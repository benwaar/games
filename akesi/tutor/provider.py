from __future__ import annotations

import logging
import os

import httpx
import instructor
import ollama
from dotenv import load_dotenv
from pydantic import BaseModel

logger = logging.getLogger(__name__)

load_dotenv()

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

GATEWAY_TIMEOUT = 300
DEFAULT_PROVIDER = "ollama"

# Per-provider token budgets.  Prompt grows from ~4.5K (phase 2) to ~9.2K
# (phase 7), so output budget must leave room.  Thinking/reasoning models
# (Claude Sonnet 5, GLM 5.3) consume part of max_tokens on internal CoT.
PROVIDER_MAX_TOKENS: dict[str, int] = {
    "ollama": 4096,
    "claude-gw": 16384,
    "glm-gw": 16384,
}

# ---------------------------------------------------------------------------
# Providers
# ---------------------------------------------------------------------------

PROVIDERS: dict = {
    "ollama": {
        "type": "ollama",
        "model": os.environ.get("OLLAMA_MODEL", "qwen3:8b"),
    },
    "claude-gw": {
        "type": "claude",
        "model": os.environ.get("CLAUDE_GW_MODEL", "uk.anthropic.claude-sonnet-5"),
        "url": os.environ.get("CLAUDE_GW_URL", ""),
        "key_env": "GATEWAY_UK_KEY",
    },
    "glm-gw": {
        "type": "openai",
        "model": os.environ.get("GLM_GW_MODEL", "zai-org/GLM-5.3-Flash"),
        "url": os.environ.get("GLM_GW_URL", ""),
        "key_env": "GATEWAY_UK_KEY",
    },
}

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _call_ollama_raw(provider: dict, prompt: str, max_tokens: int) -> str:
    response = ollama.generate(
        model=provider["model"],
        prompt=prompt,
        stream=False,
        options={"num_predict": max_tokens},
        think=False,
    )
    return response.response.strip() or "[EMPTY_RESPONSE]"


def _call_ollama_structured(provider: dict, prompt: str, max_tokens: int, response_model: type[BaseModel]) -> BaseModel:
    client = instructor.from_openai(
        _make_ollama_openai_client(provider),
    )
    return client.chat.completions.create(
        model=provider["model"],
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        response_model=response_model,
    )


def _make_ollama_openai_client(provider: dict):
    """Return an OpenAI-compatible client pointed at Ollama."""
    from openai import OpenAI  # local import — optional dependency

    return OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")


def _call_claude_raw(provider: dict, prompt: str, max_tokens: int) -> str:
    key = os.environ.get(provider["key_env"], "")
    if not key:
        return f"[ERROR: {provider['key_env']} not set]"
    if not provider.get("url"):
        return "[ERROR: CLAUDE_GW_URL not set — check .env]"

    try:
        resp = httpx.post(
            provider["url"],
            headers={
                "x-api-key": key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": provider["model"],
                "max_tokens": max_tokens,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=GATEWAY_TIMEOUT,
        )
    except httpx.TimeoutException:
        return "[EMPTY_RESPONSE]"

    if resp.status_code == 200:
        data = resp.json()
        try:
            for block in data["content"]:
                if block.get("type") == "text":
                    return block["text"].strip() or "[EMPTY_RESPONSE]"
            return "[EMPTY_RESPONSE]"
        except (KeyError, IndexError):
            return f"[ERROR: unexpected response shape: {str(data)[:200]}]"
    return f"[ERROR {resp.status_code}: {resp.text[:200]}]"


def _call_claude_structured(provider: dict, prompt: str, max_tokens: int, response_model: type[BaseModel]) -> BaseModel:
    import anthropic

    key = os.environ.get(provider["key_env"], "")
    raw_client = anthropic.Anthropic(api_key=key, base_url=provider["url"].rsplit("/messages", 1)[0].rsplit("/v1", 1)[0])
    client = instructor.from_anthropic(raw_client)
    return client.messages.create(
        model=provider["model"],
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}],
        response_model=response_model,
    )


def _call_openai_raw(provider: dict, prompt: str, max_tokens: int) -> str:
    key = os.environ.get(provider["key_env"], "")
    if not key:
        return f"[ERROR: {provider['key_env']} not set]"
    if not provider.get("url"):
        return "[ERROR: GLM_GW_URL not set — check .env]"

    try:
        resp = httpx.post(
            provider["url"],
            headers={
                "Authorization": f"Bearer {key}",
                "content-type": "application/json",
            },
            json={
                "model": provider["model"],
                "max_tokens": max_tokens,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=GATEWAY_TIMEOUT,
        )
    except httpx.TimeoutException:
        return "[EMPTY_RESPONSE]"

    if resp.status_code == 200:
        data = resp.json()
        try:
            return data["choices"][0]["message"]["content"].strip() or "[EMPTY_RESPONSE]"
        except (KeyError, IndexError):
            return f"[ERROR: unexpected response shape: {str(data)[:200]}]"
    return f"[ERROR {resp.status_code}: {resp.text[:200]}]"


def _call_openai_structured(provider: dict, prompt: str, max_tokens: int, response_model: type[BaseModel]) -> BaseModel:
    from openai import OpenAI

    key = os.environ.get(provider["key_env"], "")
    raw_client = OpenAI(base_url=provider["url"].rsplit("/chat/completions", 1)[0], api_key=key)
    client = instructor.from_openai(raw_client)
    return client.chat.completions.create(
        model=provider["model"],
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        response_model=response_model,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def call_provider(
    provider_name: str,
    prompt: str,
    max_tokens: int | None = None,
    response_model: type[BaseModel] | None = None,
) -> str | BaseModel:
    """Call the named provider with a prompt.

    Returns a raw string when response_model is None, or a validated
    Pydantic object when response_model is provided.
    """
    provider = PROVIDERS.get(provider_name)
    if provider is None:
        known = ", ".join(PROVIDERS)
        raise ValueError(f"Unknown provider '{provider_name}'. Known: {known}")

    if max_tokens is None:
        max_tokens = PROVIDER_MAX_TOKENS.get(provider_name, 2048)

    ptype = provider["type"]

    if response_model is None:
        if ptype == "ollama":
            return _call_ollama_raw(provider, prompt, max_tokens)
        if ptype == "claude":
            return _call_claude_raw(provider, prompt, max_tokens)
        if ptype == "openai":
            return _call_openai_raw(provider, prompt, max_tokens)
    else:
        if ptype == "ollama":
            return _call_ollama_structured(provider, prompt, max_tokens, response_model)
        if ptype == "claude":
            return _call_claude_structured(provider, prompt, max_tokens, response_model)
        if ptype == "openai":
            return _call_openai_structured(provider, prompt, max_tokens, response_model)

    raise ValueError(f"Unknown provider type '{ptype}'")


# ---------------------------------------------------------------------------
# Resilient wrapper — structured with regex fallback
# ---------------------------------------------------------------------------

_FALLBACK_EXTRACTORS: dict[type[BaseModel], object] = {}


def _get_fallback_extractors() -> dict[type[BaseModel], object]:
    """Lazy import to avoid circular imports at module load time."""
    if not _FALLBACK_EXTRACTORS:
        from tutor.fallback import (
            extract_builder_response,
            extract_challenge_response,
            extract_phase_guidance,
            extract_tutor_response,
        )
        from tutor.models import BuilderResponse, ChallengeResponse, PhaseGuidance, TutorResponse

        _FALLBACK_EXTRACTORS[BuilderResponse] = extract_builder_response
        _FALLBACK_EXTRACTORS[TutorResponse] = extract_tutor_response
        _FALLBACK_EXTRACTORS[PhaseGuidance] = extract_phase_guidance
        _FALLBACK_EXTRACTORS[ChallengeResponse] = extract_challenge_response
    return _FALLBACK_EXTRACTORS


def call_provider_resilient(
    provider_name: str,
    prompt: str,
    max_tokens: int | None = None,
    response_model: type[BaseModel] | None = None,
) -> str | BaseModel:
    """Call the named provider with optional structured output and regex fallback.

    When response_model is None, behaves identically to call_provider().
    When response_model is provided:
      1. Try structured output via instructor (call_provider with response_model).
      2. On any exception, fall back to raw text + regex extraction.
      3. Return a validated Pydantic model either way.

    Logs which path was taken for debugging.
    """
    if response_model is None:
        return call_provider(provider_name, prompt, max_tokens=max_tokens)

    # --- Structured path ---
    try:
        result = call_provider(provider_name, prompt, max_tokens=max_tokens, response_model=response_model)
        logger.debug("provider_resilient: structured path succeeded for %s", provider_name)
        return result
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "provider_resilient: structured output failed (%s: %s) — falling back to regex extraction",
            type(exc).__name__,
            exc,
        )

    # --- Fallback: raw text + regex ---
    raw = call_provider(provider_name, prompt, max_tokens=max_tokens, response_model=None)
    if not isinstance(raw, str):
        raise TypeError(f"Expected str from raw call, got {type(raw)}")

    extractors = _get_fallback_extractors()
    extractor = extractors.get(response_model)
    if extractor is None:
        raise ValueError(
            f"No regex fallback extractor registered for {response_model.__name__}. "
            "Register one in tutor/fallback.py and add it to _get_fallback_extractors()."
        )

    logger.debug("provider_resilient: running regex fallback for %s", response_model.__name__)
    return extractor(raw)  # type: ignore[call-arg]

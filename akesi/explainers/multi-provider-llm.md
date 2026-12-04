# Multi-Provider LLM — Local and Gateway

The akesi tutor can talk to different LLMs without changing any calling code. `provider.py` defines a provider registry and routes calls based on provider type, handling the protocol differences between Ollama, Claude, and OpenAI-compatible APIs.

---

## The provider registry

Each provider is a dict with a type and connection details:

```python
PROVIDERS = {
    "ollama":    {"type": "ollama",  "model": "qwen3:8b"},
    "claude-gw": {"type": "claude",  "model": "uk.anthropic.claude-sonnet-5", "url": "...", "key_env": "GATEWAY_UK_KEY"},
    "glm-gw":   {"type": "openai",  "model": "zai-org/GLM-5.3-Flash",        "url": "...", "key_env": "GATEWAY_UK_KEY"},
}
```

The `type` field determines the protocol. The `model`, `url`, and `key_env` fields vary per provider. URLs and keys come from environment variables (loaded from `.env`).

---

## Three provider types

### `ollama` — local, no key needed

Talks to Ollama running on `localhost:11434`. Uses the `ollama` Python package for raw calls and wraps it with an OpenAI-compatible client for structured output (instructor needs an OpenAI-shaped client).

Default model: `qwen3:8b` — small enough to run on a laptop, good enough for teaching responses.

### `claude` — Anthropic API via gateway

Sends requests to a gateway URL using the Anthropic messages format (`x-api-key` header, `content[].type=text` response shape). Uses `httpx` for raw calls, `anthropic` + `instructor` for structured output.

The gateway proxies to Anthropic — the URL and key come from your team's API gateway, not direct Anthropic credentials.

### `openai` — OpenAI-compatible APIs via gateway

Same gateway, different protocol. Uses the standard OpenAI chat completions format (`Authorization: Bearer` header, `choices[].message.content` response shape). GLM and other OpenAI-compatible models use this type.

---

## Raw vs structured calls

Every provider supports two modes:

**Raw** — send a prompt, get a string back. Used for one-shot queries and the builder (which extracts code blocks from freeform text).

**Structured** — send a prompt + a Pydantic model class, get a validated object back. Uses `instructor` to wrap the underlying client. The LLM is constrained to return JSON matching the model schema.

```python
# Raw — returns str
response = call_provider("ollama", "What is a decision tree?")

# Structured — returns TutorResponse
response = call_provider("ollama", prompt, response_model=TutorResponse)
```

The public API is `call_provider()` — it checks the provider type, picks the right internal function (`_call_ollama_raw`, `_call_claude_structured`, etc.), and returns the result.

---

## Resilient calls with regex fallback

Structured output can fail — the model returns malformed JSON, instructor can't parse it, or the provider doesn't support function calling well. `call_provider_resilient()` handles this:

1. Try structured output via instructor
2. On any exception, fall back to a raw text call
3. Parse the raw text with regex extractors from `fallback.py`
4. Return a validated Pydantic model either way

Each response model has a matching regex extractor:

| Model | Extractor | Strategy |
|-------|-----------|----------|
| `TutorResponse` | `extract_tutor_response` | Strip code blocks for explanation, first fence for hint, bold/backtick for terms |
| `BuilderResponse` | `extract_builder_response` | First prose paragraph for explanation, tagged code blocks for files |
| `PhaseGuidance` | `extract_phase_guidance` | First paragraphs for phase/build info, bold terms for concepts |
| `ChallengeResponse` | `extract_challenge_response` | Sequential paragraphs for question/hint/approach |

This means the tutor works even when the LLM ignores the schema — it just parses the freeform response instead.

---

## Token budgets

Different providers have different context windows and costs, so each gets its own max_tokens:

```python
PROVIDER_MAX_TOKENS = {
    "ollama":    4096,
    "claude-gw": 16384,
    "glm-gw":    16384,
}
```

The builder uses a fixed 8192 token budget regardless of provider, since it needs room for code blocks.

---

## Switching providers

In the REPL: `/switch claude-gw`

In scripts: edit the `PROVIDER` variable in `scripts/tutor.sh` or `scripts/builder.sh`.

Programmatically: pass a different `provider_name` string. All calling code is provider-agnostic.

---

## Key design decisions

- **Registry, not inheritance** — providers are dicts in a flat dict, not a class hierarchy. Adding a provider is adding a dict entry.
- **Type-based dispatch** — `call_provider` switches on `provider["type"]`, not the provider name. Multiple providers can share a type (e.g. two different OpenAI-compatible gateways).
- **Instructor for structured output** — wraps the native client, works with Ollama/Anthropic/OpenAI. One library covers all three.
- **Regex fallback is mandatory** — local models (qwen3:8b) are unreliable at JSON mode. The fallback path is not an edge case; it's the normal path for Ollama.
- **Keys from env, not config** — `.env` file, loaded with `python-dotenv`. No secrets in code.

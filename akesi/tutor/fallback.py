"""Regex-based fallback extractors for when structured output fails.

Each function parses a raw LLM text response into a Pydantic model,
providing a graceful degradation path from instructor+pydantic.
"""

from __future__ import annotations

import logging
import re

from tutor.builder import extract_code_blocks
from tutor.models import BuilderResponse, ChallengeResponse, PhaseGuidance, TutorResponse

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# BuilderResponse extraction
# ---------------------------------------------------------------------------


def extract_builder_response(text: str) -> BuilderResponse:
    """Parse a raw LLM builder response into a BuilderResponse.

    Extracts:
    - explanation: first non-code paragraph
    - files: tagged code blocks (```c:path)
    - next_step: last paragraph or fallback
    """
    explanation = _first_prose_paragraph(text)
    files = extract_code_blocks(text)
    next_step = _last_prose_paragraph(text) or "Continue building."

    # Avoid returning the explanation as next_step when they'd be identical
    if next_step == explanation:
        next_step = "Continue building."

    logger.debug(
        "fallback extract_builder_response: explanation=%d chars, files=%d, next_step=%d chars",
        len(explanation),
        len(files),
        len(next_step),
    )
    return BuilderResponse(explanation=explanation, files=files, next_step=next_step)


# ---------------------------------------------------------------------------
# TutorResponse extraction
# ---------------------------------------------------------------------------


def extract_tutor_response(text: str) -> TutorResponse:
    """Parse a raw LLM tutor response into a TutorResponse.

    Extracts:
    - explanation: main body (text with code blocks stripped)
    - code_hint: first fenced code block (any language)
    - next_step: line starting with 'Next:' / 'Try:' or last sentence
    - key_terms: words in **bold** or `backticks`
    """
    explanation = _strip_code_blocks(text).strip()
    code_hint = _first_code_block(text)
    next_step = _next_step_line(text)
    key_terms = _extract_key_terms(text)

    logger.debug(
        "fallback extract_tutor_response: explanation=%d chars, hint=%s, terms=%d",
        len(explanation),
        "yes" if code_hint else "no",
        len(key_terms),
    )
    return TutorResponse(
        explanation=explanation,
        code_hint=code_hint,
        next_step=next_step,
        key_terms=key_terms,
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _first_prose_paragraph(text: str) -> str:
    """Return first paragraph that contains no code fence markers."""
    paragraphs = _prose_paragraphs(text)
    return paragraphs[0] if paragraphs else text[:200].strip()


def _last_prose_paragraph(text: str) -> str:
    """Return last paragraph that contains no code fence markers."""
    paragraphs = _prose_paragraphs(text)
    return paragraphs[-1] if paragraphs else ""


def _prose_paragraphs(text: str) -> list[str]:
    """Split text into paragraphs, skipping code fence blocks."""
    # Remove fenced blocks entirely
    without_fences = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    # Split on blank lines
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", without_fences)]
    return [p for p in paragraphs if p]


def _strip_code_blocks(text: str) -> str:
    """Remove all fenced code blocks from text."""
    return re.sub(r"```.*?```", "", text, flags=re.DOTALL)


def _first_code_block(text: str) -> str | None:
    """Extract the content of the first fenced code block."""
    match = re.search(r"```[^\n]*\n(.*?)```", text, re.DOTALL)
    return match.group(1).strip() if match else None


def _next_step_line(text: str) -> str | None:
    """Find a line starting with 'Next:' or 'Try:', else return last sentence."""
    for line in text.splitlines():
        stripped = line.strip()
        if re.match(r"^(Next:|Try:)", stripped, re.IGNORECASE):
            return stripped
    # Fall back to last non-empty sentence in prose
    prose = _strip_code_blocks(text).strip()
    sentences = re.split(r"(?<=[.!?])\s+", prose)
    sentences = [s.strip() for s in sentences if s.strip()]
    return sentences[-1] if sentences else None


def _extract_key_terms(text: str) -> list[str]:
    """Extract **bold** and `backtick` terms from text, deduplicated."""
    bold = re.findall(r"\*\*(.+?)\*\*", text)
    backtick = re.findall(r"`([^`\n]+)`", text)
    seen: set[str] = set()
    terms: list[str] = []
    for term in bold + backtick:
        clean = term.strip()
        if clean and clean not in seen:
            seen.add(clean)
            terms.append(clean)
    return terms


# ---------------------------------------------------------------------------
# PhaseGuidance extraction
# ---------------------------------------------------------------------------


def extract_phase_guidance(text: str) -> PhaseGuidance:
    """Parse raw LLM text into a PhaseGuidance model."""
    paragraphs = _prose_paragraphs(text)
    phase_name = paragraphs[0][:100] if paragraphs else "Current phase"
    what_to_build = paragraphs[1] if len(paragraphs) > 1 else paragraphs[0] if paragraphs else text[:200]
    ml_concepts = _extract_key_terms(text)[:5]
    first_step = _next_step_line(text) or (paragraphs[-1] if paragraphs else "Start building.")
    return PhaseGuidance(
        phase_name=phase_name,
        what_to_build=what_to_build,
        ml_concepts=ml_concepts,
        first_step=first_step,
    )


# ---------------------------------------------------------------------------
# ChallengeResponse extraction
# ---------------------------------------------------------------------------


def extract_challenge_response(text: str) -> ChallengeResponse:
    """Parse raw LLM text into a ChallengeResponse model."""
    paragraphs = _prose_paragraphs(text)
    question = paragraphs[0] if paragraphs else text[:200]
    hint = paragraphs[1] if len(paragraphs) > 1 else ""
    expected_approach = paragraphs[2] if len(paragraphs) > 2 else paragraphs[-1] if len(paragraphs) > 1 else ""
    return ChallengeResponse(
        question=question,
        hint=hint,
        expected_approach=expected_approach,
    )

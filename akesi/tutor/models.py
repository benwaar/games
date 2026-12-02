from __future__ import annotations

from pydantic import BaseModel


class TutorResponse(BaseModel):
    """Standard teaching response."""

    explanation: str
    code_hint: str | None = None
    next_step: str | None = None
    key_terms: list[str] = []


class PhaseGuidance(BaseModel):
    """Response when asking about current phase."""

    phase_name: str
    what_to_build: str
    ml_concepts: list[str]
    first_step: str


class ChallengeResponse(BaseModel):
    """Response to 'challenge me'."""

    question: str
    hint: str
    expected_approach: str


class BuilderResponse(BaseModel):
    """Response from code generation."""

    explanation: str
    files: list[dict]  # [{path: str, content: str}]
    next_step: str


class CompileResult(BaseModel):
    """Result of a compile check."""

    success: bool
    errors: str = ""
    warnings: str = ""

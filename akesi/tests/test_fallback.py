"""Tests for the regex fallback extraction system."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from tutor.fallback import extract_builder_response, extract_tutor_response
from tutor.models import BuilderResponse, TutorResponse

FIXTURES = Path(__file__).parent / "fixtures"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _fixture(name: str) -> str:
    return (FIXTURES / name).read_text()


# ---------------------------------------------------------------------------
# extract_builder_response
# ---------------------------------------------------------------------------


def test_extract_builder_good_has_files():
    """Good builder fixture produces the expected code blocks."""
    result = extract_builder_response(_fixture("builder_ollama_good.txt"))
    assert isinstance(result, BuilderResponse)
    assert len(result.files) == 2
    paths = [f["path"] for f in result.files]
    assert "src/game.h" in paths
    assert "src/game.c" in paths


def test_extract_builder_good_has_explanation():
    """Good builder fixture produces a non-empty explanation."""
    result = extract_builder_response(_fixture("builder_ollama_good.txt"))
    assert len(result.explanation) > 10


def test_extract_builder_good_next_step():
    """Good builder fixture picks up the trailing next-step paragraph."""
    result = extract_builder_response(_fixture("builder_ollama_good.txt"))
    assert result.next_step != "Continue building."
    assert len(result.next_step) > 5


def test_extract_builder_bad_json_still_gets_files():
    """Broken JSON fixture still extracts code blocks via regex."""
    result = extract_builder_response(_fixture("builder_ollama_bad_json.txt"))
    assert isinstance(result, BuilderResponse)
    assert len(result.files) == 2


def test_extract_builder_bad_json_has_explanation():
    """Broken JSON fixture still provides a sensible explanation."""
    result = extract_builder_response(_fixture("builder_ollama_bad_json.txt"))
    assert len(result.explanation) > 5


def test_extract_builder_messy_input():
    """extract_builder_response handles text with no code blocks."""
    text = "Just some plain text with no code.\n\nAnd a second paragraph."
    result = extract_builder_response(text)
    assert isinstance(result, BuilderResponse)
    assert result.files == []
    assert len(result.explanation) > 0


def test_extract_builder_empty_input():
    """extract_builder_response handles empty string without crashing."""
    result = extract_builder_response("")
    assert isinstance(result, BuilderResponse)
    assert result.next_step == "Continue building."


# ---------------------------------------------------------------------------
# extract_tutor_response
# ---------------------------------------------------------------------------


def test_extract_tutor_good_has_explanation():
    """Good tutor fixture produces a non-empty explanation."""
    result = extract_tutor_response(_fixture("tutor_response_good.txt"))
    assert isinstance(result, TutorResponse)
    assert len(result.explanation) > 20


def test_extract_tutor_good_has_code_hint():
    """Good tutor fixture extracts the first code block as hint."""
    result = extract_tutor_response(_fixture("tutor_response_good.txt"))
    assert result.code_hint is not None
    assert "fixed8" in result.code_hint


def test_extract_tutor_good_next_step_from_next_prefix():
    """Good tutor fixture picks 'Next: ...' line as next_step."""
    result = extract_tutor_response(_fixture("tutor_response_good.txt"))
    assert result.next_step is not None
    assert result.next_step.startswith("Next:")


def test_extract_tutor_good_key_terms():
    """Good tutor fixture extracts bold and backtick terms."""
    result = extract_tutor_response(_fixture("tutor_response_good.txt"))
    assert len(result.key_terms) > 0
    # fixture has `fixed8`, `TO_FIXED`, `FROM_FIXED`, **bit shift** etc.
    assert any("fixed8" in t or "shift" in t.lower() for t in result.key_terms)


def test_extract_tutor_messy_no_code():
    """extract_tutor_response handles text with no code blocks."""
    text = "Plain text. No code here. Just an explanation.\n\nTry: attempt this yourself."
    result = extract_tutor_response(text)
    assert isinstance(result, TutorResponse)
    assert result.code_hint is None
    assert result.next_step is not None
    assert result.next_step.startswith("Try:")


def test_extract_tutor_empty():
    """extract_tutor_response handles empty string without crashing."""
    result = extract_tutor_response("")
    assert isinstance(result, TutorResponse)
    assert result.explanation == ""
    assert result.key_terms == []


def test_extract_tutor_key_terms_deduped():
    """Key terms appear only once even if repeated in text."""
    text = "Use `fixed8` here and `fixed8` there. Also **fixed8** in bold."
    result = extract_tutor_response(text)
    assert result.key_terms.count("fixed8") == 1


# ---------------------------------------------------------------------------
# Fixture files load correctly
# ---------------------------------------------------------------------------


def test_fixtures_exist():
    """All expected fixture files are present."""
    for name in ("builder_ollama_good.txt", "builder_ollama_bad_json.txt", "tutor_response_good.txt"):
        path = FIXTURES / name
        assert path.exists(), f"Missing fixture: {name}"
        assert path.stat().st_size > 0, f"Empty fixture: {name}"


def test_fixture_good_builder_parses_to_model():
    """builder_ollama_good.txt produces a valid BuilderResponse."""
    result = extract_builder_response(_fixture("builder_ollama_good.txt"))
    # Pydantic will raise if required fields are missing
    assert result.explanation
    assert isinstance(result.files, list)
    assert isinstance(result.next_step, str)


def test_fixture_tutor_good_parses_to_model():
    """tutor_response_good.txt produces a valid TutorResponse."""
    result = extract_tutor_response(_fixture("tutor_response_good.txt"))
    assert result.explanation
    assert isinstance(result.key_terms, list)


# ---------------------------------------------------------------------------
# call_provider_resilient fallback behaviour
# ---------------------------------------------------------------------------


def test_resilient_no_model_calls_raw():
    """With no response_model, call_provider_resilient delegates to call_provider."""
    with patch("tutor.provider.call_provider", return_value="raw text") as mock_cp:
        from tutor.provider import call_provider_resilient

        result = call_provider_resilient("ollama", "hello", response_model=None)
        assert result == "raw text"
        mock_cp.assert_called_once_with("ollama", "hello", max_tokens=None)


def test_resilient_structured_success():
    """call_provider_resilient returns structured model when first call succeeds."""
    expected = TutorResponse(explanation="ok", next_step="go")

    with patch("tutor.provider.call_provider", return_value=expected) as mock_cp:
        from tutor.provider import call_provider_resilient

        result = call_provider_resilient("ollama", "hello", response_model=TutorResponse)
        assert result is expected
        # Only one call — no fallback
        mock_cp.assert_called_once()


def test_resilient_falls_back_on_structured_failure():
    """call_provider_resilient falls back to regex when structured output raises."""
    raw_text = _fixture("tutor_response_good.txt")

    call_counts = [0]

    def side_effect(provider_name, prompt, max_tokens=None, response_model=None):
        call_counts[0] += 1
        if response_model is not None:
            raise ValueError("Simulated instructor failure")
        return raw_text

    with patch("tutor.provider.call_provider", side_effect=side_effect):
        from tutor.provider import call_provider_resilient

        result = call_provider_resilient("ollama", "hello", response_model=TutorResponse)
        assert isinstance(result, TutorResponse)
        assert result.explanation  # something was extracted
        assert call_counts[0] == 2  # structured attempt + raw fallback


def test_resilient_fallback_raises_for_unregistered_model():
    """Raises ValueError when no extractor is registered for the response_model."""
    from tutor.models import CompileResult

    with patch("tutor.provider.call_provider", side_effect=[ValueError("fail"), "some raw text"]):
        from tutor.provider import call_provider_resilient

        with pytest.raises(ValueError, match="No regex fallback extractor registered"):
            call_provider_resilient("ollama", "hello", response_model=CompileResult)

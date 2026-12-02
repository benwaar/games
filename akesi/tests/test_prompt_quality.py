import pytest
from unittest.mock import patch
from tutor.models import TutorResponse


def _mock_tutor_response(**kwargs):
    """Return a valid TutorResponse for mocking."""
    return TutorResponse(
        explanation="Test explanation",
        code_hint=None,
        next_step=None,
        key_terms=[],
    )


def test_tutor_prompt_includes_system_prompt():
    """Tutor prompt contains the system prompt."""
    from tutor.repl import generate, History
    from tutor.prompts import SYSTEM_PROMPT

    captured = {}

    def capture_provider(provider_name, prompt, max_tokens=2048, response_model=None):
        captured["prompt"] = prompt
        return _mock_tutor_response()

    with patch("tutor.repl.call_provider_resilient", side_effect=capture_provider):
        chunks = [{"text": "test chunk", "index": 0, "score": 0.9}]
        history = History()
        generate("what is a decision tree?", chunks, history, "ollama", 4)

    assert SYSTEM_PROMPT in captured["prompt"]


def test_tutor_prompt_includes_chunks():
    """Tutor prompt includes retrieved knowledge chunks."""
    from tutor.repl import generate, History

    captured = {}

    def capture_provider(provider_name, prompt, max_tokens=2048, response_model=None):
        captured["prompt"] = prompt
        return _mock_tutor_response()

    with patch("tutor.repl.call_provider_resilient", side_effect=capture_provider):
        chunks = [
            {"text": "Decision trees split data on features", "index": 0, "score": 0.95},
            {"text": "Boosting combines weak learners", "index": 5, "score": 0.7},
        ]
        history = History()
        generate("explain decision trees", chunks, history, "ollama", 4)

    assert "Decision trees split data on features" in captured["prompt"]
    assert "Boosting combines weak learners" in captured["prompt"]


def test_tutor_prompt_includes_phase():
    """Tutor prompt includes phase context when phase is set."""
    from tutor.repl import generate, History

    captured = {}

    def capture_provider(provider_name, prompt, max_tokens=2048, response_model=None):
        captured["prompt"] = prompt
        return _mock_tutor_response()

    with patch("tutor.repl.call_provider_resilient", side_effect=capture_provider):
        chunks = [{"text": "chunk", "index": 0, "score": 0.5}]
        history = History()
        generate("help", chunks, history, "ollama", 4)

    assert "Phase 4" in captured["prompt"]


def test_tutor_prompt_includes_history():
    """Tutor prompt includes conversation history."""
    from tutor.repl import generate, History

    captured = {}

    def capture_provider(provider_name, prompt, max_tokens=2048, response_model=None):
        captured["prompt"] = prompt
        return _mock_tutor_response()

    history = History()
    history.add("user", "what is k-means?")
    history.add("assistant", "K-means is a clustering algorithm.")

    with patch("tutor.repl.call_provider_resilient", side_effect=capture_provider):
        chunks = [{"text": "chunk", "index": 0, "score": 0.5}]
        generate("tell me more", chunks, history, "ollama", 6)

    assert "what is k-means?" in captured["prompt"]
    assert "K-means is a clustering algorithm" in captured["prompt"]

import pytest
from pathlib import Path

# Test corpus chunking
def test_load_chunks_splits_on_separator():
    """Chunks are split on --- separators."""
    from tutor.corpus import load_chunks
    chunks = load_chunks(str(Path(__file__).parent.parent / "knowledge" / "classic_ml.md"))
    assert len(chunks) > 10  # should have ~31 chunks
    for chunk in chunks:
        assert "text" in chunk
        assert "index" in chunk
        assert len(chunk["text"].strip()) > 0

def test_load_chunks_no_empty():
    """No empty chunks after splitting."""
    from tutor.corpus import load_chunks
    chunks = load_chunks(str(Path(__file__).parent.parent / "knowledge" / "classic_ml.md"))
    for chunk in chunks:
        assert chunk["text"].strip() != ""

# Test models
def test_tutor_response_model():
    """TutorResponse validates correctly."""
    from tutor.models import TutorResponse
    resp = TutorResponse(
        explanation="Decision trees split data on feature thresholds.",
        code_hint="if (enemy_dist < threshold) { attack(); }",
        next_step="Try implementing a 3-level tree",
        key_terms=["decision tree", "threshold", "split"]
    )
    assert resp.explanation
    assert resp.key_terms == ["decision tree", "threshold", "split"]

def test_tutor_response_optional_fields():
    """Optional fields default to None/empty."""
    from tutor.models import TutorResponse
    resp = TutorResponse(explanation="Basic explanation")
    assert resp.code_hint is None
    assert resp.next_step is None
    assert resp.key_terms == []

def test_phase_guidance_model():
    """PhaseGuidance validates correctly."""
    from tutor.models import PhaseGuidance
    resp = PhaseGuidance(
        phase_name="Phase 4: Decision Tree",
        what_to_build="Grunt enemy AI using a decision tree",
        ml_concepts=["decision tree", "feature selection", "threshold"],
        first_step="Collect training data from player behaviour"
    )
    assert "decision tree" in resp.ml_concepts

def test_challenge_response_model():
    """ChallengeResponse validates correctly."""
    from tutor.models import ChallengeResponse
    resp = ChallengeResponse(
        question="How would you handle enemy distance in fixed-point?",
        hint="Think about 8.8 format",
        expected_approach="Use 8.8 fixed-point with Manhattan distance"
    )
    assert resp.question


# ---------------------------------------------------------------------------
# _phase_context tests
# ---------------------------------------------------------------------------

def test_phase_context_no_step():
    """_phase_context with no step_info returns phase description only."""
    from tutor.repl import _phase_context
    result = _phase_context(4)
    assert "Phase 4" in result
    assert "Decision tree" in result
    assert "Current step" not in result

def test_phase_context_with_step_info():
    """_phase_context with active step includes step heading."""
    from tutor.repl import _phase_context
    step = {"phase": 4, "step": "4.2", "title": "Export thresholds", "file": ""}
    result = _phase_context(4, step_info=step)
    assert "Phase 4" in result
    assert "Current step" in result
    assert "4.2" in result
    assert "Export thresholds" in result

def test_phase_context_step_done_omits_step_heading():
    """_phase_context with step='done' does not add step heading."""
    from tutor.repl import _phase_context
    step = {"phase": 7, "step": "done", "title": "All exercises complete", "file": ""}
    result = _phase_context(7, step_info=step)
    assert "Current step" not in result

def test_phase_context_with_concepts():
    """_phase_context with concepts includes phase concepts block."""
    from tutor.repl import _phase_context
    concepts = [
        {"concept": "Decision tree", "type": "ML", "description": "splits on thresholds"},
        {"concept": "Fixed-point", "type": "C", "description": "integer arithmetic"},
    ]
    result = _phase_context(4, concepts=concepts)
    assert "Phase concepts" in result
    assert "Decision tree" in result
    assert "Fixed-point" in result

def test_phase_context_unknown_phase_returns_empty():
    """_phase_context for an unknown phase returns empty string."""
    from tutor.repl import _phase_context
    assert _phase_context(99) == ""


# ---------------------------------------------------------------------------
# _generate_phase_guidance prompt-shape tests
# ---------------------------------------------------------------------------

def test_generate_phase_guidance_step_in_prompt(monkeypatch):
    """Prompt sent to provider includes step number and title when step_info provided."""
    from tutor import repl

    captured: list[str] = []

    def fake_call(provider, prompt, max_tokens, response_model):
        captured.append(prompt)
        from tutor.models import PhaseGuidance
        return PhaseGuidance(
            phase_name="Phase 4",
            what_to_build="build grunt",
            ml_concepts=[],
            first_step="write if/else",
        )

    monkeypatch.setattr(repl, "call_provider_resilient", fake_call)

    step = {"phase": 4, "step": "4.3", "title": "Add fixed-point thresholds", "file": ""}
    repl._generate_phase_guidance("ollama", 4, step_info=step)

    assert len(captured) == 1
    prompt = captured[0]
    assert "4.3" in prompt
    assert "Add fixed-point thresholds" in prompt
    assert "Focus specifically on this step" in prompt

def test_generate_phase_guidance_no_step_whole_phase_prompt(monkeypatch):
    """Without step_info the prompt targets the whole phase, not a step."""
    from tutor import repl

    captured: list[str] = []

    def fake_call(provider, prompt, max_tokens, response_model):
        captured.append(prompt)
        from tutor.models import PhaseGuidance
        return PhaseGuidance(
            phase_name="Phase 4",
            what_to_build="build grunt",
            ml_concepts=[],
            first_step="write if/else",
        )

    monkeypatch.setattr(repl, "call_provider_resilient", fake_call)

    repl._generate_phase_guidance("ollama", 4)

    prompt = captured[0]
    assert "Phase 4" in prompt
    assert "Focus specifically on this step" not in prompt

def test_generate_phase_guidance_concepts_in_prompt(monkeypatch):
    """Concepts are included in the prompt when supplied."""
    from tutor import repl

    captured: list[str] = []

    def fake_call(provider, prompt, max_tokens, response_model):
        captured.append(prompt)
        from tutor.models import PhaseGuidance
        return PhaseGuidance(
            phase_name="Phase 4",
            what_to_build="build grunt",
            ml_concepts=[],
            first_step="write if/else",
        )

    monkeypatch.setattr(repl, "call_provider_resilient", fake_call)

    concepts = [{"concept": "Gini impurity", "type": "ML", "description": "split quality metric"}]
    repl._generate_phase_guidance("ollama", 4, concepts=concepts)

    assert "Gini impurity" in captured[0]


# ---------------------------------------------------------------------------
# _augment_query tests
# ---------------------------------------------------------------------------

def test_augment_query_appends_concept_names():
    """Concept names are appended to the question."""
    from tutor.repl import _augment_query
    concepts = [
        {"concept": "decision tree", "type": "ML", "description": "..."},
        {"concept": "entropy", "type": "ML", "description": "..."},
        {"concept": "threshold", "type": "C", "description": "..."},
    ]
    result = _augment_query("how does a decision tree work?", concepts)
    assert result.startswith("how does a decision tree work?")
    assert "decision tree" in result
    assert "entropy" in result
    assert "threshold" in result


def test_augment_query_no_concepts_returns_original():
    """Empty concepts list returns the original question unchanged."""
    from tutor.repl import _augment_query
    result = _augment_query("what is entropy?", [])
    assert result == "what is entropy?"


def test_augment_query_separator():
    """Concept names are space-separated and appended after the question."""
    from tutor.repl import _augment_query
    concepts = [
        {"concept": "alpha", "type": "ML", "description": "..."},
        {"concept": "beta", "type": "ML", "description": "..."},
    ]
    result = _augment_query("test question", concepts)
    assert result == "test question alpha beta"


# ---------------------------------------------------------------------------
# _diff_block tests
# ---------------------------------------------------------------------------

def test_diff_block_none_returns_empty():
    """None diff produces empty string."""
    from tutor.repl import _diff_block
    assert _diff_block(None) == ""


def test_diff_block_formats_as_section():
    """Diff content is wrapped in a ## section and code fence."""
    from tutor.repl import _diff_block
    result = _diff_block("+ added line\n- removed line")
    assert "## What changed in this phase" in result
    assert "```diff" in result
    assert "+ added line" in result


def test_diff_block_truncates_long_diffs():
    """Diffs longer than DIFF_MAX_CHARS are truncated."""
    from tutor.repl import _diff_block, DIFF_MAX_CHARS
    long_diff = "x" * (DIFF_MAX_CHARS + 500)
    result = _diff_block(long_diff)
    assert "... (truncated)" in result
    assert len(result) < DIFF_MAX_CHARS + 200


def test_diff_block_short_diff_not_truncated():
    """Short diffs are not truncated."""
    from tutor.repl import _diff_block
    short_diff = "+ one line"
    result = _diff_block(short_diff)
    assert "... (truncated)" not in result
    assert "+ one line" in result


# ---------------------------------------------------------------------------
# read_phase_diff (via builder import) tests
# ---------------------------------------------------------------------------

def test_read_phase_diff_existing():
    """Returns diff text for a phase that has a consecutive diff."""
    from tutor.builder import read_phase_diff
    result = read_phase_diff(2)
    assert result is not None
    assert len(result) > 0


def test_read_phase_diff_missing_returns_none():
    """Returns None when no diff file exists for the given phase."""
    from tutor.builder import read_phase_diff
    result = read_phase_diff(99)
    assert result is None


# ---------------------------------------------------------------------------
# generate() includes diff in prompt
# ---------------------------------------------------------------------------

def test_generate_includes_diff_in_prompt(monkeypatch):
    """When phase_diff is provided, the prompt contains the diff section."""
    from tutor import repl

    captured: list[str] = []

    def fake_call(provider, prompt, max_tokens, response_model):
        captured.append(prompt)
        from tutor.models import TutorResponse
        return TutorResponse(explanation="ok")

    monkeypatch.setattr(repl, "call_provider_resilient", fake_call)

    history = repl.History()
    chunks = [{"index": 0, "score": 0.9, "text": "some knowledge"}]
    repl.generate(
        "what is a tree?",
        chunks,
        history,
        "ollama",
        phase=4,
        phase_diff="+ added enemy_tree.c\n- removed enemy_simple.c",
    )

    assert len(captured) == 1
    assert "What changed in this phase" in captured[0]
    assert "enemy_tree.c" in captured[0]


def test_generate_no_diff_omits_section(monkeypatch):
    """When phase_diff is None, the diff section is absent from the prompt."""
    from tutor import repl

    captured: list[str] = []

    def fake_call(provider, prompt, max_tokens, response_model):
        captured.append(prompt)
        from tutor.models import TutorResponse
        return TutorResponse(explanation="ok")

    monkeypatch.setattr(repl, "call_provider_resilient", fake_call)

    history = repl.History()
    chunks = [{"index": 0, "score": 0.9, "text": "some knowledge"}]
    repl.generate("what is a tree?", chunks, history, "ollama", phase=4, phase_diff=None)

    assert "What changed in this phase" not in captured[0]


# ---------------------------------------------------------------------------
# _generate_phase_guidance includes diff in prompt
# ---------------------------------------------------------------------------

def test_generate_phase_guidance_diff_in_prompt(monkeypatch):
    """phase_diff is included in the /phase guidance prompt."""
    from tutor import repl

    captured: list[str] = []

    def fake_call(provider, prompt, max_tokens, response_model):
        captured.append(prompt)
        from tutor.models import PhaseGuidance
        return PhaseGuidance(
            phase_name="Phase 4",
            what_to_build="build grunt",
            ml_concepts=[],
            first_step="write if/else",
        )

    monkeypatch.setattr(repl, "call_provider_resilient", fake_call)

    repl._generate_phase_guidance("ollama", 4, phase_diff="+ enemy_tree.c added")

    assert "What changed in this phase" in captured[0]
    assert "enemy_tree.c" in captured[0]

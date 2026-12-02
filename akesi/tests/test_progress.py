"""Tests for tutor/progress.py.

Uses the actual exercise files and concept map in the repo as test data.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tutor.progress import (
    find_current_step,
    get_concepts_up_to,
    get_phase_concepts,
    get_phase_progress,
)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# get_phase_progress
# ---------------------------------------------------------------------------


def test_phase_progress_phase2_has_steps():
    """Phase 2 exercise file exists and contains steps."""
    result = get_phase_progress(2)
    assert result["phase"] == 2
    assert result["total_steps"] > 0
    assert isinstance(result["steps"], list)
    assert all({"step", "title", "complete"} <= s.keys() for s in result["steps"])


def test_phase_progress_step_ids_match_phase():
    """All step IDs in phase 2 start with '2.'."""
    result = get_phase_progress(2)
    for step in result["steps"]:
        assert step["step"].startswith("2."), f"Unexpected step id: {step['step']}"


def test_phase_progress_phase1_has_steps():
    """Phase 1 exercise file exists and contains parseable steps."""
    result = get_phase_progress(1)
    assert result["phase"] == 1
    assert result["total_steps"] > 0
    assert isinstance(result["steps"], list)
    for step in result["steps"]:
        assert step["step"].startswith("1.")


def test_phase_progress_completed_counts_match():
    """completed + remaining == total_steps."""
    for phase in range(2, 8):
        result = get_phase_progress(phase)
        incomplete = sum(1 for s in result["steps"] if not s["complete"])
        assert result["completed"] + incomplete == result["total_steps"]


def test_phase_progress_current_step_is_first_incomplete():
    """current_step matches the first incomplete step in the list."""
    for phase in range(2, 8):
        result = get_phase_progress(phase)
        first_incomplete = next((s["step"] for s in result["steps"] if not s["complete"]), None)
        assert result["current_step"] == first_incomplete


# ---------------------------------------------------------------------------
# find_current_step
# ---------------------------------------------------------------------------


def test_find_current_step_returns_valid_shape():
    """Return dict has required keys."""
    result = find_current_step()
    assert {"phase", "step", "title", "file"} == result.keys()


def test_find_current_step_phase_in_range():
    """Phase is between 2 and 7 (or 7 with step='done')."""
    result = find_current_step()
    assert 2 <= result["phase"] <= 7


def test_find_current_step_done_scenario(tmp_path):
    """When all checkboxes are checked, returns done sentinel."""
    phase_dir = tmp_path
    for p in range(2, 8):
        content = f"# Phase {p}\n\n### {p}.1 — Stub step\n\n- [x] Done item\n"
        (phase_dir / f"phase{p}_exercises.md").write_text(content)

    result = find_current_step(exercise_dir=str(phase_dir))
    assert result["step"] == "done"
    assert result["phase"] == 7
    assert result["file"] == ""


def test_find_current_step_picks_first_unchecked(tmp_path):
    """Picks the earliest unchecked step across phases."""
    phase_dir = tmp_path
    # Phase 2 all done, phase 3 has unchecked
    (phase_dir / "phase2_exercises.md").write_text(
        "# Phase 2\n\n### 2.1 — Done\n\n- [x] done\n"
    )
    (phase_dir / "phase3_exercises.md").write_text(
        "# Phase 3\n\n### 3.1 — Not done\n\n- [ ] todo\n"
    )
    for p in range(4, 8):
        (phase_dir / f"phase{p}_exercises.md").write_text(
            f"# Phase {p}\n\n### {p}.1 — Later\n\n- [ ] later\n"
        )

    result = find_current_step(exercise_dir=str(phase_dir))
    assert result["phase"] == 3
    assert result["step"] == "3.1"


# ---------------------------------------------------------------------------
# get_phase_concepts
# ---------------------------------------------------------------------------


def test_phase_concepts_phase1_returns_list():
    """Phase 1 concepts are parseable."""
    concepts = get_phase_concepts(1)
    assert isinstance(concepts, list)
    assert len(concepts) > 0


def test_phase_concepts_shape():
    """Each concept dict has required keys."""
    for phase in range(1, 8):
        concepts = get_phase_concepts(phase)
        for c in concepts:
            assert {"concept", "type", "description"} == c.keys(), f"Bad shape in phase {phase}: {c}"


def test_phase_concepts_no_header_rows():
    """Table header row ('Concept' | 'Type' | ...) is not returned."""
    for phase in range(1, 8):
        concepts = get_phase_concepts(phase)
        for c in concepts:
            assert c["concept"].lower() != "concept"
            assert "---" not in c["concept"]


def test_phase_concepts_phase2_has_fixed_point():
    """Phase 2 concept map includes fixed-point entry."""
    concepts = get_phase_concepts(2)
    names = [c["concept"] for c in concepts]
    assert any("fixed" in n.lower() or "8.8" in n for n in names)


def test_phase_concepts_missing_file():
    """Non-existent concept map returns empty list."""
    concepts = get_phase_concepts(1, concept_map_path="nonexistent.md")
    assert concepts == []


# ---------------------------------------------------------------------------
# get_concepts_up_to
# ---------------------------------------------------------------------------


def test_concepts_up_to_accumulates():
    """get_concepts_up_to(n) returns at least as many concepts as phase n alone."""
    for phase in range(2, 8):
        cumulative = get_concepts_up_to(phase)
        single = get_phase_concepts(phase)
        assert len(cumulative) >= len(single)


def test_concepts_up_to_phase1_equals_phase1():
    """Up to phase 1 == phase 1 concepts only."""
    assert get_concepts_up_to(1) == get_phase_concepts(1)


def test_concepts_up_to_grows_monotonically():
    """Each subsequent phase adds at least one concept."""
    prev_count = 0
    for phase in range(1, 8):
        count = len(get_concepts_up_to(phase))
        assert count >= prev_count
        prev_count = count


def test_concepts_up_to_phase7_includes_phase1_concepts():
    """Phase 7 cumulative includes concepts from phase 1."""
    phase1_concepts = {c["concept"] for c in get_phase_concepts(1)}
    all_concepts = {c["concept"] for c in get_concepts_up_to(7)}
    assert phase1_concepts.issubset(all_concepts)

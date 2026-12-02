"""Learner progress tracking — exercises and concept map.

Scans phase exercise files for checkbox completion and parses the concept map
to give the builder and tutor a view of where the learner is and what they know.
"""

from __future__ import annotations

import re
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Regex patterns
_STEP_HEADING = re.compile(r"^###\s+(\d+\.\d+)\s+[—-]+\s+(.+)$")
_CHECKED = re.compile(r"^- \[x\]", re.IGNORECASE)
_UNCHECKED = re.compile(r"^- \[ \]")
_CONCEPT_ROW = re.compile(r"^\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|")
_PHASE_HEADING = re.compile(r"^##\s+Phase\s+(\d+)\s+")


def _exercise_file(phase: int, exercise_dir: str) -> Path:
    p = Path(exercise_dir)
    root = p if p.is_absolute() else _PROJECT_ROOT / exercise_dir
    return root / f"phase{phase}_exercises.md"


def _parse_steps(phase: int, exercise_dir: str) -> list[dict]:
    """Parse all steps from a phase exercise file.

    Returns list of {"step": str, "title": str, "complete": bool}.
    """
    path = _exercise_file(phase, exercise_dir)
    if not path.exists():
        return []

    lines = path.read_text().splitlines()
    steps: list[dict] = []
    current_step: str | None = None
    current_title: str | None = None
    checked: list[bool] = []

    def _flush() -> None:
        if current_step is None:
            return
        # A step is complete when it has at least one checkbox and all are checked.
        complete = bool(checked) and all(checked)
        steps.append({"step": current_step, "title": current_title or "", "complete": complete})

    for line in lines:
        m = _STEP_HEADING.match(line)
        if m:
            _flush()
            current_step = m.group(1)
            current_title = m.group(2).strip()
            checked = []
            continue
        if current_step is not None:
            if _CHECKED.match(line):
                checked.append(True)
            elif _UNCHECKED.match(line):
                checked.append(False)

    _flush()
    return steps


def find_current_step(exercise_dir: str = "reference") -> dict:
    """Find the first unchecked step across all exercise files.

    Returns {"phase": int, "step": str, "title": str, "file": str}.
    If all complete, returns phase=7, step="done".
    """
    for phase in range(2, 8):
        path = _exercise_file(phase, exercise_dir)
        steps = _parse_steps(phase, exercise_dir)
        for step in steps:
            if not step["complete"]:
                return {
                    "phase": phase,
                    "step": step["step"],
                    "title": step["title"],
                    "file": str(path),
                }

    return {
        "phase": 7,
        "step": "done",
        "title": "All exercises complete",
        "file": "",
    }


def get_phase_progress(phase: int, exercise_dir: str = "reference") -> dict:
    """Progress summary for a single phase.

    Returns:
        {
            "phase": int,
            "total_steps": int,
            "completed": int,
            "current_step": str | None,  # first incomplete step id, or None
            "steps": list[{"step", "title", "complete"}],
        }
    """
    steps = _parse_steps(phase, exercise_dir)
    completed = sum(1 for s in steps if s["complete"])
    current_step: str | None = None
    for s in steps:
        if not s["complete"]:
            current_step = s["step"]
            break

    return {
        "phase": phase,
        "total_steps": len(steps),
        "completed": completed,
        "current_step": current_step,
        "steps": steps,
    }


def get_phase_concepts(
    phase: int,
    concept_map_path: str = "CONCEPT-MAP.md",
) -> list[dict]:
    """Concepts introduced in a specific phase.

    Returns list of {"concept": str, "type": str, "description": str}.
    """
    path = _PROJECT_ROOT / concept_map_path
    if not path.exists():
        return []

    lines = path.read_text().splitlines()
    in_phase = False
    concepts: list[dict] = []

    for line in lines:
        heading_match = _PHASE_HEADING.match(line)
        if heading_match:
            found_phase = int(heading_match.group(1))
            in_phase = found_phase == phase
            continue

        if not in_phase:
            continue

        # Stop at the next section (## heading)
        if line.startswith("## ") and not _PHASE_HEADING.match(line):
            break
        if line.startswith("## "):
            # Another phase heading — handled above on next iteration
            continue

        row = _CONCEPT_ROW.match(line)
        if row:
            concept, ctype, description = row.group(1), row.group(2), row.group(3)
            # Skip table header / separator rows
            if concept.lower() in ("concept", "---") or "---" in concept:
                continue
            concepts.append({"concept": concept, "type": ctype, "description": description})

    return concepts


def get_step_body(phase: int, step: str, exercise_dir: str = "reference") -> str:
    """Extract the full markdown body for a specific exercise step.

    Returns everything between the step's ### heading and the next ### heading
    (or end of file), excluding the heading itself.
    """
    path = _exercise_file(phase, exercise_dir)
    if not path.exists():
        return ""

    lines = path.read_text().splitlines()
    collecting = False
    body_lines: list[str] = []

    for line in lines:
        m = _STEP_HEADING.match(line)
        if m:
            if collecting:
                break
            if m.group(1) == step:
                collecting = True
            continue
        if collecting:
            body_lines.append(line)

    return "\n".join(body_lines).strip()


def get_concepts_up_to(
    phase: int,
    concept_map_path: str = "CONCEPT-MAP.md",
) -> list[dict]:
    """All concepts from phase 1 through the given phase (inclusive).

    Used by the builder to know what the learner has seen so far.
    """
    all_concepts: list[dict] = []
    for p in range(1, phase + 1):
        all_concepts.extend(get_phase_concepts(p, concept_map_path))
    return all_concepts

"""Tests for compare_checkpoint and tick_exercise in tutor/builder.py."""

import pytest
from pathlib import Path
from tutor.builder import compare_checkpoint, tick_exercise


# ---------------------------------------------------------------------------
# compare_checkpoint
# ---------------------------------------------------------------------------


def test_compare_checkpoint_no_reference(tmp_path, monkeypatch):
    """Returns summary message when reference snapshot doesn't exist."""
    import tutor.builder as builder_mod
    monkeypatch.setattr(builder_mod, "_PROJECT_ROOT", tmp_path)
    result = compare_checkpoint(99)
    assert result["summary"] == "No reference snapshot for phase 99"
    assert result["matching_files"] == []
    assert result["differing_files"] == []
    assert result["missing_files"] == []
    assert result["extra_files"] == []


def test_compare_checkpoint_all_match(tmp_path, monkeypatch):
    """All files match when learner's src is identical to reference."""
    import tutor.builder as builder_mod
    monkeypatch.setattr(builder_mod, "_PROJECT_ROOT", tmp_path)

    ref_dir = tmp_path / "reference" / "src_2"
    ref_dir.mkdir(parents=True)
    (ref_dir / "game.c").write_text("int main(){}")
    (ref_dir / "game.h").write_text("#ifndef GAME_H\n#define GAME_H\n#endif")

    src_dir = tmp_path / "src"
    src_dir.mkdir()
    (src_dir / "game.c").write_text("int main(){}")
    (src_dir / "game.h").write_text("#ifndef GAME_H\n#define GAME_H\n#endif")

    result = compare_checkpoint(2)
    assert sorted(result["matching_files"]) == ["game.c", "game.h"]
    assert result["differing_files"] == []
    assert result["missing_files"] == []
    assert result["extra_files"] == []
    assert "2/2 files match" in result["summary"]


def test_compare_checkpoint_differing_file(tmp_path, monkeypatch):
    """Detects files that differ from reference."""
    import tutor.builder as builder_mod
    monkeypatch.setattr(builder_mod, "_PROJECT_ROOT", tmp_path)

    ref_dir = tmp_path / "reference" / "src_2"
    ref_dir.mkdir(parents=True)
    (ref_dir / "game.c").write_text("int main() { return 0; }")

    src_dir = tmp_path / "src"
    src_dir.mkdir()
    (src_dir / "game.c").write_text("int main() { return 1; }")

    result = compare_checkpoint(2)
    assert result["differing_files"] == ["game.c"]
    assert result["matching_files"] == []
    assert "differ" in result["summary"]


def test_compare_checkpoint_missing_file(tmp_path, monkeypatch):
    """Detects files in reference that are absent from learner's src."""
    import tutor.builder as builder_mod
    monkeypatch.setattr(builder_mod, "_PROJECT_ROOT", tmp_path)

    ref_dir = tmp_path / "reference" / "src_2"
    ref_dir.mkdir(parents=True)
    (ref_dir / "game.c").write_text("int main(){}")
    (ref_dir / "player.c").write_text("void player_update(){}")

    src_dir = tmp_path / "src"
    src_dir.mkdir()
    (src_dir / "game.c").write_text("int main(){}")
    # player.c intentionally absent

    result = compare_checkpoint(2)
    assert result["missing_files"] == ["player.c"]
    assert result["matching_files"] == ["game.c"]
    assert "missing" in result["summary"]


def test_compare_checkpoint_extra_file(tmp_path, monkeypatch):
    """Detects files in learner's src that are not in reference."""
    import tutor.builder as builder_mod
    monkeypatch.setattr(builder_mod, "_PROJECT_ROOT", tmp_path)

    ref_dir = tmp_path / "reference" / "src_2"
    ref_dir.mkdir(parents=True)
    (ref_dir / "game.c").write_text("int main(){}")

    src_dir = tmp_path / "src"
    src_dir.mkdir()
    (src_dir / "game.c").write_text("int main(){}")
    (src_dir / "extra.c").write_text("// bonus file")

    result = compare_checkpoint(2)
    assert result["extra_files"] == ["extra.c"]
    assert result["matching_files"] == ["game.c"]
    assert "extra" in result["summary"]


def test_compare_checkpoint_ignores_non_c_files(tmp_path, monkeypatch):
    """Only .c and .h files are compared; Makefile, .txt, etc. are ignored."""
    import tutor.builder as builder_mod
    monkeypatch.setattr(builder_mod, "_PROJECT_ROOT", tmp_path)

    ref_dir = tmp_path / "reference" / "src_2"
    ref_dir.mkdir(parents=True)
    (ref_dir / "game.c").write_text("int main(){}")
    (ref_dir / "Makefile").write_text("all: game")

    src_dir = tmp_path / "src"
    src_dir.mkdir()
    (src_dir / "game.c").write_text("int main(){}")
    (src_dir / "notes.txt").write_text("my notes")

    result = compare_checkpoint(2)
    assert result["matching_files"] == ["game.c"]
    assert result["extra_files"] == []
    assert result["missing_files"] == []


# ---------------------------------------------------------------------------
# tick_exercise
# ---------------------------------------------------------------------------

SAMPLE_EXERCISE = """\
# Phase 2 Exercises

## Simple

### 2.1 — Fixed-point types

- [ ] Create `src/game.h`
- [ ] Define `fixed_t` as `int16_t`

Gate: file exists.

---

### 2.2 — Player and Game structs

- [ ] In `game.h`, define `CH_PLAYER '@'`
- [ ] Add the Player struct

Gate: compiles.

---
"""


def _write_exercise(tmp_path: Path, content: str) -> Path:
    ref_dir = tmp_path / "reference"
    ref_dir.mkdir(parents=True, exist_ok=True)
    path = ref_dir / "phase2_exercises.md"
    path.write_text(content)
    return path


def test_tick_exercise_ticks_step(tmp_path, monkeypatch):
    """tick_exercise replaces [ ] with [x] in the matching step section."""
    import tutor.builder as builder_mod
    monkeypatch.setattr(builder_mod, "_PROJECT_ROOT", tmp_path)
    _write_exercise(tmp_path, SAMPLE_EXERCISE)

    result = tick_exercise(2, "2.1", exercise_dir="reference")
    assert result is True

    text = (tmp_path / "reference" / "phase2_exercises.md").read_text()
    assert "- [x] Create `src/game.h`" in text
    assert "- [x] Define `fixed_t` as `int16_t`" in text
    # 2.2 should be untouched
    assert "- [ ] In `game.h`, define `CH_PLAYER '@'`" in text


def test_tick_exercise_only_ticks_target_section(tmp_path, monkeypatch):
    """tick_exercise does not tick checkboxes outside the target section."""
    import tutor.builder as builder_mod
    monkeypatch.setattr(builder_mod, "_PROJECT_ROOT", tmp_path)
    _write_exercise(tmp_path, SAMPLE_EXERCISE)

    tick_exercise(2, "2.2", exercise_dir="reference")

    text = (tmp_path / "reference" / "phase2_exercises.md").read_text()
    # 2.1 untouched
    assert "- [ ] Create `src/game.h`" in text
    # 2.2 ticked
    assert "- [x] In `game.h`, define `CH_PLAYER '@'`" in text


def test_tick_exercise_returns_false_step_not_found(tmp_path, monkeypatch):
    """tick_exercise returns False when the step heading doesn't exist."""
    import tutor.builder as builder_mod
    monkeypatch.setattr(builder_mod, "_PROJECT_ROOT", tmp_path)
    _write_exercise(tmp_path, SAMPLE_EXERCISE)

    result = tick_exercise(2, "9.9", exercise_dir="reference")
    assert result is False


def test_tick_exercise_returns_false_already_complete(tmp_path, monkeypatch):
    """tick_exercise returns False when all checkboxes are already [x]."""
    import tutor.builder as builder_mod
    monkeypatch.setattr(builder_mod, "_PROJECT_ROOT", tmp_path)

    already_done = SAMPLE_EXERCISE.replace(
        "- [ ] Create `src/game.h`", "- [x] Create `src/game.h`"
    ).replace(
        "- [ ] Define `fixed_t` as `int16_t`", "- [x] Define `fixed_t` as `int16_t`"
    )
    _write_exercise(tmp_path, already_done)

    result = tick_exercise(2, "2.1", exercise_dir="reference")
    assert result is False


def test_tick_exercise_missing_file(tmp_path, monkeypatch):
    """tick_exercise returns False when the exercise file doesn't exist."""
    import tutor.builder as builder_mod
    monkeypatch.setattr(builder_mod, "_PROJECT_ROOT", tmp_path)
    # No file written — reference dir doesn't even exist

    result = tick_exercise(2, "2.1", exercise_dir="reference")
    assert result is False


def test_tick_exercise_idempotent(tmp_path, monkeypatch):
    """Calling tick_exercise twice on an already-ticked step is safe."""
    import tutor.builder as builder_mod
    monkeypatch.setattr(builder_mod, "_PROJECT_ROOT", tmp_path)
    _write_exercise(tmp_path, SAMPLE_EXERCISE)

    tick_exercise(2, "2.1", exercise_dir="reference")
    result = tick_exercise(2, "2.1", exercise_dir="reference")
    assert result is False

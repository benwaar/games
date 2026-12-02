import pytest
from tutor.builder import read_source, extract_code_blocks, _assemble_prompt, _concepts_section


def test_read_source_finds_c_files():
    """read_source finds .c and .h files in src/."""
    files = read_source()
    assert len(files) > 0
    for path in files:
        assert path.endswith(".c") or path.endswith(".h")


def test_read_source_includes_main():
    """read_source includes main.c."""
    files = read_source()
    assert any("main.c" in p for p in files)


def test_extract_code_blocks_tagged():
    """extract_code_blocks parses ```c:path tagged blocks."""
    text = '''Here is the code:

```c:src/game.c
#include "game.h"
void game_init(void) {}
```

And another file:

```c:src/game.h
#ifndef GAME_H
#define GAME_H
void game_init(void);
#endif
```
'''
    blocks = extract_code_blocks(text)
    assert len(blocks) == 2
    assert blocks[0]["path"] == "src/game.c"
    assert "game_init" in blocks[0]["content"]
    assert blocks[1]["path"] == "src/game.h"


def test_extract_code_blocks_no_tag():
    """extract_code_blocks ignores untagged code blocks."""
    text = '''Some text:

```c
int x = 0;
```
'''
    blocks = extract_code_blocks(text)
    assert len(blocks) == 0


def test_extract_code_blocks_empty():
    """extract_code_blocks returns empty on no blocks."""
    assert extract_code_blocks("no code here") == []


# ---------------------------------------------------------------------------
# _concepts_section
# ---------------------------------------------------------------------------


def test_concepts_section_formats_list():
    """_concepts_section formats each concept as a bullet line."""
    concepts = [
        {"concept": "Fixed-point 8.8", "type": "C/math", "description": "int16_t, shift 8"},
        {"concept": "Game loop", "type": "Game pattern", "description": "input→update→render"},
    ]
    result = _concepts_section(concepts)
    assert "Fixed-point 8.8" in result
    assert "Game loop" in result
    assert "(C/math)" in result
    assert result.count("\n") == 1  # two items, one newline between


def test_concepts_section_empty():
    """_concepts_section with no concepts returns placeholder."""
    assert _concepts_section([]) == "(no concepts listed)"


# ---------------------------------------------------------------------------
# _assemble_prompt — step_info injection
# ---------------------------------------------------------------------------


def test_assemble_prompt_includes_step_section():
    """When step_info is provided, the prompt contains the exercise step heading."""
    sources = {"src/main.c": "int main(void) { return 0; }"}
    chunks = []
    step_info = {"phase": 2, "step": "2.1", "title": "Game loop skeleton", "file": ""}

    prompt = _assemble_prompt(2, sources, chunks, step_info=step_info)

    assert "## Current exercise step" in prompt
    assert "Step 2.1: Game loop skeleton" in prompt
    assert "Generate ONLY the code changes listed above for step 2.1" in prompt


def test_assemble_prompt_no_step_info_omits_step_section():
    """Without step_info, the prompt does not contain the exercise step heading."""
    sources = {}
    chunks = []

    prompt = _assemble_prompt(2, sources, chunks)

    assert "## Current exercise step" not in prompt
    assert "Generate ONLY the code changes" not in prompt


def test_assemble_prompt_includes_phase_concepts():
    """Prompt includes the phase concepts section."""
    sources = {}
    chunks = []

    prompt = _assemble_prompt(2, sources, chunks)

    assert "## Phase 2 concepts" in prompt
    # Phase 2 has fixed-point entries
    assert "Fixed-point" in prompt or "fixed" in prompt.lower()


def test_assemble_prompt_includes_ref_sources():
    """When ref_sources is provided, the prompt contains the reference snapshot section."""
    sources = {"src/main.c": "int main(void) { return 0; }"}
    ref_sources = {"reference/src_2/game.c": "// phase 2 game.c"}
    chunks = []

    prompt = _assemble_prompt(2, sources, chunks, ref_sources=ref_sources)

    assert "Reference snapshot" in prompt
    assert "reference/src_2/game.c" in prompt


def test_assemble_prompt_no_ref_sources_omits_reference_section():
    """Without ref_sources, the reference snapshot section is absent."""
    sources = {}
    chunks = []

    prompt = _assemble_prompt(2, sources, chunks, ref_sources=None)

    assert "Reference snapshot" not in prompt


def test_assemble_prompt_learner_source_heading():
    """Prompt uses 'Learner's current source' heading (not plain 'Current source')."""
    sources = {"src/main.c": "int main(void) { return 0; }"}
    chunks = []

    prompt = _assemble_prompt(2, sources, chunks)

    assert "Learner's current source" in prompt


# ---------------------------------------------------------------------------
# build_step — phase-complete early exit (uses tmp exercise dir)
# ---------------------------------------------------------------------------


def test_build_step_returns_phase_complete_when_all_done(tmp_path, monkeypatch):
    """build_step returns 'phase complete' when all exercises are done."""
    import numpy as np
    from tutor.builder import build_step

    # Write exercise files with all checkboxes ticked
    for p in range(2, 8):
        content = f"# Phase {p}\n\n### {p}.1 — Stub step\n\n- [x] Done item\n"
        (tmp_path / f"phase{p}_exercises.md").write_text(content)

    # Patch find_current_step to use our tmp dir
    import tutor.builder as builder_mod
    from tutor import progress

    original_find = progress.find_current_step

    def patched_find(exercise_dir="reference"):
        return original_find(exercise_dir=str(tmp_path))

    monkeypatch.setattr(builder_mod, "find_current_step", patched_find)

    vectors = np.zeros((1, 4), dtype=np.float32)
    metadata = [{"text": "dummy"}]

    result = build_step(2, "ollama", vectors, metadata, dry_run=True)

    assert result["next_step"] == "Phase complete — no more steps to generate."
    assert result["files_written"] == []


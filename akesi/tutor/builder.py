"""Builder — corpus-grounded C code generator for akesi.

Reads current src/, retrieves relevant knowledge via RAG, generates C code,
writes files, and compile-checks with retry.

Usage:
    from tutor.builder import build_step, compile_check, read_source
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import numpy as np

from tutor.builder_prompts import BUILDER_SYSTEM_PROMPT, step_instruction
from tutor.corpus import search
from tutor.debug import prompt_stats
from tutor.models import BuilderResponse, CompileResult
from tutor.progress import find_current_step, get_phase_concepts, get_step_body
from tutor.prompts import PHASES
from tutor.provider import call_provider

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = _PROJECT_ROOT / "tutor" / "data"
SRC_DIR = _PROJECT_ROOT / "reference" / "src"
TOP_K = 5
MAX_TOKENS = 8192
MAX_RETRIES = 2

# ---------------------------------------------------------------------------
# Source reading
# ---------------------------------------------------------------------------


def read_source(src_dir: str = "reference/src") -> dict[str, str]:
    """Read all .c and .h files from src_dir. Returns {relative_path: content}."""
    base = _PROJECT_ROOT / src_dir
    result: dict[str, str] = {}
    if not base.exists():
        return result
    for path in sorted(base.iterdir()):
        if path.suffix in {".c", ".h"}:
            rel = f"{src_dir}/{path.name}"
            result[rel] = path.read_text()
    return result


# ---------------------------------------------------------------------------
# Code block extraction
# ---------------------------------------------------------------------------


def extract_code_blocks(text: str) -> list[dict]:
    """Parse ```c:path/to/file.c tagged code blocks from LLM output.

    Returns list of {path: str, content: str}.
    Handles both ```c:src/game.c and ```c:path forms.
    """
    # Match ```c:path\n...``` or ```c src/file.c\n...```
    # Primary pattern: ```c:path/to/file
    pattern = r"```(?:c):([^\n`]+)\n(.*?)```"
    matches = re.findall(pattern, text, re.DOTALL)
    blocks = []
    for raw_path, content in matches:
        path = raw_path.strip()
        blocks.append({
            "path": path,
            "content": content.rstrip() + "\n",
        })
    return blocks


# ---------------------------------------------------------------------------
# Checkpoint comparison
# ---------------------------------------------------------------------------


def compare_checkpoint(phase: int, src_dir: str = "src") -> dict:
    """Diff learner's code against the reference phase snapshot.

    Returns {
        "matching_files": list[str],     # files identical to reference
        "differing_files": list[str],    # files that differ
        "missing_files": list[str],      # in reference but not in learner's src
        "extra_files": list[str],        # in learner's src but not in reference
        "summary": str,                  # human-readable one-liner
    }
    """
    ref_dir = _PROJECT_ROOT / f"reference/src_{phase}"
    if not ref_dir.exists():
        return {
            "matching_files": [],
            "differing_files": [],
            "missing_files": [],
            "extra_files": [],
            "summary": f"No reference snapshot for phase {phase}",
        }

    learner_dir = _PROJECT_ROOT / src_dir
    ref_files = {p.name for p in ref_dir.iterdir() if p.suffix in {".c", ".h"}}
    learner_files = (
        {p.name for p in learner_dir.iterdir() if p.suffix in {".c", ".h"}}
        if learner_dir.exists()
        else set()
    )

    matching: list[str] = []
    differing: list[str] = []
    missing: list[str] = []

    for name in sorted(ref_files):
        ref_content = (ref_dir / name).read_text()
        learner_path = learner_dir / name
        if not learner_path.exists():
            missing.append(name)
        elif learner_path.read_text() == ref_content:
            matching.append(name)
        else:
            differing.append(name)

    extra = sorted(learner_files - ref_files)

    total = len(ref_files)
    summary = f"{len(matching)}/{total} files match reference/src_{phase}/"
    if missing:
        summary += f", {len(missing)} missing"
    if differing:
        summary += f", {len(differing)} differ"
    if extra:
        summary += f", {len(extra)} extra"

    return {
        "matching_files": matching,
        "differing_files": differing,
        "missing_files": missing,
        "extra_files": extra,
        "summary": summary,
    }


# ---------------------------------------------------------------------------
# Exercise ticking
# ---------------------------------------------------------------------------


def tick_exercise(phase: int, step: str, exercise_dir: str = "reference") -> bool:
    """Mark a step as [x] in the exercise file. Returns True if ticked.

    Exercise files are at reference/phase{N}_exercises.md.
    Finds the section headed '### {step}' and replaces '- [ ]' with '- [x]'
    within that section only.
    """
    exercise_file = _PROJECT_ROOT / exercise_dir / f"phase{phase}_exercises.md"
    if not exercise_file.exists():
        return False

    lines = exercise_file.read_text().splitlines(keepends=True)
    in_section = False
    ticked = False
    result: list[str] = []

    for line in lines:
        if line.startswith("### "):
            in_section = line.startswith(f"### {step}")

        if in_section and "- [ ]" in line:
            line = line.replace("- [ ]", "- [x]", 1)
            ticked = True

        result.append(line)

    if ticked:
        exercise_file.write_text("".join(result))

    return ticked


# ---------------------------------------------------------------------------
# Compile check
# ---------------------------------------------------------------------------


def compile_check() -> tuple[bool, str]:
    """Run `make -f Makefile.learner native` from project root. Returns (success, error_output)."""
    result = subprocess.run(
        ["make", "-f", "Makefile.learner", "native"],
        capture_output=True,
        text=True,
        cwd=str(_PROJECT_ROOT),
    )
    combined = result.stdout + result.stderr
    return result.returncode == 0, combined


# ---------------------------------------------------------------------------
# Prompt assembly
# ---------------------------------------------------------------------------


def _source_section(sources: dict[str, str]) -> str:
    """Format source files as markdown code fences."""
    if not sources:
        return "(no source files yet)"
    parts = []
    for path, content in sorted(sources.items()):
        parts.append(f"### {path}\n```c\n{content}\n```")
    return "\n\n".join(parts)


def _chunks_section(chunks: list[dict]) -> str:
    """Format retrieved corpus chunks."""
    if not chunks:
        return "(no knowledge chunks retrieved)"
    parts = []
    for chunk in chunks:
        score = chunk.get("score", 0.0)
        text = chunk.get("text", "")
        # Try to extract a title from first heading or first line
        first_line = text.splitlines()[0] if text else ""
        header = first_line.lstrip("# ").strip() or "(chunk)"
        parts.append(f"### {header} (score: {score:.3f})\n{text}")
    return "\n\n---\n\n".join(parts)


def _concepts_section(concepts: list[dict]) -> str:
    """Format phase concepts as a brief list."""
    if not concepts:
        return "(no concepts listed)"
    lines = []
    for c in concepts:
        lines.append(f"- **{c['concept']}** ({c['type']}): {c['description']}")
    return "\n".join(lines)


def read_phase_diff(phase: int) -> str | None:
    """Read the consecutive diff for this phase (e.g. phase_1_to_2.diff)."""
    diff_path = _PROJECT_ROOT / "reference" / "diffs" / f"phase_{phase - 1}_to_{phase}.diff"
    if diff_path.exists():
        return diff_path.read_text()
    return None


def _assemble_prompt(
    phase: int,
    sources: dict[str, str],
    chunks: list[dict],
    extra_instruction: str = "",
    step_info: dict | None = None,
    ref_sources: dict[str, str] | None = None,
    phase_diff: str | None = None,
) -> str:
    """Assemble the full builder prompt."""
    description = PHASES.get(phase, f"Phase {phase}")
    source_section = _source_section(sources)
    chunks_section = _chunks_section(chunks)
    step_inst = step_instruction(phase)
    concepts = get_phase_concepts(phase)
    concepts_section = _concepts_section(concepts)

    prompt = f"""{BUILDER_SYSTEM_PROMPT}

## Learner's current source

{source_section}
"""

    if ref_sources:
        ref_section = _source_section(ref_sources)
        prompt += f"""
## Reference snapshot (phase {phase} target — where the learner is heading)

{ref_section}
"""

    if phase_diff:
        prompt += f"""
## Phase diff (what changed from phase {phase - 1} to {phase})

```diff
{phase_diff}
```
"""

    prompt += f"""
## Knowledge

{chunks_section}

## Phase {phase} concepts

{concepts_section}

## Phase {phase}: {description}

{step_inst}
"""

    if step_info:
        step_num = step_info.get("step", "")
        step_title = step_info.get("title", "")
        step_body = get_step_body(phase, step_num)
        prompt += f"""
## Current exercise step

Step {step_num}: {step_title}

{step_body}

IMPORTANT: Generate ONLY the code changes listed above for step {step_num}.
Do NOT implement any later steps. ~5-15 lines of new code maximum.
"""

    prompt += "\nGenerate the code for this step. Tag each code block with its file path.\n"

    if extra_instruction:
        prompt += f"\n{extra_instruction}\n"
    return prompt


# ---------------------------------------------------------------------------
# File writing
# ---------------------------------------------------------------------------


def _write_code_blocks(blocks: list[dict]) -> list[str]:
    """Write code blocks to disk. Returns list of paths written."""
    written = []
    for block in blocks:
        target = _PROJECT_ROOT / block["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(block["content"])
        written.append(block["path"])
        print(f"  wrote: {block['path']} ({len(block['content'])} bytes)")
    return written


# ---------------------------------------------------------------------------
# Main build step
# ---------------------------------------------------------------------------


def build_step(
    phase: int,
    provider_name: str,
    vectors: np.ndarray,
    metadata: list[dict],
    dry_run: bool = False,
    dump_prompt: bool = False,
    step: str | None = None,
) -> dict:
    """Main builder function.

    1. Read current source files
    2. Determine what to build from phase + PHASES dict
    3. Retrieve relevant corpus chunks
    4. Assemble prompt: builder system prompt + source context + chunks + step instruction
    5. If dry_run: print prompt stats (chars, est tokens, chunks used), first 500 chars, return
    6. If dump_prompt: write full prompt to tutor/data/last_prompt.txt
    7. Call LLM with raw text response (extract code blocks from response)
    8. Extract code blocks from response
    9. Write files to disk
    10. Compile check — if fails, retry up to 2x feeding errors back
    11. Return {files_written, compile_ok, explanation, next_step, checkpoint, step_ticked}
    """
    phase_description = PHASES.get(phase, f"Phase {phase}")
    print(f"\n{'='*60}")
    print(f"BUILD STEP — Phase {phase}: {phase_description}")
    print(f"{'='*60}")

    # Step 1a: find current exercise step
    step_info = find_current_step("reference")
    if step_info["step"] == "done":
        print("All exercises complete — nothing left to build.")
        return {
            "files_written": [],
            "compile_ok": None,
            "explanation": "All exercises complete.",
            "next_step": "Phase complete — no more steps to generate.",
            "stats": {},
        }

    print(f"Exercise step: {step_info['step']} — {step_info['title']}")

    # Step 1b: read current source (learner's src/)
    sources = read_source("src")

    # Step 1c: read reference snapshot for target context
    ref_src_path = f"reference/src_{phase}"
    ref_sources = read_source(ref_src_path)

    # Step 1d: read phase diff
    phase_diff = read_phase_diff(phase)

    # Step 2+3: retrieve corpus chunks (use step title for better retrieval)
    query = f"phase {phase} {phase_description} {step_info['title']}"
    chunks = search(query, vectors, metadata, top_k=TOP_K)

    # Step 4: assemble prompt
    prompt = _assemble_prompt(phase, sources, chunks, step_info=step_info, ref_sources=ref_sources or None, phase_diff=phase_diff)

    # Print stats
    stats = prompt_stats(prompt, chunks, provider_name)

    # Step 5: dry run
    if dry_run:
        print(f"\n[DRY RUN]\nFirst 500 chars of prompt:\n{prompt[:500]}")
        return {
            "files_written": [],
            "compile_ok": None,
            "explanation": "[dry run]",
            "next_step": f"Run build_step(phase={phase}) without dry_run to generate.",
            "stats": stats,
        }

    # Step 6: dump prompt
    if dump_prompt:
        dump_path = DATA_DIR / "last_prompt.txt"
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        dump_path.write_text(prompt)
        print(f"Prompt written to {dump_path}")

    # Step 7: call LLM
    print(f"\nGenerating with {provider_name}...")
    response = call_provider(provider_name, prompt, max_tokens=MAX_TOKENS)

    files_written: list[str] = []
    compile_ok = False
    compile_output = ""

    for attempt in range(MAX_RETRIES + 1):
        if attempt == 0:
            current_response = response
        else:
            # Retry with compiler errors appended
            retry_prompt = prompt + f"\n\nFix these compiler errors:\n```\n{compile_output}\n```\n"
            print(f"\nRetry {attempt}/{MAX_RETRIES}: ~{len(retry_prompt)//4} tokens...")
            current_response = call_provider(provider_name, retry_prompt, max_tokens=MAX_TOKENS)

        # Step 8: extract code blocks
        blocks = extract_code_blocks(current_response)

        if not blocks:
            print(f"  No tagged code blocks found in response (attempt {attempt + 1})")
            if attempt == 0:
                # On first attempt with no blocks, don't retry — no compile errors to feed back
                break
            compile_output = "No code blocks were generated."
            continue

        print(f"\nExtracted {len(blocks)} file(s):")
        for b in blocks:
            print(f"  c: {b['path']}")

        # Step 9: write files
        files_written = _write_code_blocks(blocks)

        # Step 10: compile check
        compile_ok, compile_output = compile_check()
        print(f"  compile: {'OK' if compile_ok else 'FAILED'}")

        if compile_ok:
            break

        if attempt < MAX_RETRIES:
            # Trim error output to keep prompt manageable
            error_lines = compile_output.strip().splitlines()
            trimmed = "\n".join(error_lines[:40])
            compile_output = trimmed
            print(f"  errors:\n{trimmed[:500]}")

    # Build explanation from response (first non-code paragraph)
    explanation = _extract_explanation(current_response)

    # Checkpoint comparison and exercise ticking (only on success)
    checkpoint: dict | None = None
    step_ticked: bool | None = None
    if compile_ok:
        checkpoint = compare_checkpoint(phase)
        print(f"  checkpoint: {checkpoint['summary']}")
        tick_step = step or step_info.get("step")
        if tick_step:
            step_ticked = tick_exercise(phase, tick_step)
            if step_ticked:
                print(f"  ticked: phase{phase}_exercises.md step {tick_step}")

    next_step = _next_step_hint(phase, compile_ok)

    return {
        "files_written": files_written,
        "compile_ok": compile_ok,
        "explanation": explanation,
        "next_step": next_step,
        "stats": stats,
        "checkpoint": checkpoint,
        "step_ticked": step_ticked,
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _extract_explanation(response: str) -> str:
    """Pull the first non-code paragraph from the response as explanation."""
    lines = []
    in_code_block = False
    for line in response.splitlines():
        if line.startswith("```"):
            in_code_block = not in_code_block
            continue
        if not in_code_block and line.strip():
            lines.append(line.strip())
            if len(lines) >= 5:
                break
    return " ".join(lines) if lines else response[:200]


def _next_step_hint(phase: int, compile_ok: bool) -> str:
    if not compile_ok:
        return f"Fix compiler errors above, then re-run build_step(phase={phase})."
    next_info = find_current_step("reference")
    if next_info["step"] != "done":
        return f"step {next_info['step']} — {next_info['title']}"
    next_phase = phase + 1
    if next_phase in PHASES:
        desc = PHASES[next_phase]
        return f"phase {next_phase} — {desc}"
    return "All phases complete."

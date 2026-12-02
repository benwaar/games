#!/usr/bin/env python3
"""Test each provider with a real builder prompt, capture output as fixtures.

Runs against: ollama (qwen3:8b), claude-gw, glm-gw.
Saves raw output to tests/fixtures/builder_{provider}.txt
Tests: raw output quality, code block extraction, structured output parsing.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tutor.builder import extract_code_blocks, read_source, _assemble_prompt, _source_section, _chunks_section
from tutor.builder_prompts import BUILDER_SYSTEM_PROMPT, step_instruction
from tutor.fallback import extract_builder_response, extract_tutor_response
from tutor.models import BuilderResponse, TutorResponse
from tutor.prompts import PHASES
from tutor.provider import call_provider

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIXTURE_DIR = PROJECT_ROOT / "tests" / "fixtures"
FIXTURE_DIR.mkdir(parents=True, exist_ok=True)

PROVIDERS_TO_TEST = ["ollama", "claude-gw", "glm-gw"]
TEST_PHASE = 2
MAX_TOKENS = 4096


def build_test_prompt() -> str:
    """Assemble a phase 2 builder prompt with minimal source context."""
    sources = read_source("reference/src_1")
    description = PHASES.get(TEST_PHASE, f"Phase {TEST_PHASE}")
    source_section = _source_section(sources)
    step_inst = step_instruction(TEST_PHASE)

    return f"""{BUILDER_SYSTEM_PROMPT}

## Current source

{source_section}

## Phase {TEST_PHASE}: {description}

{step_inst}

Generate the code for this step. Tag each code block with its file path.
"""


def test_provider(name: str, prompt: str) -> dict:
    """Test a single provider. Returns results dict."""
    result = {
        "provider": name,
        "success": False,
        "raw_length": 0,
        "code_blocks": 0,
        "code_block_paths": [],
        "has_explanation": False,
        "structured_ok": False,
        "structured_error": None,
        "fallback_ok": False,
        "fallback_error": None,
        "duration_s": 0,
        "error": None,
    }

    print(f"\n{'='*60}")
    print(f"Testing: {name}")
    print(f"{'='*60}")

    start = time.time()

    try:
        raw = call_provider(name, prompt, max_tokens=MAX_TOKENS)
        result["duration_s"] = round(time.time() - start, 1)
        result["raw_length"] = len(raw)
        print(f"  raw response: {len(raw)} chars in {result['duration_s']}s")

        # Save raw output
        fixture_path = FIXTURE_DIR / f"builder_{name.replace('-', '_')}.txt"
        fixture_path.write_text(raw)
        print(f"  saved: {fixture_path.relative_to(PROJECT_ROOT)}")

        # Test code block extraction
        blocks = extract_code_blocks(raw)
        result["code_blocks"] = len(blocks)
        result["code_block_paths"] = [b["path"] for b in blocks]
        print(f"  code blocks: {len(blocks)}")
        for b in blocks:
            print(f"    {b['path']} ({len(b['content'])} bytes)")

        # Test structured output via instructor
        try:
            structured = call_provider(name, prompt, max_tokens=MAX_TOKENS, response_model=BuilderResponse)
            result["structured_ok"] = True
            print(f"  structured output: OK ({len(structured.files)} files)")
        except Exception as e:
            result["structured_error"] = f"{type(e).__name__}: {str(e)[:200]}"
            print(f"  structured output: FAILED — {type(e).__name__}: {str(e)[:100]}")

        # Test fallback extraction
        try:
            fallback = extract_builder_response(raw)
            result["fallback_ok"] = True
            result["has_explanation"] = bool(fallback.explanation)
            print(f"  fallback extraction: OK (explanation={len(fallback.explanation)} chars, files={len(fallback.files)})")
        except Exception as e:
            result["fallback_error"] = f"{type(e).__name__}: {str(e)[:200]}"
            print(f"  fallback extraction: FAILED — {type(e).__name__}: {str(e)[:100]}")

        result["success"] = True

    except Exception as e:
        result["duration_s"] = round(time.time() - start, 1)
        result["error"] = f"{type(e).__name__}: {str(e)[:200]}"
        print(f"  ERROR: {type(e).__name__}: {str(e)[:200]}")

    return result


def main():
    prompt = build_test_prompt()
    print(f"Prompt: {len(prompt)} chars (~{len(prompt)//4} tokens)")

    results = []
    for name in PROVIDERS_TO_TEST:
        r = test_provider(name, prompt)
        results.append(r)

    # Summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"{'Provider':<12} {'Raw':>6} {'Blocks':>7} {'Struct':>7} {'Fallback':>9} {'Time':>6}")
    print("-" * 50)
    for r in results:
        raw = f"{r['raw_length']}" if r["success"] else "ERR"
        blocks = str(r["code_blocks"]) if r["success"] else "-"
        struct = "OK" if r["structured_ok"] else "FAIL"
        fb = "OK" if r["fallback_ok"] else "FAIL"
        t = f"{r['duration_s']}s"
        if r["error"]:
            struct = fb = "-"
        print(f"{r['provider']:<12} {raw:>6} {blocks:>7} {struct:>7} {fb:>9} {t:>6}")

    # Save full results as JSON
    report_path = FIXTURE_DIR / "provider_test_results.json"
    report_path.write_text(json.dumps(results, indent=2))
    print(f"\nFull results: {report_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()

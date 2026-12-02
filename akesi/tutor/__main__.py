"""Entry point for `python -m tutor`."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from tutor.corpus import build_index, load_index, search, DEFAULT_DATA_DIR
from tutor.provider import PROVIDERS
from tutor.repl import run_repl


def _detect_phase() -> int | None:
    """Read docs/PLAN.md and return the first unchecked phase number, or None."""
    plan = Path(__file__).parent.parent / "docs" / "PLAN.md"
    if not plan.exists():
        return None
    for line in plan.read_text().splitlines():
        if "- [ ]" in line:
            match = re.search(r"[Pp]hase\s+(\d+)", line)
            if match:
                return int(match.group(1))
    return None


def _index_exists() -> bool:
    data = Path(DEFAULT_DATA_DIR)
    return (data / "vectors.npy").exists() and (data / "metadata.json").exists()


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="tutor",
        description="Akesi study-mode RAG tutor",
    )
    parser.add_argument(
        "--build",
        action="store_true",
        help="Rebuild the vector index from the knowledge corpus and exit",
    )
    parser.add_argument(
        "--query",
        metavar="STR",
        help="One-shot query — search + LLM call, print response, then exit",
    )
    parser.add_argument(
        "--provider",
        choices=list(PROVIDERS.keys()),
        default="ollama",
        help="LLM provider to use (default: ollama)",
    )
    parser.add_argument(
        "--phase",
        type=int,
        metavar="N",
        help="Override current phase (default: auto-detect from docs/PLAN.md)",
    )
    parser.add_argument(
        "--build-step",
        action="store_true",
        help="Generate code for the next build step",
    )
    parser.add_argument(
        "--exercise",
        action="store_true",
        help="Exercise-aware mode — auto-detect current step, tick on success",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show prompt stats without calling LLM",
    )
    parser.add_argument(
        "--dump-prompt",
        action="store_true",
        help="Write full prompt to tutor/data/last_prompt.txt",
    )
    args = parser.parse_args()

    phase = args.phase if args.phase is not None else (_detect_phase() or 2)

    # Build index (--build flag rebuilds the vector index)
    if args.build:
        print("Building vector index…")
        build_index()
        print("Done.")
        sys.exit(0)

    # Load or auto-build index
    if not _index_exists():
        print("No index found — building now…")
        build_index()

    vectors, metadata = load_index()

    # Build step (code generation)
    if args.build_step or args.exercise:
        from tutor.builder import build_step
        from tutor.progress import find_current_step

        # In exercise mode, auto-detect phase from current step
        if args.exercise:
            step_info = find_current_step("reference")
            if step_info["step"] != "done":
                phase = step_info["phase"]

        result = build_step(
            phase=phase,
            provider_name=args.provider,
            vectors=vectors,
            metadata=metadata,
            dry_run=args.dry_run,
            dump_prompt=args.dump_prompt,
        )
        if not args.dry_run:
            if result.get("compile_ok") is None:
                print(f"\n{result['explanation']}")
            elif result["compile_ok"]:
                print(f"\nSuccess: {len(result['files_written'])} files written, compiles clean.")
                if result.get("checkpoint"):
                    print(f"Checkpoint: {result['checkpoint']['summary']}")
                if result.get("step_ticked"):
                    print("Exercise step ticked.")
            else:
                print(f"\nWarning: {len(result['files_written'])} files written but compile failed.")
            print(f"Next: {result['next_step']}")
        sys.exit(0)

    # One-shot query
    if args.query:
        from tutor.provider import call_provider

        chunks = search(args.query, vectors, metadata)
        context = "\n\n".join(c["text"] for c in chunks)
        prompt = f"Knowledge:\n{context}\n\nQuestion: {args.query}"
        response = call_provider(args.provider, prompt)
        print(response)
        sys.exit(0)

    # Interactive REPL
    run_repl(args.provider, vectors, metadata, phase)


if __name__ == "__main__":
    main()

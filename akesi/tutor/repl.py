"""REPL logic for the akesi ML tutor: history, prompt building, main loop."""

from __future__ import annotations

from tutor.builder import read_phase_diff
from tutor.corpus import search
from tutor.debug import prompt_stats
from tutor.models import ChallengeResponse, PhaseGuidance, TutorResponse
from tutor.progress import find_current_step, get_phase_concepts
from tutor.prompts import PHASES, SYSTEM_PROMPT
from tutor.provider import PROVIDERS, call_provider_resilient
from tutor.shell import get_input, is_goodbye, loop, show_status

DIFF_MAX_CHARS = 2000
HISTORY_WINDOW = 6


# ---------------------------------------------------------------------------
# Conversation history
# ---------------------------------------------------------------------------


class History:
    """Sliding window of conversation turns."""

    def __init__(self, window: int = HISTORY_WINDOW):
        self.window = window
        self.turns: list[dict] = []

    def add(self, role: str, content: str) -> None:
        self.turns.append({"role": role, "content": content})
        if len(self.turns) > self.window:
            self.turns = self.turns[-self.window :]

    def format(self) -> str:
        if not self.turns:
            return ""
        lines = []
        for turn in self.turns:
            prefix = "You" if turn["role"] == "user" else "Tutor"
            lines.append(f"{prefix}: {turn['content']}")
        return "\n".join(lines)

    def clear(self) -> None:
        self.turns = []

    def __len__(self) -> int:
        return len(self.turns)


# ---------------------------------------------------------------------------
# Prompt building + generation
# ---------------------------------------------------------------------------


def _phase_context(
    phase: int,
    step_info: dict | None = None,
    concepts: list[dict] | None = None,
) -> str:
    desc = PHASES.get(phase)
    if not desc:
        return ""
    parts = [f"## Current phase\n\nPhase {phase}: {desc}"]
    if step_info and step_info.get("step") != "done":
        parts.append(
            f"\n## Current step\n\nStep {step_info['step']}: {step_info['title']}"
        )
    if concepts:
        concept_lines = "\n".join(
            f"- {c['concept']} ({c['type']}): {c['description']}" for c in concepts
        )
        parts.append(f"\n## Phase concepts\n\n{concept_lines}")
    return "\n".join(parts)


def _augment_query(question: str, concepts: list[dict]) -> str:
    """Append phase concept names to the query to bias RAG toward phase-relevant chunks."""
    if not concepts:
        return question
    names = " ".join(c["concept"] for c in concepts)
    return f"{question} {names}"


def _diff_block(phase_diff: str | None) -> str:
    """Format a diff as a prompt section, truncated to DIFF_MAX_CHARS."""
    if not phase_diff:
        return ""
    truncated = phase_diff[:DIFF_MAX_CHARS]
    if len(phase_diff) > DIFF_MAX_CHARS:
        truncated += "\n... (truncated)"
    return f"\n\n## What changed in this phase\n\n```diff\n{truncated}\n```"


def generate(
    question: str,
    chunks: list[dict],
    history: History,
    provider_name: str,
    phase: int,
    max_tokens: int = 1024,
    debug: bool = False,
    step_info: dict | None = None,
    concepts: list[dict] | None = None,
    phase_diff: str | None = None,
) -> TutorResponse:
    """Build prompt from system prompt + knowledge chunks + history + phase, call provider."""
    context_block = "\n\n---\n\n".join(
        f"### Chunk {r['index']} (score: {r['score']:.3f})\n{r['text']}"
        for r in chunks
    )

    history_block = history.format()
    history_section = (
        f"\n\n## Conversation so far\n\n{history_block}" if history_block else ""
    )

    phase_section = _phase_context(phase, step_info=step_info, concepts=concepts)
    phase_block = f"\n\n{phase_section}" if phase_section else ""

    prompt = (
        f"{SYSTEM_PROMPT}\n\n"
        f"## Knowledge chunks\n\n{context_block}"
        f"{phase_block}"
        f"{_diff_block(phase_diff)}"
        f"{history_section}\n\n"
        f"## Question\n\n{question}"
    )

    if debug:
        prompt_stats(prompt, chunks, provider_name)

    result = call_provider_resilient(provider_name, prompt, max_tokens, response_model=TutorResponse)
    return result  # type: ignore[return-value]


def _generate_phase_guidance(
    provider_name: str,
    phase: int,
    step_info: dict | None = None,
    concepts: list[dict] | None = None,
    phase_diff: str | None = None,
) -> PhaseGuidance:
    desc = PHASES.get(phase, f"Phase {phase}")

    if step_info and step_info.get("step") != "done":
        context_line = (
            f"The learner is on Step {step_info['step']}: {step_info['title']} "
            f"(Phase {phase}: {desc})"
        )
        focus_note = " Focus specifically on this step, not the whole phase."
    else:
        context_line = f"The learner is on Phase {phase}: {desc}"
        focus_note = ""

    concept_block = ""
    if concepts:
        concept_lines = "\n".join(
            f"- {c['concept']} ({c['type']}): {c['description']}" for c in concepts
        )
        concept_block = f"\n\nPhase concepts:\n{concept_lines}"

    prompt = (
        f"{SYSTEM_PROMPT}\n\n"
        f"{context_line}{concept_block}"
        f"{_diff_block(phase_diff)}\n\n"
        f"Give concrete guidance on what to build next and which ML concepts to understand.{focus_note}"
    )
    result = call_provider_resilient(provider_name, prompt, 512, response_model=PhaseGuidance)
    return result  # type: ignore[return-value]


def _generate_challenge(
    vectors,
    metadata: list[dict],
    provider_name: str,
    phase: int,
) -> ChallengeResponse:
    retrieved = search("machine learning challenge exercise", vectors, metadata, top_k=3)
    context_block = "\n\n---\n\n".join(
        f"### Chunk {r['index']}\n{r['text']}" for r in retrieved
    )
    phase_desc = PHASES.get(phase, f"Phase {phase}")
    prompt = (
        f"{SYSTEM_PROMPT}\n\n"
        f"## Knowledge chunks\n\n{context_block}\n\n"
        f"The learner is on Phase {phase}: {phase_desc}\n\n"
        "Generate a focused, achievable challenge question for this phase. "
        "Do not give the solution. The challenge should test understanding "
        "of the ML concept being introduced."
    )
    result = call_provider_resilient(provider_name, prompt, 512, response_model=ChallengeResponse)
    return result  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Response formatting
# ---------------------------------------------------------------------------


def _bold(text: str) -> str:
    """ANSI bold."""
    return f"\033[1m{text}\033[0m"


def _format_tutor_response(r: TutorResponse) -> str:
    lines: list[str] = []
    lines.append("")
    lines.append(r.explanation)
    if r.code_hint:
        lines.append("")
        lines.append(_bold("Code hint:"))
        for line in r.code_hint.splitlines():
            lines.append(f"  {line}")
    if r.next_step:
        lines.append("")
        lines.append(_bold("Next step:") + f"  {r.next_step}")
    if r.key_terms:
        lines.append("")
        lines.append(_bold("Key terms:") + "  " + ", ".join(r.key_terms))
    lines.append("")
    return "\n".join(lines)


def _format_phase_guidance(r: PhaseGuidance) -> str:
    lines: list[str] = [
        "",
        _bold(f"Phase: {r.phase_name}"),
        "",
        r.what_to_build,
    ]
    if r.ml_concepts:
        lines.append("")
        lines.append(_bold("ML concepts:"))
        for concept in r.ml_concepts:
            lines.append(f"  - {concept}")
    lines.append("")
    lines.append(_bold("First step:") + f"  {r.first_step}")
    lines.append("")
    return "\n".join(lines)


def _format_challenge(r: ChallengeResponse) -> str:
    lines = [
        "",
        _bold("Challenge:"),
        f"  {r.question}",
        "",
        _bold("Hint:") + f"  {r.hint}",
        "",
        _bold("Approach:") + f"  {r.expected_approach}",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main REPL
# ---------------------------------------------------------------------------


def run_repl(
    provider_name: str,
    vectors,
    metadata: list[dict],
    phase: int,
) -> None:
    """Main study REPL. Delegates input loop to shell.loop()."""
    history = History()
    provider_list = ", ".join(PROVIDERS.keys())

    show_status(provider_name, vectors is not None)

    phase_desc = PHASES.get(phase, f"Phase {phase}")

    step_info = find_current_step("reference")
    concepts = get_phase_concepts(phase)
    phase_diff = read_phase_diff(phase)

    print(f"Phase {phase}: {phase_desc}")
    if step_info.get("step") != "done":
        print(f"Current step: {step_info['step']} — {step_info['title']}")
    else:
        print("Current step: all exercises complete")
    print()
    print("Ask anything about ML, the game, or the current phase.")
    print(f"Commands: /phase  /history  /clear  /switch <provider>  /debug  |  challenge me  |  bye to quit")
    print(f"Providers: {provider_list}")
    print()

    # mutable state captured by closure
    state = {
        "provider": provider_name,
        "debug": False,
        "step_info": step_info,
        "concepts": concepts,
        "phase_diff": phase_diff,
    }

    def handle(line: str) -> bool:
        nonlocal history

        if line == "/phase":
            try:
                guidance = _generate_phase_guidance(
                    state["provider"],
                    phase,
                    step_info=state["step_info"],
                    concepts=state["concepts"],
                    phase_diff=state["phase_diff"],
                )
                print(_format_phase_guidance(guidance))
            except Exception as exc:
                # Fallback: show step + phase description without LLM
                si = state["step_info"]
                step_label = (
                    f"  Step {si['step']}: {si['title']}" if si.get("step") != "done" else ""
                )
                print(f"\n{_bold(f'Phase {phase}:')}  {phase_desc}{step_label}\n")
                print(f"(Could not get LLM guidance: {exc})\n")
            return True

        if line == "/history":
            if history.turns:
                print(f"\n{history.format()}\n")
            else:
                print("\n(no history yet)\n")
            return True

        if line == "/clear":
            history.clear()
            print("\nHistory cleared.\n")
            return True

        if line == "/debug":
            state["debug"] = not state["debug"]
            mode = "on" if state["debug"] else "off"
            print(f"\nDebug mode {mode}\n")
            return True

        if line.startswith("/switch"):
            parts = line.split()
            if len(parts) < 2 or parts[1] not in PROVIDERS:
                print(f"\nAvailable providers: {provider_list}\n")
            else:
                state["provider"] = parts[1]
                print(f"\nSwitched to {parts[1]}\n")
            return True

        if line.strip().lower() == "challenge me":
            try:
                challenge = _generate_challenge(vectors, metadata, state["provider"], phase)
                print(_format_challenge(challenge))
            except Exception as exc:
                print(f"\n(Challenge generation failed: {exc})\n")
            return True

        # Default: RAG query — augment with phase concept names for weighted retrieval
        augmented = _augment_query(line, state["concepts"])
        retrieved = search(augmented, vectors, metadata)
        try:
            response = generate(
                line,
                retrieved,
                history,
                state["provider"],
                phase,
                debug=state["debug"],
                step_info=state["step_info"],
                concepts=state["concepts"],
                phase_diff=state["phase_diff"],
            )
            history.add("user", line)
            history.add("assistant", response.explanation)
            print(_format_tutor_response(response))
        except Exception as exc:
            print(f"\n(Error: {exc})\n")
        return True

    loop(handle, prompt="you> ")

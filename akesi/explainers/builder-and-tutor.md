# Builder and Tutor — LLM-Guided Code Generation

The akesi builder is a code generator that writes C files one exercise step at a time. It reads the learner's current source, retrieves relevant knowledge via RAG, asks an LLM to generate code, writes the files, and compile-checks the result — retrying with error feedback if compilation fails.

The tutor REPL is the interactive counterpart: a study shell where you ask questions and get RAG-grounded answers with structured output.

---

## The builder loop

`builder.py` runs a 10-step pipeline:

1. **Find current step** — reads `reference/phase{N}_exercises.md`, finds the first unchecked `- [ ]` item
2. **Read learner source** — loads all `.c` and `.h` files from `src/`
3. **Read reference snapshot** — loads the target phase snapshot (`reference/src_{N}/`) so the LLM knows where the learner is heading
4. **Read phase diff** — loads the diff between consecutive snapshots (`reference/diffs/phase_{N-1}_to_{N}.diff`)
5. **RAG search** — embeds the step title + phase description, retrieves top-5 corpus chunks
6. **Assemble prompt** — builder system prompt + current source + reference source + diff + knowledge chunks + step instruction + phase concepts
7. **Call LLM** — raw text response (not structured — the builder extracts code blocks from freeform text)
8. **Extract code blocks** — parses ` ```c:path/to/file.c ` tagged fences from the response
9. **Write files** — writes extracted code blocks to disk
10. **Compile check** — runs `make -f Makefile.learner native`. If it fails, appends errors to the prompt and retries (up to 2 retries)

On success, it also compares against the reference snapshot (checkpoint) and ticks the exercise step in the markdown file.

---

## Compile gates

The builder won't claim success unless the code compiles. `compile_check()` runs the learner's Makefile and returns `(success, error_output)`.

On failure, the error output is trimmed to 40 lines and fed back to the LLM:

```
Fix these compiler errors:
```
error: implicit declaration of function 'collision_check'
error: 'BULLET_SPEED' undeclared
```
```

The LLM gets up to 2 retries with this feedback. This handles the common case where the model forgets an `#include` or uses the wrong constant name.

---

## Exercise step tracking

Exercises are defined in `reference/phase{N}_exercises.md` as markdown checklists:

```markdown
### Step 2.1: Game loop skeleton
- [ ] Create main.c with game_init, game_update, game_render
- [ ] Add platform.h with input/render function signatures
```

`progress.py` scans these files to find the current step. When the builder compiles successfully, it ticks the checkbox (`- [ ]` → `- [x]`), and `find_current_step()` advances to the next unchecked item.

Each step targets ~5-15 lines of new code. This keeps the LLM focused and the diff reviewable.

---

## The tutor REPL

`repl.py` is the interactive study mode. The loop:

1. User types a question
2. Query is augmented with phase concept names (biases RAG toward relevant chunks)
3. Top-3 chunks retrieved from corpus
4. Prompt assembled: system prompt + knowledge chunks + conversation history + phase context + question
5. LLM called with `call_provider_resilient()` and `TutorResponse` model
6. Structured response formatted and printed (explanation, code hint, next step, key terms)

### REPL commands

| Command | What it does |
|---------|-------------|
| `/phase` | Generates phase guidance via LLM (what to build, which concepts) |
| `/switch <provider>` | Changes LLM provider mid-session |
| `/debug` | Toggles prompt stats (token counts, chunk scores) |
| `/history` | Shows conversation window |
| `/clear` | Resets conversation history |
| `challenge me` | Generates a challenge question for the current phase |

### Conversation history

The REPL keeps a sliding window of 6 turns (3 exchanges). This is injected into the prompt so the LLM can reference prior context without re-reading the entire conversation. The window is small deliberately — local models have limited context windows.

---

## Structured output in the tutor

The tutor uses Pydantic models to get structured responses:

```python
class TutorResponse(BaseModel):
    explanation: str           # the main teaching content
    code_hint: str | None      # optional code snippet
    next_step: str | None      # what to try next
    key_terms: list[str] = []  # vocabulary to remember
```

This means the REPL can format each part separately — bold the key terms, indent the code hint, put the next step on its own line. Without structured output, you'd have to regex-parse freeform text every time.

The builder uses `BuilderResponse` with an `explanation`, `files` list, and `next_step`. But in practice it uses raw text mode and extracts tagged code blocks, because the builder needs ` ```c:path ` fences which don't map cleanly to JSON.

---

## Prompt design

Both the tutor and builder follow the same prompt structure:

```
{system prompt}      — role, constraints, output format
{knowledge chunks}   — RAG-retrieved context
{phase context}      — what phase, what concepts, what step
{conversation/source} — history (tutor) or current code (builder)
{question/instruction} — what to answer or generate
```

The system prompt, phase descriptions, and step instructions are all in separate files (`prompts.py`, `builder_prompts.py`) to keep them editable and testable independently of the pipeline logic.

---

## Key design decisions

- **Raw text for the builder, structured for the tutor** — the builder needs tagged code fences which are awkward in JSON. The tutor benefits from structured fields for formatting.
- **Compile-check-retry loop** — the most valuable part of the builder. Local models often forget includes or misspell constants. Two retries with error feedback fixes most issues.
- **Max 15 lines per step** — keeps the LLM's generation scope small. Large code generation from local models is unreliable; small steps succeed.
- **Phase snapshots as ground truth** — the reference code is the answer key. The builder and tutor can always check whether the learner's code matches.
- **Concept-augmented retrieval** — appending phase concept names to queries ensures RAG pulls in relevant chunks even when the user's question is vague.

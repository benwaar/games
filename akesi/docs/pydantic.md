# Structured LLM output — pydantic + instructor

LLMs return free-form text. That's fine for a chat window, but useless when your program needs to do something with the answer. If the tutor says "here's some code" but buries it in a paragraph with no clear boundaries, your code generator can't extract the files reliably.

Pydantic solves this by defining *what a valid response looks like* as a Python class. Instructor connects that definition to an LLM client so the model is forced to return JSON that matches the class — and retries if it doesn't.

## What pydantic does

Pydantic is a data validation library. You define a class with typed fields, and pydantic checks that any data you put in matches the types:

```python
from pydantic import BaseModel

class TutorResponse(BaseModel):
    explanation: str
    code_hint: str | None = None
    next_step: str | None = None
    key_terms: list[str] = []
```

If you try `TutorResponse(explanation=42)`, pydantic raises a `ValidationError` — `explanation` must be a string. If you omit `code_hint`, it defaults to `None`. The model is both documentation (what fields exist) and enforcement (wrong types are rejected).

**In practice:** Our tutor has 5 response models in `tutor/models.py`:

| Model | Fields | Used by |
|-------|--------|---------|
| `TutorResponse` | explanation, code_hint, next_step, key_terms | Tutor REPL — standard answers |
| `PhaseGuidance` | phase_name, what_to_build, ml_concepts, first_step | `/phase` command |
| `ChallengeResponse` | question, hint, expected_approach | "challenge me" |
| `BuilderResponse` | explanation, files[], next_step | Code generator |
| `CompileResult` | success, errors, warnings | Compile gate (not LLM — just validation) |

Each model shape matches how the downstream code consumes the response. `BuilderResponse.files` is a list of `{path, content}` dicts because the builder writes each file to disk. `TutorResponse.key_terms` is a list because the REPL might highlight them.

## How instructor works

Instructor patches an LLM client so that instead of returning raw text, the client returns a validated pydantic object:

```python
import instructor
from openai import OpenAI

client = instructor.from_openai(OpenAI())
response = client.chat.completions.create(
    model="gpt-4",
    messages=[{"role": "user", "content": "Explain decision trees"}],
    response_model=TutorResponse,
)
# response is a TutorResponse, not a string
print(response.explanation)
```

Under the hood, instructor:

1. Converts the pydantic model to a JSON schema
2. Sends that schema to the LLM as a tool/function definition (or in the system prompt)
3. Parses the LLM's output as JSON
4. Validates it against the pydantic model
5. If validation fails, sends the error back to the LLM and retries (up to `max_retries`)

Different LLM APIs use different mechanisms for structured output. Instructor abstracts this:

| API | Method | How instructor uses it |
|-----|--------|----------------------|
| OpenAI | Function calling / tool use | `instructor.from_openai()` |
| Anthropic | Tool use | `instructor.from_anthropic()` |
| Ollama | OpenAI-compatible API | `instructor.from_openai()` with custom base URL |

**In practice:** Our `provider.py` has three structured-output paths — one per provider type. Each creates the right instructor client:

```python
# Ollama — OpenAI-compatible endpoint at localhost:11434
client = instructor.from_openai(
    OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
)

# Claude — Anthropic client via gateway
client = instructor.from_anthropic(
    anthropic.Anthropic(api_key=key, base_url=gateway_url)
)

# GLM — OpenAI-compatible endpoint via gateway
client = instructor.from_openai(
    OpenAI(base_url=gateway_url, api_key=key)
)
```

## Multi-provider: same model, different behaviour

The same pydantic model definition goes to all three providers, but they don't all handle it the same way. This is where things got interesting.

### Ollama (qwen3:8b, local)

- **Raw output:** Excellent. Returns clean tagged code blocks (`\`\`\`c:path/file.c`), prose explanations, and clear structure.
- **Structured output:** Fails. The model runs out of tokens trying to fit its response into the JSON schema. With `max_tokens: 4096`, the JSON overhead plus thinking tokens leave almost nothing for actual content.
- **Lesson:** Small local models are great at generating text in a pattern they've seen before (markdown with code blocks), but struggle with the extra cognitive load of strict JSON formatting.

### Claude Sonnet 5 (gateway)

- **Structured output:** Works perfectly. Returns validated pydantic objects every time.
- **Raw output:** Empty. Claude 5 uses "extended thinking" — it generates internal chain-of-thought tokens that consume the token budget before producing any visible text. The raw response comes back with a `thinking` block but an empty `text` block.
- **Fix:** Updated `_call_claude_raw()` to iterate through response blocks and find the first `type: "text"` entry, skipping thinking blocks.

### GLM 5.3 Flash (gateway)

- **Structured output:** Works perfectly.
- **Raw output:** Empty for the same reason as Claude — reasoning tokens consume the budget.

### The pattern

| Provider | Structured | Raw text | Sweet spot |
|----------|-----------|----------|------------|
| Ollama qwen3:8b | Fails (token limit) | Excellent | Raw + regex fallback |
| Claude Sonnet 5 | Works | Empty (thinking) | Structured directly |
| GLM 5.3 Flash | Works | Empty (reasoning) | Structured directly |

No single approach works for all providers. You need both paths.

## Graceful degradation: structured → regex fallback

`call_provider_resilient()` in `provider.py` implements a two-tier strategy:

```
1. Try structured output (instructor + pydantic)
   ↓ on failure
2. Fall back to raw text + regex extraction
```

The fallback path in `tutor/fallback.py` uses regex to parse the same information out of unstructured text:

```python
def extract_tutor_response(text: str) -> TutorResponse:
    explanation = _strip_code_blocks(text).strip()
    code_hint = _first_code_block(text)
    next_step = _next_step_line(text)       # lines starting with "Next:" or "Try:"
    key_terms = _extract_key_terms(text)    # **bold** and `backtick` terms
    return TutorResponse(
        explanation=explanation,
        code_hint=code_hint,
        next_step=next_step,
        key_terms=key_terms,
    )
```

For the builder, `extract_builder_response()` pulls out the first prose paragraph (explanation), tagged code blocks (files), and last prose paragraph (next step).

**In practice:** With Ollama, structured output fails almost every time. The fallback fires, parses the markdown response with regex, and returns a valid `BuilderResponse` or `TutorResponse`. The caller never knows which path was taken — it always gets a typed pydantic object.

The logging tells you:

```
provider_resilient: structured path succeeded for claude-gw
provider_resilient: structured output failed (ValidationError: ...) — falling back to regex extraction
```

## The fixed-point parallel

There's a satisfying echo between how pydantic validates LLM output and how our gate checks validate C code.

| Layer | Input | Validation | Failure mode |
|-------|-------|------------|--------------|
| Pydantic | LLM JSON response | Type checking against schema | `ValidationError` → retry or fallback |
| Float gate | Generated C code | Regex scan for float literals | Reject the code, feed errors back to LLM |
| Platform gate | Generated C code | Check for `#include "platform_*.h"` in shared files | Reject, ask for fix |
| Compile gate | Generated C files | `make native` exit code | Retry with compiler errors in prompt |

In both cases:

1. **Define what valid looks like** — a pydantic model for LLM output, a set of rules for C code
2. **Check automatically** — pydantic validates JSON, gates scan C source
3. **Fail fast with useful errors** — validation error messages go back to the source (LLM or developer) so they can fix the problem
4. **Never trust the input** — LLMs hallucinate JSON fields, generated code sneaks in floats. Always validate.

The builder's retry loop is the same pattern at a larger scale: generate code → compile-check → if it fails, feed the errors back and try again (up to 2 retries). Pydantic's `max_retries` does the same thing for structured output.

## Key takeaways

- **Pydantic models are contracts.** Define the shape you need, let the library enforce it. This works for LLM output, API responses, and config files.
- **Instructor is the bridge.** It translates pydantic models into the right structured-output mechanism for each LLM API.
- **Always have a fallback.** Structured output is brittle — different models fail differently. A regex extractor that returns the same pydantic type gives you resilience without changing the caller.
- **Validate at the boundary.** Whether the input is JSON from an LLM or C code from a generator, check it at the point of entry. Everything downstream can trust the validated object.

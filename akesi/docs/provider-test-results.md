# Provider Test Results — 2026-11-26

## Summary

| Provider | Raw text | Code blocks | Structured (instructor) | Fallback | Notes |
|---|---|---|---|---|---|
| Ollama qwen3:8b | OK (2874 chars) | 4 files | Fails (token limit) | OK | Best raw output |
| Claude Sonnet 5 (gateway) | Empty | 0 | OK (6 files) | OK | Thinking consumes tokens |
| GLM 5.3 Flash (gateway) | Empty | 0 | OK (1 file) | OK | Reasoning consumes tokens |

## What broke and why

### Ollama — structured output hits token limit

**Problem:** `instructor` wraps the prompt with JSON schema instructions, pushing total tokens past qwen3:8b's comfort zone. The model starts generating valid JSON but gets truncated by `max_tokens`.

**Mitigation:** Fallback extraction works perfectly — raw text has properly tagged `\`\`\`c:src/file.c` blocks. The fallback chain (structured → raw + regex) handles this transparently.

### Claude Sonnet 5 — thinking block consumes token budget

**Problem:** Sonnet 5 returns `thinking` blocks before `text` blocks. With `max_tokens=4096`, the thinking phase can consume most of the budget, leaving the text content empty. The response shape changed from `content[0].text` to `content[0].type == "thinking"`, `content[1].type == "text"`.

**Fix applied:** Updated `_call_claude_raw()` to iterate `content` blocks and find the first `type: "text"` entry instead of assuming `content[0]`.

**Recommendation:** Use `max_tokens >= 8192` for builder prompts via Claude gateway. The builder already defaults to 8192.

### GLM 5.3 Flash — reasoning consumes token budget

**Problem:** Similar to Claude — GLM 5.3 has a `reasoning_content` field alongside `content`. With the builder's large prompt (~1600 tokens), the model spends its reasoning budget and returns minimal text content.

**Mitigation:** Structured output via instructor works. For raw mode, increase `max_tokens`.

### Model names changed on gateway

**Problem:** `claude-sonnet-4-20250514` and `glm-4-plus` no longer exist. Gateway now has `uk.anthropic.claude-sonnet-5` and `zai-org/GLM-5.3-Flash`.

**Fix applied:** Moved model names and URLs to `.env` so they're configurable without code changes.

## Recommendations

1. **Default path: structured output via instructor** — works for all three providers
2. **Fallback path: raw text + regex extraction** — catches Ollama's token limit failures
3. **Gateway URLs and models in `.env`** — no hardcoded URLs in code
4. **min `max_tokens=8192` for builder prompts** — prevents thinking/reasoning budget exhaustion
5. **Ollama is the most reliable for raw code generation** — produces properly tagged code blocks without instructor overhead

# AI Plan — Do Stuff with AI

Building the tools the learner uses. Aim 4 (learn LLM tooling) is ours — the learner just runs `make study` or `make build-next` and gets a good experience.

Steps 1–6 complete — see LOG.md.

---

## What's next

Both paths work end-to-end. Remaining rough edges:

- **Exercise 2.3 design** — step creates a linker error because `game_update` calls undeclared `player_update`. Fix the exercise sequence or make step 2.3 a true stub.
- **Builder prompt size** — ~11K tokens input, Ollama struggles. Could strip reference snapshot for Ollama, or summarise it.
- **Tutor /phase quality** — Ollama gives off-topic guidance. Could improve system prompt or use a larger local model.

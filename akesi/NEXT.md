# NEXT — Pick next direction

Experience polish done. Both paths work:
- Builder generates 1 file per step, compiles, ticks exercises, shows next step
- Tutor REPL handles `/phase` with Ollama via fallback, answers questions with RAG

## Rough edges to decide on

- [x] Fix exercise 2.3 design (linker error from `player_update` call before stub exists)
- [ ] Reduce builder prompt size for Ollama (~11K tokens, model struggles)
- [ ] Improve tutor `/phase` content quality with Ollama
- [ ] Or: pick a new aim entirely

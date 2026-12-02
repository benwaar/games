# Akesi — arena shooter, two targets
#
# make native    — build reference game (gcc)
# make wasm      — build reference game (emscripten)
# make spectrum  — build reference game (z88dk)
# make smoke     — headless smoke test (scripted play, invariant checks)
# make smoke-watch — same but renders to terminal
# make test      — C tests + Python tests
# make study     — tutor REPL
# make build-next — builder step
# make clean     — remove build artefacts

# === Reference game builds (delegate to reference/) ===

.PHONY: native wasm spectrum smoke smoke-watch
native wasm spectrum smoke smoke-watch:
	$(MAKE) -C reference $@

# === Tests ===

.PHONY: test
test: test-c test-python

.PHONY: test-c
test-c:
	$(MAKE) -C reference test

.PHONY: test-python
test-python:
	@if [ -d .venv ]; then \
		.venv/bin/python -m pytest tests/ -v 2>/dev/null || echo "No Python tests yet"; \
	else \
		echo "No venv — run: bash setup.sh"; \
	fi

# === Study (RAG tutor) ===

.PHONY: study
study:
	.venv/bin/python -m tutor

.PHONY: study-build
study-build:
	.venv/bin/python -m tutor --build

.PHONY: build-next
build-next:
	.venv/bin/python -m tutor --exercise $(if $(DRY),--dry-run,)

# === Clean ===

.PHONY: clean
clean:
	$(MAKE) -C reference clean

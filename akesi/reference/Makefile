# reference/Makefile — build the reference game
#
# make native    — gcc build for local testing
# make wasm      — emscripten → .wasm
# make spectrum  — z88dk → .tap
# make test      — C unit tests
# make clean     — remove build artefacts

CC       = gcc
EMCC     = emcc
CFLAGS   = -Wall -Wextra -Werror -std=c99 -O2
CFLAGS_WASM = -Wall -Wextra -Werror -std=gnu99 -O2 -sASYNCIFY
SRC_DIR  = src
BUILD    = build

# z88dk — prefer local build in ../_tools/, fall back to system
Z88DK_DIR = ../_tools/z88dk
ZCC       = $(if $(wildcard $(Z88DK_DIR)/bin/zcc),$(Z88DK_DIR)/bin/zcc,zcc)
export ZCCCFG = $(if $(wildcard $(Z88DK_DIR)/lib/config),$(Z88DK_DIR)/lib/config,)
export PATH := $(if $(wildcard $(Z88DK_DIR)/bin/zcc),$(CURDIR)/$(Z88DK_DIR)/bin:$(PATH),$(PATH))

# Source files
CORE_SRC = $(wildcard $(SRC_DIR)/game.c $(SRC_DIR)/player.c $(SRC_DIR)/bullet.c \
             $(SRC_DIR)/collision.c $(SRC_DIR)/enemy.c $(SRC_DIR)/render.c \
             $(SRC_DIR)/input.c $(SRC_DIR)/ai_*.c)

# === Native (terminal) ===

.PHONY: native
native: $(BUILD)/akesi
$(BUILD)/akesi: $(SRC_DIR)/main.c $(CORE_SRC) $(SRC_DIR)/platform_native.c
	@mkdir -p $(BUILD)
	$(CC) $(CFLAGS) -o $@ $^

# === WASM (browser) ===

.PHONY: wasm
wasm: $(BUILD)/akesi.wasm
$(BUILD)/akesi.wasm: $(SRC_DIR)/main.c $(CORE_SRC) $(SRC_DIR)/platform_wasm.c
	@mkdir -p $(BUILD)
	$(EMCC) $(CFLAGS_WASM) -o $(BUILD)/akesi.html $^ \
		-s EXPORTED_FUNCTIONS='["_main"]' \
		-s EXPORTED_RUNTIME_METHODS='["ccall"]' \
		--shell-file ../shell.html 2>/dev/null || \
	$(EMCC) $(CFLAGS_WASM) -o $(BUILD)/akesi.html $^

# === Spectrum (z88dk) ===

.PHONY: spectrum
spectrum: $(BUILD)/akesi.tap
$(BUILD)/akesi.tap: $(SRC_DIR)/main.c $(CORE_SRC) $(SRC_DIR)/platform_zx.c
	@mkdir -p $(BUILD)
	$(ZCC) +zx -vn -startup=1 -o $(BUILD)/akesi_zx $^ -create-app
	@mv $(BUILD)/akesi_zx.tap $(BUILD)/akesi.tap 2>/dev/null || true

# === Tests ===

.PHONY: test
test:
	@if ls tests/test_*.c >/dev/null 2>&1; then \
		mkdir -p $(BUILD) && \
		$(CC) $(CFLAGS) -I$(SRC_DIR) -o $(BUILD)/test_runner \
			tests/test_*.c tests/platform_stub.c $(CORE_SRC) && \
		./$(BUILD)/test_runner; \
	else \
		echo "No C tests yet"; \
	fi

.PHONY: smoke
smoke: $(BUILD)/smoke_test
	./$(BUILD)/smoke_test

.PHONY: smoke-watch
smoke-watch: $(BUILD)/smoke_test
	./$(BUILD)/smoke_test --watch

$(BUILD)/smoke_test: tests/smoke_test.c $(CORE_SRC)
	@mkdir -p $(BUILD)
	$(CC) $(CFLAGS) -I$(SRC_DIR) -o $@ $^

# === Clean ===

.PHONY: clean
clean:
	rm -rf $(BUILD)

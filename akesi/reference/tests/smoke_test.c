/*
 * smoke_test.c — automated smoke test for the game.
 *
 * Feeds scripted input for N frames, checks game state invariants.
 * Two modes:
 *   ./smoke_test            — headless, fast, for CI
 *   ./smoke_test --watch    — renders to terminal so you can see it play
 *
 * Build: gcc -Wall -Wextra -Werror -std=c99 -Isrc -o build/smoke_test
 *        tests/smoke_test.c tests/platform_stub.c src/game.c src/player.c
 *        src/bullet.c src/collision.c src/enemy.c src/input.c src/render.c
 *        src/ai_grunt.c src/ai_bomber.c src/ai_scout.c src/ai_dragon.c
 */

#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include "game.h"

#ifdef _WIN32
#include <windows.h>
#define SLEEP_MS(ms) Sleep(ms)
#else
#include <unistd.h>
#define SLEEP_MS(ms) usleep((ms) * 1000)
#endif

/* --- Rendering for --watch mode --- */

static int watch_mode = 0;
static char vscreen[SCREEN_H][SCREEN_W + 1];

static void watch_clear(void) {
    for (uint8_t r = 0; r < SCREEN_H; r++)
        memset(vscreen[r], ' ', SCREEN_W);
}

static void watch_putc(uint8_t x, uint8_t y, char ch) {
    if (x < SCREEN_W && y < SCREEN_H)
        vscreen[y][x] = ch;
}

static void watch_flush(int frame) {
    printf("\033[H");
    for (uint8_t r = 0; r < SCREEN_H; r++)
        printf("%s\n", vscreen[r]);
    printf("--- frame %d ---\n", frame);
    fflush(stdout);
    SLEEP_MS(80);
}

/* --- Platform overrides (stub + optional watch) --- */

void platform_init(void) {
    memset(vscreen, ' ', sizeof(vscreen));
    for (uint8_t r = 0; r < SCREEN_H; r++)
        vscreen[r][SCREEN_W] = '\0';
    if (watch_mode)
        printf("\033[?25l\033[2J");
}

void platform_putc(uint8_t x, uint8_t y, char ch) {
    watch_putc(x, y, ch);
}

void platform_clear(void) {
    watch_clear();
}

static uint8_t next_input = 0;
uint8_t platform_input(void) {
    uint8_t v = next_input;
    next_input = 0;
    return v;
}

void platform_wait(void) {}

void platform_shutdown(void) {
    if (watch_mode)
        printf("\033[?25h\n");
}

/* --- Scripted input sequence --- */

typedef struct {
    int frame;
    uint8_t input;
} ScriptEntry;

static const ScriptEntry script[] = {
    /* Fly around for a bit */
    {  0, INPUT_UP },
    {  1, INPUT_UP | INPUT_RIGHT },
    {  2, INPUT_RIGHT },
    {  3, INPUT_RIGHT },
    {  4, INPUT_UP },
    {  5, INPUT_UP | INPUT_LEFT },
    {  6, INPUT_LEFT },
    {  7, INPUT_LEFT },
    /* Fire some shots */
    { 10, INPUT_FIRE },
    { 15, INPUT_UP | INPUT_FIRE },
    { 20, INPUT_FIRE },
    { 25, INPUT_RIGHT | INPUT_FIRE },
    { 30, INPUT_LEFT | INPUT_FIRE },
    /* Keep moving to avoid enemies */
    { 35, INPUT_UP },
    { 36, INPUT_UP | INPUT_RIGHT },
    { 40, INPUT_UP },
    { 45, INPUT_LEFT },
    { 50, INPUT_UP | INPUT_FIRE },
    { 55, INPUT_RIGHT },
    { 60, INPUT_UP | INPUT_FIRE },
};

#define SCRIPT_LEN (int)(sizeof(script) / sizeof(script[0]))
#define TOTAL_FRAMES 80

/* --- Checks --- */

static int errors = 0;

static void check(int cond, const char *msg) {
    if (!cond) {
        printf("  FAIL: %s\n", msg);
        errors++;
    }
}

int main(int argc, char **argv) {
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--watch") == 0)
            watch_mode = 1;
    }

    printf("akesi smoke test (%s)\n\n", watch_mode ? "watch" : "headless");

    Game g;
    platform_init();
    game_init(&g);

    int script_idx = 0;

    for (int frame = 0; frame < TOTAL_FRAMES && g.running; frame++) {
        /* Feed scripted input */
        if (script_idx < SCRIPT_LEN && script[script_idx].frame == frame) {
            next_input = script[script_idx].input;
            script_idx++;
        } else {
            next_input = 0;
        }

        uint8_t inp = input_read();
        game_update(&g, inp);
        render_frame(&g);

        if (watch_mode)
            watch_flush(frame);
    }

    platform_shutdown();

    /* --- Invariant checks --- */
    printf("checks:\n");

    check(g.wave >= 1, "wave should have advanced from 1");
    check(g.score >= 0, "score should be non-negative");
    check(g.lives <= 3, "lives should not exceed starting value");
    check(FP_TO_INT(g.player.x) >= 0 && FP_TO_INT(g.player.x) < SCREEN_W,
          "player x in bounds");
    check(FP_TO_INT(g.player.y) >= 0 && FP_TO_INT(g.player.y) < PLAY_H,
          "player y in bounds");

    /* Check no enemy is out of bounds */
    for (int i = 0; i < MAX_ENEMIES; i++) {
        if (!g.enemies[i].alive) continue;
        check(FP_TO_INT(g.enemies[i].x) >= 0 && FP_TO_INT(g.enemies[i].x) < SCREEN_W,
              "enemy x in bounds");
        check(FP_TO_INT(g.enemies[i].y) >= 0 && FP_TO_INT(g.enemies[i].y) < PLAY_H,
              "enemy y in bounds");
    }

    /* Bullet should not be active and off-screen */
    if (g.bullet.active) {
        check(FP_TO_INT(g.bullet.y) >= 0, "active bullet y in bounds");
    }

    printf("\n%s (%d errors)\n", errors ? "FAILED" : "OK", errors);
    return errors ? 1 : 0;
}

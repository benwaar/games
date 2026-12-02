#include "platform.h"
#include <emscripten.h>
#include <stdio.h>
#include <string.h>

static char screen[SCREEN_H][SCREEN_W + 1];

void platform_init(void) {
    memset(screen, ' ', sizeof(screen));
    for (uint8_t r = 0; r < SCREEN_H; r++)
        screen[r][SCREEN_W] = '\0';
}

void platform_putc(uint8_t x, uint8_t y, char ch) {
    if (x < SCREEN_W && y < SCREEN_H)
        screen[y][x] = ch;
}

void platform_clear(void) {
    for (uint8_t r = 0; r < SCREEN_H; r++)
        memset(screen[r], ' ', SCREEN_W);
}

uint8_t platform_input(void) { return 0; }

void platform_wait(void) {
    EM_ASM({
        var el = document.getElementById('screen');
        if (!el) {
            el = document.createElement('pre');
            el.id = 'screen';
            el.style.fontFamily = 'monospace';
            el.style.fontSize = '16px';
            document.body.appendChild(el);
        }
        var lines = [];
        for (var r = 0; r < $0; r++)
            lines.push(UTF8ToString($1 + r * ($2 + 1)));
        el.textContent = lines.join('\n');
    }, SCREEN_H, screen, SCREEN_W);
}

void platform_shutdown(void) {}

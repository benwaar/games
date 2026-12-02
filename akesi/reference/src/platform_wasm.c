/*
 * platform_wasm.c — browser (emscripten)
 *
 * NOTE: build with -sASYNCIFY to allow emscripten_sleep() in platform_wait().
 * Add to Makefile WASM target: -sASYNCIFY
 *
 * Key state is tracked in JS via keydown/keyup listeners set up in
 * platform_init(). platform_input() queries JS for the current bitmask.
 */

#include "platform.h"
#include "game.h"
#include <emscripten.h>
#include <stdio.h>
#include <string.h>

static char screen[SCREEN_H][SCREEN_W + 1];

void platform_init(void) {
    memset(screen, ' ', sizeof(screen));
    for (uint8_t r = 0; r < SCREEN_H; r++) {
        screen[r][SCREEN_W] = '\0';
    }

    /* Register JS key listeners; store bitmask in window._akesiKeys */
    EM_ASM({
        window._akesiKeys = 0;

        var INPUT_LEFT  = 0x01;
        var INPUT_RIGHT = 0x02;
        var INPUT_UP    = 0x04;
        var INPUT_FIRE  = 0x08;

        function keyBit(code) {
            switch (code) {
                case 'ArrowLeft':  case 'KeyA': return INPUT_LEFT;
                case 'ArrowRight': case 'KeyD': return INPUT_RIGHT;
                case 'ArrowUp':    case 'KeyW': return INPUT_UP;
                case 'Space':                   return INPUT_FIRE;
                default: return 0;
            }
        }

        document.addEventListener('keydown', function(e) {
            window._akesiKeys |= keyBit(e.code);
            e.preventDefault();
        });

        document.addEventListener('keyup', function(e) {
            window._akesiKeys &= ~keyBit(e.code);
            e.preventDefault();
        });
    });
}

void platform_putc(uint8_t x, uint8_t y, char ch) {
    if (x < SCREEN_W && y < SCREEN_H) {
        screen[y][x] = ch;
    }
}

void platform_clear(void) {
    for (uint8_t r = 0; r < SCREEN_H; r++) {
        memset(screen[r], ' ', SCREEN_W);
    }
}

uint8_t platform_input(void) {
    return (uint8_t)EM_ASM_INT({ return window._akesiKeys || 0; });
}

void platform_wait(void) {
    /* Dump screen buffer to the pre element */
    EM_ASM({
        var el = document.getElementById('screen');
        if (!el) {
            el = document.createElement('pre');
            el.id = 'screen';
            el.style.fontFamily = 'monospace';
            el.style.fontSize   = '16px';
            el.style.lineHeight = '1.2';
            document.body.appendChild(el);
        }
        var lines = [];
        for (var r = 0; r < $0; r++) {
            lines.push(UTF8ToString($1 + r * ($2 + 1)));
        }
        el.textContent = lines.join('\n');
    }, SCREEN_H, screen, SCREEN_W);

    /* ~20fps: 50ms per frame — requires -sASYNCIFY in build */
    emscripten_sleep(50);
}

void platform_shutdown(void) {
}

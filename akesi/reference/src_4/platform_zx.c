/*
 * platform_zx.c — ZX Spectrum 48K (z88dk)
 *
 * Classic game keys: Q=UP, O=LEFT, P=RIGHT, SPACE=FIRE.
 * Frame sync via HALT (PAL: 1/50s = 20ms per interrupt).
 */

#include "platform.h"
#include "game.h"
#include <stdio.h>
#include <arch/zx.h>

void platform_init(void) {
    zx_cls();
}

void platform_putc(uint8_t x, uint8_t y, char ch) {
    /* ROM PRINT AT: control code 22, then row, then col */
    fputc_cons(22);
    fputc_cons(y);
    fputc_cons(x);
    fputc_cons(ch);
}

void platform_clear(void) {
    zx_cls();
}

uint8_t platform_input(void) {
    uint8_t mask = 0;
    int k = getk();  /* returns ASCII of held key, 0 if none */

    switch (k) {
        case 'q': case 'Q': mask |= INPUT_UP;    break;
        case 'o': case 'O': mask |= INPUT_LEFT;  break;
        case 'p': case 'P': mask |= INPUT_RIGHT; break;
        case ' ':           mask |= INPUT_FIRE;  break;
        default: break;
    }

    return mask;
}

void platform_wait(void) {
    /*
     * HALT suspends the CPU until the next maskable interrupt.
     * On PAL Spectrum that fires at 50Hz — one HALT = 20ms = 1 frame.
     */
    __asm
    halt
    __endasm;
}

void platform_shutdown(void) {
}

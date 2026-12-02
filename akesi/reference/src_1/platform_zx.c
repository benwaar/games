#include "platform.h"
#include <stdio.h>
#include <arch/zx.h>

void platform_init(void) { zx_cls(); }

void platform_putc(uint8_t x, uint8_t y, char ch) {
    fputc_cons(22); fputc_cons(y); fputc_cons(x); fputc_cons(ch);
}

void platform_clear(void) { zx_cls(); }

uint8_t platform_input(void) { return 0; }

void platform_wait(void) {
    for (volatile uint16_t i = 0; i < 60000u; i++) {}
}

void platform_shutdown(void) {
    __asm
    halt
    __endasm;
}

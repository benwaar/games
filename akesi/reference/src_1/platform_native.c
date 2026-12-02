#include "platform.h"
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
    for (uint8_t r = 0; r < SCREEN_H; r++)
        printf("%s\n", screen[r]);
}

void platform_shutdown(void) {}

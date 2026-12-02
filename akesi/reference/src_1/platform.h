#ifndef PLATFORM_H
#define PLATFORM_H

#include <stdint.h>

/* Screen dimensions — character cells */
#define SCREEN_W 32
#define SCREEN_H 24

/* Initialise the platform (screen, input, timing) */
void platform_init(void);

/* Put a character at column x, row y */
void platform_putc(uint8_t x, uint8_t y, char ch);

/* Clear the screen */
void platform_clear(void);

/* Read input — returns a bitmask (0 = no input) */
uint8_t platform_input(void);

/* Wait one frame (~50ms / 20fps) */
void platform_wait(void);

/* Shut down cleanly */
void platform_shutdown(void);

#endif

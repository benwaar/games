/* platform_stub.c — no-op platform for test builds */

#include "platform.h"

void platform_init(void) {}
void platform_putc(uint8_t x, uint8_t y, char ch) { (void)x; (void)y; (void)ch; }
void platform_clear(void) {}
uint8_t platform_input(void) { return 0; }
void platform_wait(void) {}
void platform_shutdown(void) {}

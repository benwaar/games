#include "platform.h"

int main(void) {
    platform_init();
    platform_clear();

    const char *title = "AKESI";
    uint8_t x = (SCREEN_W - 5) / 2;
    uint8_t y = SCREEN_H / 2;
    for (uint8_t i = 0; title[i]; i++)
        platform_putc(x + i, y, title[i]);

    platform_wait();
    platform_shutdown();
    return 0;
}

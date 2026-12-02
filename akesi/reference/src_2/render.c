#include "game.h"
#include "platform.h"

static uint8_t put_uint16(uint8_t x, uint8_t y, uint16_t val) {
    char buf[5];
    int8_t i;
    uint8_t start;

    if (val == 0) {
        platform_putc(x, y, '0');
        return (uint8_t)(x + 1);
    }

    for (i = 4; i >= 0; i--) {
        buf[i] = (char)('0' + (val % 10));
        val /= 10;
        if (val == 0) {
            start = (uint8_t)i;
            break;
        }
        start = 0;
    }

    for (i = (int8_t)start; i < 5; i++) {
        platform_putc(x, y, buf[i]);
        x++;
    }
    return x;
}

void render_frame(Game *g) {
    uint8_t cx;

    platform_clear();

    platform_putc((uint8_t)FP_TO_INT(g->player.x),
                  (uint8_t)FP_TO_INT(g->player.y),
                  CH_PLAYER);

    cx = 0;
    platform_putc(cx++, 22, 'L');
    platform_putc(cx++, 22, ':');
    cx = put_uint16(cx, 22, (uint16_t)g->lives);
    platform_putc(cx++, 22, ' ');
    platform_putc(cx++, 22, ' ');
    platform_putc(cx++, 22, 'S');
    platform_putc(cx++, 22, ':');
    cx = put_uint16(cx, 22, g->score);
    (void)cx;
}

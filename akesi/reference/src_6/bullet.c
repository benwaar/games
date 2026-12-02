#include "game.h"

void bullet_update(Bullet *b, Player *p, uint8_t input) {
    if (!b->active) {
        if (input & INPUT_FIRE) {
            b->x      = p->x;
            b->y      = p->y;
            b->active = 1;
        }
        return;
    }

    b->y -= FP_ONE;

    if (b->y < 0) {
        b->active = 0;
    }
}

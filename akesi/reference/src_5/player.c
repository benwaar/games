#include "game.h"

void player_update(Player *p, uint8_t input) {
    /* Gravity */
    p->vy += FP_ONE / 4;

    /* Thrust */
    if (input & INPUT_UP) {
        p->vy = -FP_ONE;
    }

    /* Horizontal */
    if (input & INPUT_LEFT) {
        p->vx = -FP_ONE;
    } else if (input & INPUT_RIGHT) {
        p->vx = FP_ONE;
    } else {
        p->vx = 0;
    }

    /* Apply velocity */
    p->x += p->vx;
    p->y += p->vy;

    /* Clamp horizontal */
    if (p->x < 0) {
        p->x = 0;
    }
    if (p->x > INT_TO_FP(SCREEN_W - 1)) {
        p->x = INT_TO_FP(SCREEN_W - 1);
    }

    /* Clamp vertical */
    if (p->y < 0) {
        p->y  = 0;
        p->vy = 0;
    }
    if (p->y >= INT_TO_FP(PLAY_H - 1)) {
        p->y  = INT_TO_FP(PLAY_H - 1);
        p->vy = 0;
    }
}

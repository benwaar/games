#include "game.h"

void collision_check(Game *g) {
    uint8_t i;
    int8_t  bx, by, ex, ey, px, py;

    for (i = 0; i < MAX_ENEMIES; i++) {
        if (!g->enemies[i].alive) continue;

        ex = FP_TO_INT(g->enemies[i].x);
        ey = FP_TO_INT(g->enemies[i].y);

        /* Bullet vs enemy */
        if (g->bullet.active) {
            bx = FP_TO_INT(g->bullet.x);
            by = FP_TO_INT(g->bullet.y);

            if (bx == ex && by == ey) {
                g->enemies[i].health--;
                if (g->enemies[i].health <= 0) {
                    g->enemies[i].alive = 0;
                }
                g->bullet.active    = 0;
                g->score           += 10;
            }
        }

        /* Player vs enemy */
        if (!g->enemies[i].alive) continue;

        px = FP_TO_INT(g->player.x);
        py = FP_TO_INT(g->player.y);

        if (px == ex && py == ey) {
            g->enemies[i].alive = 0;
            if (g->lives > 0) g->lives--;
            g->player.x         = INT_TO_FP(16);
            g->player.y         = INT_TO_FP(18);
            g->player.vx        = 0;
            g->player.vy        = 0;
            break;
        }
    }
}

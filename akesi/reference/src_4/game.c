#include "game.h"

void game_init(Game *g) {
    uint8_t i;

    g->player.x  = INT_TO_FP(16);
    g->player.y  = INT_TO_FP(18);
    g->player.vx = 0;
    g->player.vy = 0;

    g->bullet.x      = 0;
    g->bullet.y      = 0;
    g->bullet.active = 0;

    for (i = 0; i < MAX_ENEMIES; i++) {
        g->enemies[i].type   = ENEMY_NONE;
        g->enemies[i].alive  = 0;
        g->enemies[i].health = 0;
        g->enemies[i].x      = 0;
        g->enemies[i].y      = 0;
    }

    g->num_enemies = 0;
    g->score       = 0;
    g->lives       = 3;
    g->wave        = 1;
    g->running     = 1;
}

void game_update(Game *g, uint8_t input) {
    player_update(&g->player, input);
    bullet_update(&g->bullet, &g->player, input);
    enemy_update(g);
    collision_check(g);

    if (g->lives == 0) {
        g->running = 0;
    }
}

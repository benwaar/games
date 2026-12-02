#include "game.h"

static uint32_t lcg_seed = 12345;

static uint32_t lcg_next(void) {
    lcg_seed = lcg_seed * 1103515245u + 12345u;
    return lcg_seed;
}

static fixed_t rand_x(void) {
    return INT_TO_FP((int8_t)(1 + (lcg_next() >> 16) % 30));
}

void enemy_spawn(Game *g, uint8_t type, fixed_t x, fixed_t y) {
    uint8_t i;
    int8_t  slot = -1;

    for (i = 0; i < MAX_ENEMIES; i++) {
        if (!g->enemies[i].alive) {
            slot = (int8_t)i;
            break;
        }
    }
    if (slot < 0) return;

    g->enemies[slot].x      = x;
    g->enemies[slot].y      = y;
    g->enemies[slot].type   = type;
    g->enemies[slot].alive  = 1;
    g->enemies[slot].health = 1;

    if ((uint8_t)slot >= g->num_enemies) {
        g->num_enemies = (uint8_t)(slot + 1);
    }
}

static uint8_t any_alive(Game *g) {
    uint8_t i;
    for (i = 0; i < MAX_ENEMIES; i++) {
        if (g->enemies[i].alive) return 1;
    }
    return 0;
}

static void spawn_wave(Game *g) {
    uint8_t i;
    uint8_t count = (uint8_t)(3 + g->wave);
    if (count > MAX_ENEMIES) count = MAX_ENEMIES;

    for (i = 0; i < count; i++) {
        enemy_spawn(g, ENEMY_GRUNT, rand_x(), INT_TO_FP(1));
    }
    g->wave++;
}

void enemy_update(Game *g) {
    uint8_t i;

    for (i = 0; i < MAX_ENEMIES; i++) {
        if (!g->enemies[i].alive) continue;
        /* No AI — enemies are static */
    }

    if (!any_alive(g)) {
        g->num_enemies = 0;
        spawn_wave(g);
    }
}

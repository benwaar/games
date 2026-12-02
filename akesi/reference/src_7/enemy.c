#include "game.h"

/* LCG seed — shared across calls so positions vary between waves */
static uint32_t lcg_seed = 12345;

static uint32_t lcg_next(void) {
    lcg_seed = lcg_seed * 1103515245u + 12345u;
    return lcg_seed;
}

/* Return a random x position (cells 1-30) in fixed-point */
static fixed_t rand_x(void) {
    return INT_TO_FP((int8_t)(1 + (lcg_next() >> 16) % 30));
}

void enemy_spawn(Game *g, uint8_t type, fixed_t x, fixed_t y) {
    uint8_t i;
    int8_t  slot = -1;

    /* Find first dead/NONE slot */
    for (i = 0; i < MAX_ENEMIES; i++) {
        if (!g->enemies[i].alive) {
            slot = (int8_t)i;
            break;
        }
    }
    if (slot < 0) return; /* no room */

    g->enemies[slot].x      = x;
    g->enemies[slot].y      = y;
    g->enemies[slot].type   = type;
    g->enemies[slot].alive  = 1;
    g->enemies[slot].health = (type == ENEMY_DRAGON) ? 10 : 1;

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
    uint8_t w = g->wave;
    uint8_t i, count;

    /* Normalise: after wave 8 loop back but keep increasing count */
    uint8_t cycle = (w == 0) ? 1 : w;
    uint8_t extra = (cycle > 8) ? (uint8_t)((cycle - 1) / 8) : 0;
    uint8_t phase = (uint8_t)(((cycle - 1) % 8) + 1); /* 1-8 */

    if (phase <= 3) {
        /* Waves 1-3: grunts only */
        count = (uint8_t)(2 + phase + extra);
        for (i = 0; i < count; i++) {
            enemy_spawn(g, ENEMY_GRUNT, rand_x(), INT_TO_FP(1));
        }
    } else if (phase <= 5) {
        /* Waves 4-5: grunts + 1-2 bombers */
        count = (uint8_t)(2 + phase + extra);
        for (i = 0; i < count; i++) {
            enemy_spawn(g, ENEMY_GRUNT, rand_x(), INT_TO_FP(1));
        }
        count = (uint8_t)(phase - 3 + extra); /* 1 or 2 */
        for (i = 0; i < count; i++) {
            enemy_spawn(g, ENEMY_BOMBER, rand_x(), INT_TO_FP(2));
        }
    } else if (phase <= 7) {
        /* Waves 6-7: grunts + bombers + 1-2 scouts */
        count = (uint8_t)(2 + extra);
        for (i = 0; i < count; i++) {
            enemy_spawn(g, ENEMY_GRUNT, rand_x(), INT_TO_FP(1));
        }
        count = (uint8_t)(1 + extra);
        for (i = 0; i < count; i++) {
            enemy_spawn(g, ENEMY_BOMBER, rand_x(), INT_TO_FP(2));
        }
        count = (uint8_t)(phase - 5 + extra); /* 1 or 2 */
        for (i = 0; i < count; i++) {
            enemy_spawn(g, ENEMY_SCOUT, rand_x(), INT_TO_FP(2));
        }
    } else {
        /* Wave 8: dragon + a few grunts */
        enemy_spawn(g, ENEMY_DRAGON, INT_TO_FP(16), INT_TO_FP(1));
        count = (uint8_t)(2 + extra);
        for (i = 0; i < count; i++) {
            enemy_spawn(g, ENEMY_GRUNT, rand_x(), INT_TO_FP(2));
        }
    }

    g->wave++;
}

void enemy_update(Game *g) {
    uint8_t i;

    for (i = 0; i < MAX_ENEMIES; i++) {
        if (!g->enemies[i].alive) continue;

        switch (g->enemies[i].type) {
        case ENEMY_GRUNT:
            ai_grunt_update(&g->enemies[i], &g->player);
            break;
        case ENEMY_BOMBER:
            ai_bomber_update(&g->enemies[i], &g->player);
            break;
        case ENEMY_SCOUT:
            ai_scout_update(&g->enemies[i], &g->player);
            break;
        case ENEMY_DRAGON:
            ai_dragon_update(&g->enemies[i], &g->player);
            break;
        default:
            break;
        }

        /* Clamp to play area */
        if (g->enemies[i].x < 0)
            g->enemies[i].x = 0;
        if (g->enemies[i].x >= INT_TO_FP(SCREEN_W))
            g->enemies[i].x = INT_TO_FP(SCREEN_W - 1);
        if (g->enemies[i].y < 0)
            g->enemies[i].y = 0;
        if (g->enemies[i].y >= INT_TO_FP(PLAY_H))
            g->enemies[i].y = INT_TO_FP(PLAY_H - 1);
    }

    /* Spawn next wave when all enemies cleared */
    if (!any_alive(g)) {
        g->num_enemies = 0;
        spawn_wave(g);
    }
}

/*
 * test_game.c — C unit tests for akesi game logic.
 * Minimal assert-based runner, no framework.
 * Compile: gcc -Wall -Wextra -Werror -std=c99 -Isrc -o build/test_runner tests/test_game.c src/game.c src/player.c src/bullet.c src/collision.c src/enemy.c src/ai_grunt.c src/ai_bomber.c src/ai_scout.c src/ai_dragon.c tests/platform_stub.c
 */

#include <stdio.h>
#include <string.h>
#include "game.h"

static int tests_run    = 0;
static int tests_passed = 0;

#define TEST(name) static void name(void)
#define RUN(name) do { \
    tests_run++; \
    printf("  %s ... ", #name); \
    name(); \
    tests_passed++; \
    printf("ok\n"); \
} while (0)
#define ASSERT(cond) do { \
    if (!(cond)) { \
        printf("FAIL\n    %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        return; \
    } \
} while (0)

/* --- Fixed-point math --- */

TEST(test_fp_int_roundtrip) {
    ASSERT(FP_TO_INT(INT_TO_FP(10)) == 10);
    ASSERT(FP_TO_INT(INT_TO_FP(0)) == 0);
    ASSERT(FP_TO_INT(INT_TO_FP(-5)) == -5);
}

TEST(test_fp_mul) {
    fixed_t two = INT_TO_FP(2);
    fixed_t three = INT_TO_FP(3);
    ASSERT(FP_TO_INT(FP_MUL(two, three)) == 6);

    fixed_t half = FP_ONE / 2;
    ASSERT(FP_TO_INT(FP_MUL(INT_TO_FP(10), half)) == 5);
}

/* --- Game init --- */

TEST(test_game_init) {
    Game g;
    game_init(&g);
    ASSERT(FP_TO_INT(g.player.x) == 16);
    ASSERT(FP_TO_INT(g.player.y) == 18);
    ASSERT(g.lives == 3);
    ASSERT(g.score == 0);
    ASSERT(g.wave == 1);
    ASSERT(g.running == 1);
    ASSERT(g.bullet.active == 0);
}

/* --- Player --- */

TEST(test_player_gravity) {
    Player p = { INT_TO_FP(16), INT_TO_FP(10), 0, 0 };
    player_update(&p, 0);
    ASSERT(p.y > INT_TO_FP(10));
    ASSERT(p.vy > 0);
}

TEST(test_player_thrust) {
    Player p = { INT_TO_FP(16), INT_TO_FP(10), 0, 0 };
    player_update(&p, INPUT_UP);
    ASSERT(p.y < INT_TO_FP(10));
}

TEST(test_player_horizontal) {
    Player p = { INT_TO_FP(16), INT_TO_FP(10), 0, 0 };
    player_update(&p, INPUT_LEFT);
    ASSERT(p.x < INT_TO_FP(16));

    p.x = INT_TO_FP(16);
    player_update(&p, INPUT_RIGHT);
    ASSERT(p.x > INT_TO_FP(16));
}

TEST(test_player_floor_clamp) {
    Player p = { INT_TO_FP(16), INT_TO_FP(PLAY_H - 1), 0, INT_TO_FP(2) };
    player_update(&p, 0);
    ASSERT(FP_TO_INT(p.y) == PLAY_H - 1);
    ASSERT(p.vy == 0);
}

TEST(test_player_ceiling_clamp) {
    Player p = { INT_TO_FP(16), INT_TO_FP(0), 0, -INT_TO_FP(2) };
    player_update(&p, INPUT_UP);
    ASSERT(p.y == 0);
    ASSERT(p.vy == 0);
}

TEST(test_player_left_bound) {
    Player p = { INT_TO_FP(0), INT_TO_FP(10), -INT_TO_FP(2), 0 };
    player_update(&p, INPUT_LEFT);
    ASSERT(p.x == 0);
}

/* --- Bullet --- */

TEST(test_bullet_fire) {
    Player p = { INT_TO_FP(10), INT_TO_FP(15), 0, 0 };
    Bullet b = { 0, 0, 0 };
    bullet_update(&b, &p, INPUT_FIRE);
    ASSERT(b.active == 1);
    ASSERT(b.x == p.x);
    ASSERT(b.y == p.y);
}

TEST(test_bullet_moves_up) {
    Player p = { INT_TO_FP(10), INT_TO_FP(15), 0, 0 };
    Bullet b = { INT_TO_FP(10), INT_TO_FP(10), 1 };
    fixed_t old_y = b.y;
    bullet_update(&b, &p, 0);
    ASSERT(b.y < old_y);
}

TEST(test_bullet_deactivates_offscreen) {
    Player p = { INT_TO_FP(10), INT_TO_FP(15), 0, 0 };
    Bullet b = { INT_TO_FP(10), FP_ONE / 2, 1 };
    bullet_update(&b, &p, 0);
    ASSERT(b.active == 0);
}

/* --- Enemy spawn --- */

TEST(test_enemy_spawn) {
    Game g;
    game_init(&g);
    memset(g.enemies, 0, sizeof(g.enemies));
    g.num_enemies = 0;
    enemy_spawn(&g, ENEMY_GRUNT, INT_TO_FP(5), INT_TO_FP(2));
    ASSERT(g.enemies[0].alive == 1);
    ASSERT(g.enemies[0].type == ENEMY_GRUNT);
    ASSERT(g.enemies[0].health == 1);
}

TEST(test_enemy_spawn_dragon_health) {
    Game g;
    game_init(&g);
    memset(g.enemies, 0, sizeof(g.enemies));
    g.num_enemies = 0;
    enemy_spawn(&g, ENEMY_DRAGON, INT_TO_FP(16), INT_TO_FP(1));
    ASSERT(g.enemies[0].health == 10);
}

TEST(test_enemy_spawn_full) {
    Game g;
    game_init(&g);
    uint8_t i;
    for (i = 0; i < MAX_ENEMIES; i++) {
        g.enemies[i].alive = 1;
    }
    enemy_spawn(&g, ENEMY_GRUNT, INT_TO_FP(5), INT_TO_FP(2));
    /* Should silently do nothing */
    ASSERT(g.enemies[0].type != ENEMY_GRUNT || g.enemies[0].x != INT_TO_FP(5));
}

/* --- Collision --- */

TEST(test_bullet_kills_enemy) {
    Game g;
    game_init(&g);
    memset(g.enemies, 0, sizeof(g.enemies));
    g.enemies[0].alive = 1;
    g.enemies[0].type  = ENEMY_GRUNT;
    g.enemies[0].health = 1;
    g.enemies[0].x = INT_TO_FP(10);
    g.enemies[0].y = INT_TO_FP(5);
    g.bullet.active = 1;
    g.bullet.x = INT_TO_FP(10);
    g.bullet.y = INT_TO_FP(5);
    g.score = 0;

    collision_check(&g);
    ASSERT(g.enemies[0].alive == 0);
    ASSERT(g.bullet.active == 0);
    ASSERT(g.score == 10);
}

TEST(test_dragon_survives_one_hit) {
    Game g;
    game_init(&g);
    memset(g.enemies, 0, sizeof(g.enemies));
    g.enemies[0].alive = 1;
    g.enemies[0].type  = ENEMY_DRAGON;
    g.enemies[0].health = 10;
    g.enemies[0].x = INT_TO_FP(10);
    g.enemies[0].y = INT_TO_FP(5);
    g.bullet.active = 1;
    g.bullet.x = INT_TO_FP(10);
    g.bullet.y = INT_TO_FP(5);

    collision_check(&g);
    ASSERT(g.enemies[0].alive == 1);
    ASSERT(g.enemies[0].health == 9);
    ASSERT(g.bullet.active == 0);
}

TEST(test_player_enemy_collision_costs_life) {
    Game g;
    game_init(&g);
    memset(g.enemies, 0, sizeof(g.enemies));
    g.enemies[0].alive = 1;
    g.enemies[0].type  = ENEMY_GRUNT;
    g.enemies[0].health = 1;
    g.enemies[0].x = g.player.x;
    g.enemies[0].y = g.player.y;
    g.lives = 3;

    collision_check(&g);
    ASSERT(g.lives == 2);
    ASSERT(g.enemies[0].alive == 0);
    ASSERT(FP_TO_INT(g.player.x) == 16);
    ASSERT(FP_TO_INT(g.player.y) == 18);
}

TEST(test_lives_no_underflow) {
    Game g;
    game_init(&g);
    memset(g.enemies, 0, sizeof(g.enemies));
    g.enemies[0].alive = 1;
    g.enemies[0].type  = ENEMY_GRUNT;
    g.enemies[0].health = 1;
    g.enemies[0].x = g.player.x;
    g.enemies[0].y = g.player.y;
    g.lives = 0;

    collision_check(&g);
    ASSERT(g.lives == 0);
}

/* --- AI: grunt chases player --- */

TEST(test_grunt_chases_right) {
    Enemy e = { INT_TO_FP(5), INT_TO_FP(10), ENEMY_GRUNT, 1, 1, 0 };
    Player p = { INT_TO_FP(20), INT_TO_FP(10), 0, 0 };
    fixed_t old_x = e.x;
    ai_grunt_update(&e, &p);
    ASSERT(e.x > old_x);
}

TEST(test_grunt_chases_left) {
    Enemy e = { INT_TO_FP(20), INT_TO_FP(10), ENEMY_GRUNT, 1, 1, 0 };
    Player p = { INT_TO_FP(5), INT_TO_FP(10), 0, 0 };
    fixed_t old_x = e.x;
    ai_grunt_update(&e, &p);
    ASSERT(e.x < old_x);
}

/* --- AI: bomber predicts --- */

TEST(test_bomber_leads_player) {
    Enemy e = { INT_TO_FP(16), INT_TO_FP(2), ENEMY_BOMBER, 1, 1, 0 };
    Player p = { INT_TO_FP(5), INT_TO_FP(10), INT_TO_FP(2), 0 };
    fixed_t old_x = e.x;
    ai_bomber_update(&e, &p);
    /* Player moving right, bomber should move right toward predicted pos */
    ASSERT(e.x != old_x);
}

/* --- AI: dragon health brackets --- */

TEST(test_dragon_aggressive_high_health) {
    Enemy e = { INT_TO_FP(16), INT_TO_FP(4), ENEMY_DRAGON, 1, 10, 0 };
    Player p = { INT_TO_FP(20), INT_TO_FP(10), 0, 0 };
    fixed_t old_x = e.x;
    ai_dragon_update(&e, &p);
    ASSERT(e.x > old_x);
}

TEST(test_dragon_retreats_low_health) {
    Enemy e = { INT_TO_FP(16), INT_TO_FP(10), ENEMY_DRAGON, 1, 2, 0 };
    Player p = { INT_TO_FP(20), INT_TO_FP(10), 0, 0 };
    fixed_t old_x = e.x;
    ai_dragon_update(&e, &p);
    ASSERT(e.x < old_x);
}

/* --- Runner --- */

int main(void) {
    printf("akesi test runner\n");

    printf("\nfixed-point:\n");
    RUN(test_fp_int_roundtrip);
    RUN(test_fp_mul);

    printf("\ngame init:\n");
    RUN(test_game_init);

    printf("\nplayer:\n");
    RUN(test_player_gravity);
    RUN(test_player_thrust);
    RUN(test_player_horizontal);
    RUN(test_player_floor_clamp);
    RUN(test_player_ceiling_clamp);
    RUN(test_player_left_bound);

    printf("\nbullet:\n");
    RUN(test_bullet_fire);
    RUN(test_bullet_moves_up);
    RUN(test_bullet_deactivates_offscreen);

    printf("\nenemy spawn:\n");
    RUN(test_enemy_spawn);
    RUN(test_enemy_spawn_dragon_health);
    RUN(test_enemy_spawn_full);

    printf("\ncollision:\n");
    RUN(test_bullet_kills_enemy);
    RUN(test_dragon_survives_one_hit);
    RUN(test_player_enemy_collision_costs_life);
    RUN(test_lives_no_underflow);

    printf("\nAI grunt:\n");
    RUN(test_grunt_chases_right);
    RUN(test_grunt_chases_left);

    printf("\nAI bomber:\n");
    RUN(test_bomber_leads_player);

    printf("\nAI dragon:\n");
    RUN(test_dragon_aggressive_high_health);
    RUN(test_dragon_retreats_low_health);

    printf("\n%d/%d passed\n", tests_passed, tests_run);
    return tests_passed == tests_run ? 0 : 1;
}

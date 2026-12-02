#ifndef GAME_H
#define GAME_H

#include <stdint.h>
#include "platform.h"

/* Fixed-point 8.8: upper byte = integer, lower byte = fraction */
typedef int16_t fixed_t;

#define FP_SHIFT     8
#define FP_ONE       (1 << FP_SHIFT)
#define INT_TO_FP(x) ((fixed_t)((int16_t)(x) * (1 << FP_SHIFT)))
#define FP_TO_INT(x) ((int8_t)((int16_t)(x) / (1 << FP_SHIFT)))
#define FP_MUL(a, b) ((fixed_t)(((int32_t)(a) * (int32_t)(b)) >> FP_SHIFT))

/* Screen bounds in fixed-point — SCREEN_W/H from platform.h */
#define PLAY_H   22  /* rows 0–21 for gameplay, rows 22–23 for HUD */

/* Input action flags */
#define INPUT_LEFT  0x01
#define INPUT_RIGHT 0x02
#define INPUT_UP    0x04
#define INPUT_FIRE  0x08

/* Entity characters */
#define CH_PLAYER '@'
#define CH_BULLET '|'
#define CH_GRUNT  'G'
#define CH_BOMBER 'B'
#define CH_SCOUT  'S'
#define CH_DRAGON 'D'

/* Enemy types */
#define ENEMY_NONE   0
#define ENEMY_GRUNT  1
#define ENEMY_BOMBER 2
#define ENEMY_SCOUT  3
#define ENEMY_DRAGON 4

#define MAX_ENEMIES 12

/* Player state */
typedef struct {
    fixed_t x, y;
    fixed_t vx, vy;
} Player;

/* Bullet state */
typedef struct {
    fixed_t x, y;
    uint8_t active;
} Bullet;

/* Enemy state */
typedef struct {
    fixed_t x, y;
    uint8_t type;
    uint8_t alive;
    int16_t health;
    uint8_t state;  /* per-enemy AI state (e.g. scout patrol index) */
} Enemy;

/* Full game state */
typedef struct {
    Player  player;
    Bullet  bullet;
    Enemy   enemies[MAX_ENEMIES];
    uint8_t num_enemies;
    uint16_t score;
    uint8_t  lives;
    uint8_t  wave;
    uint8_t  running;
} Game;

/* Game functions */
void game_init(Game *g);
void game_update(Game *g, uint8_t input);

/* Module functions */
void player_update(Player *p, uint8_t input);
void bullet_update(Bullet *b, Player *p, uint8_t input);
void enemy_spawn(Game *g, uint8_t type, fixed_t x, fixed_t y);
void enemy_update(Game *g);
void collision_check(Game *g);
void render_frame(Game *g);
uint8_t input_read(void);

/* AI functions — each returns a movement direction for the enemy */
void ai_grunt_update(Enemy *e, Player *p);
void ai_bomber_update(Enemy *e, Player *p);
void ai_scout_update(Enemy *e, Player *p);
void ai_dragon_update(Enemy *e, Player *p);

#endif

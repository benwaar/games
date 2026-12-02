#ifndef GAME_H
#define GAME_H

#include <stdint.h>
#include "platform.h"

typedef int16_t fixed_t;

#define FP_SHIFT     8
#define FP_ONE       (1 << FP_SHIFT)
#define INT_TO_FP(x) ((fixed_t)((int16_t)(x) * (1 << FP_SHIFT)))
#define FP_TO_INT(x) ((int8_t)((int16_t)(x) / (1 << FP_SHIFT)))

#define PLAY_H   22

#define INPUT_LEFT  0x01
#define INPUT_RIGHT 0x02
#define INPUT_UP    0x04
#define INPUT_FIRE  0x08

#define CH_PLAYER '@'

typedef struct {
    fixed_t x, y;
    fixed_t vx, vy;
} Player;

typedef struct {
    Player   player;
    uint16_t score;
    uint8_t  lives;
    uint8_t  running;
} Game;

void game_init(Game *g);
void game_update(Game *g, uint8_t input);
void player_update(Player *p, uint8_t input);
void render_frame(Game *g);
uint8_t input_read(void);

#endif

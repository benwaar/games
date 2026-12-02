#include "game.h"
#include <string.h>

void game_init(Game *g) {
    memset(g, 0, sizeof(Game));
    g->player.x = INT_TO_FP(16);
    g->player.y = INT_TO_FP(18);
    g->lives    = 3;
    g->running  = 1;
}

void game_update(Game *g, uint8_t input) {
    player_update(&g->player, input);
}

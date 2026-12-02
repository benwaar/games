#include "game.h"

void ai_grunt_update(Enemy *e, Player *p)
{
    fixed_t dx = p->x - e->x;
    fixed_t dy = p->y - e->y;

    if (dx > INT_TO_FP(2))
        e->x += FP_ONE / 2;
    else if (dx < -INT_TO_FP(2))
        e->x -= FP_ONE / 2;

    if (dy > INT_TO_FP(2))
        e->y += FP_ONE / 4;
    else if (dy < -INT_TO_FP(2))
        e->y -= FP_ONE / 4;
}

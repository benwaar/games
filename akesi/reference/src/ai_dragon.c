#include "game.h"

/* Health thresholds — replaced by trained values after train/boost.py */
#define DRAGON_AGGRESSIVE_HP 7
#define DRAGON_DEFENSIVE_HP  4

void ai_dragon_update(Enemy *e, Player *p)
{
    fixed_t dx = p->x - e->x;
    fixed_t dy = p->y - e->y;

    if (e->health > DRAGON_AGGRESSIVE_HP) {
        /* AGGRESSIVE: chase player at full speed */
        if (dx > 0)       e->x += FP_ONE;
        else if (dx < 0)  e->x -= FP_ONE;
        if (dy > 0)       e->y += FP_ONE;
        else if (dy < 0)  e->y -= FP_ONE;

    } else if (e->health >= DRAGON_DEFENSIVE_HP) {
        /* DEFENSIVE: match player x, hold y = row 4 */
        if (dx > FP_ONE)       e->x += FP_ONE / 2;
        else if (dx < -FP_ONE) e->x -= FP_ONE / 2;

        fixed_t dy_t = INT_TO_FP(4) - e->y;
        if (dy_t > FP_ONE)       e->y += FP_ONE / 2;
        else if (dy_t < -FP_ONE) e->y -= FP_ONE / 2;

    } else {
        /* RETREAT: flee from player at full speed */
        if (dx > 0)       e->x -= FP_ONE;
        else if (dx < 0)  e->x += FP_ONE;
        if (dy > 0)       e->y -= FP_ONE;
        else if (dy < 0)  e->y += FP_ONE;
    }
}

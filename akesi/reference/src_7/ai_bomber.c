#include "game.h"

/* Weights in 8.8 fixed-point — replaced by trained values after train/regression.py */
#define BOMBER_W0   256   /* 1.0 in 8.8 */
#define BOMBER_W1   1280  /* 5.0 in 8.8 */
#define BOMBER_BIAS 0

void ai_bomber_update(Enemy *e, Player *p)
{
    fixed_t predicted_x = FP_MUL((fixed_t)BOMBER_W0, p->x)
                        + FP_MUL((fixed_t)BOMBER_W1, p->vx)
                        + BOMBER_BIAS;

    if (predicted_x > e->x)
        e->x += FP_ONE / 2;
    else if (predicted_x < e->x)
        e->x -= FP_ONE / 2;

    e->y += FP_ONE / 4;
}

#include "game.h"

/* Patrol centroids in 8.8 fixed-point — replaced by trained values after train/kmeans.py */
static const fixed_t CENTROIDS[4][2] = {
    { INT_TO_FP(6),  INT_TO_FP(4)  },
    { INT_TO_FP(25), INT_TO_FP(4)  },
    { INT_TO_FP(6),  INT_TO_FP(14) },
    { INT_TO_FP(25), INT_TO_FP(14) }
};

void ai_scout_update(Enemy *e, Player *p)
{
    uint8_t target_idx = e->state;

    fixed_t dx_p = p->x - e->x;
    fixed_t dy_p = p->y - e->y;
    fixed_t abs_dp = (dx_p < 0 ? -dx_p : dx_p) + (dy_p < 0 ? -dy_p : dy_p);

    if (abs_dp < INT_TO_FP(5)) {
        /* Dive: move toward player at full speed */
        if (dx_p > 0)       e->x += FP_ONE;
        else if (dx_p < 0)  e->x -= FP_ONE;
        if (dy_p > 0)       e->y += FP_ONE;
        else if (dy_p < 0)  e->y -= FP_ONE;
    } else {
        /* Patrol toward current centroid */
        fixed_t dx_c = CENTROIDS[target_idx][0] - e->x;
        fixed_t dy_c = CENTROIDS[target_idx][1] - e->y;

        if (dx_c > FP_ONE)       e->x += FP_ONE / 2;
        else if (dx_c < -FP_ONE) e->x -= FP_ONE / 2;
        if (dy_c > FP_ONE)       e->y += FP_ONE / 2;
        else if (dy_c < -FP_ONE) e->y -= FP_ONE / 2;

        /* Advance to next centroid when close enough */
        fixed_t abs_dc = (dx_c < 0 ? -dx_c : dx_c) + (dy_c < 0 ? -dy_c : dy_c);
        if (abs_dc < INT_TO_FP(2)) {
            target_idx = (uint8_t)((target_idx + 1u) % 4u);
            e->state = target_idx;
        }
    }
}

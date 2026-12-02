#include "game.h"
#include "platform.h"

int main(void) {
    Game g;
    uint8_t inp;

    platform_init();
    game_init(&g);

    while (g.running) {
        inp = input_read();
        game_update(&g, inp);
        render_frame(&g);
        platform_wait();
    }

    platform_shutdown();
    return 0;
}

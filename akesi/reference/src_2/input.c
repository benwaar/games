#include "game.h"
#include "platform.h"

uint8_t input_read(void) {
    return platform_input();
}

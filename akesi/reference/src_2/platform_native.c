/*
 * platform_native.c — terminal (gcc, local testing)
 * Raw/non-blocking termios input, ANSI redraw, 20fps via usleep.
 */

#include "platform.h"
#include "game.h"
#include <stdio.h>
#include <string.h>
#include <termios.h>
#include <unistd.h>
#include <fcntl.h>

static char screen[SCREEN_H][SCREEN_W + 1];
static struct termios orig_termios;

void platform_init(void) {
    struct termios raw;

    /* Save original terminal settings */
    tcgetattr(STDIN_FILENO, &orig_termios);

    raw = orig_termios;
    /* Raw mode: no echo, no canonical, no signals */
    raw.c_lflag &= (tcflag_t)~(ECHO | ICANON | ISIG);
    raw.c_iflag &= (tcflag_t)~(IXON | ICRNL);
    raw.c_cc[VMIN]  = 0;  /* non-blocking: return immediately */
    raw.c_cc[VTIME] = 0;
    tcsetattr(STDIN_FILENO, TCSANOW, &raw);

    /* Non-blocking stdin */
    int flags = fcntl(STDIN_FILENO, F_GETFL, 0);
    fcntl(STDIN_FILENO, F_SETFL, flags | O_NONBLOCK);

    /* Init screen buffer */
    memset(screen, ' ', sizeof(screen));
    for (uint8_t r = 0; r < SCREEN_H; r++) {
        screen[r][SCREEN_W] = '\0';
    }

    /* Hide cursor, clear screen */
    printf("\033[?25l\033[2J");
    fflush(stdout);
}

void platform_putc(uint8_t x, uint8_t y, char ch) {
    if (x < SCREEN_W && y < SCREEN_H) {
        screen[y][x] = ch;
    }
}

void platform_clear(void) {
    for (uint8_t r = 0; r < SCREEN_H; r++) {
        memset(screen[r], ' ', SCREEN_W);
    }
}

uint8_t platform_input(void) {
    uint8_t mask = 0;
    char buf[4];
    int n;

    n = (int)read(STDIN_FILENO, buf, sizeof(buf));
    if (n <= 0) {
        return 0;
    }

    /* Arrow key escape sequences: ESC [ A/B/C/D */
    if (n == 3 && buf[0] == '\033' && buf[1] == '[') {
        switch (buf[2]) {
            case 'A': mask |= INPUT_UP;    break;  /* up arrow */
            case 'C': mask |= INPUT_RIGHT; break;  /* right arrow */
            case 'D': mask |= INPUT_LEFT;  break;  /* left arrow */
            default: break;
        }
        return mask;
    }

    /* WASD + space (single byte) */
    for (int i = 0; i < n; i++) {
        switch (buf[i]) {
            case 'w': case 'W': mask |= INPUT_UP;    break;
            case 'a': case 'A': mask |= INPUT_LEFT;  break;
            case 'd': case 'D': mask |= INPUT_RIGHT; break;
            case ' ':           mask |= INPUT_FIRE;  break;
            default: break;
        }
    }

    return mask;
}

void platform_wait(void) {
    /* Move cursor to home, redraw buffer in-place */
    printf("\033[H");
    for (uint8_t r = 0; r < SCREEN_H; r++) {
        printf("%s\n", screen[r]);
    }
    fflush(stdout);

    /* ~20fps: 50ms per frame */
    usleep(50000);
}

void platform_shutdown(void) {
    /* Restore terminal, show cursor */
    tcsetattr(STDIN_FILENO, TCSANOW, &orig_termios);
    printf("\033[?25h\033[2J\033[H");
    fflush(stdout);
}

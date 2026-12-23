typedef unsigned int u32;
typedef unsigned short u16;
#define MI ((volatile u32 *)0xa4300000)
#define VI ((volatile u32 *)0xa4400000)
#define SI ((volatile u32 *)0xa4800000)
#define PACKET ((volatile u32 *)0x8000f800)
#define FB ((volatile u16 *)0x80006000)
#define W 160
#define H 120
#define RGB(r, g, b) ((r) << 11 | (g) << 6 | (b) << 1 | 1)

// The host provides only raw controller state. Read it through two 64-byte
// transfers, polling the SI busy bit and acknowledging both interrupts.
static u32 controls(void) {
    for (int i = 0; i < 4; i++)
        PACKET[2 * i] = 0xff010401;
    PACKET[8] = 0xfe000000;
    PACKET[15] = 1;
    SI[0] = 0xf800;
    SI[4] = 0x1fc007c0;
    while (SI[6] & 1) {
    }
    SI[6] = 0;
    SI[0] = 0xf840;
    SI[1] = 0x1fc007c0;
    while (SI[6] & 1) {
    }
    SI[6] = 0;
    return PACKET[17];
}
#include "game.h"

void race(void) {
    VI[0] = 0x302;
    VI[1] = 0x6000;
    VI[2] = W;
    VI[3] = 256;
    VI[9] = (128 << 16) | (128 + W);
    VI[10] = (16 << 16) | (16 + 2 * H);
    VI[12] = VI[13] = 1024;
    VI[7] = 1791;
    VI[6] = 259;
    for (;;) {
        play(controls());
        // Wait for scanout via MI, then acknowledge via VI_CURRENT.
        while (!(MI[2] & 8)) {
        }
        VI[4] = 0;
    }
}

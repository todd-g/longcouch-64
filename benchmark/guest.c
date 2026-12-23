// Reuse the complete four-seat race, including its software framebuffer.
// Replace the controller hardware and display wait with a fixed input trace
// and an end-of-work marker. The same executable runs on all three cores.
#define race interactive_race
#include "../sunset/four.c"
#undef race

void race(void) {
    for (u32 t = 0;; t++) {
        u32 pads[4];
        for (u32 i = 0; i < 4; i++) {
            int steer = ((t / 12 + i) & 1) ? -64 : 64;
            if (i == 1 && *(volatile u32 *)0xa0020000)
                steer = -steer; // wrong remote turn, injected by the rollback trial
            pads[i] = ((t + i * 7) % 30 < 15 ? 0x80000000 : 0) | ((steer & 255) << 8);
        }
        play(pads);
        VI[4] = t + 1;
    }
}

// Three Frames Late. The entire simulation and every pixel run in MIPS guest code.
// Fixed-point coordinates keep the driving and collision rules reproducible.
enum { READY, DRIVE, CRASH, FINISH };
enum { LENGTH = 36, GATE = 256, LIMIT = LENGTH * GATE };
typedef struct {
    int mode, ticks, distance, x, lives, gems, hit, shine, prev, speed, frame;
} State;
#define S (*(State *)0x8000f900)
#define NIGHT RGB(3, 2, 9)
#define WHITE RGB(31, 31, 29)
#define GOLD RGB(31, 26, 6)
#define PINK RGB(31, 6, 16)
#define MINT RGB(8, 31, 27)
#define BLUE RGB(6, 10, 28)

static int clamp(int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; }
static int mag(int v) { return v < 0 ? -v : v; }
static void span(int y, int a, int b, u16 c) {
    if ((u32)y >= H)
        return;
    if (a < 0)
        a = 0;
    if (b > W)
        b = W;
    if (a >= b)
        return;
    volatile u16 *p = FB + y * W;
    if (a & 1)
        p[a++] = c;
    u32 pair = ((u32)c << 16) | c;
    for (; a + 1 < b; a += 2)
        *(volatile u32 *)(p + a) = pair;
    if (a < b)
        p[a] = c;
}
static void rect(int x, int y, int w, int h, u16 c) {
    for (int i = 0; i < h; i++)
        span(y + i, x, x + w, c);
}
static const u16 glyphs[] = {
    0x7b6f, 0x2c97, 0x73e7, 0x73cf, 0x5bc9, 0x79cf, 0x79ef, 0x7249, 0x7bef, 0x7bcf, 0x2bed, 0x6bae,
    0x3923, 0x6b6e, 0x79a7, 0x79a4, 0x396b, 0x5bed, 0x7497, 0x126a, 0x5bad, 0x4927, 0x5fed, 0x5f6d,
    0x2b6a, 0x6ba4, 0x2b7b, 0x6bad, 0x388e, 0x7492, 0x5b6f, 0x5b6a, 0x5bfd, 0x5aad, 0x5a92, 0x72a7,
};
static void letter(int x, int y, int id, int size, u16 c) {
    u32 bits = glyphs[id];
    for (int j = 0; j < 5; j++)
        for (int i = 0; i < 3; i++, bits <<= 1)
            if (bits & 0x4000)
                rect(x + i * size, y + j * size, size, size, c);
}
static void word(int y, const char *s, int len, int size, u16 c) {
    int x = (W - (4 * len - 1) * size) / 2;
    for (int i = 0; i < len; i++, x += 4 * size)
        if (s[i] != ' ')
            letter(x, y, s[i] - 'A' + 10, size, c);
}
static void num(int x, int y, int n, u16 c) {
    letter(x, y, n / 10, 1, c);
    letter(x + 4, y, n % 10, 1, c);
}

// Horizontal bands, a cut-out sun, and two layers of ridgelines.
static void sky(void) {
    static const u16 colors[] = {RGB(4, 3, 12),   RGB(6, 4, 15),   RGB(9, 4, 17),   RGB(12, 4, 19),
                                 RGB(15, 4, 20),  RGB(18, 5, 20),  RGB(21, 5, 20),  RGB(24, 6, 19),
                                 RGB(27, 7, 18),  RGB(30, 8, 16),  RGB(31, 10, 14), RGB(31, 13, 12),
                                 RGB(31, 16, 11), RGB(31, 19, 10), RGB(31, 21, 12), RGB(31, 23, 13)};
    static const int half[] = {4, 7, 9, 10, 12, 13, 14, 14, 15, 16, 16, 17, 17, 17, 18, 18, 18, 18, 18};
    for (int y = 0; y < 48; y++) {
        span(y, 0, W, colors[y / 3]);
        if (y >= 11 && (y < 26 || ((y - 26) % 5) < 3)) {
            int r = half[18 - mag(y - 29)];
            span(y, 80 - r, 80 + r, RGB(31, 31 - (y - 11) / 2, 16 - (y - 11) / 3));
        }
    }
    for (int i = 0; i < 24; i++) {
        int x = (i * 101) % 160, y = (i * i * 17) % 21;
        if (y < 10 || mag(x - 80) > 20)
            FB[y * W + x] = i % 3 ? RGB(28, 17, 26) : WHITE;
    }
    for (int x = 0; x < W; x++) {
        int t = mag(x - 80);
        int y = 45 - t / 6 + mag((x + 8) % 24 - 12) / 2 + mag(x % 9 - 4) / 2;
        for (int j = y; j < 48; j++)
            FB[j * W + x] = j == y ? RGB(28, 9, 19) : RGB(13, 5, 19);
        y = 47 - t / 5 + mag((x + 1) % 35 - 17) / 2;
        for (int j = y; j < 48; j++)
            FB[j * W + x] = j == y ? RGB(16, 6, 20) : NIGHT;
    }
}
static int halfwidth(int depth) { return 9 + depth * 7 / 5; }
static int center(int depth) {
    int curve = mag(((S.distance >> 3) & 127) - 64) - 32;
    int k = clamp(50 - depth, 0, 50);
    return 80 + (k * k * curve >> 12);
}

static void road(void) {
    for (int d = 0; d < 72; d++) {
        int y = 48 + d, mid = center(d), w = halfwidth(d);
        int band = (4096 / (d + 6) + (S.distance >> 1)) & 63;
        u16 side = band < 5 ? RGB(22, 7, 21) : RGB(7, 4, 14);
        u16 tar = band < 32 ? RGB(6, 5, 12) : RGB(7, 6, 14);
        int edge = 1 + (d >> 3);
        span(y, 0, mid - w, side);
        span(y, mid + w, W, side);
        span(y, mid - w, mid + w, tar);
        u16 c = band < 32 ? PINK : WHITE;
        span(y, mid - w, mid - w + edge, c);
        span(y, mid + w - edge, mid + w, c);
        if (band < 28) {
            span(y, mid - w / 3, mid - w / 3 + 1 + (d >> 5), RGB(24, 17, 27));
            span(y, mid + w / 3, mid + w / 3 + 1 + (d >> 5), RGB(24, 17, 27));
        }
        if (d < 38) {
            int drift = (d * 2 + 6);
            span(y, mid - w - drift, mid - w - drift + 2, RGB(17, 5, 20));
            span(y, mid + w + drift, mid + w + drift + 2, RGB(17, 5, 20));
        }
    }
    for (int i = 0; i < 4; i++) {
        int d = 3 + ((i * 32 + (S.distance >> 1)) & 127);
        d = (d * d >> 8);
        int mid = center(d), w = halfwidth(d) + 4;
        for (int j = -1; j <= 1; j += 2) {
            int x = mid + j * w, h = 4 + (d >> 1);
            rect(x, 48 + d - h, 1 + d / 16, h, NIGHT);
            rect(x - 1, 48 + d - h, 3 + d / 16, 1 + d / 12, MINT);
        }
    }
}

static void car(int x, int y, int w, int player) {
    u16 paint = player ? MINT : RGB(31, 7, 8);
    u16 low = player ? RGB(2, 12, 17) : RGB(18, 2, 9);
    int h = player ? 15 : w + 1, f = w / 2;
    rect(x - w - 1, y - 1, w * 2 + 2, 2, NIGHT);
    if (!player && w < 7) {
        rect(x - w, y - 3, w * 2, 3, paint);
        rect(x - f, y - 5, 2 * f, 2, NIGHT);
        rect(x - w, y - 2, 2, 1, GOLD);
        rect(x + w - 2, y - 2, 2, 1, GOLD);
        return;
    }
    rect(x - w + 1, y - 4, w * 2 - 2, 5, NIGHT);
    rect(x - f - 1, y - h, 2 * f + 2, h / 2 + 1, paint);
    rect(x - f, y - h + 1, 2 * f, h / 2, NIGHT);
    rect(x - f + 1, y - h + 1, f, 1, BLUE);
    rect(x - w, y - h / 2 - 2, w * 2, h / 2, low);
    rect(x - w, y - h / 2 - 2, w * 2, 2, paint);
    rect(x - w + 1, y - h / 2, w * 2 - 2, 2, NIGHT);
    rect(x - w + 1, y - h / 2, f, 2, PINK);
    rect(x + w - f - 1, y - h / 2, f, 2, PINK);
    if (player) {
        rect(x - w + 2, y - 3, w * 2 - 4, 1, MINT);
        rect(x - 3, y - 5, 6, 2, WHITE);
        rect(x - w - 1, y - h / 2 - 4, w * 2 + 2, 1, WHITE);
        if (S.speed > 4)
            for (int i = -1; i <= 1; i += 2) {
                rect(x + i * 8 - 2, y - 1, 4, 4 + S.frame % 3, BLUE);
                rect(x + i * 8 - 1, y - 1, 2, 3, WHITE);
            }
    }
}

// The route repeats after eighteen gates. A cyan vehicle is the player.
// Each arrival has a red car and a gold pickup in two different lanes.
static const signed char route[][2] = {{0, -1}, {-1, 1}, {0, 1}, {1, 0},  {1, -1}, {0, -1},
                                       {-1, 0}, {1, 0},  {0, 1}, {-1, 1}, {1, -1}, {0, -1},
                                       {-1, 0}, {0, 1},  {1, 0}, {-1, 0}, {0, -1}, {1, -1}};
static void traffic(void) {
    int gate = S.distance / GATE;
    for (int i = gate + 3; i >= gate; i--) {
        if (i >= LENGTH)
            continue;
        int z = (i + 1) * GATE - S.distance;
        int d = clamp(11400 / (z + 166) - 10, 0, 58);
        int x = center(d), step = (halfwidth(d) * 2) / 3;
        int w = 3 + d / 6;
        car(x + route[i % 18][0] * step, 48 + d, w, 0);
        int gx = x + route[i % 18][1] * step, gy = 46 + d - w / 2, r = 1 + w / 2;
        for (int j = -r; j <= r; j++) {
            int t = r - mag(j) + 1;
            span(gy + j, gx - t, gx + t + 1, j == 0 ? WHITE : j > 0 ? RGB(31, 15, 2) : GOLD);
        }
    }
}

static void hud(void) {
    for (int i = 0; i < 3; i++) {
        int x = 5 + 9 * i;
        u16 c = i < S.lives ? PINK : RGB(8, 5, 12);
        rect(x, 5, 6, 3, c);
        rect(x + 1, 8, 4, 1, c);
        rect(x + 2, 9, 2, 1, c);
        rect(x, 4, 2, 1, c);
        rect(x + 4, 4, 2, 1, c);
    }
    rect(40, 5, 80, 4, NIGHT);
    rect(41, 6, 78 * S.distance / LIMIT, 2, MINT);
    rect(134, 5, 5, 3, GOLD);
    rect(135, 4, 3, 5, GOLD);
    num(145, 4, S.gems, WHITE);
    if (S.mode != DRIVE) {
        int start = S.mode == READY;
        rect(26, 55, 108, 26, NIGHT);
        rect(26, 55, 108, 1, start ? MINT : PINK);
        rect(26, 80, 108, 1, start ? MINT : PINK);
        if (start)
            word(61, "THREE FRAMES LATE", 17, 1, GOLD);
        else if (S.mode == CRASH)
            word(59, "WIPED OUT", 9, 2, PINK);
        else
            word(59, "FINISH", 6, 2, MINT);
        word(73, start ? "PRESS A" : "A TO RETRY", start ? 7 : 10, 1, WHITE);
    }
}
static void play(u32 pad) {
    int a = (pad >> 31) | (pad >> 28 & 1);
    int stick = (signed char)(pad >> 8);
    if (pad & 0x02000000)
        stick = -80;
    if (pad & 0x01000000)
        stick = 80;
    if (S.mode != DRIVE && a && !S.prev) {
        S.mode = DRIVE;
        S.lives = 3;
        S.distance = 0;
        S.x = 0;
        S.ticks = 0;
        S.hit = 0;
        S.shine = 0;
        S.gems = 0;
    }
    S.prev = a;
    if (S.mode == DRIVE) {
        S.ticks++;
        if (S.hit)
            S.hit--;
        if (S.shine)
            S.shine--;
        if (mag(stick) > 12)
            S.x = clamp(S.x + clamp(stick, -80, 80), -1664, 1664);
        S.speed = a ? 7 : 3 + S.distance / (LIMIT / 2);
        int i = S.distance / GATE;
        S.distance += S.speed;
        if (S.distance / GATE != i) {
            if (mag(S.x - route[i % 18][0] * 1664) < 800) {
                S.lives--;
                S.hit = 20;
            } else if (mag(S.x - route[i % 18][1] * 1664) < 700) {
                S.gems++;
                S.shine = 14;
            }
            if (!S.lives)
                S.mode = CRASH;
            else if (S.distance >= LIMIT) {
                S.mode = FINISH;
                S.distance = LIMIT;
            }
        }
    } else if (S.mode == READY)
        S.lives = 3;
    sky();
    road();
    traffic();
    car(80 + (S.x >> 5), 108, 16, 1);
    hud();
    if (S.mode == DRIVE && (S.hit || S.shine)) {
        u16 c = S.hit ? PINK : GOLD;
        rect(0, 0, W, 2, c);
        rect(0, H - 2, W, 2, c);
        rect(0, 0, 2, H, c);
        rect(W - 2, 0, 2, H, c);
    }
    S.frame++;
}

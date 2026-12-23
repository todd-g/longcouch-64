// Three Frames Late for four drivers: one 160 x 120 screen split into four
// labeled 80 x 60 views. Every seat races the solo game's route with the same
// steering, boost, traffic, diamonds and fixed-point rules. Port N drives only
// seat N. Port 1's A starts everyone, and after the race (released, pressed
// again) starts the next one. Each seat's 64-byte record sits at
// 0x8000f900 + 64 * seat: words 0..10 match the solo game, word 11 is the
// live standing 1..4 (unique; finishers by time, then racers by distance,
// then wiped-out seats by distance, then seat number).
typedef unsigned int u32;
typedef unsigned short u16;
#define MI ((volatile u32 *)0xa4300000)
#define VI ((volatile u32 *)0xa4400000)
#define SI ((volatile u32 *)0xa4800000)
#define PACKET ((volatile u32 *)0x8000f800)
#define FB ((volatile u16 *)0x80006000)
#define W 160
#define H 120
#define QW 80
#define QH 60
#define RGB(r, g, b) ((r) << 11 | (g) << 6 | (b) << 1 | 1)

enum { READY, DRIVE, CRASH, FINISH };
enum { LENGTH = 36, GATE = 256, LIMIT = LENGTH * GATE, SEATS = 4 };
typedef struct {
    int mode, ticks, distance, x, lives, gems, hit, shine, prev, speed, frame, rank;
    int spare[4];
} State;
#define SEAT ((State *)0x8000f900)

#define NIGHT RGB(3, 2, 9)
#define WHITE RGB(31, 31, 29)
#define GOLD RGB(31, 26, 6)
#define PINK RGB(31, 6, 16)
#define MINT RGB(8, 31, 27)
#define BLUE RGB(6, 10, 28)
#define DIM RGB(8, 5, 12)

// Seat paint (body, shadow). Traffic stays red, so no seat is red.
static const u16 paint[SEATS][2] = {
    {MINT, RGB(2, 12, 17)},
    {GOLD, RGB(18, 11, 2)},
    {RGB(14, 31, 6), RGB(4, 14, 2)},
    {RGB(22, 12, 31), RGB(9, 4, 16)},
};

// The host provides only raw controller state. Two 64-byte transfers, polling
// the SI busy bit and acknowledging both interrupts, as in the solo game.
static void controls(u32 pad[SEATS]) {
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
    for (int i = 0; i < SEATS; i++)
        pad[i] = PACKET[17 + 2 * i];
}

static int clamp(int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; }
static int mag(int v) { return v < 0 ? -v : v; }

// All drawing below is in the current view's local coordinates, clipped to it.
static volatile u16 *view;
static int stride;
static void span(int y, int a, int b, u16 c) {
    if ((u32)y >= QH)
        return;
    if (a < 0)
        a = 0;
    if (b > QW)
        b = QW;
    if (a >= b)
        return;
    volatile u16 *p = view + y * stride;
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
static void dot(int x, int y, u16 c) {
    if ((u32)x < QW && (u32)y < QH)
        view[y * stride + x] = c;
}
static const u16 glyphs[] = {
    0x7b6f, 0x2c97, 0x73e7, 0x73cf, 0x5bc9, 0x79cf, 0x79ef, 0x7249, 0x7bef, 0x7bcf, 0x2bed, 0x6bae,
    0x3923, 0x6b6e, 0x79a7, 0x79a4, 0x396b, 0x5bed, 0x7497, 0x126a, 0x5bad, 0x4927, 0x5fed, 0x5f6d,
    0x2b6a, 0x6ba4, 0x2b7b, 0x6bad, 0x388e, 0x7492, 0x5b6f, 0x5b6a, 0x5bfd, 0x5aad, 0x5a92, 0x72a7,
};
// Glyphs stay inside the view, so their pixels skip the clip.
static void letter(int x, int y, int id, int size, u16 c) {
    u32 bits = glyphs[id];
    volatile u16 *row = view + y * stride + x;
    for (int j = 0; j < 5; j++, row += size * stride)
        for (int i = 0; i < 3; i++, bits <<= 1)
            if (bits & 0x4000) {
                volatile u16 *p = row + i * size;
                p[0] = c;
                if (size == 2) {
                    p[1] = c;
                    p[stride] = c;
                    p[stride + 1] = c;
                }
            }
}
// Letters, digits and spaces; centered in the view when x < 0.
static void text(int x, int y, const char *s, int size, u16 c) {
    int len = 0;
    while (s[len])
        len++;
    if (x < 0)
        x = (QW - (4 * len - 1) * size) / 2;
    for (int i = 0; i < len; i++, x += 4 * size)
        if (s[i] >= 'A')
            letter(x, y, s[i] - 'A' + 10, size, c);
        else if (s[i] >= '0')
            letter(x, y, s[i] - '0', size, c);
}
static void num(int x, int y, int n, u16 c) {
    letter(x, y, n / 10, 1, c);
    letter(x + 4, y, n % 10, 1, c);
}
static const char *const place[] = {"1ST", "2ND", "3RD", "4TH"};

// The solo sky at half size: bands, a cut-out sun, stars and two ridgelines.
// It never changes, so it is drawn once into a private copy and copied per view.
static u32 skybuf[24 * QW / 2];
static void paint_sky(void) {
    static const u16 colors[] = {RGB(4, 3, 12),   RGB(6, 4, 15),   RGB(9, 4, 17),   RGB(12, 4, 19),
                                 RGB(15, 4, 20),  RGB(18, 5, 20),  RGB(21, 5, 20),  RGB(24, 6, 19),
                                 RGB(27, 7, 18),  RGB(30, 8, 16),  RGB(31, 10, 14), RGB(31, 13, 12),
                                 RGB(31, 16, 11), RGB(31, 19, 10), RGB(31, 21, 12), RGB(31, 23, 13)};
    static const int half[] = {4, 7, 9, 10, 12, 13, 14, 14, 15, 16, 16, 17, 17, 17, 18, 18, 18, 18, 18};
    for (int y = 0; y < 24; y++) {
        int sy = 2 * y;
        span(y, 0, QW, colors[sy / 3]);
        if (sy >= 12 && (sy < 26 || ((sy - 26) % 5) < 3)) {
            int r = half[18 - mag(sy - 29)] / 2;
            span(y, 40 - r, 40 + r, RGB(31, 31 - (sy - 11) / 2, 16 - (sy - 11) / 3));
        }
    }
    for (int i = 0; i < 12; i++) {
        int x = (i * 101) % QW, y = (i * i * 17) % 11;
        if (y < 5 || mag(x - 40) > 10)
            dot(x, y, i % 3 ? RGB(28, 17, 26) : WHITE);
    }
    for (int x = 0; x < QW; x++) {
        int t = mag(x - 40);
        int y = 22 - t / 6 + mag((x + 4) % 12 - 6) / 2 + mag(x % 5 - 2) / 2;
        for (int j = y; j < 24; j++)
            view[j * stride + x] = j == y ? RGB(28, 9, 19) : RGB(13, 5, 19);
        y = 23 - t / 5 + mag(x % 17 - 8) / 2;
        for (int j = y; j < 24; j++)
            view[j * stride + x] = j == y ? RGB(16, 6, 20) : NIGHT;
    }
}
static void sky(void) {
    if (!skybuf[0]) {
        volatile u16 *keep = view;
        view = (volatile u16 *)skybuf;
        stride = QW;
        paint_sky();
        view = keep;
        stride = W;
    }
    const u32 *src = skybuf;
    for (int y = 0; y < 24; y++) {
        volatile u32 *dst = (volatile u32 *)(view + y * W);
        for (int i = 0; i < QW / 2; i += 4, src += 4) {
            dst[i] = src[0];
            dst[i + 1] = src[1];
            dst[i + 2] = src[2];
            dst[i + 3] = src[3];
        }
    }
}

static int halfwidth(int depth) { return 4 + depth * 7 / 5; }
static int center(const State *s, int depth) {
    int curve = mag(((s->distance >> 3) & 127) - 64) - 32;
    int k = clamp(25 - depth, 0, 25);
    return 40 + (k * k * curve >> 11);
}
// Depth row (0..29) for something z distance units ahead, as in the solo game.
static int depth(int z) { return clamp(11400 / (z + 166) - 10, 0, 58) >> 1; }

static void road(const State *s) {
    for (int d = 0; d < 36; d++) {
        int y = 24 + d, mid = center(s, d), w = halfwidth(d);
        int band = (2048 / (d + 3) + (s->distance >> 1)) & 63;
        u16 side = band < 5 ? RGB(22, 7, 21) : RGB(7, 4, 14);
        u16 tar = band < 32 ? RGB(6, 5, 12) : RGB(7, 6, 14);
        int edge = 1 + (d >> 4);
        span(y, 0, mid - w, side);
        span(y, mid + w, QW, side);
        span(y, mid - w, mid + w, tar);
        u16 c = band < 32 ? PINK : WHITE;
        span(y, mid - w, mid - w + edge, c);
        span(y, mid + w - edge, mid + w, c);
        if (band < 28) {
            dot(mid - w / 3, y, RGB(24, 17, 27));
            dot(mid + w / 3, y, RGB(24, 17, 27));
        }
        if (d < 19) {
            int drift = d * 2 + 3;
            dot(mid - w - drift, y, RGB(17, 5, 20));
            dot(mid + w + drift, y, RGB(17, 5, 20));
        }
    }
    for (int i = 0; i < 4; i++) {
        int d = 3 + ((i * 32 + (s->distance >> 1)) & 127);
        d = (d * d >> 9);
        int mid = center(s, d), w = halfwidth(d) + 2;
        for (int j = -1; j <= 1; j += 2) {
            int x = mid + j * w, h = 2 + (d >> 1);
            rect(x, 24 + d - h, 1 + d / 16, h, NIGHT);
            rect(x - 1, 24 + d - h, 3 + d / 16, 1, MINT);
        }
    }
}

// A car seen from behind. w is the half width; the seat's own car is w = 8.
static void car(int x, int y, int w, u16 body, u16 low, int own, int boost, int frame) {
    int f = w / 2;
    rect(x - w - 1, y - 1, w * 2 + 2, 1, NIGHT);
    if (w < 4) {
        rect(x - w, y - 2, w * 2, 2, body);
        rect(x - f, y - 3, 2 * f, 1, NIGHT);
        dot(x - w, y - 1, GOLD);
        dot(x + w - 1, y - 1, GOLD);
        return;
    }
    int h = own ? 8 : w + 1;
    rect(x - w + 1, y - 2, w * 2 - 2, 2, NIGHT);
    rect(x - f, y - h, 2 * f, h / 2, body);
    rect(x - f + 1, y - h + 1, 2 * f - 2, h / 2 - 1, NIGHT);
    rect(x - w, y - h / 2 - 1, w * 2, h / 2, low);
    rect(x - w, y - h / 2 - 1, w * 2, 1, body);
    rect(x - w + 1, y - h / 2 + 1, f, 1, PINK);
    rect(x + w - f - 1, y - h / 2 + 1, f, 1, PINK);
    if (own) {
        rect(x - 2, y - 3, 4, 1, WHITE);
        if (boost)
            for (int i = -1; i <= 1; i += 2)
                rect(x + i * 4 - 1, y, 2, 1 + frame % 2, BLUE);
    }
}

// The solo route: per gate, the traffic lane and the diamond lane.
static const signed char route[][2] = {{0, -1}, {-1, 1}, {0, 1}, {1, 0},  {1, -1}, {0, -1},
                                       {-1, 0}, {1, 0},  {0, 1}, {-1, 1}, {1, -1}, {0, -1},
                                       {-1, 0}, {0, 1},  {1, 0}, {-1, 0}, {0, -1}, {1, -1}};
static void traffic(const State *s) {
    int gate = s->distance / GATE;
    for (int i = gate + 3; i >= gate; i--) {
        if (i >= LENGTH)
            continue;
        int d = depth((i + 1) * GATE - s->distance);
        int x = center(s, d), step = (halfwidth(d) * 2) / 3;
        int w = 2 + d / 6;
        car(x + route[i % 18][0] * step, 24 + d, w, RGB(31, 7, 8), RGB(18, 2, 9), 0, 0, 0);
        int gx = x + route[i % 18][1] * step, gy = 23 + d - w / 2, r = w / 2;
        for (int j = -r; j <= r; j++) {
            int t = r - mag(j);
            span(gy + j, gx - t, gx + t + 1, j == 0 ? WHITE : j > 0 ? RGB(31, 15, 2) : GOLD);
        }
    }
}

// Rivals up to four gates ahead appear on this seat's road in their paint.
static void rivals(int me) {
    const State *s = &SEAT[me];
    for (int q = 0; q < SEATS; q++) {
        const State *o = &SEAT[q];
        int z = o->distance - s->distance;
        if (q == me || o->mode == READY || z <= 48 || z > 4 * GATE)
            continue;
        int d = depth(z);
        int x = center(s, d) + o->x * ((halfwidth(d) * 2) / 3) / 1664;
        int w = 2 + d / 5;
        car(x, 24 + d, w, paint[q][0], paint[q][1], 0, 0, 0);
        if (o->mode == CRASH && (o->frame & 8))
            rect(x - 1, 24 + d - w - 3, 2, 2, PINK);
    }
}

static void hud(int me) {
    const State *s = &SEAT[me];
    u16 mine = paint[me][0];
    rect(0, 0, 9, 7, NIGHT);
    letter(1, 1, 'P' - 'A' + 10, 1, mine);
    letter(5, 1, me + 1, 1, mine);
    for (int i = 0; i < 3; i++) {
        u16 c = i < s->lives ? PINK : DIM;
        rect(11 + 5 * i, 2, 3, 2, c);
        dot(12 + 5 * i, 4, c);
    }
    // Progress: everyone's marker on one bar, this seat's drawn last and tallest.
    rect(27, 2, 36, 3, NIGHT);
    for (int q = 0; q < SEATS; q++)
        if (q != me)
            rect(27 + 34 * SEAT[q].distance / LIMIT, 2, 2, 3, paint[q][0]);
    rect(27 + 34 * s->distance / LIMIT, 1, 2, 5, WHITE);
    rect(66, 2, 3, 2, GOLD);
    dot(67, 1, GOLD);
    dot(67, 4, GOLD);
    num(71, 1, s->gems, WHITE);
    if (s->mode != READY)
        text(1, 8, place[s->rank - 1], 1, s->rank == 1 ? GOLD : WHITE);
}

static void banner(u16 edge) {
    rect(4, 14, 72, 26, NIGHT);
    rect(4, 14, 72, 1, edge);
    rect(4, 39, 72, 1, edge);
}

// Unique live standings, written to each seat's word 11.
static int ahead(const State *a, int i, const State *b, int j) {
    static const int tier[] = {1, 1, 2, 0};
    int ta = tier[a->mode], tb = tier[b->mode];
    if (ta != tb)
        return ta < tb;
    if (a->mode == FINISH && a->ticks != b->ticks)
        return a->ticks < b->ticks;
    if (a->distance != b->distance)
        return a->distance > b->distance;
    return i < j;
}
static void standings(void) {
    for (int i = 0; i < SEATS; i++) {
        int r = 1;
        for (int j = 0; j < SEATS; j++)
            if (j != i && ahead(&SEAT[j], j, &SEAT[i], i))
                r++;
        SEAT[i].rank = r;
    }
}

static int pressed(u32 pad) { return (pad >> 31) | (pad >> 28 & 1); }

static void drive(State *s, u32 pad) {
    int a = pressed(pad);
    int stick = (signed char)(pad >> 8);
    if (pad & 0x02000000)
        stick = -80;
    if (pad & 0x01000000)
        stick = 80;
    s->ticks++;
    if (s->hit)
        s->hit--;
    if (s->shine)
        s->shine--;
    if (mag(stick) > 12)
        s->x = clamp(s->x + clamp(stick, -80, 80), -1664, 1664);
    s->speed = a ? 7 : 3 + s->distance / (LIMIT / 2);
    int i = s->distance / GATE;
    s->distance += s->speed;
    if (s->distance / GATE != i) {
        if (mag(s->x - route[i % 18][0] * 1664) < 800) {
            s->lives--;
            s->hit = 20;
        } else if (mag(s->x - route[i % 18][1] * 1664) < 700) {
            s->gems++;
            s->shine = 14;
        }
        if (!s->lives)
            s->mode = CRASH;
        else if (s->distance >= LIMIT) {
            s->mode = FINISH;
            s->distance = LIMIT;
        }
    }
}

static void draw(int me) {
    const State *s = &SEAT[me];
    view = FB + (me >> 1) * QH * W + (me & 1) * QW;
    stride = W;
    sky();
    road(s);
    traffic(s);
    rivals(me);
    car(40 + (s->x >> 6), 54, 8, paint[me][0], paint[me][1], 1, s->mode == DRIVE && s->speed > 4, s->frame);
    hud(me);
    int over = 1;
    for (int q = 0; q < SEATS; q++)
        over &= SEAT[q].mode == CRASH || SEAT[q].mode == FINISH;
    if (s->mode == READY) {
        banner(MINT);
        text(-1, 19, "THREE FRAMES LATE", 1, GOLD);
        text(-1, 31, me ? "P1 STARTS" : "PRESS A", 1, WHITE);
    } else if (over) {
        banner(s->rank == 1 ? GOLD : paint[me][0]);
        text(-1, 17, place[s->rank - 1], 2, s->rank == 1 ? GOLD : WHITE);
        text(-1, 31, me ? (s->mode == FINISH ? "FINISHED" : "WIPED OUT") : "A TO RETRY", 1,
             s->mode == FINISH ? MINT : PINK);
    } else if (s->mode != DRIVE) {
        banner(s->mode == FINISH ? MINT : PINK);
        text(-1, 17, s->mode == FINISH ? "FINISH" : "OUT", 2, s->mode == FINISH ? MINT : PINK);
        text(-1, 31, "WAITING", 1, WHITE);
    }
    // A dark seam on the inner edges keeps the four views apart.
    if (!(me & 1))
        rect(QW - 1, 0, 1, QH, NIGHT);
    if (me < 2)
        rect(0, QH - 1, QW, 1, NIGHT);
    if (s->mode == DRIVE && (s->hit || s->shine)) {
        u16 c = s->hit ? PINK : GOLD;
        rect(0, 0, QW, 1, c);
        rect(0, QH - 1, QW, 1, c);
        rect(0, 0, 1, QH, c);
        rect(QW - 1, 0, 1, QH, c);
    }
}

static void play(const u32 pad[SEATS]) {
    State *host = &SEAT[0];
    int a = pressed(pad[0]);
    int go = a && !host->prev;
    int idle = 1;
    for (int q = 0; q < SEATS; q++)
        idle &= SEAT[q].mode != DRIVE;
    if (go && idle)
        for (int q = 0; q < SEATS; q++) {
            // Word stores, one at a time: the MIPS3 backend cannot pair them.
            volatile int *w = (volatile int *)&SEAT[q];
            for (int i = 1; i < 8; i++)
                w[i] = 0;
            w[0] = DRIVE;
            w[4] = 3;
        }
    for (int q = 0; q < SEATS; q++) {
        State *s = &SEAT[q];
        int held = pressed(pad[q]);
        // As in the solo game, the starting field already drives.
        if (s->mode == DRIVE)
            drive(s, pad[q]);
        else if (s->mode == READY)
            s->lives = 3;
        s->prev = held;
    }
    standings();
    for (int q = 0; q < SEATS; q++)
        draw(q);
    for (int q = 0; q < SEATS; q++)
        SEAT[q].frame++;
}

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
    u32 pad[SEATS];
    for (;;) {
        controls(pad);
        play(pad);
        // Wait for scanout via MI, then acknowledge via VI_CURRENT.
        while (!(MI[2] & 8)) {
        }
        VI[4] = 0;
    }
}

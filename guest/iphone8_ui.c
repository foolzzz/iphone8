/*
 * Native 64-bit arm64-apple-ios11.0 guest userland UI for iPhone 8 (iPhone10,1 / D20AP).
 * Compiled with `xcrun clang -target arm64-apple-ios11.0 -O2 -ffreestanding -nostdlib`
 * and executed entirely inside a64cpu + darwin64.
 */
#include <stdint.h>
#include <stddef.h>

#define PT_W 375
#define PT_H 667
#define SCALE 2
#define FB_W (PT_W * SCALE)
#define FB_H (PT_H * SCALE)

static uint32_t g_fb[FB_W * FB_H];

/* Raw Darwin arm64 svc #0x80 wrapper */
static inline int64_t darwin_svc(int64_t num, uint64_t a0, uint64_t a1, uint64_t a2,
                                 uint64_t a3, uint64_t a4, uint64_t a5) {
    register uint64_t x0 __asm__("x0") = a0;
    register uint64_t x1 __asm__("x1") = a1;
    register uint64_t x2 __asm__("x2") = a2;
    register uint64_t x3 __asm__("x3") = a3;
    register uint64_t x4 __asm__("x4") = a4;
    register uint64_t x5 __asm__("x5") = a5;
    register int64_t x16 __asm__("x16") = num;
    __asm__ volatile("svc #0x80"
                     : "+r"(x0)
                     : "r"(x1), "r"(x2), "r"(x3), "r"(x4), "r"(x5), "r"(x16)
                     : "memory", "cc");
    return (int64_t)x0;
}

static inline uint64_t hypercall(uint64_t op, uint64_t a0, uint64_t a1, uint64_t a2) {
    register uint64_t x0 __asm__("x0") = a0;
    register uint64_t x1 __asm__("x1") = a1;
    register uint64_t x2 __asm__("x2") = a2;
    register uint64_t x16 __asm__("x16") = op;
    __asm__ volatile("svc #0x90"
                     : "+r"(x0)
                     : "r"(x1), "r"(x2), "r"(x16)
                     : "memory", "cc");
    return x0;
}

static size_t c_strlen(const char *s) {
    size_t n = 0;
    while (s[n]) n++;
    return n;
}

static void c_strcpy_n(char *dst, const char *src, size_t cap) {
    size_t i = 0;
    while (i + 1 < cap && src[i]) {
        dst[i] = src[i];
        i++;
    }
    if (cap > 0) dst[i] = 0;
}

static void u64_to_dec(uint64_t v, char *buf) {
    char tmp[24];
    int n = 0;
    if (v == 0) {
        buf[0] = '0';
        buf[1] = 0;
        return;
    }
    while (v > 0 && n < 23) {
        tmp[n++] = (char)('0' + (v % 10));
        v /= 10;
    }
    for (int i = 0; i < n; i++) buf[i] = tmp[n - 1 - i];
    buf[n] = 0;
}

static void u32_to_hex(uint32_t v, char *buf) {
    static const char hex[] = "0123456789ABCDEF";
    buf[0] = '0';
    buf[1] = 'x';
    for (int i = 0; i < 8; i++) {
        buf[2 + i] = hex[(v >> (28 - i * 4)) & 0xf];
    }
    buf[10] = 0;
}

static void sysctl_str(const char *name, char *out, size_t cap) {
    uint64_t len = cap;
    out[0] = 0;
    darwin_svc(274, (uint64_t)name, c_strlen(name), (uint64_t)out, (uint64_t)&len, 0, 0);
    if (cap > 0) out[cap - 1] = 0;
}

static uint32_t sysctl_u32(const char *name) {
    uint32_t val = 0;
    uint64_t len = sizeof(val);
    darwin_svc(274, (uint64_t)name, c_strlen(name), (uint64_t)&val, (uint64_t)&len, 0, 0);
    return val;
}

static uint64_t sysctl_u64(const char *name) {
    uint64_t val = 0;
    uint64_t len = sizeof(val);
    darwin_svc(274, (uint64_t)name, c_strlen(name), (uint64_t)&val, (uint64_t)&len, 0, 0);
    return val;
}

/* Minimal crisp 5x7 uppercase/lowercase/symbol ASCII bitmap font */
static void glyph_rows(char c, uint8_t rows[7]) {
    for (int i = 0; i < 7; i++) rows[i] = 0;
    if (c >= 'a' && c <= 'z') c = (char)(c - 'a' + 'A');
    switch (c) {
        case '0': { uint8_t r[7]={0x0E,0x11,0x13,0x15,0x19,0x11,0x0E}; for(int i=0;i<7;i++) rows[i]=r[i]; break; }
        case '1': { uint8_t r[7]={0x04,0x0C,0x04,0x04,0x04,0x04,0x0E}; for(int i=0;i<7;i++) rows[i]=r[i]; break; }
        case '2': { uint8_t r[7]={0x0E,0x11,0x01,0x02,0x04,0x08,0x1F}; for(int i=0;i<7;i++) rows[i]=r[i]; break; }
        case '3': { uint8_t r[7]={0x1E,0x01,0x01,0x0E,0x01,0x01,0x1E}; for(int i=0;i<7;i++) rows[i]=r[i]; break; }
        case '4': { uint8_t r[7]={0x02,0x06,0x0A,0x12,0x1F,0x02,0x02}; for(int i=0;i<7;i++) rows[i]=r[i]; break; }
        case '5': { uint8_t r[7]={0x1F,0x10,0x1E,0x01,0x01,0x11,0x0E}; for(int i=0;i<7;i++) rows[i]=r[i]; break; }
        case '6': { uint8_t r[7]={0x06,0x08,0x10,0x1E,0x11,0x11,0x0E}; for(int i=0;i<7;i++) rows[i]=r[i]; break; }
        case '7': { uint8_t r[7]={0x1F,0x01,0x02,0x04,0x08,0x08,0x08}; for(int i=0;i<7;i++) rows[i]=r[i]; break; }
        case '8': { uint8_t r[7]={0x0E,0x11,0x11,0x0E,0x11,0x11,0x0E}; for(int i=0;i<7;i++) rows[i]=r[i]; break; }
        case '9': { uint8_t r[7]={0x0E,0x11,0x11,0x0F,0x01,0x02,0x0C}; for(int i=0;i<7;i++) rows[i]=r[i]; break; }
        case 'A': { uint8_t r[7]={0x0E,0x11,0x11,0x1F,0x11,0x11,0x11}; for(int i=0;i<7;i++) rows[i]=r[i]; break; }
        case 'B': { uint8_t r[7]={0x1E,0x11,0x11,0x1E,0x11,0x11,0x1E}; for(int i=0;i<7;i++) rows[i]=r[i]; break; }
        case 'C': { uint8_t r[7]={0x0E,0x11,0x10,0x10,0x10,0x11,0x0E}; for(int i=0;i<7;i++) rows[i]=r[i]; break; }
        case 'D': { uint8_t r[7]={0x1C,0x12,0x11,0x11,0x11,0x12,0x1C}; for(int i=0;i<7;i++) rows[i]=r[i]; break; }
        case 'E': { uint8_t r[7]={0x1F,0x10,0x10,0x1E,0x10,0x10,0x1F}; for(int i=0;i<7;i++) rows[i]=r[i]; break; }
        case 'F': { uint8_t r[7]={0x1F,0x10,0x10,0x1E,0x10,0x10,0x10}; for(int i=0;i<7;i++) rows[i]=r[i]; break; }
        case 'G': { uint8_t r[7]={0x0E,0x11,0x10,0x17,0x11,0x11,0x0F}; for(int i=0;i<7;i++) rows[i]=r[i]; break; }
        case 'H': { uint8_t r[7]={0x11,0x11,0x11,0x1F,0x11,0x11,0x11}; for(int i=0;i<7;i++) rows[i]=r[i]; break; }
        case 'I': { uint8_t r[7]={0x0E,0x04,0x04,0x04,0x04,0x04,0x0E}; for(int i=0;i<7;i++) rows[i]=r[i]; break; }
        case 'J': { uint8_t r[7]={0x07,0x02,0x02,0x02,0x02,0x12,0x0C}; for(int i=0;i<7;i++) rows[i]=r[i]; break; }
        case 'K': { uint8_t r[7]={0x11,0x12,0x14,0x18,0x14,0x12,0x11}; for(int i=0;i<7;i++) rows[i]=r[i]; break; }
        case 'L': { uint8_t r[7]={0x10,0x10,0x10,0x10,0x10,0x10,0x1F}; for(int i=0;i<7;i++) rows[i]=r[i]; break; }
        case 'M': { uint8_t r[7]={0x11,0x1B,0x15,0x15,0x11,0x11,0x11}; for(int i=0;i<7;i++) rows[i]=r[i]; break; }
        case 'N': { uint8_t r[7]={0x11,0x19,0x15,0x13,0x11,0x11,0x11}; for(int i=0;i<7;i++) rows[i]=r[i]; break; }
        case 'O': { uint8_t r[7]={0x0E,0x11,0x11,0x11,0x11,0x11,0x0E}; for(int i=0;i<7;i++) rows[i]=r[i]; break; }
        case 'P': { uint8_t r[7]={0x1E,0x11,0x11,0x1E,0x10,0x10,0x10}; for(int i=0;i<7;i++) rows[i]=r[i]; break; }
        case 'Q': { uint8_t r[7]={0x0E,0x11,0x11,0x11,0x15,0x12,0x0D}; for(int i=0;i<7;i++) rows[i]=r[i]; break; }
        case 'R': { uint8_t r[7]={0x1E,0x11,0x11,0x1E,0x14,0x12,0x11}; for(int i=0;i<7;i++) rows[i]=r[i]; break; }
        case 'S': { uint8_t r[7]={0x0F,0x10,0x10,0x0E,0x01,0x01,0x1E}; for(int i=0;i<7;i++) rows[i]=r[i]; break; }
        case 'T': { uint8_t r[7]={0x1F,0x04,0x04,0x04,0x04,0x04,0x04}; for(int i=0;i<7;i++) rows[i]=r[i]; break; }
        case 'U': { uint8_t r[7]={0x11,0x11,0x11,0x11,0x11,0x11,0x0E}; for(int i=0;i<7;i++) rows[i]=r[i]; break; }
        case 'V': { uint8_t r[7]={0x11,0x11,0x11,0x11,0x11,0x0A,0x04}; for(int i=0;i<7;i++) rows[i]=r[i]; break; }
        case 'W': { uint8_t r[7]={0x11,0x11,0x11,0x15,0x15,0x1B,0x11}; for(int i=0;i<7;i++) rows[i]=r[i]; break; }
        case 'X': { uint8_t r[7]={0x11,0x11,0x0A,0x04,0x0A,0x11,0x11}; for(int i=0;i<7;i++) rows[i]=r[i]; break; }
        case 'Y': { uint8_t r[7]={0x11,0x11,0x0A,0x04,0x04,0x04,0x04}; for(int i=0;i<7;i++) rows[i]=r[i]; break; }
        case 'Z': { uint8_t r[7]={0x1F,0x01,0x02,0x04,0x08,0x10,0x1F}; for(int i=0;i<7;i++) rows[i]=r[i]; break; }
        case ':': { uint8_t r[7]={0x00,0x04,0x04,0x00,0x04,0x04,0x00}; for(int i=0;i<7;i++) rows[i]=r[i]; break; }
        case '.': { uint8_t r[7]={0x00,0x00,0x00,0x00,0x00,0x0C,0x0C}; for(int i=0;i<7;i++) rows[i]=r[i]; break; }
        case ',': { uint8_t r[7]={0x00,0x00,0x00,0x00,0x04,0x04,0x08}; for(int i=0;i<7;i++) rows[i]=r[i]; break; }
        case '-': { uint8_t r[7]={0x00,0x00,0x00,0x1F,0x00,0x00,0x00}; for(int i=0;i<7;i++) rows[i]=r[i]; break; }
        case '/': { uint8_t r[7]={0x01,0x02,0x02,0x04,0x08,0x08,0x10}; for(int i=0;i<7;i++) rows[i]=r[i]; break; }
        case '(': { uint8_t r[7]={0x02,0x04,0x08,0x08,0x08,0x04,0x02}; for(int i=0;i<7;i++) rows[i]=r[i]; break; }
        case ')': { uint8_t r[7]={0x08,0x04,0x02,0x02,0x02,0x04,0x08}; for(int i=0;i<7;i++) rows[i]=r[i]; break; }
        case '%': { uint8_t r[7]={0x19,0x19,0x02,0x04,0x08,0x13,0x13}; for(int i=0;i<7;i++) rows[i]=r[i]; break; }
        case '<': { uint8_t r[7]={0x02,0x04,0x08,0x10,0x08,0x04,0x02}; for(int i=0;i<7;i++) rows[i]=r[i]; break; }
        case '>': { uint8_t r[7]={0x08,0x04,0x02,0x01,0x02,0x04,0x08}; for(int i=0;i<7;i++) rows[i]=r[i]; break; }
        case '|': { uint8_t r[7]={0x04,0x04,0x04,0x04,0x04,0x04,0x04}; for(int i=0;i<7;i++) rows[i]=r[i]; break; }
        case '_': { uint8_t r[7]={0x00,0x00,0x00,0x00,0x00,0x00,0x1F}; for(int i=0;i<7;i++) rows[i]=r[i]; break; }
        case '@': { uint8_t r[7]={0x0E,0x11,0x17,0x15,0x17,0x10,0x0E}; for(int i=0;i<7;i++) rows[i]=r[i]; break; }
        default: break;
    }
}

static inline void put_px(int x, int y, uint32_t col) {
    if ((unsigned)x < FB_W && (unsigned)y < FB_H) {
        g_fb[y * FB_W + x] = col;
    }
}

static void fill_rect(int x, int y, int w, int h, uint32_t col) {
    int sx = x * SCALE;
    int sy = y * SCALE;
    int sw = w * SCALE;
    int sh = h * SCALE;
    for (int dy = 0; dy < sh; dy++) {
        int py = sy + dy;
        if ((unsigned)py >= FB_H) continue;
        uint32_t *row = &g_fb[py * FB_W];
        for (int dx = 0; dx < sw; dx++) {
            int px = sx + dx;
            if ((unsigned)px < FB_W) row[px] = col;
        }
    }
}

static void fill_round_rect(int x, int y, int w, int h, int r, uint32_t col) {
    int sx = x * SCALE;
    int sy = y * SCALE;
    int sw = w * SCALE;
    int sh = h * SCALE;
    int sr = r * SCALE;
    int r2 = sr * sr;
    for (int dy = 0; dy < sh; dy++) {
        int py = sy + dy;
        if ((unsigned)py >= FB_H) continue;
        int cy = 0;
        if (dy < sr) cy = sr - dy;
        else if (dy >= sh - sr) cy = dy - (sh - sr - 1);
        int cy2 = cy * cy;
        uint32_t *row = &g_fb[py * FB_W];
        for (int dx = 0; dx < sw; dx++) {
            int cx = 0;
            if (dx < sr) cx = sr - dx;
            else if (dx >= sw - sr) cx = dx - (sw - sr - 1);
            if (cx * cx + cy2 <= r2) {
                int px = sx + dx;
                if ((unsigned)px < FB_W) row[px] = col;
            }
        }
    }
}

static void draw_text(int x, int y, int scale, uint32_t col, const char *s) {
    int cx = x;
    int cy = y;
    for (size_t i = 0; s[i]; i++) {
        if (s[i] == '\n') {
            cx = x;
            cy += 9 * scale;
            continue;
        }
        uint8_t rows[7];
        glyph_rows(s[i], rows);
        for (int ry = 0; ry < 7; ry++) {
            for (int rx = 0; rx < 5; rx++) {
                if (rows[ry] & (1 << (4 - rx))) {
                    fill_rect(cx + rx * scale, cy + ry * scale, scale, scale, col);
                }
            }
        }
        cx += 6 * scale;
    }
}

static void draw_text_centered(int y, int scale, uint32_t col, const char *s) {
    int w = (int)c_strlen(s) * 6 * scale - scale;
    draw_text((PT_W - w) / 2, y, scale, col, s);
}

static void draw_text_wrapped(int x, int y, int max_w, int max_y, int scale, uint32_t col, const char *s) {
    int cx = x;
    int cy = y;
    int adv = 6 * scale;
    int line_h = 10 * scale;
    for (size_t i = 0; s[i]; i++) {
        if (s[i] == '\n') {
            cx = x;
            cy += line_h;
            if (cy + 7 * scale > max_y) break;
            continue;
        }
        if (cx + 5 * scale > x + max_w) {
            cx = x;
            cy += line_h;
            if (cy + 7 * scale > max_y) break;
        }
        uint8_t rows[7];
        glyph_rows(s[i], rows);
        for (int ry = 0; ry < 7; ry++) {
            for (int rx = 0; rx < 5; rx++) {
                if (rows[ry] & (1 << (4 - rx))) {
                    fill_rect(cx + rx * scale, cy + ry * scale, scale, scale, col);
                }
            }
        }
        cx += adv;
    }
}

static uint32_t lerp_rgb(uint32_t c0, uint32_t c1, int num, int den) {
    int r0 = (c0 >> 16) & 255, g0 = (c0 >> 8) & 255, b0 = c0 & 255;
    int r1 = (c1 >> 16) & 255, g1 = (c1 >> 8) & 255, b1 = c1 & 255;
    int r = r0 + (r1 - r0) * num / den;
    int g = g0 + (g1 - g0) * num / den;
    int b = b0 + (b1 - b0) * num / den;
    return 0xFF000000u | ((uint32_t)r << 16) | ((uint32_t)g << 8) | (uint32_t)b;
}

static void draw_ios11_wallpaper(void) {
    int band1 = 240 * SCALE;
    int band2 = 460 * SCALE;
    for (int y = 0; y < FB_H; y++) {
        uint32_t c;
        if (y < band1) {
            c = lerp_rgb(0xFF0F2046u, 0xFF1E5D8Au, y, band1);
        } else if (y < band2) {
            c = lerp_rgb(0xFF1E5D8Au, 0xFFE3A978u, y - band1, band2 - band1);
        } else {
            c = lerp_rgb(0xFFE3A978u, 0xFF1A3A5Cu, y - band2, FB_H - band2);
        }
        uint32_t *row = &g_fb[y * FB_W];
        for (int x = 0; x < FB_W; x++) {
            row[x] = c;
        }
    }
}

typedef struct {
    uint32_t hour, min, sec, month, day, battery;
    uint64_t executed;
} HostTime;

static void draw_status_bar(const HostTime *t, int dark_text) {
    uint32_t fg = dark_text ? 0xFF111111u : 0xFFFFFFFFu;
    /* Signal dots */
    for (int i = 0; i < 4; i++) {
        fill_rect(12 + i * 5, 16 - i * 2, 3, 4 + i * 2, fg);
    }
    draw_text(36, 10, 1, fg, "IPHONE 8");

    char clock_buf[8];
    clock_buf[0] = (char)('0' + (t->hour / 10) % 10);
    clock_buf[1] = (char)('0' + (t->hour % 10));
    clock_buf[2] = ':';
    clock_buf[3] = (char)('0' + (t->min / 10) % 10);
    clock_buf[4] = (char)('0' + (t->min % 10));
    clock_buf[5] = 0;
    draw_text_centered(10, 1, fg, clock_buf);

    /* Battery % + icon */
    char bat[8];
    u64_to_dec(t->battery, bat);
    size_t bl = c_strlen(bat);
    bat[bl] = '%';
    bat[bl + 1] = 0;
    draw_text(PT_W - 64, 10, 1, fg, bat);
    fill_rect(PT_W - 32, 9, 22, 10, fg);
    fill_rect(PT_W - 30, 11, 18, 6, dark_text ? 0xFFF2F2F7u : 0xFF0F2046u);
    int fill_w = (int)(t->battery * 16 / 100);
    fill_rect(PT_W - 29, 12, fill_w, 4, 0xFF34C759u);
    fill_rect(PT_W - 10, 12, 2, 4, fg);
}

typedef struct {
    char machine[32];
    char model[32];
    char os_ver[32];
    char build[32];
    char kernel[32];
    uint32_t ncpu;
    uint32_t pagesize;
    uint32_t cpufamily;
    uint64_t mem_mb;
    int rootfs_present;
    char probe_text[1024];
    uint64_t bench_result;
    uint64_t bench_insns;
} DeviceInfo;

static void collect_device_info(DeviceInfo *info) {
    sysctl_str("hw.machine", info->machine, sizeof(info->machine));
    sysctl_str("hw.model", info->model, sizeof(info->model));
    sysctl_str("kern.osproductversion", info->os_ver, sizeof(info->os_ver));
    sysctl_str("kern.osversion", info->build, sizeof(info->build));
    sysctl_str("kern.osrelease", info->kernel, sizeof(info->kernel));
    info->ncpu = sysctl_u32("hw.ncpu");
    info->pagesize = sysctl_u32("hw.pagesize");
    info->cpufamily = sysctl_u32("hw.cpufamily");
    info->mem_mb = sysctl_u64("hw.memsize") / (1024 * 1024);

    int64_t fd = darwin_svc(5, (uint64_t)"/System/Library/CoreServices/SystemVersion.plist", 0, 0, 0, 0, 0);
    if (fd >= 3) {
        info->rootfs_present = 1;
        darwin_svc(6, (uint64_t)fd, 0, 0, 0, 0, 0);
    } else {
        info->rootfs_present = 0;
    }
    c_strcpy_n(info->probe_text, "TAP RUN TO BOOT STOCK /SBIN/LAUNCHD\nVIA IPHONE 8 15G77 /USR/LIB/DYLD", sizeof(info->probe_text));
    info->bench_result = 0;
    info->bench_insns = 0;
}

/* Screens: 0=Lock, 1=Home, 2=About/Settings, 3=dyld Probe, 4=A11 Bench */
static void render_screen(int screen, const HostTime *t, const DeviceInfo *info) {
    if (screen == 0) {
        draw_ios11_wallpaper();
        draw_status_bar(t, 0);

        char clk[8];
        clk[0] = (char)('0' + (t->hour / 10) % 10);
        clk[1] = (char)('0' + (t->hour % 10));
        clk[2] = ':';
        clk[3] = (char)('0' + (t->min / 10) % 10);
        clk[4] = (char)('0' + (t->min % 10));
        clk[5] = 0;
        draw_text_centered(96, 8, 0xFFFFFFFFu, clk);

        draw_text_centered(176, 2, 0xFFE8F1FAu, "IPHONE 8  IOS 11.4.1");

        /* Notification glass card */
        fill_round_rect(22, 240, PT_W - 44, 128, 16, 0xFF1D3557u);
        draw_text(38, 256, 2, 0xFF7DD3FCu, "APPLE A11 ARM64");
        draw_text(38, 286, 1, 0xFFFFFFFFu, "MODEL: IPHONE10,1 (D20AP)");
        draw_text(38, 304, 1, 0xFFFFFFFFu, "OS: IOS 11.4.1 (15G77) 64-BIT");
        draw_text(38, 322, 1, info->rootfs_present ? 0xFF4ADE80u : 0xFFFBBF24u,
                  info->rootfs_present ? "ROOTFS 15G77: MOUNTED READY" : "ROOTFS 15G77: DOWNLOADING...");
        draw_text(38, 340, 1, 0xFFCBD5E1u, "CPU: 6-CORE A11  RAM: 2048 MB");

        /* Unlock button */
        fill_round_rect(68, 560, PT_W - 136, 48, 24, 0xFF2563EBu);
        draw_text_centered(578, 2, 0xFFFFFFFFu, "PRESS TO UNLOCK");
        draw_text_centered(624, 1, 0xFFE2E8F0u, "OR PRESS HOME BUTTON (CMD+SHIFT+H)");
        return;
    }

    if (screen == 1) {
        draw_ios11_wallpaper();
        draw_status_bar(t, 0);

        /* Row 1 Icons: Genuine Stock iOS 11.4.1 (15G77) UIKit Apps */
        struct { int x, y; uint32_t bg; const char *glyph; const char *label; } stock_apps[4] = {
            { 26,  64, 0xFF0A84FFu, "FTM", "FTM DIAG"  },
            { 113, 64, 0xFF30D158u, "FLD", "FIELDTEST" },
            { 200, 64, 0xFF5E5CE6u, "PRT", "PRINT CTR" },
            { 287, 64, 0xFFFF9F0Au, "IAD", "IAD DIAG"  },
        };
        for (int i = 0; i < 4; i++) {
            fill_round_rect(stock_apps[i].x, stock_apps[i].y, 62, 62, 15, stock_apps[i].bg);
            int gw = (int)c_strlen(stock_apps[i].glyph) * 12 - 2;
            int lw = (int)c_strlen(stock_apps[i].label) * 6 - 1;
            draw_text(stock_apps[i].x + (62 - gw) / 2, stock_apps[i].y + 24, 2, 0xFFFFFFFFu, stock_apps[i].glyph);
            draw_text(stock_apps[i].x + (62 - lw) / 2, stock_apps[i].y + 70, 1, 0xFFFFFFFFu, stock_apps[i].label);
        }

        /* Row 2 Icons: System & A11 Hardware Tools */
        struct { int x, y; uint32_t bg; const char *glyph; const char *label; } sys_apps[4] = {
            { 26,  162, 0xFF64748Bu, "SET", "SETTINGS"  },
            { 113, 162, 0xFF0EA5E9u, "DYL", "DYLD 15G"  },
            { 200, 162, 0xFFF97316u, "A11", "A11 BENCH" },
            { 287, 162, 0xFF22C55Eu, "SYS", "ABOUT"     },
        };
        for (int i = 0; i < 4; i++) {
            fill_round_rect(sys_apps[i].x, sys_apps[i].y, 62, 62, 15, sys_apps[i].bg);
            int gw = (int)c_strlen(sys_apps[i].glyph) * 12 - 2;
            int lw = (int)c_strlen(sys_apps[i].label) * 6 - 1;
            draw_text(sys_apps[i].x + (62 - gw) / 2, sys_apps[i].y + 24, 2, 0xFFFFFFFFu, sys_apps[i].glyph);
            draw_text(sys_apps[i].x + (62 - lw) / 2, sys_apps[i].y + 70, 1, 0xFFFFFFFFu, sys_apps[i].label);
        }

        /* Live A11 widget card */
        fill_round_rect(24, 264, PT_W - 48, 170, 18, 0xFF14273Du);
        draw_text(40, 282, 2, 0xFF38BDF8u, "IPHONE 8 LIVE");
        draw_text(40, 314, 1, 0xFFFFFFFFu, "HARDWARE: IPHONE10,1 / D20AP");
        draw_text(40, 332, 1, 0xFFFFFFFFu, "ARCH: ARM64 ARMV8.2-A (16K)");
        draw_text(40, 350, 1, 0xFFFFFFFFu, "UIKIT: 750X1334 RETINA + JIT");
        char insn_line[64];
        c_strcpy_n(insn_line, "ARM64 INSNS: ", sizeof(insn_line));
        u64_to_dec(t->executed, insn_line + c_strlen(insn_line));
        draw_text(40, 368, 1, 0xFF86EFACu, insn_line);
        draw_text(40, 390, 1, info->rootfs_present ? 0xFF4ADE80u : 0xFFFBBF24u,
                  info->rootfs_present ? "15G77 ROOTFS + DYLD CACHE: OK" : "15G77 ROOTFS: PENDING");
        draw_text(40, 408, 1, 0xFF94A3B8u, "TAP ANY ICON TO LAUNCH APP");

        /* Bottom Dock */
        fill_round_rect(14, 574, PT_W - 28, 78, 24, 0xFF28415Eu);
        uint32_t dock_cols[4] = { 0xFF0A84FFu, 0xFF30D158u, 0xFF5E5CE6u, 0xFF64748Bu };
        const char *dock_lbl[4] = { "FTM", "FLD", "PRT", "SET" };
        for (int i = 0; i < 4; i++) {
            int dx = 28 + i * 86;
            int dw = (int)c_strlen(dock_lbl[i]) * 12 - 2;
            fill_round_rect(dx, 584, 58, 58, 14, dock_cols[i]);
            draw_text(dx + (58 - dw) / 2, 606, 2, 0xFFFFFFFFu, dock_lbl[i]);
        }
        return;
    }

    /* White iOS 11 Settings / Detail navigation shell */
    fill_rect(0, 0, PT_W, PT_H, 0xFFF2F2F7u);
    fill_rect(0, 0, PT_W, 74, 0xFFF8F8FAu);
    fill_rect(0, 74, PT_W, 1, 0xFFD1D1D6u);
    draw_status_bar(t, 1);
    draw_text(14, 44, 2, 0xFF007AFFu, "< HOME");

    if (screen == 2) {
        draw_text_centered(44, 2, 0xFF111111u, "ABOUT");
        fill_round_rect(16, 94, PT_W - 32, 340, 12, 0xFFFFFFFFu);

        char mem_s[32], cpu_s[32], page_s[32], fam_s[32];
        u64_to_dec(info->mem_mb, mem_s);
        u64_to_dec(info->ncpu, cpu_s);
        u64_to_dec(info->pagesize, page_s);
        u32_to_hex(info->cpufamily, fam_s);

        const char *labels[9] = {
            "NAME", "MODEL", "BOARD", "IOS VERSION", "BUILD",
            "KERNEL", "CPU CORES", "MEMORY MB", "CPU FAMILY"
        };
        const char *values[9] = {
            "IPHONE 8", info->machine, info->model, info->os_ver, info->build,
            info->kernel, cpu_s, mem_s, fam_s
        };
        for (int i = 0; i < 9; i++) {
            int ry = 108 + i * 36;
            draw_text(28, ry, 1, 0xFF111111u, labels[i]);
            draw_text(165, ry, 1, 0xFF64748Bu, values[i]);
            if (i < 8) fill_rect(28, ry + 22, PT_W - 56, 1, 0xFFE5E5EAu);
        }

        fill_round_rect(16, 454, PT_W - 32, 92, 12, 0xFFFFFFFFu);
        draw_text(28, 468, 1, 0xFF111111u, "PAGE SIZE (BYTES):");
        draw_text(185, 468, 1, 0xFF007AFFu, page_s);
        draw_text(28, 496, 1, 0xFF111111u, "ROOTFS 15G77:");
        draw_text(185, 496, 1, info->rootfs_present ? 0xFF16A34Au : 0xFFD97706u,
                  info->rootfs_present ? "INSTALLED" : "NOT FOUND");
        draw_text(28, 520, 1, 0xFF64748Bu, "QUERIED VIA DARWIN SVC #0X80");
    } else if (screen == 3) {
        draw_text_centered(44, 2, 0xFF111111u, "DYLD PROBE");
        fill_round_rect(16, 94, PT_W - 32, 48, 12, 0xFF007AFFu);
        draw_text_centered(111, 2, 0xFFFFFFFFu, "RUN STOCK /SBIN/LAUNCHD");

        fill_round_rect(16, 160, PT_W - 32, 460, 12, 0xFF0F172Au);
        draw_text(28, 178, 1, 0xFF38BDF8u, "STOCK IPHONE 8 15G77 DYLD TRACE:");
        draw_text_wrapped(28, 202, PT_W - 56, 608, 1, 0xFFE2E8F0u, info->probe_text);
    } else if (screen == 4) {
        draw_text_centered(44, 2, 0xFF111111u, "A11 BENCH");
        fill_round_rect(16, 94, PT_W - 32, 48, 12, 0xFFF97316u);
        draw_text_centered(111, 2, 0xFFFFFFFFu, "RUN ARM64 LOOP BENCH");

        fill_round_rect(16, 162, PT_W - 32, 180, 12, 0xFFFFFFFFu);
        char res_s[32], ins_s[32];
        u64_to_dec(info->bench_result, res_s);
        u64_to_dec(info->bench_insns, ins_s);
        draw_text(28, 184, 1, 0xFF111111u, "CHECKSUM (ARM64 64-BIT):");
        draw_text(28, 204, 2, 0xFF007AFFu, res_s);
        draw_text(28, 246, 1, 0xFF111111u, "EXECUTED AARCH64 INSNS:");
        draw_text(28, 266, 2, 0xFF16A34Au, ins_s);
    }
}

static void run_arm64_bench(DeviceInfo *info) {
    HostTime t0, t1;
    hypercall(4, (uint64_t)&t0, 0, 0);
    uint64_t acc = 0x123456789abcdef0ULL;
    for (uint64_t i = 1; i <= 50000; i++) {
        acc = (acc ^ (i * 2654435761ULL)) + ((acc >> 7) | (acc << 57));
    }
    hypercall(4, (uint64_t)&t1, 0, 0);
    info->bench_result = acc & 0xFFFFFFFFULL;
    info->bench_insns = t1.executed - t0.executed;
}

typedef struct {
    uint32_t kind;
    uint32_t phase;
    float x;
    float y;
} InputEvent;

void _start(void) {
    DeviceInfo info;
    collect_device_info(&info);

    int screen = (hypercall(15, 0, 0, 0) != 0) ? 1 : 0; // 0=Lock Screen, 1=Home Screen
    int dirty = 1;
    HostTime ht;
    uint32_t last_sec = 99;

    while (1) {
        hypercall(4, (uint64_t)&ht, 0, 0);
        if (ht.sec != last_sec) {
            last_sec = ht.sec;
            dirty = 1;
        }

        InputEvent ev;
        while (hypercall(2, (uint64_t)&ev, 0, 0) == 1) {
            if (ev.kind == 2) {
                /* Home button: unlock from lock screen, or return to Home from any app */
                screen = 1;
                dirty = 1;
                continue;
            }
            if (ev.kind == 1 && ev.phase == 6) {
                /* Touch Up */
                float x = ev.x, y = ev.y;
                if (screen == 0) {
                    if (y >= 500.0f) {
                        screen = 1;
                        dirty = 1;
                    }
                } else if (screen == 1) {
                    if (y >= 58.0f && y <= 148.0f) {
                        /* Row 1: Genuine Stock iOS 11 (15G77) UIKit Apps */
                        if (x < 102.0f) {
                            hypercall(14, (uint64_t)"ftminternal", 0, 0);
                        } else if (x < 188.0f) {
                            hypercall(14, (uint64_t)"fieldtest", 0, 0);
                        } else if (x < 274.0f) {
                            hypercall(14, (uint64_t)"printcenter", 0, 0);
                        } else {
                            hypercall(14, (uint64_t)"iadoptout", 0, 0);
                        }
                    } else if (y >= 156.0f && y <= 246.0f) {
                        /* Row 2: System & A11 Hardware Tools */
                        if (x < 102.0f) {
                            collect_device_info(&info);
                            screen = 2;
                            dirty = 1;
                        } else if (x < 188.0f) {
                            screen = 3;
                            dirty = 1;
                        } else if (x < 274.0f) {
                            run_arm64_bench(&info);
                            screen = 4;
                            dirty = 1;
                        } else {
                            collect_device_info(&info);
                            screen = 2;
                            dirty = 1;
                        }
                    } else if (y >= 570.0f) {
                        /* Bottom Dock shortcuts */
                        if (x < 102.0f) {
                            hypercall(14, (uint64_t)"ftminternal", 0, 0);
                        } else if (x < 188.0f) {
                            hypercall(14, (uint64_t)"fieldtest", 0, 0);
                        } else if (x < 274.0f) {
                            hypercall(14, (uint64_t)"printcenter", 0, 0);
                        } else {
                            collect_device_info(&info);
                            screen = 2;
                            dirty = 1;
                        }
                    }
                } else {
                    if (y < 76.0f && x < 120.0f) {
                        screen = 1;
                        dirty = 1;
                    } else if (screen == 3 && y >= 90.0f && y <= 148.0f) {
                        hypercall(5, (uint64_t)"/sbin/launchd", (uint64_t)info.probe_text, sizeof(info.probe_text));
                        dirty = 1;
                    } else if (screen == 4 && y >= 90.0f && y <= 148.0f) {
                        run_arm64_bench(&info);
                        dirty = 1;
                    }
                }
            }
        }

        if (dirty) {
            render_screen(screen, &ht, &info);
            hypercall(1, (uint64_t)g_fb, FB_W, FB_H);
            dirty = 0;
        } else {
            hypercall(3, 0, 0, 0);
        }
    }
}

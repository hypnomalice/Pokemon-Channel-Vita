// Procedural anti-aliased PlayStation Vita button glyph replacement for Pokemon Channel (USA GPAE01).
// Hooks into gx::texture_lookup() once per matched GameCube UI texture hash (zero runtime overhead).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

static inline uint32_t pack_rgba(uint32_t r, uint32_t g, uint32_t b, uint32_t a) {
    return (r & 0xFFu) | ((g & 0xFFu) << 8) | ((b & 0xFFu) << 16) | ((a & 0xFFu) << 24);
}

static inline void blend_px(uint32_t* buf, uint32_t w, uint32_t h, int x, int y,
                            float r, float g, float b, float a) {
    if (x < 0 || y < 0 || (uint32_t)x >= w || (uint32_t)y >= h || a <= 0.001f) return;
    if (a >= 0.999f) {
        buf[(uint32_t)y * w + (uint32_t)x] = pack_rgba((uint32_t)r, (uint32_t)g, (uint32_t)b, 255u);
        return;
    }
    const uint32_t dst = buf[(uint32_t)y * w + (uint32_t)x];
    const float dr = (float)(dst & 0xFFu);
    const float dg = (float)((dst >> 8) & 0xFFu);
    const float db = (float)((dst >> 16) & 0xFFu);
    const float da = (float)((dst >> 24) & 0xFFu) / 255.0f;
    const float out_a = a + da * (1.0f - a);
    if (out_a <= 0.001f) {
        buf[(uint32_t)y * w + (uint32_t)x] = 0u;
        return;
    }
    const float inv = 1.0f / out_a;
    const float rr = (r * a + dr * da * (1.0f - a)) * inv;
    const float gg = (g * a + dg * da * (1.0f - a)) * inv;
    const float bb = (b * a + db * da * (1.0f - a)) * inv;
    buf[(uint32_t)y * w + (uint32_t)x] = pack_rgba(
        (uint32_t)std::clamp((int)std::lround(rr), 0, 255),
        (uint32_t)std::clamp((int)std::lround(gg), 0, 255),
        (uint32_t)std::clamp((int)std::lround(bb), 0, 255),
        (uint32_t)std::clamp((int)std::lround(out_a * 255.0f), 0, 255));
}

static inline float smoothstep(float e0, float e1, float x) {
    float t = std::clamp((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

static inline float dist_seg(float px, float py, float ax, float ay, float bx, float by) {
    const float vx = bx - ax, vy = by - ay;
    const float wx = px - ax, wy = py - ay;
    const float c1 = vx * wx + vy * wy;
    if (c1 <= 0.0f) return std::sqrt(wx * wx + wy * wy);
    const float c2 = vx * vx + vy * vy;
    if (c2 <= c1) {
        const float dx = px - bx, dy = py - by;
        return std::sqrt(dx * dx + dy * dy);
    }
    const float t = c1 / c2;
    const float dx = px - (ax + t * vx), dy = py - (ay + t * vy);
    return std::sqrt(dx * dx + dy * dy);
}

enum class VitaFaceBtn { Cross, Circle, Square, Triangle };

// Draws a glossy dark charcoal PS Vita face button with colored PlayStation symbol.
static void draw_vita_face_btn(uint32_t* buf, uint32_t w, uint32_t h,
                               float cx, float cy, float radius, VitaFaceBtn kind) {
    const int x0 = std::max(0, (int)std::floor(cx - radius - 2.0f));
    const int y0 = std::max(0, (int)std::floor(cy - radius - 2.0f));
    const int x1 = std::min((int)w - 1, (int)std::ceil(cx + radius + 2.0f));
    const int y1 = std::min((int)h - 1, (int)std::ceil(cy + radius + 2.0f));

    float sr = 92.0f, sg = 174.0f, sb = 255.0f; // Cross blue
    if (kind == VitaFaceBtn::Circle)        { sr = 255.0f; sg =  90.0f; sb = 110.0f; }
    else if (kind == VitaFaceBtn::Square)   { sr = 238.0f; sg = 124.0f; sb = 238.0f; }
    else if (kind == VitaFaceBtn::Triangle) { sr =  72.0f; sg = 232.0f; sb = 166.0f; }

    const float sym_r = radius * 0.50f;
    const float stroke = std::max(1.6f, radius * 0.135f);

    for (int y = y0; y <= y1; y++) {
        for (int x = x0; x <= x1; x++) {
            const float dx = ((float)x + 0.5f) - cx;
            const float dy = ((float)y + 0.5f) - cy;
            const float d  = std::sqrt(dx * dx + dy * dy);
            if (d > radius + 1.5f) continue;

            const float alpha = 1.0f - smoothstep(radius - 0.8f, radius + 0.8f, d);
            // Outer black border + glossy charcoal body + subtle top specular
            const float rim = smoothstep(radius - 2.6f, radius - 1.2f, d);
            const float inner_rim = smoothstep(radius - 4.0f, radius - 2.5f, d) * (1.0f - rim);
            const float gloss = std::max(0.0f, (-dy / radius) * 0.45f + 0.25f) * (1.0f - d / radius);
            float br = 30.0f + gloss * 52.0f + inner_rim * 38.0f;
            float bg = 34.0f + gloss * 56.0f + inner_rim * 42.0f;
            float bb = 44.0f + gloss * 66.0f + inner_rim * 50.0f;
            br *= (1.0f - rim * 0.82f);
            bg *= (1.0f - rim * 0.82f);
            bb *= (1.0f - rim * 0.82f);

            // Signed distance to PlayStation symbol
            float sd = 1e6f;
            if (kind == VitaFaceBtn::Cross) {
                const float k = sym_r * 0.82f;
                float d1 = dist_seg(dx, dy, -k, -k,  k,  k);
                float d2 = dist_seg(dx, dy, -k,  k,  k, -k);
                sd = std::min(d1, d2);
            } else if (kind == VitaFaceBtn::Circle) {
                sd = std::fabs(d - sym_r * 0.88f);
            } else if (kind == VitaFaceBtn::Square) {
                const float k = sym_r * 0.78f;
                float d1 = dist_seg(dx, dy, -k, -k,  k, -k);
                float d2 = dist_seg(dx, dy,  k, -k,  k,  k);
                float d3 = dist_seg(dx, dy,  k,  k, -k,  k);
                float d4 = dist_seg(dx, dy, -k,  k, -k, -k);
                sd = std::min(std::min(d1, d2), std::min(d3, d4));
            } else {
                const float ty = -sym_r * 0.92f;
                const float by =  sym_r * 0.72f;
                const float bx =  sym_r * 0.92f;
                float d1 = dist_seg(dx, dy, 0.0f, ty,  bx, by);
                float d2 = dist_seg(dx, dy,  bx,  by, -bx, by);
                float d3 = dist_seg(dx, dy, -bx,  by, 0.0f, ty);
                sd = std::min(std::min(d1, d2), d3);
            }
            const float sym_cov = 1.0f - smoothstep(stroke - 0.7f, stroke + 0.7f, sd);
            const float fr = br * (1.0f - sym_cov) + sr * sym_cov;
            const float fg = bg * (1.0f - sym_cov) + sg * sym_cov;
            const float fb = bb * (1.0f - sym_cov) + sb * sym_cov;
            blend_px(buf, w, h, x, y, fr, fg, fb, alpha);
        }
    }
}

// Compact 5x7 uppercase bitmap font for SELECT / START / Help overlay
static const uint8_t* glyph_5x7(char ch) {
    static const uint8_t kSpace[7] = {0,0,0,0,0,0,0};
    static const uint8_t kA[7] = {0x0E,0x11,0x11,0x1F,0x11,0x11,0x11};
    static const uint8_t kB[7] = {0x1E,0x11,0x11,0x1E,0x11,0x11,0x1E};
    static const uint8_t kC[7] = {0x0E,0x11,0x10,0x10,0x10,0x11,0x0E};
    static const uint8_t kD[7] = {0x1E,0x11,0x11,0x11,0x11,0x11,0x1E};
    static const uint8_t kE[7] = {0x1F,0x10,0x10,0x1E,0x10,0x10,0x1F};
    static const uint8_t kF[7] = {0x1F,0x10,0x10,0x1E,0x10,0x10,0x10};
    static const uint8_t kG[7] = {0x0E,0x11,0x10,0x17,0x11,0x11,0x0E};
    static const uint8_t kH[7] = {0x11,0x11,0x11,0x1F,0x11,0x11,0x11};
    static const uint8_t kI[7] = {0x0E,0x04,0x04,0x04,0x04,0x04,0x0E};
    static const uint8_t kK[7] = {0x11,0x12,0x14,0x18,0x14,0x12,0x11};
    static const uint8_t kL[7] = {0x10,0x10,0x10,0x10,0x10,0x10,0x1F};
    static const uint8_t kM[7] = {0x11,0x1B,0x15,0x15,0x11,0x11,0x11};
    static const uint8_t kN[7] = {0x11,0x19,0x15,0x13,0x11,0x11,0x11};
    static const uint8_t kO[7] = {0x0E,0x11,0x11,0x11,0x11,0x11,0x0E};
    static const uint8_t kP[7] = {0x1E,0x11,0x11,0x1E,0x10,0x10,0x10};
    static const uint8_t kQ[7] = {0x0E,0x11,0x11,0x11,0x15,0x12,0x0D};
    static const uint8_t kR[7] = {0x1E,0x11,0x11,0x1E,0x14,0x12,0x11};
    static const uint8_t kS[7] = {0x0F,0x10,0x10,0x0E,0x01,0x01,0x1E};
    static const uint8_t kT[7] = {0x1F,0x04,0x04,0x04,0x04,0x04,0x04};
    static const uint8_t kU[7] = {0x11,0x11,0x11,0x11,0x11,0x11,0x0E};
    static const uint8_t kV[7] = {0x11,0x11,0x11,0x11,0x11,0x0A,0x04};
    static const uint8_t kW[7] = {0x11,0x11,0x11,0x15,0x15,0x1B,0x11};
    static const uint8_t kX[7] = {0x11,0x11,0x0A,0x04,0x0A,0x11,0x11};
    static const uint8_t kY[7] = {0x11,0x11,0x0A,0x04,0x04,0x04,0x04};
    static const uint8_t kZ[7] = {0x1F,0x01,0x02,0x04,0x08,0x10,0x1F};
    static const uint8_t kCol[7] = {0x00,0x04,0x04,0x00,0x04,0x04,0x00};
    static const uint8_t kSl[7]  = {0x01,0x02,0x02,0x04,0x08,0x08,0x10};
    static const uint8_t kDsh[7] = {0x00,0x00,0x00,0x1F,0x00,0x00,0x00};
    static const uint8_t kPls[7] = {0x00,0x04,0x04,0x1F,0x04,0x04,0x00};
    if (ch >= 'a' && ch <= 'z') ch = (char)(ch - 'a' + 'A');
    switch (ch) {
    case 'A': return kA; case 'B': return kB; case 'C': return kC; case 'D': return kD;
    case 'E': return kE; case 'F': return kF; case 'G': return kG; case 'H': return kH;
    case 'I': return kI; case 'K': return kK; case 'L': return kL; case 'M': return kM;
    case 'N': return kN; case 'O': return kO; case 'P': return kP; case 'Q': return kQ;
    case 'R': return kR; case 'S': return kS; case 'T': return kT; case 'U': return kU;
    case 'V': return kV; case 'W': return kW; case 'X': return kX; case 'Y': return kY;
    case 'Z': return kZ; case ':': return kCol; case '/': return kSl; case '-': return kDsh;
    case '+': return kPls; default: return kSpace;
    }
}

static void draw_text(uint32_t* buf, uint32_t w, uint32_t h, int x0, int y0, int scale,
                      const char* txt, float r, float g, float b, bool shadow = true) {
    int cx = x0;
    for (const char* p = txt; *p; p++) {
        const uint8_t* gbm = glyph_5x7(*p);
        for (int row = 0; row < 7; row++) {
            for (int col = 0; col < 5; col++) {
                if ((gbm[row] & (1u << (4 - col))) == 0u) continue;
                for (int sy = 0; sy < scale; sy++) {
                    for (int sx = 0; sx < scale; sx++) {
                        int px = cx + col * scale + sx;
                        int py = y0 + row * scale + sy;
                        if (shadow) blend_px(buf, w, h, px + 1, py + 1, 0, 0, 0, 0.85f);
                        blend_px(buf, w, h, px, py, r, g, b, 1.0f);
                    }
                }
            }
        }
        cx += 6 * scale;
    }
}

static void draw_vita_pill(uint32_t* buf, uint32_t w, uint32_t h,
                           float cx, float cy, float half_w, float half_h,
                           const char* label, int scale = 2) {
    const float rad = half_h;
    const float flat = std::max(0.0f, half_w - rad);
    const int x0 = std::max(0, (int)std::floor(cx - half_w - 2.0f));
    const int y0 = std::max(0, (int)std::floor(cy - half_h - 2.0f));
    const int x1 = std::min((int)w - 1, (int)std::ceil(cx + half_w + 2.0f));
    const int y1 = std::min((int)h - 1, (int)std::ceil(cy + half_h + 2.0f));
    for (int y = y0; y <= y1; y++) {
        for (int x = x0; x <= x1; x++) {
            const float dx = std::fabs(((float)x + 0.5f) - cx);
            const float dy = ((float)y + 0.5f) - cy;
            const float ex = std::max(0.0f, dx - flat);
            const float d  = std::sqrt(ex * ex + dy * dy);
            if (d > rad + 1.5f) continue;
            const float alpha = 1.0f - smoothstep(rad - 0.8f, rad + 0.8f, d);
            const float rim   = smoothstep(rad - 2.2f, rad - 0.8f, d);
            const float gloss = std::max(0.0f, (-dy / rad) * 0.4f + 0.25f);
            float br = (28.0f + gloss * 48.0f) * (1.0f - rim * 0.65f) + rim * 120.0f;
            float bg = (32.0f + gloss * 52.0f) * (1.0f - rim * 0.65f) + rim * 130.0f;
            float bb = (42.0f + gloss * 62.0f) * (1.0f - rim * 0.65f) + rim * 145.0f;
            blend_px(buf, w, h, x, y, br, bg, bb, alpha);
        }
    }
    const int tw = (int)std::strlen(label) * 6 * scale - scale;
    const int th = 7 * scale;
    draw_text(buf, w, h, (int)std::lround(cx - tw * 0.5f), (int)std::lround(cy - th * 0.5f),
              scale, label, 240.0f, 246.0f, 255.0f, true);
}

// Fill a rectangular area by copying clean background tile samples from an unoccluded region.
static void fill_blue_grid_rect(uint32_t* buf, uint32_t w, uint32_t h,
                                int x0, int y0, int x1, int y1, int src_x0, int src_y0, int tile_w, int tile_h) {
    for (int y = std::max(0, y0); y < std::min((int)h, y1); y++) {
        for (int x = std::max(0, x0); x < std::min((int)w, x1); x++) {
            const int sx = src_x0 + ((x - x0) % tile_w);
            const int sy = src_y0 + ((y - y0) % tile_h);
            buf[(uint32_t)y * w + (uint32_t)x] = buf[(uint32_t)sy * w + (uint32_t)sx];
        }
    }
}

static void fill_solid_rect(uint32_t* buf, uint32_t w, uint32_t h,
                            int x0, int y0, int x1, int y1, uint32_t col) {
    for (int y = std::max(0, y0); y < std::min((int)h, y1); y++) {
        for (int x = std::max(0, x0); x < std::min((int)w, x1); x++) {
            buf[(uint32_t)y * w + (uint32_t)x] = col;
        }
    }
}

static void draw_vita_stick_64(uint32_t* buf, uint32_t w, uint32_t h) {
    std::memset(buf, 0, w * h * 4u);
    const float cx = w * 0.5f, cy = h * 0.5f, R = 29.0f;
    for (uint32_t y = 0; y < h; y++) {
        for (uint32_t x = 0; x < w; x++) {
            const float dx = ((float)x + 0.5f) - cx;
            const float dy = ((float)y + 0.5f) - cy;
            const float d  = std::sqrt(dx * dx + dy * dy);
            if (d > R + 1.5f) continue;
            const float a = 1.0f - smoothstep(R - 0.8f, R + 0.8f, d);
            // Outer ring (matte dark charcoal) + concave thumb well + subtle top highlight
            float v = 34.0f;
            if (d > 23.0f) {
                v = 56.0f + (-dy / R) * 26.0f;
            } else if (d > 19.5f) {
                v = 86.0f + (-dy / R) * 32.0f; // raised rubber rim
            } else {
                v = 24.0f + (dy / 19.5f) * 16.0f + (d / 19.5f) * 14.0f; // concave dish
            }
            const float edge = smoothstep(R - 2.0f, R - 0.5f, d);
            v *= (1.0f - edge * 0.7f);
            blend_px(buf, w, h, (int)x, (int)y, v, v * 1.04f, v * 1.14f, a);
        }
    }
}

static void draw_vita_shoulder_57x48(uint32_t* buf, uint32_t w, uint32_t h) {
    std::memset(buf, 0, w * h * 4u);
    // Sleek dark Vita shoulder bumper silhouette matching the original trigger curve
    for (uint32_t y = 0; y < h; y++) {
        for (uint32_t x = 0; x < w; x++) {
            const float nx = ((float)x + 0.5f) / (float)w; // 0..1
            const float ny = ((float)y + 0.5f) / (float)h; // 0..1
            // Curved shoulder bumper top & bottom profile
            const float top_y = 0.16f + 0.42f * (1.0f - nx) * (1.0f - nx);
            const float bot_y = 0.72f + 0.14f * (1.0f - nx);
            if (nx < 0.08f || nx > 0.94f || ny < top_y - 0.04f || ny > bot_y + 0.04f) continue;
            const float d_top = ny - top_y;
            const float d_bot = bot_y - ny;
            const float d_l   = nx - 0.10f;
            const float d_r   = 0.92f - nx;
            const float d_in  = std::min(std::min(d_top, d_bot), std::min(d_l, d_r));
            const float a     = smoothstep(-0.02f, 0.04f, d_in);
            if (a <= 0.01f) continue;
            const float rim   = 1.0f - smoothstep(0.02f, 0.10f, d_in);
            const float spec  = std::max(0.0f, 1.0f - std::fabs(d_top - 0.08f) * 8.0f);
            float r = 46.0f + spec * 75.0f + rim * 50.0f;
            float g = 52.0f + spec * 80.0f + rim * 55.0f;
            float b = 64.0f + spec * 90.0f + rim * 65.0f;
            blend_px(buf, w, h, (int)x, (int)y, r, g, b, a);
        }
    }
}

static void patch_pmini_keyassign_640x480(uint32_t* buf, uint32_t w, uint32_t h) {
    // Cleanly replace the right-side GameCube controller + bottom GC text with PS Vita controls!
    // Sample the clean teal background grid from top-right (x=460..500, y=10..50, 20px grid pitch).
    fill_blue_grid_rect(buf, w, h, 220, 215, 625, 422, 460, 10, 40, 40);
    fill_blue_grid_rect(buf, w, h, 10, 422, 630, 476, 460, 10, 40, 40);

    // Draw clean translucent dark-glass PS Vita control legend card on the right
    const int bx0 = 250, by0 = 224, bx1 = 616, by1 = 414;
    for (int y = by0; y < by1; y++) {
        for (int x = bx0; x < bx1; x++) {
            const bool border = (x < bx0 + 2 || x >= bx1 - 2 || y < by0 + 2 || y >= by1 - 2);
            if (border) blend_px(buf, w, h, x, y, 110, 195, 255, 0.95f);
            else        blend_px(buf, w, h, x, y, 16, 24, 40, 0.88f);
        }
    }
    draw_text(buf, w, h, bx0 + 16, by0 + 12, 2, "PS VITA CONTROLS", 255, 232, 110);
    draw_text(buf, w, h, bx0 + 16, by0 + 44, 2, "R / SELECT : C BUTTON", 215, 175, 255);
    draw_text(buf, w, h, bx0 + 16, by0 + 72, 2, "CROSS      : A BUTTON", 115, 210, 255);
    draw_text(buf, w, h, bx0 + 16, by0 + 100, 2, "CIRCLE     : B BUTTON", 255, 130, 145);
    draw_text(buf, w, h, bx0 + 16, by0 + 128, 2, "START      : POWER", 235, 240, 250);
    draw_text(buf, w, h, bx0 + 16, by0 + 156, 2, "L / R-STK  : SHAKE", 130, 240, 190);

    // Bottom bar with native Vita Square & Triangle button glyphs
    draw_vita_face_btn(buf, w, h, 42.0f, 449.0f, 16.0f, VitaFaceBtn::Square);
    draw_text(buf, w, h, 66, 442, 2, ": ZOOM IN / OUT", 245, 250, 255);
    draw_vita_face_btn(buf, w, h, 392.0f, 449.0f, 16.0f, VitaFaceBtn::Triangle);
    draw_text(buf, w, h, 416, 442, 2, ": EXIT", 245, 250, 255);
}

// Synthesize the Pokemon Mini blue grid background cleanly (avoids sampling overlapping text)
static void fill_pmini_blue_grid(uint32_t* buf, uint32_t w, uint32_t h,
                                 int x0, int y0, int x1, int y1) {
    for (int y = std::max(0, y0); y < std::min((int)h, y1); y++) {
        for (int x = std::max(0, x0); x < std::min((int)w, x1); x++) {
            const bool grid = ((x % 12) == 0) || ((y % 12) == 0);
            buf[(uint32_t)y * w + (uint32_t)x] = grid
                ? pack_rgba(148u, 192u, 248u, 255u)
                : pack_rgba( 76u, 144u, 232u, 255u);
        }
    }
}

// Monochrome white-alpha helpers for FONTbfn1 I4 inline dialog button icons (32x44 cells on 64x1024 sheets)
static void set_i4_px(uint32_t* buf, uint32_t w, uint32_t h, int x, int y, float alpha) {
    if (x < 0 || y < 0 || (uint32_t)x >= w || (uint32_t)y >= h) return;
    const uint32_t v = (uint32_t)std::clamp((int)std::lround(alpha * 255.0f), 0, 255);
    buf[(uint32_t)y * w + (uint32_t)x] = pack_rgba(v, v, v, v);
}

static void clear_bfn_cell(uint32_t* buf, uint32_t w, uint32_t h, int x0, int y0, int cw, int ch) {
    for (int y = y0; y < y0 + ch && y < (int)h; y++) {
        for (int x = x0; x < x0 + cw && x < (int)w; x++) {
            buf[(uint32_t)y * w + (uint32_t)x] = 0u;
        }
    }
}

static void draw_bfn_face_btn(uint32_t* buf, uint32_t w, uint32_t h,
                              int cell_x, int cell_y, VitaFaceBtn kind) {
    clear_bfn_cell(buf, w, h, cell_x, cell_y, 32, 44);
    const float cx = (float)cell_x + 16.0f;
    const float cy = (float)cell_y + 22.0f;
    const float R = 13.5f;
    const float sym_r = 7.4f;
    const float stroke = 1.95f;
    for (int y = cell_y; y < cell_y + 44; y++) {
        for (int x = cell_x; x < cell_x + 32; x++) {
            const float dx = ((float)x + 0.5f) - cx;
            const float dy = ((float)y + 0.5f) - cy;
            const float d  = std::sqrt(dx * dx + dy * dy);
            if (d > R + 1.5f) continue;
            const float outer = 1.0f - smoothstep(R - 0.8f, R + 0.8f, d);
            float sd = 1e6f;
            if (kind == VitaFaceBtn::Cross) {
                const float k = sym_r * 0.82f;
                sd = std::min(dist_seg(dx, dy, -k, -k, k, k), dist_seg(dx, dy, -k, k, k, -k));
            } else if (kind == VitaFaceBtn::Circle) {
                sd = std::fabs(d - sym_r * 0.88f);
            } else if (kind == VitaFaceBtn::Square) {
                const float k = sym_r * 0.78f;
                sd = std::min(std::min(dist_seg(dx, dy, -k, -k, k, -k), dist_seg(dx, dy, k, -k, k, k)),
                              std::min(dist_seg(dx, dy, k, k, -k, k), dist_seg(dx, dy, -k, k, -k, -k)));
            } else {
                const float ty = -sym_r * 0.90f, by = sym_r * 0.72f, bx = sym_r * 0.90f;
                sd = std::min(std::min(dist_seg(dx, dy, 0.0f, ty, bx, by), dist_seg(dx, dy, bx, by, -bx, by)),
                              dist_seg(dx, dy, -bx, by, 0.0f, ty));
            }
            const float cut = 1.0f - smoothstep(stroke - 0.6f, stroke + 0.6f, sd);
            set_i4_px(buf, w, h, x, y, outer * (1.0f - cut * 0.92f));
        }
    }
}

static void draw_bfn_text_cutout(uint32_t* buf, uint32_t w, uint32_t h,
                                 int x0, int y0, int scale, const char* s) {
    int cx = x0;
    for (const char* p = s; *p; p++) {
        const uint8_t* rows = glyph_5x7(*p);
        for (int ry = 0; ry < 7; ry++) {
            for (int rx = 0; rx < 5; rx++) {
                if (rows[ry] & (1u << (4 - rx))) {
                    for (int sy = 0; sy < scale; sy++) {
                        for (int sx = 0; sx < scale; sx++) {
                            set_i4_px(buf, w, h, cx + rx * scale + sx, y0 + ry * scale + sy, 0.06f);
                        }
                    }
                }
            }
        }
        cx += 6 * scale;
    }
}

static void draw_bfn_pill(uint32_t* buf, uint32_t w, uint32_t h,
                          int x0, int y0, int cw, int ch,
                          float cx, float cy, float rx, float ry,
                          const char* label) {
    clear_bfn_cell(buf, w, h, x0, y0, cw, ch);
    for (int y = y0; y < y0 + ch; y++) {
        for (int x = x0; x < x0 + cw; x++) {
            const float dx = std::fabs(((float)x + 0.5f) - cx);
            const float dy = std::fabs(((float)y + 0.5f) - cy);
            const float inner_x = std::max(0.0f, rx - ry);
            const float qx = std::max(0.0f, dx - inner_x);
            const float d  = std::sqrt(qx * qx + dy * dy);
            if (d > ry + 1.5f) continue;
            const float a = 1.0f - smoothstep(ry - 0.8f, ry + 0.8f, d);
            set_i4_px(buf, w, h, x, y, a);
        }
    }
    const int len = (int)std::strlen(label);
    const int tw = len * 6 - 1;
    draw_bfn_text_cutout(buf, w, h, (int)std::lround(cx - tw * 0.5f), (int)std::lround(cy - 3.5f), 1, label);
}

static void draw_bfn_stick(uint32_t* buf, uint32_t w, uint32_t h, int cell_x, int cell_y) {
    clear_bfn_cell(buf, w, h, cell_x, cell_y, 32, 44);
    const float cx = (float)cell_x + 16.0f, cy = (float)cell_y + 22.0f, R = 13.5f;
    for (int y = cell_y; y < cell_y + 44; y++) {
        for (int x = cell_x; x < cell_x + 32; x++) {
            const float dx = ((float)x + 0.5f) - cx;
            const float dy = ((float)y + 0.5f) - cy;
            const float d  = std::sqrt(dx * dx + dy * dy);
            if (d > R + 1.5f) continue;
            const float outer = 1.0f - smoothstep(R - 0.8f, R + 0.8f, d);
            const float ring  = 1.0f - smoothstep(1.2f, 2.2f, std::fabs(d - 8.2f));
            const float v = (d < 7.0f) ? 0.45f : (0.95f - ring * 0.65f);
            set_i4_px(buf, w, h, x, y, outer * v);
        }
    }
}

static void patch_bfn_sheet2(uint32_t* buf, uint32_t w, uint32_t h) {
    // Row 2 (cols 0..1 = full 64px width): wide GC [Z] -> Vita [SELECT] pill
    draw_bfn_pill(buf, w, h, 0, 2 * 44, 64, 44, 32.0f, 2 * 44 + 22.0f, 28.0f, 11.0f, "SELECT");
    // Row 19 col 0: GC (X) -> Vita Square
    draw_bfn_face_btn(buf, w, h, 0, 19 * 44, VitaFaceBtn::Square);
    // Row 20 col 0: GC Stick -> Vita Stick
    draw_bfn_stick(buf, w, h, 0, 20 * 44);
    // Row 20 col 1: GC (Y) -> Vita Triangle
    draw_bfn_face_btn(buf, w, h, 32, 20 * 44, VitaFaceBtn::Triangle);
    // Row 21 col 0: left half of START/PAUSE -> Vita START pill
    draw_bfn_pill(buf, w, h, 0, 21 * 44, 32, 44, 16.0f, 21 * 44 + 22.0f, 14.5f, 9.5f, "STRT");
    // Row 22 col 1: GC (A) -> Vita Cross
    draw_bfn_face_btn(buf, w, h, 32, 22 * 44, VitaFaceBtn::Cross);
}

static void patch_bfn_sheet3(uint32_t* buf, uint32_t w, uint32_t h) {
    // Row 2 col 0: GC (B) -> Vita Circle
    draw_bfn_face_btn(buf, w, h, 0, 2 * 44, VitaFaceBtn::Circle);
    // Row 4 col 0: GC [R] -> Vita [R] pill
    draw_bfn_pill(buf, w, h, 0, 4 * 44, 32, 44, 16.0f, 4 * 44 + 22.0f, 13.5f, 10.0f, "R");
    // Row 4 col 1: small GC [Z] -> Vita [SEL] pill
    draw_bfn_pill(buf, w, h, 32, 4 * 44, 32, 44, 48.0f, 4 * 44 + 22.0f, 14.0f, 9.5f, "SEL");
    // Row 5 col 1: right half of START/PAUSE -> Vita START pill
    draw_bfn_pill(buf, w, h, 32, 5 * 44, 32, 44, 48.0f, 5 * 44 + 22.0f, 14.5f, 9.5f, "STRT");
    // Row 7 col 1: GC [L] -> Vita [L] pill
    draw_bfn_pill(buf, w, h, 32, 7 * 44, 32, 44, 48.0f, 7 * 44 + 22.0f, 13.5f, 10.0f, "L");
}

} // namespace

extern "C" int vita_widescreen_bg_kind(uint64_t hash) {
    // 1 = pch/t_pokemon_mini_cartridge_case.dat cream artwork ONLY (keep 0xB4E7A8ADCE190625 tray cutouts 4:3!)
    if (hash == 0x296BF188D382F91Bull) return 1;
    switch (hash) {
    // 2 = pch/t_pokemon_mini_bg.dat (12 unique tiled backdrop cells behind live Pokemon Mini)
    case 0x49BB84F1143648C5ull:
    case 0xF96B236D843C9932ull:
    case 0x080F23905109AD3Eull:
    case 0x85809E5CF39752DCull:
    case 0xAB49A422D1C16B3Full:
    case 0x895E2DF40355785Cull:
    case 0x1DEC476C7661F562ull:
    case 0xC8FFF6C223185F47ull:
    case 0x80764B8FB81B8D77ull:
    case 0x85C051861D2A94FBull:
    case 0x41F6A86913C961F7ull:
    case 0xFA9F8DEB59A0B5BDull:
        return 2;
    // 7 = Nice Cards album & inspect blue swirl (stretched 16:9 + activates right-edge binder extension)
    case 0xED4CF17DBD95D2A5ull: // pch/t_nicecard_stage_bg.dat
        return 7;
    // 3 = Full-16:9 stretched unique-artwork backgrounds & patterned screen transitions/wipes
    case 0xB2814F3F6886423Bull: // pch/stage_quiz_updown.dat (Quiz Wobbuffet 4x128 vertical sky gradient back wall)
    case 0x49E9D34E52E11368ull: // pch/t_report_back.dat (Report Oak backdrop; keeps Oak & UI 4:3)
    case 0x491EE1C56C6D4A45ull: // pch/t_tvguide_bg_blue.dat (Channel Guide blue backdrop; keeps channel cards 4:3)
    case 0x94E5F637CEED46D9ull: // pch/t_tvguide_bg_green.dat (Channel Guide green backdrop)
    case 0xAC08839EF9E47B37ull: // en/pch/t_tvguide_bg.dat (Channel Guide gradient backdrop)
    case 0x8ACD7E0558F410C5ull: // pch/t_tvguide_omake_bg.dat (Channel Guide / Theater omake backdrop 1..6)
    case 0x10635C0577CB86C5ull:
    case 0x7AD02A056E5AD4C5ull:
    case 0x6DCFA70510572FC5ull:
    case 0x6475E20564D538C5ull:
    case 0xDA145F054D91D4C5ull:
    case 0x4A6BE825D7F7E1E5ull: // pch/system_wipe_line.dat
    case 0x21CB742B3C057F01ull: // pch/t_wipe_ball.dat (Pokeball transition wipe)
    case 0x98F4528CBAC5212Full: // pch/t_tenki_wipe.dat
        return 3;
    // 6 = Full-16:9 stretched Pokemon Channel eyecatcher bump backgrounds
    //     (also signals render_vitagxm to stretch the 4 untextured black eyecatcher masks to 16:9)
    case 0xFC09BFA99D61DB5Eull: // pch/t_eyecatcher_bg_bikkuri.dat
    case 0xCBA91090664C3B30ull: // pch/t_eyecatcher_bg_flower.dat
    case 0x0B3D2B1BC454E57Eull: // pch/t_eyecatcher_bg_monchan.dat
    case 0xC7DBD344A5E993EAull: // pch/t_eyecatcher_bg_sky.dat
        return 6;
    // 5 = Solid-color fade textures (hash-collide with solid black/white 3D props like the TV bezel!):
    //     ONLY stretch on UI/2D cameras when the quad genuinely spans full screen width!
    case 0xCB30DC11490C5679ull: // pch/system_fade_black.dat
    case 0x89DEAA7370E4A102ull: // pch/system_fade_white.dat
    case 0xC9C60E21BC6DEABAull: // pch/t_eyecatcher_bg_white.dat
        return 5;
    // 4 = 4:3 opaque sponsor/credit/interstitial splashes (render pure-black pillarboxes to mask 3D room edges)
    case 0xB0E6243712B288FEull: // pch/system_sponsor.dat
    case 0xA1FA3E28DBA01E0Aull: // pch/t_system_credit.dat
    case 0x731CB25201898541ull: // pch/t_system_nintendo.dat
    case 0xA7F280BDAB4B5303ull: // pch/t_eyecatcher_02.dat
    case 0x280574B2A5FAB723ull: // pch/t_eyecatcher_03.dat
    case 0x18E57E39B3AA90C5ull: // pch/t_eyecatcher_04.dat
    case 0xF1EEA05948EB2C43ull: // pch/t_eyecatcher_05.dat
        return 4;
    default:
        return 0;
    }
}

extern "C" void vita_patch_button_glyph_rgba(uint64_t hash, uint32_t w, uint32_t h, uint32_t* px) {
    if (!px || w == 0u || h == 0u) return;

    // 1. pch/t_system_window_end.dat (64x64): Green GC (A) -> PS Vita Cross
    if (hash == 0x8CB4B040D2D16A16ull && w == 64u && h == 64u) {
        std::memset(px, 0, w * h * 4u);
        draw_vita_face_btn(px, w, h, 32.0f, 32.0f, 27.5f, VitaFaceBtn::Cross);
        return;
    }

    // 2. en/pch/system_b_modoru.dat (116x46): Red GC (B) Back -> PS Vita Circle + Back
    if (hash == 0x19325EF8CE8807B8ull && w == 116u && h == 46u) {
        fill_solid_rect(px, w, h, 0, 0, 46, 46, 0u);
        draw_vita_face_btn(px, w, h, 23.0f, 23.0f, 20.5f, VitaFaceBtn::Circle);
        return;
    }

    // 3. en/pch/t_pokemon_mini_xy.dat (171x147): (X):Zoom in / (Y):Exit / (X):Zoom out
    // Original text ':' starts at x=54 on rows 0/2 (narrow GC X) and x=83 on row 1 (wide GC Y ends at x=78).
    if (hash == 0x824F6C8B117A7FB8ull && w == 171u && h == 147u) {
        fill_pmini_blue_grid(px, w, h, 14,   2, 53,  47);
        fill_pmini_blue_grid(px, w, h, 10,  50, 81,  96);
        fill_pmini_blue_grid(px, w, h, 14,  99, 53, 145);
        draw_vita_face_btn(px, w, h, 33.5f,  24.5f, 16.0f, VitaFaceBtn::Square);
        draw_vita_face_btn(px, w, h, 45.5f,  73.5f, 17.5f, VitaFaceBtn::Triangle);
        draw_vita_face_btn(px, w, h, 33.5f, 122.5f, 16.0f, VitaFaceBtn::Square);
        return;
    }

    // 4. en/pch/t_pokemon_mini_z.dat (171x49): (Z):Info -> SELECT:Info
    if (hash == 0x0BB0BDE14CF56D17ull && w == 171u && h == 49u) {
        fill_pmini_blue_grid(px, w, h, 10, 4, 83, 45);
        draw_vita_pill(px, w, h, 46.0f, 24.5f, 32.0f, 12.5f, "SELECT", 1);
        return;
    }

    // 5. en/pch/t_moji_menu_kesu.dat (128x47): Name Entry (B) -> PS Vita Circle
    if (hash == 0x6D11BD31702C94C2ull && w == 128u && h == 47u) {
        const uint32_t bg = px[2u * w + 2u];
        fill_solid_rect(px, w, h, 36, 2, 92, 45, bg);
        draw_vita_face_btn(px, w, h, 64.0f, 23.5f, 18.5f, VitaFaceBtn::Circle);
        return;
    }

    // 6. en/pch/t_moji_menu_kettei.dat (128x47): Name Entry START/PAUSE -> PS Vita START pill
    if (hash == 0xCD32E5C34379AD3Bull && w == 128u && h == 47u) {
        const uint32_t bg = px[2u * w + 2u];
        fill_solid_rect(px, w, h, 14, 2, 114, 45, bg);
        draw_vita_pill(px, w, h, 64.0f, 24.0f, 40.0f, 14.0f, "START", 2);
        return;
    }

    // 7. en/pch/system_gosogoso_lever.dat (64x64): GC Control Stick -> PS Vita Stick
    if (hash == 0xA5E48F6D729B1EF0ull && w == 64u && h == 64u) {
        draw_vita_stick_64(px, w, h);
        return;
    }

    // 8. en/pch/t_anime_menu_hayaokuri/makimodosi (57x48): GC L/R trigger -> PS Vita bumper
    if (hash == 0xA2F717EC1040AA11ull && w == 57u && h == 48u) {
        draw_vita_shoulder_57x48(px, w, h);
        return;
    }

    // 9. en/pch/t_pokemon_mini_keyassign.dat (640x480): GC controller help -> PS Vita controls
    if (hash == 0xB9E5E82F0B436D2Aull && w == 640u && h == 480u) {
        patch_pmini_keyassign_640x480(px, w, h);
        return;
    }

    // 10. pch/info_abtn.dat (50x50), info_bbtn.dat (40x40), info_ybtn.dat (39x39)
    if (hash == 0xF84803EB6EAC8E3Dull && w == 50u && h == 50u) {
        std::memset(px, 0, w * h * 4u);
        draw_vita_face_btn(px, w, h, 25.0f, 25.0f, 22.0f, VitaFaceBtn::Cross);
        return;
    }
    if (hash == 0x4451A7CB467B2248ull && w == 40u && h == 40u) {
        std::memset(px, 0, w * h * 4u);
        draw_vita_face_btn(px, w, h, 20.0f, 20.0f, 18.0f, VitaFaceBtn::Circle);
        return;
    }
    if (hash == 0x58F2583C8DE1867Eull && w == 39u && h == 39u) {
        std::memset(px, 0, w * h * 4u);
        draw_vita_face_btn(px, w, h, 19.5f, 19.5f, 17.5f, VitaFaceBtn::Triangle);
        return;
    }

    // 11. Embedded FONTbfn1 inline dialog button icons (64x1024 I4 sheets 2 & 3, both game fonts)
    if ((hash == 0x812C883E9E5D4692ull || hash == 0xD4C467C9DEC9FBE0ull) && w == 64u && h == 1024u) {
        patch_bfn_sheet2(px, w, h);
        return;
    }
    if ((hash == 0x9623CEE1208AF817ull || hash == 0x581663FC54FBF96Aull) && w == 64u && h == 1024u) {
        patch_bfn_sheet3(px, w, h);
        return;
    }
}

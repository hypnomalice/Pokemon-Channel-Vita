// Native C++ HLE for hot Hudson HVQM4 video decoder & YUV->GX tile swizzle loops (Pokemon Channel USA GPAE01).
// Uses an 8-bit fast Huffman LUT, frame-hoisted bitstreams & plane state, and ARM NEON UV swizzle
// so Pichu Bros (.h4m) reaches locked 30.0 FPS on PS Vita.
#include "runtime.h"
#include "recomp.h"
#include "gx/render.h"
#include <atomic>
#include <cstdint>
#include <cstring>
#ifdef __vita__
#include <psp2/kernel/threadmgr.h>
int64_t clock_ns_until_next_event_wallclock();
#endif
#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

extern "C" {
void fn_800A92DC(CPU* c);
void fn_800A9270(CPU* c);
void fn_800AB5FC(CPU* c);
}

namespace {

static inline uint32_t bswap32(uint32_t v) { return __builtin_bswap32(v); }
static inline uint16_t bswap16(uint16_t v) { return __builtin_bswap16(v); }

static inline uint32_t ram_r32(uint32_t a) {
    uint32_t v;
    memcpy(&v, g_mem + (a & 0x01FFFFFFu), 4);
    return bswap32(v);
}
static inline uint16_t ram_r16(uint32_t a) {
    uint16_t v;
    memcpy(&v, g_mem + (a & 0x01FFFFFFu), 2);
    return bswap16(v);
}
static inline uint8_t ram_r8(uint32_t a) {
    return g_mem[a & 0x01FFFFFFu];
}
static inline void ram_w32(uint32_t a, uint32_t v) {
    v = bswap32(v);
    memcpy(g_mem + (a & 0x01FFFFFFu), &v, 4);
}
static inline void ram_w16(uint32_t a, uint16_t v) {
    v = bswap16(v);
    memcpy(g_mem + (a & 0x01FFFFFFu), &v, 2);
}

static inline const uint8_t* hvqm_clamp_tbl() {
    return g_mem + ((0x80346460u + 128u) & 0x01FFFFFFu);
}

// ---------------------------------------------------------------------------
// 8-bit Fast Huffman LUT Cache (16 slots, L1-resident 2 KB primary table)
// ---------------------------------------------------------------------------
struct HuffLutEntry {
    uint32_t val;     // decoded 32-bit symbol if is_leaf, else internal node >= 256
    uint8_t  bits;    // 1..8 bits consumed (always 8 if !is_leaf)
    uint8_t  is_leaf; // 1 = leaf, 0 = continue walking from internal node `val`
    uint16_t _pad;
};

struct HuffLut {
    uint32_t tree_addr;
    uint32_t gen;
    uint32_t stamp;
    uint32_t root_val;
    uint8_t  root_leaf;
    uint8_t  _pad[3];
    HuffLutEntry tbl[256];
    uint32_t leaf[256];
    int32_t  left[256];
    int32_t  right[256];
};

static HuffLut  g_huff_cache[16];
static uint32_t g_huff_gen = 1u;
static uint32_t g_huff_rr = 0u;
static bool     g_huff_in_frame = false;

static void fill_huff_lut_rec(HuffLut& lut, int32_t node, uint32_t prefix, uint32_t depth) {
    if (node < 256) {
        const uint32_t val = (node >= 0) ? lut.leaf[node] : 0u;
        const uint32_t span = 1u << (8u - depth);
        const HuffLutEntry e = {val, (uint8_t)depth, 1u, 0u};
        for (uint32_t i = 0; i < span; i++) lut.tbl[prefix + i] = e;
        return;
    }
    if (depth == 8u) {
        lut.tbl[prefix] = {(uint32_t)node, 8u, 0u, 0u};
        return;
    }
    const int32_t idx = (node < 512) ? (node - 256) : 0;
    fill_huff_lut_rec(lut, lut.left[idx],  prefix, depth + 1u);
    fill_huff_lut_rec(lut, lut.right[idx], prefix + (1u << (7u - depth)), depth + 1u);
}

static inline uint32_t compute_tree_stamp(const uint8_t* tmem, int32_t root) {
    const uint32_t* w = reinterpret_cast<const uint32_t*>(tmem + 8u);
    uint32_t h = (uint32_t)root * 2654435761u;
    for (uint32_t i = 0; i < 16u; i++) h = (h ^ w[i * 16u]) * 16777619u;
    if (root >= 256 && root < 512) {
        h = (h ^ w[root]) * 16777619u;
        h = (h ^ w[512 + root]) * 16777619u;
        h = (h ^ w[256]) * 16777619u;
        h = (h ^ w[512 + 256]) * 16777619u;
        const int32_t mid = 256 + ((root - 256) >> 1);
        h = (h ^ w[mid]) * 16777619u;
        h = (h ^ w[512 + mid]) * 16777619u;
    }
    return h;
}

static const HuffLut* get_huff_lut(uint32_t tree_addr) {
    if (__builtin_expect(g_huff_in_frame, 1)) {
        for (uint32_t i = 0; i < 16u; i++) {
            if (g_huff_cache[i].tree_addr == tree_addr && g_huff_cache[i].gen == g_huff_gen) {
                return &g_huff_cache[i];
            }
        }
    }
    const uint8_t* const tmem = g_mem + (tree_addr & 0x01FFFFFFu);
    uint32_t root_be;
    memcpy(&root_be, tmem + 4u, 4);
    const int32_t root = (int32_t)bswap32(root_be);
    uint32_t stamp = 0u;
    if (!g_huff_in_frame) {
        stamp = compute_tree_stamp(tmem, root);
        for (uint32_t i = 0; i < 16u; i++) {
            if (g_huff_cache[i].tree_addr == tree_addr && g_huff_cache[i].stamp == stamp) {
                return &g_huff_cache[i];
            }
        }
    }

    uint32_t slot = 16u;
    for (uint32_t i = 0; i < 16u; i++) {
        if (g_huff_cache[i].tree_addr == tree_addr) { slot = i; break; }
    }
    if (slot == 16u) {
        for (uint32_t i = 0; i < 16u; i++) {
            if (g_huff_cache[i].tree_addr == 0u || (g_huff_in_frame && g_huff_cache[i].gen != g_huff_gen)) {
                slot = i;
                break;
            }
        }
        if (slot == 16u) slot = (g_huff_rr++) & 15u;
    }

    HuffLut& lut = g_huff_cache[slot];
    lut.tree_addr = tree_addr;
    lut.gen = g_huff_gen;
    lut.stamp = g_huff_in_frame ? compute_tree_stamp(tmem, root) : stamp;
    const uint32_t* w = reinterpret_cast<const uint32_t*>(tmem + 8u);
    if (__builtin_expect(root < 256, 0)) {
        lut.root_leaf = 1u;
        lut.root_val = (root >= 0) ? bswap32(w[root]) : 0u;
        return &lut;
    }
    lut.root_leaf = 0u;
    for (int i = 0; i < 256; i++) lut.leaf[i] = bswap32(w[i]);
    for (int i = 0; i < 256; i++) {
        lut.left[i]  = (int32_t)bswap32(w[256 + i]);
        lut.right[i] = (int32_t)bswap32(w[768 + i]);
    }
    fill_huff_lut_rec(lut, root, 0u, 0u);
    return &lut;
}

struct HvqmBitStream {
    uint32_t       addr;
    const uint8_t* p;
    uint64_t       bitbuf;
    int32_t        nbits;
    uint32_t       tree;
    const HuffLut* lut;

    inline void load(uint32_t bs_addr) {
        addr = bs_addr;
        const uint32_t ptr = ram_r32(bs_addr + 0u);
        const uint32_t w   = ram_r32(bs_addr + 8u);
        const int32_t  b   = (int32_t)ram_r32(bs_addr + 12u);
        p = g_mem + (ptr & 0x01FFFFFFu);
        if (b >= 0) {
            nbits = b + 1;
            bitbuf = (uint64_t)w << (64 - nbits);
        } else {
            nbits = 0;
            bitbuf = 0;
        }
        tree = ram_r32(bs_addr + 16u);
        lut  = (tree != 0u) ? get_huff_lut(tree) : nullptr;
    }

    inline void store() const {
        const uint8_t* sp = p;
        int32_t sb = nbits;
        if (sb > 32) {
            sp -= 4;
            sb -= 32;
        }
        const uint32_t ptr = 0x80000000u | (uint32_t)(sp - g_mem);
        const uint32_t w   = (sb > 0) ? (uint32_t)(bitbuf >> (64 - sb)) : 0u;
        ram_w32(addr + 0u, ptr);
        ram_w32(addr + 8u, w);
        ram_w32(addr + 12u, (uint32_t)(sb - 1));
    }

    inline void ensure16() {
        if (__builtin_expect(nbits < 16, 0)) {
            uint32_t w;
            memcpy(&w, p, 4);
            p += 4;
            bitbuf |= (uint64_t)bswap32(w) << (32 - nbits);
            nbits += 32;
        }
    }

    inline uint32_t read_bit() {
        if (__builtin_expect(nbits == 0, 0)) {
            uint32_t w;
            memcpy(&w, p, 4);
            p += 4;
            bitbuf = (uint64_t)bswap32(w) << 32;
            nbits = 32;
        }
        const uint32_t b = (uint32_t)(bitbuf >> 63);
        bitbuf <<= 1;
        nbits--;
        return b;
    }

    inline uint32_t huff_decode() {
        const HuffLut* const l = lut;
        if (__builtin_expect(l->root_leaf != 0u, 0)) return l->root_val;
        ensure16();
        const HuffLutEntry& e = l->tbl[bitbuf >> 56];
        bitbuf <<= e.bits;
        nbits -= (int32_t)e.bits;
        if (__builtin_expect(e.is_leaf != 0u, 1)) return e.val;
        int32_t node = (int32_t)e.val;
        while (node >= 256) {
            const uint32_t b = read_bit();
            node = b ? l->right[node - 256] : l->left[node - 256];
        }
        return l->leaf[node];
    }

    inline uint32_t huff_decode_run255() {
        uint32_t sum = 0u;
        for (;;) {
            const int32_t v = (int32_t)huff_decode();
            sum += (uint32_t)v;
            if (v < 255) break;
        }
        return sum;
    }

    inline int32_t huff_decode_signed(int32_t dc_min, int32_t dc_max) {
        int32_t sum = 0;
        for (;;) {
            const int32_t d = (int32_t)huff_decode();
            sum += d;
            if (dc_min >= d || d >= dc_max) continue;
            break;
        }
        return sum;
    }
};

// Frame-hoisted stream & constant state for zero-overhead PB/intra MB decoding inside hle_fn_8013418C
struct HvqmFrameCtx {
    uint32_t ctx;
    uint32_t w_stride;
    uint8_t  flag_6260;
    uint8_t  sh98;
    uint8_t  sh99;
    int32_t  dc_max;
    int32_t  dc_min;
    // Per-plane constants
    uint32_t blk_init[3];
    uint32_t blk_stride[3];
    uint32_t stride[3];
    uint32_t psize[3];
    uint32_t shx[3];
    uint32_t shy[3];
    uint32_t nb[3];
    uint32_t idx[3][4];
    uint32_t off[3][4];
    uint32_t step_x[3];
    uint32_t step_y[3];
    uint32_t bstep_x[3];
    uint32_t bstep_y[3];
    // Per-plane mutable pixel-pass state
    uint32_t dst_row[3];
    uint32_t dst_cur[3];
    uint32_t blk_row[3];
    uint32_t blk_cur[3];
    uint32_t ref_cur[3];
    uint32_t ref0[3];
    uint32_t ref1[3];
    uint32_t raw_ptr[3];
    // Lazy-loaded bitstreams
    HvqmBitStream bs_dc[3];
    HvqmBitStream bs_scale[3];
    bool dc_loaded[3];
    bool scale_loaded[3];

    inline HvqmBitStream& get_dc(uint32_t p) {
        if (__builtin_expect(!dc_loaded[p], 0)) {
            bs_dc[p].load(ctx + p * 20u + 0x60D8u);
            dc_loaded[p] = true;
        }
        return bs_dc[p];
    }
    inline HvqmBitStream& get_scale(uint32_t p) {
        if (__builtin_expect(!scale_loaded[p], 0)) {
            bs_scale[p].load(ctx + p * 20u + 0x6150u);
            scale_loaded[p] = true;
        }
        return bs_scale[p];
    }
    inline void flush_streams() {
        for (uint32_t p = 0; p < 3u; p++) {
            ram_w32(ctx + (p << 4) + 0x61DCu, raw_ptr[p]);
            if (dc_loaded[p]) { bs_dc[p].store(); dc_loaded[p] = false; }
            if (scale_loaded[p]) { bs_scale[p].store(); scale_loaded[p] = false; }
        }
    }
};

static inline void mc4x4_00_ptr(uint8_t* d, uint32_t ds, const uint8_t* s, uint32_t ss) {
    memcpy(d, s, 4); d += ds; s += ss;
    memcpy(d, s, 4); d += ds; s += ss;
    memcpy(d, s, 4); d += ds; s += ss;
    memcpy(d, s, 4);
}

static inline void mc4x4_10_ptr(uint8_t* d, uint32_t ds, const uint8_t* s, uint32_t ss) {
#ifdef __ARM_NEON
    for (int y = 0; y < 4; y++) {
        uint8x8_t r = vrhadd_u8(vld1_u8(s), vld1_u8(s + 1));
        uint32_t v = vget_lane_u32(vreinterpret_u32_u8(r), 0);
        memcpy(d, &v, 4);
        d += ds;
        s += ss;
    }
#else
    for (int y = 0; y < 4; y++) {
        d[0] = (uint8_t)((s[0] + s[1] + 1u) >> 1);
        d[1] = (uint8_t)((s[1] + s[2] + 1u) >> 1);
        d[2] = (uint8_t)((s[2] + s[3] + 1u) >> 1);
        d[3] = (uint8_t)((s[3] + s[4] + 1u) >> 1);
        d += ds;
        s += ss;
    }
#endif
}

static inline void mc4x4_01_ptr(uint8_t* d, uint32_t ds, const uint8_t* s0, uint32_t ss) {
#ifdef __ARM_NEON
    uint8x8_t r0 = vld1_u8(s0);
    uint8x8_t r1 = vld1_u8(s0 + ss);
    uint8x8_t r2 = vld1_u8(s0 + ss * 2u);
    uint8x8_t r3 = vld1_u8(s0 + ss * 3u);
    uint8x8_t r4 = vld1_u8(s0 + ss * 4u);
    uint32_t v0 = vget_lane_u32(vreinterpret_u32_u8(vrhadd_u8(r0, r1)), 0);
    uint32_t v1 = vget_lane_u32(vreinterpret_u32_u8(vrhadd_u8(r1, r2)), 0);
    uint32_t v2 = vget_lane_u32(vreinterpret_u32_u8(vrhadd_u8(r2, r3)), 0);
    uint32_t v3 = vget_lane_u32(vreinterpret_u32_u8(vrhadd_u8(r3, r4)), 0);
    memcpy(d, &v0, 4); d += ds;
    memcpy(d, &v1, 4); d += ds;
    memcpy(d, &v2, 4); d += ds;
    memcpy(d, &v3, 4);
#else
    const uint8_t* s1 = s0 + ss;
    for (int y = 0; y < 4; y++) {
        d[0] = (uint8_t)((s0[0] + s1[0] + 1u) >> 1);
        d[1] = (uint8_t)((s0[1] + s1[1] + 1u) >> 1);
        d[2] = (uint8_t)((s0[2] + s1[2] + 1u) >> 1);
        d[3] = (uint8_t)((s0[3] + s1[3] + 1u) >> 1);
        d += ds;
        s0 = s1;
        s1 += ss;
    }
#endif
}

static inline void mc4x4_11_ptr(uint8_t* d, uint32_t ds, const uint8_t* s0, uint32_t ss) {
#ifdef __ARM_NEON
    uint8x8_t a0 = vld1_u8(s0),         b0 = vld1_u8(s0 + 1);
    uint8x8_t a1 = vld1_u8(s0 + ss),    b1 = vld1_u8(s0 + ss + 1);
    uint8x8_t a2 = vld1_u8(s0 + ss*2u), b2 = vld1_u8(s0 + ss*2u + 1);
    uint8x8_t a3 = vld1_u8(s0 + ss*3u), b3 = vld1_u8(s0 + ss*3u + 1);
    uint8x8_t a4 = vld1_u8(s0 + ss*4u), b4 = vld1_u8(s0 + ss*4u + 1);
    uint16x8_t h0 = vaddl_u8(a0, b0);
    uint16x8_t h1 = vaddl_u8(a1, b1);
    uint16x8_t h2 = vaddl_u8(a2, b2);
    uint16x8_t h3 = vaddl_u8(a3, b3);
    uint16x8_t h4 = vaddl_u8(a4, b4);
    uint32_t v0 = vget_lane_u32(vreinterpret_u32_u8(vrshrn_n_u16(vaddq_u16(h0, h1), 2)), 0);
    uint32_t v1 = vget_lane_u32(vreinterpret_u32_u8(vrshrn_n_u16(vaddq_u16(h1, h2), 2)), 0);
    uint32_t v2 = vget_lane_u32(vreinterpret_u32_u8(vrshrn_n_u16(vaddq_u16(h2, h3), 2)), 0);
    uint32_t v3 = vget_lane_u32(vreinterpret_u32_u8(vrshrn_n_u16(vaddq_u16(h3, h4), 2)), 0);
    memcpy(d, &v0, 4); d += ds;
    memcpy(d, &v1, 4); d += ds;
    memcpy(d, &v2, 4); d += ds;
    memcpy(d, &v3, 4);
#else
    const uint8_t* s1 = s0 + ss;
    for (int y = 0; y < 4; y++) {
        const uint32_t a0 = s0[0] + s1[0];
        const uint32_t a1 = s0[1] + s1[1];
        const uint32_t a2 = s0[2] + s1[2];
        const uint32_t a3 = s0[3] + s1[3];
        const uint32_t a4 = s0[4] + s1[4];
        d[0] = (uint8_t)((a0 + a1 + 2u) >> 2);
        d[1] = (uint8_t)((a1 + a2 + 2u) >> 2);
        d[2] = (uint8_t)((a2 + a3 + 2u) >> 2);
        d[3] = (uint8_t)((a3 + a4 + 2u) >> 2);
        d += ds;
        s0 = s1;
        s1 += ss;
    }
#endif
}

static inline void mc4x4_00(uint32_t dst_addr, uint32_t ds, uint32_t src_addr, uint32_t ss) {
    mc4x4_00_ptr(g_mem + (dst_addr & 0x01FFFFFFu), ds, g_mem + (src_addr & 0x01FFFFFFu), ss);
}
static inline void mc4x4_10(uint32_t dst_addr, uint32_t ds, uint32_t src_addr, uint32_t ss) {
    mc4x4_10_ptr(g_mem + (dst_addr & 0x01FFFFFFu), ds, g_mem + (src_addr & 0x01FFFFFFu), ss);
}
static inline void mc4x4_01(uint32_t dst_addr, uint32_t ds, uint32_t src_addr, uint32_t ss) {
    mc4x4_01_ptr(g_mem + (dst_addr & 0x01FFFFFFu), ds, g_mem + (src_addr & 0x01FFFFFFu), ss);
}
static inline void mc4x4_11(uint32_t dst_addr, uint32_t ds, uint32_t src_addr, uint32_t ss) {
    mc4x4_11_ptr(g_mem + (dst_addr & 0x01FFFFFFu), ds, g_mem + (src_addr & 0x01FFFFFFu), ss);
}

// fn_80131310: 4x4 bilinear weighted intra block fill
static inline void do_hvqm_weight_im_block(uint32_t dst_addr, uint32_t stride, uint32_t dc,
                                           uint8_t top, uint8_t bot, uint8_t left, uint8_t right) {
    const uint8_t* const clamp = hvqm_clamp_tbl();
    uint8_t* d0 = g_mem + (dst_addr & 0x01FFFFFFu);
    uint8_t* d1 = d0 + stride;
    uint8_t* d2 = d1 + stride;
    uint8_t* d3 = d2 + stride;

    const int32_t t = top, b = bot, l = left, r = right;
    const int32_t dc2 = (int32_t)((dc << 1) & 0x1FEu);
    const int32_t dc8p4 = (int32_t)(((dc << 3) & 0x7F8u) + 4u);
    const int32_t tb = t - b;
    const int32_t lr = l - r;
    const int32_t r9 = tb + lr;
    const int32_t r11 = tb - lr;
    const int32_t r30 = (t + l) - dc2;
    const int32_t r29 = (t + r) - dc2;
    const int32_t r28_2 = (b + r) - dc2;
    const int32_t r7 = (l + b) - dc2;
    const int32_t r28 = t - l;
    const int32_t r27 = t - r;
    const int32_t r26 = b - r;
    const int32_t r0 = b - l;

    const int32_t r5 = dc8p4 + r9;
    const int32_t r8 = dc8p4 + r11;
    const int32_t r5_2 = dc8p4 - r11;
    const int32_t r9_2 = dc8p4 - r9;

    d0[0] = clamp[(r30 + r5) >> 3];
    d0[1] = clamp[(r28 + r5) >> 3];
    d0[2] = clamp[(r27 + r8) >> 3];
    d0[3] = clamp[(r29 + r8) >> 3];

    d1[0] = clamp[(r5 - r28) >> 3];
    d1[1] = clamp[(dc8p4 - r28_2) >> 3];
    d1[2] = clamp[(dc8p4 - r7) >> 3];
    d1[3] = clamp[(r8 - r27) >> 3];

    d2[0] = clamp[(r5_2 - r0) >> 3];
    d2[1] = clamp[(dc8p4 - r29) >> 3];
    d2[2] = clamp[(dc8p4 - r30) >> 3];
    d2[3] = clamp[(r9_2 - r26) >> 3];

    d3[0] = clamp[(r7 + r5_2) >> 3];
    d3[1] = clamp[(r0 + r5_2) >> 3];
    d3[2] = clamp[(r26 + r9_2) >> 3];
    d3[3] = clamp[(r28_2 + r9_2) >> 3];
}

// Shared intra basis helper (takes explicit bitstream & raw_ptr)
static inline int32_t do_hvqm_decode_intra_basis_ex(uint32_t ctx, uint32_t w_stride, uint8_t flag_6260,
                                                    uint8_t out16[16], int32_t& scale_acc,
                                                    uint32_t& raw_ptr, HvqmBitStream& bs_scale) {
    const uint8_t* const bp = g_mem + (raw_ptr & 0x01FFFFFFu);
    const uint32_t code = ((uint32_t)bp[0] << 8) | (uint32_t)bp[1];
    raw_ptr += 2u;

    uint32_t sx_bit, sy_bit, off;
    if (flag_6260 != 0u) {
        sx_bit = (code >> 11) & 1u;
        sy_bit = (code >> 12) & 1u;
        off = (code & 0x3Fu) + (((code >> 6) & 0x1Fu) * w_stride);
    } else {
        sx_bit = (code >> 12) & 1u;
        sy_bit = (code >> 11) & 1u;
        off = ((code >> 6) & 0x1Fu) + ((code & 0x3Fu) * w_stride);
    }

    const uint8_t* const base = g_mem + ((ctx + off) & 0x01FFFFFFu);
    const uint32_t step_x2 = 1u << (sx_bit << 1);
    const uint32_t step_y2 = w_stride << (sy_bit << 1);

    const uint8_t* const minp = base + 0x6CC5u;
    int32_t vmin = minp[0];
    if (minp[step_x2] < vmin) vmin = minp[step_x2];
    if (minp[step_y2] < vmin) vmin = minp[step_y2];
    if (minp[step_y2 + step_x2] < vmin) vmin = minp[step_y2 + step_x2];

    const uint8_t* const maxp = base + 0x7729u;
    int32_t vmax = maxp[0];
    if (maxp[step_x2] > vmax) vmax = maxp[step_x2];
    if (maxp[step_y2] > vmax) vmax = maxp[step_y2];
    if (maxp[step_y2 + step_x2] > vmax) vmax = maxp[step_y2 + step_x2];

    scale_acc += (int32_t)bs_scale.huff_decode();
    const int32_t lut = (int32_t)ram_r32(0x80346660u + ((uint32_t)(vmax - vmin) << 2));
    int32_t coeff = (scale_acc + (int32_t)((code >> 13) & 3u)) * lut;
    if (code & 0x8000u) coeff = -coeff;

    const uint32_t sx = 1u << sx_bit;
    const uint32_t sy = w_stride << sy_bit;
    const uint8_t* row = base + 0x6261u;
    for (int r = 0; r < 4; r++, row += sy) {
        out16[r * 4 + 0] = row[0];
        out16[r * 4 + 1] = row[sx];
        out16[r * 4 + 2] = row[sx * 2u];
        out16[r * 4 + 3] = row[sx * 3u];
    }
    return coeff;
}

static inline int32_t do_hvqm_decode_intra_basis(uint32_t ctx, uint8_t out16[16], int32_t& scale_acc, uint32_t plane) {
    const uint32_t ptr_slot = ctx + (plane << 4) + 0x61DCu;
    uint32_t raw_ptr = ram_r32(ptr_slot);
    HvqmBitStream bs{};
    bs.load(ctx + plane * 20u + 0x6150u);
    const int32_t coeff = do_hvqm_decode_intra_basis_ex(ctx, ram_r16(ctx + 0x625Cu), ram_r8(ctx + 0x6260u),
                                                        out16, scale_acc, raw_ptr, bs);
    ram_w32(ptr_slot, raw_ptr);
    bs.store();
    return coeff;
}

static inline void do_hvqm_decode_intra_block_ex(uint32_t ctx, uint32_t w_stride, uint8_t flag_6260, uint32_t sh98,
                                                 uint32_t dst_addr, uint32_t stride, uint8_t dc_val, uint8_t btype,
                                                 uint32_t& raw_ptr, HvqmBitStream& bs_scale) {
    uint8_t* dst = g_mem + (dst_addr & 0x01FFFFFFu);
    if (btype == 6u) {
        const uint8_t* s = g_mem + (raw_ptr & 0x01FFFFFFu);
        memcpy(dst, s + 0, 4); dst += stride;
        memcpy(dst, s + 4, 4); dst += stride;
        memcpy(dst, s + 8, 4); dst += stride;
        memcpy(dst, s + 12, 4);
        raw_ptr += 16u;
        return;
    }

    const int32_t dc_scaled = (sh98 >= 32u) ? 0 : ((int32_t)dc_val << sh98);
#ifdef __ARM_NEON
    int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
    int32_t scale_acc = 0;
    uint8_t basis[16];
    for (uint32_t k = 0; k < btype; k++) {
        const int32_t c = do_hvqm_decode_intra_basis_ex(ctx, w_stride, flag_6260, basis, scale_acc, raw_ptr, bs_scale);
        uint8x16_t vb = vld1q_u8(basis);
        int16x8_t lo16 = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(vb)));
        int16x8_t hi16 = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(vb)));
        a0 = vmlaq_n_s32(a0, vmovl_s16(vget_low_s16(lo16)),  c);
        a1 = vmlaq_n_s32(a1, vmovl_s16(vget_high_s16(lo16)), c);
        a2 = vmlaq_n_s32(a2, vmovl_s16(vget_low_s16(hi16)),  c);
        a3 = vmlaq_n_s32(a3, vmovl_s16(vget_high_s16(hi16)), c);
    }
    int32x4_t s0123 = vaddq_s32(vaddq_s32(a0, a1), vaddq_s32(a2, a3));
    int32x2_t sp = vpadd_s32(vget_low_s32(s0123), vget_high_s32(s0123));
    const int32_t sum = vget_lane_s32(vpadd_s32(sp, sp), 0);
    const int32x4_t vbias = vdupq_n_s32(dc_scaled - (sum >> 4));
    const int32x4_t vsh = vdupq_n_s32(sh98 >= 32u ? -31 : -(int32_t)sh98);
    int32x4_t p0 = vshlq_s32(vaddq_s32(a0, vbias), vsh);
    int32x4_t p1 = vshlq_s32(vaddq_s32(a1, vbias), vsh);
    int32x4_t p2 = vshlq_s32(vaddq_s32(a2, vbias), vsh);
    int32x4_t p3 = vshlq_s32(vaddq_s32(a3, vbias), vsh);
    uint8x8_t out01 = vqmovun_s16(vcombine_s16(vqmovn_s32(p0), vqmovn_s32(p1)));
    uint8x8_t out23 = vqmovun_s16(vcombine_s16(vqmovn_s32(p2), vqmovn_s32(p3)));
    uint32_t r0 = vget_lane_u32(vreinterpret_u32_u8(out01), 0);
    uint32_t r1 = vget_lane_u32(vreinterpret_u32_u8(out01), 1);
    uint32_t r2 = vget_lane_u32(vreinterpret_u32_u8(out23), 0);
    uint32_t r3 = vget_lane_u32(vreinterpret_u32_u8(out23), 1);
    memcpy(dst, &r0, 4); dst += stride;
    memcpy(dst, &r1, 4); dst += stride;
    memcpy(dst, &r2, 4); dst += stride;
    memcpy(dst, &r3, 4);
#else
    int32_t acc[16] = {};
    int32_t scale_acc = 0;
    uint8_t basis[16];
    for (uint32_t k = 0; k < btype; k++) {
        const int32_t c = do_hvqm_decode_intra_basis_ex(ctx, w_stride, flag_6260, basis, scale_acc, raw_ptr, bs_scale);
        for (int i = 0; i < 16; i++) acc[i] += c * (int32_t)basis[i];
    }
    int32_t sum = 0;
    for (int i = 0; i < 16; i++) sum += acc[i];
    const int32_t bias = dc_scaled - (sum >> 4);
    const uint8_t* const clamp = hvqm_clamp_tbl();
    for (int r = 0; r < 4; r++, dst += stride) {
        const int base_i = r * 4;
        dst[0] = clamp[(acc[base_i + 0] + bias) >> sh98];
        dst[1] = clamp[(acc[base_i + 1] + bias) >> sh98];
        dst[2] = clamp[(acc[base_i + 2] + bias) >> sh98];
        dst[3] = clamp[(acc[base_i + 3] + bias) >> sh98];
    }
#endif
}

static inline void do_hvqm_decode_intra_block(uint32_t ctx, uint32_t dst_addr, uint32_t stride,
                                              uint8_t dc_val, uint8_t btype, uint32_t plane) {
    const uint32_t ptr_slot = ctx + (plane << 4) + 0x61DCu;
    uint32_t raw_ptr = ram_r32(ptr_slot);
    if (btype == 6u) {
        uint8_t* dst = g_mem + (dst_addr & 0x01FFFFFFu);
        const uint8_t* s = g_mem + (raw_ptr & 0x01FFFFFFu);
        memcpy(dst, s + 0, 4); dst += stride;
        memcpy(dst, s + 4, 4); dst += stride;
        memcpy(dst, s + 8, 4); dst += stride;
        memcpy(dst, s + 12, 4);
        ram_w32(ptr_slot, raw_ptr + 16u);
        return;
    }
    HvqmBitStream bs{};
    bs.load(ctx + plane * 20u + 0x6150u);
    do_hvqm_decode_intra_block_ex(ctx, ram_r16(ctx + 0x625Cu), ram_r8(ctx + 0x6260u),
                                  ram_r8(ctx + 0x8198u) & 0x3Fu, dst_addr, stride, dc_val, btype, raw_ptr, bs);
    ram_w32(ptr_slot, raw_ptr);
    bs.store();
}

// Shared PB basis helper (takes explicit bitstream & raw_ptr)
static inline int32_t do_hvqm_decode_pb_basis_ex(uint8_t flag_6260, uint8_t out16[16], int32_t& scale_acc,
                                                 uint32_t ref_base, uint32_t ref_stride,
                                                 uint32_t& raw_ptr, HvqmBitStream& bs_scale) {
    const uint8_t* const bp = g_mem + (raw_ptr & 0x01FFFFFFu);
    const uint32_t code = ((uint32_t)bp[0] << 8) | (uint32_t)bp[1];
    raw_ptr += 2u;

    uint32_t sx, sy, off;
    if (flag_6260 != 0u) {
        sx = 1u << ((code >> 11) & 1u);
        sy = ref_stride << ((code >> 12) & 1u);
        off = (code & 0x3Fu) + (((code >> 6) & 0x1Fu) * ref_stride);
    } else {
        sx = 1u << ((code >> 12) & 1u);
        sy = ref_stride << ((code >> 11) & 1u);
        off = ((code >> 6) & 0x1Fu) + ((code & 0x3Fu) * ref_stride);
    }

    const uint8_t* row = g_mem + ((ref_base + off) & 0x01FFFFFFu);
    int32_t vmin = 15, vmax = 0;
    for (int r = 0; r < 4; r++, row += sy) {
        const int32_t v0 = (row[0] >> 4) & 0xF;
        const int32_t v1 = (row[sx] >> 4) & 0xF;
        const int32_t v2 = (row[sx * 2u] >> 4) & 0xF;
        const int32_t v3 = (row[sx * 3u] >> 4) & 0xF;
        out16[r * 4 + 0] = (uint8_t)v0;
        out16[r * 4 + 1] = (uint8_t)v1;
        out16[r * 4 + 2] = (uint8_t)v2;
        out16[r * 4 + 3] = (uint8_t)v3;
        if (v0 < vmin) vmin = v0; if (v0 > vmax) vmax = v0;
        if (v1 < vmin) vmin = v1; if (v1 > vmax) vmax = v1;
        if (v2 < vmin) vmin = v2; if (v2 > vmax) vmax = v2;
        if (v3 < vmin) vmin = v3; if (v3 > vmax) vmax = v3;
    }

    scale_acc += (int32_t)bs_scale.huff_decode();
    const int32_t lut = (int32_t)ram_r32(0x80346660u + ((uint32_t)(vmax - vmin) << 2));
    int32_t coeff = (scale_acc + (int32_t)((code >> 13) & 3u)) * lut;
    if (code & 0x8000u) coeff = -coeff;
    return coeff;
}

static inline int32_t do_hvqm_decode_pb_basis(uint32_t ctx, uint8_t out16[16], int32_t& scale_acc,
                                              uint32_t ref_base, uint32_t ref_stride, uint32_t plane) {
    const uint32_t ptr_slot = ctx + (plane << 4) + 0x61DCu;
    uint32_t raw_ptr = ram_r32(ptr_slot);
    HvqmBitStream bs{};
    bs.load(ctx + plane * 20u + 0x6150u);
    const int32_t coeff = do_hvqm_decode_pb_basis_ex(ram_r8(ctx + 0x6260u), out16, scale_acc,
                                                     ref_base, ref_stride, raw_ptr, bs);
    ram_w32(ptr_slot, raw_ptr);
    bs.store();
    return coeff;
}

static inline void do_hvqm_decode_pb_block_ex(uint8_t flag_6260, int32_t dc_min, int32_t dc_max,
                                              uint32_t sh98, uint32_t sh99,
                                              uint32_t dst_addr, uint32_t src_addr, uint32_t stride,
                                              uint32_t btype, uint32_t ref_base, uint32_t ref_stride,
                                              uint32_t hx, uint32_t hy, uint32_t& raw_ptr,
                                              HvqmBitStream& bs_dc, HvqmBitStream* bs_scale) {
    const uint32_t nbasis = (btype - 1u) & 0xFFu;
#ifdef __ARM_NEON
    int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
    int32_t mean_acc = 0;
    if (nbasis > 0u) {
        int32_t scale_acc = 0;
        uint8_t basis[16];
        for (uint32_t k = 0; k < nbasis; k++) {
            const int32_t c = do_hvqm_decode_pb_basis_ex(flag_6260, basis, scale_acc,
                                                         ref_base, ref_stride, raw_ptr, *bs_scale);
            uint8x16_t vb = vld1q_u8(basis);
            int16x8_t lo16 = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(vb)));
            int16x8_t hi16 = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(vb)));
            a0 = vmlaq_n_s32(a0, vmovl_s16(vget_low_s16(lo16)),  c);
            a1 = vmlaq_n_s32(a1, vmovl_s16(vget_high_s16(lo16)), c);
            a2 = vmlaq_n_s32(a2, vmovl_s16(vget_low_s16(hi16)),  c);
            a3 = vmlaq_n_s32(a3, vmovl_s16(vget_high_s16(hi16)), c);
        }
        int32x4_t s0123 = vaddq_s32(vaddq_s32(a0, a1), vaddq_s32(a2, a3));
        int32x2_t sp = vpadd_s32(vget_low_s32(s0123), vget_high_s32(s0123));
        mean_acc = vget_lane_s32(vpadd_s32(sp, sp), 0) >> 4;
    }

    uint8_t pred[16];
    const uint8_t* const sptr = g_mem + (src_addr & 0x01FFFFFFu);
    if (hy != 0u) {
        if (hx != 0u) mc4x4_11_ptr(pred, 4u, sptr, stride);
        else          mc4x4_01_ptr(pred, 4u, sptr, stride);
    } else {
        if (hx != 0u) mc4x4_10_ptr(pred, 4u, sptr, stride);
        else          mc4x4_00_ptr(pred, 4u, sptr, stride);
    }

    const uint8x16_t vpred = vld1q_u8(pred);
    const uint8x8_t vlo = vget_low_u8(vpred), vhi = vget_high_u8(vpred);
    uint8x8_t mn = vmin_u8(vlo, vhi);
    uint8x8_t mx = vmax_u8(vlo, vhi);
    mn = vpmin_u8(mn, mn); mn = vpmin_u8(mn, mn); mn = vpmin_u8(mn, mn);
    mx = vpmax_u8(mx, mx); mx = vpmax_u8(mx, mx); mx = vpmax_u8(mx, mx);
    const uint32_t drange = (uint32_t)vget_lane_u8(mx, 0) - (uint32_t)vget_lane_u8(mn, 0);

    const uint16x8_t ps = vaddl_u8(vlo, vhi);
    uint16x4_t ps4 = vadd_u16(vget_low_u16(ps), vget_high_u16(ps));
    ps4 = vpadd_u16(ps4, ps4);
    ps4 = vpadd_u16(ps4, ps4);
    const int32_t pavg = ((int32_t)vget_lane_u16(ps4, 0) + 8) >> 4;

    const int32_t v1 = bs_dc.huff_decode_signed(dc_min, dc_max);
    const int32_t v2 = bs_dc.huff_decode_signed(dc_min, dc_max);
    const int32_t v1s = (sh99 >= 32u) ? (v1 >> 31) : (v1 >> sh99);
    const int32_t v2s = (sh99 >= 32u) ? (v2 >> 31) : (v2 >> sh99);
    const int32_t bias = ((sh98 >= 32u) ? 0 : (v1s << sh98)) - mean_acc;
    const int32_t lut = (int32_t)ram_r32(0x803466A0u + (drange << 2));
    const int32_t cscale = lut * v2s;

    const int16x8_t p16_lo = vreinterpretq_s16_u16(vmovl_u8(vlo));
    const int16x8_t p16_hi = vreinterpretq_s16_u16(vmovl_u8(vhi));
    const int16x8_t vavg16 = vdupq_n_s16((int16_t)pavg);
    const int16x8_t d16_lo = vsubq_s16(p16_lo, vavg16);
    const int16x8_t d16_hi = vsubq_s16(p16_hi, vavg16);

    const int32x4_t vbias = vdupq_n_s32(bias);
    const int32x4_t vsh = vdupq_n_s32(sh98 >= 32u ? -31 : -(int32_t)sh98);
    int32x4_t t0 = vmlaq_n_s32(vbias, vmovl_s16(vget_low_s16(d16_lo)),  cscale);
    int32x4_t t1 = vmlaq_n_s32(vbias, vmovl_s16(vget_high_s16(d16_lo)), cscale);
    int32x4_t t2 = vmlaq_n_s32(vbias, vmovl_s16(vget_low_s16(d16_hi)),  cscale);
    int32x4_t t3 = vmlaq_n_s32(vbias, vmovl_s16(vget_high_s16(d16_hi)), cscale);
    if (nbasis > 0u) {
        t0 = vaddq_s32(t0, a0);
        t1 = vaddq_s32(t1, a1);
        t2 = vaddq_s32(t2, a2);
        t3 = vaddq_s32(t3, a3);
    }
    int32x4_t q0 = vaddq_s32(vmovl_s16(vget_low_s16(p16_lo)),  vshlq_s32(t0, vsh));
    int32x4_t q1 = vaddq_s32(vmovl_s16(vget_high_s16(p16_lo)), vshlq_s32(t1, vsh));
    int32x4_t q2 = vaddq_s32(vmovl_s16(vget_low_s16(p16_hi)),  vshlq_s32(t2, vsh));
    int32x4_t q3 = vaddq_s32(vmovl_s16(vget_high_s16(p16_hi)), vshlq_s32(t3, vsh));
    uint8x8_t out01 = vqmovun_s16(vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1)));
    uint8x8_t out23 = vqmovun_s16(vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3)));
    uint32_t r0 = vget_lane_u32(vreinterpret_u32_u8(out01), 0);
    uint32_t r1 = vget_lane_u32(vreinterpret_u32_u8(out01), 1);
    uint32_t r2 = vget_lane_u32(vreinterpret_u32_u8(out23), 0);
    uint32_t r3 = vget_lane_u32(vreinterpret_u32_u8(out23), 1);
    uint8_t* dst = g_mem + (dst_addr & 0x01FFFFFFu);
    memcpy(dst, &r0, 4); dst += stride;
    memcpy(dst, &r1, 4); dst += stride;
    memcpy(dst, &r2, 4); dst += stride;
    memcpy(dst, &r3, 4);
#else
    int32_t acc[16] = {};
    int32_t mean_acc = 0;
    if (nbasis > 0u) {
        int32_t scale_acc = 0;
        uint8_t basis[16];
        for (uint32_t k = 0; k < nbasis; k++) {
            const int32_t c = do_hvqm_decode_pb_basis_ex(flag_6260, basis, scale_acc,
                                                         ref_base, ref_stride, raw_ptr, *bs_scale);
            for (int i = 0; i < 16; i++) acc[i] += c * (int32_t)basis[i];
        }
        int32_t acc_sum = 0;
        for (int i = 0; i < 16; i++) acc_sum += acc[i];
        mean_acc = acc_sum >> 4;
    }

    uint8_t pred[16];
    const uint8_t* const sptr = g_mem + (src_addr & 0x01FFFFFFu);
    if (hy != 0u) {
        if (hx != 0u) mc4x4_11_ptr(pred, 4u, sptr, stride);
        else          mc4x4_01_ptr(pred, 4u, sptr, stride);
    } else {
        if (hx != 0u) mc4x4_10_ptr(pred, 4u, sptr, stride);
        else          mc4x4_00_ptr(pred, 4u, sptr, stride);
    }

    int32_t psum = 8;
    for (int i = 0; i < 16; i++) psum += pred[i];
    const int32_t pavg = psum >> 4;

    int32_t pdiff[16];
    int32_t dmin = (int32_t)pred[0] - pavg;
    int32_t dmax = dmin;
    pdiff[0] = dmin;
    for (int i = 1; i < 16; i++) {
        const int32_t d = (int32_t)pred[i] - pavg;
        pdiff[i] = d;
        if (d < dmin) dmin = d;
        else if (d > dmax) dmax = d;
    }

    const int32_t v1 = bs_dc.huff_decode_signed(dc_min, dc_max);
    const int32_t v2 = bs_dc.huff_decode_signed(dc_min, dc_max);

    const int32_t v1s = (sh99 >= 32u) ? (v1 >> 31) : (v1 >> sh99);
    const int32_t v2s = (sh99 >= 32u) ? (v2 >> 31) : (v2 >> sh99);
    const int32_t bias = ((sh98 >= 32u) ? 0 : (v1s << sh98)) - mean_acc;
    const int32_t lut = (int32_t)ram_r32(0x803466A0u + ((uint32_t)(dmax - dmin) << 2));
    const int32_t cscale = lut * v2s;

    const uint8_t* const clamp = hvqm_clamp_tbl();
    uint8_t* dst = g_mem + (dst_addr & 0x01FFFFFFu);
    if (nbasis == 0u) {
        for (int r = 0; r < 4; r++, dst += stride) {
            const int bi = r * 4;
            for (int col = 0; col < 4; col++) {
                const int32_t total = bias + cscale * pdiff[bi + col];
                const int32_t delta = (sh98 >= 32u) ? (total >> 31) : (total >> sh98);
                dst[col] = clamp[(int32_t)pred[bi + col] + delta];
            }
        }
    } else {
        for (int r = 0; r < 4; r++, dst += stride) {
            const int bi = r * 4;
            for (int col = 0; col < 4; col++) {
                const int32_t total = bias + cscale * pdiff[bi + col] + acc[bi + col];
                const int32_t delta = (sh98 >= 32u) ? (total >> 31) : (total >> sh98);
                dst[col] = clamp[(int32_t)pred[bi + col] + delta];
            }
        }
    }
#endif
}

static inline void do_hvqm_decode_pb_block(uint32_t ctx, uint32_t dst_addr, uint32_t src_addr, uint32_t stride,
                                           uint32_t btype, uint32_t ref_base, uint32_t ref_stride, uint32_t plane,
                                           uint32_t hx, uint32_t hy) {
    const uint32_t ptr_slot = ctx + (plane << 4) + 0x61DCu;
    uint32_t raw_ptr = ram_r32(ptr_slot);
    HvqmBitStream bs_dc{}, bs_scale{};
    bs_dc.load(ctx + plane * 20u + 0x60D8u);
    const uint32_t nbasis = (btype - 1u) & 0xFFu;
    if (nbasis > 0u) bs_scale.load(ctx + plane * 20u + 0x6150u);
    do_hvqm_decode_pb_block_ex(ram_r8(ctx + 0x6260u), (int32_t)ram_r32(ctx + 0x8194u), (int32_t)ram_r32(ctx + 0x8190u),
                               ram_r8(ctx + 0x8198u) & 0x3Fu, ram_r8(ctx + 0x8199u) & 0x3Fu,
                               dst_addr, src_addr, stride, btype, ref_base, ref_stride, hx, hy,
                               raw_ptr, bs_dc, nbasis > 0u ? &bs_scale : nullptr);
    bs_dc.store();
    if (nbasis > 0u) {
        ram_w32(ptr_slot, raw_ptr);
        bs_scale.store();
    }
}

// Fast frame-hoisted PB non-skip MB
static inline void fast_decode_pb_mb(HvqmFrameCtx& fc, int32_t mv_x, int32_t mv_y) {
    const uint32_t y_stride = fc.stride[0];
    const uint32_t y_ref0 = fc.ref_cur[0];
    const uint32_t ref_base = (fc.flag_6260 != 0u)
        ? (y_ref0 + (uint32_t)((mv_x >> 1) + (((mv_y >> 1) - 16) * (int32_t)y_stride) - 32))
        : (y_ref0 + (uint32_t)((mv_x >> 1) + (((mv_y >> 1) - 32) * (int32_t)y_stride) - 16));

    for (uint32_t plane = 0; plane < 3u; plane++) {
        const uint32_t shx = fc.shx[plane];
        const uint32_t shy = fc.shy[plane];
        const int32_t sx = (shx >= 32u) ? (mv_x >> 31) : (mv_x >> shx);
        const int32_t sy = (shy >= 32u) ? (mv_y >> 31) : (mv_y >> shy);
        const uint32_t stride = fc.stride[plane];
        const uint32_t hx = (uint32_t)sx & 1u;
        const uint32_t hy = (uint32_t)sy & 1u;
        const uint32_t src_base = fc.ref_cur[plane] + (uint32_t)((sy >> 1) * (int32_t)stride + (sx >> 1));
        const uint32_t dst_base = fc.dst_cur[plane];
        const uint32_t blk_base = fc.blk_cur[plane];
        const uint32_t nb = fc.nb[plane];

        for (uint32_t i = 0; i < nb; i++) {
            const uint32_t idx = fc.idx[plane][i];
            const uint32_t off = fc.off[plane][i];
            const uint32_t btype = g_mem[(blk_base + (idx << 1) + 1u) & 0x01FFFFFFu] & 0xFu;
            const uint32_t daddr = dst_base + off;
            if (btype == 0u) {
                const uint32_t saddr = src_base + off;
                if (hy != 0u) {
                    if (hx != 0u) mc4x4_11(daddr, stride, saddr, stride);
                    else          mc4x4_01(daddr, stride, saddr, stride);
                } else {
                    if (hx != 0u) mc4x4_10(daddr, stride, saddr, stride);
                    else          mc4x4_00(daddr, stride, saddr, stride);
                }
            } else if (btype == 6u) {
                const uint8_t* s = g_mem + (fc.raw_ptr[plane] & 0x01FFFFFFu);
                uint8_t* d = g_mem + (daddr & 0x01FFFFFFu);
                memcpy(d, s + 0, 4); d += stride;
                memcpy(d, s + 4, 4); d += stride;
                memcpy(d, s + 8, 4); d += stride;
                memcpy(d, s + 12, 4);
                fc.raw_ptr[plane] += 16u;
            } else {
                HvqmBitStream& bs_dc = fc.get_dc(plane);
                HvqmBitStream* bs_sc = (((btype - 1u) & 0xFFu) > 0u) ? &fc.get_scale(plane) : nullptr;
                do_hvqm_decode_pb_block_ex(fc.flag_6260, fc.dc_min, fc.dc_max, fc.sh98, fc.sh99,
                                           daddr, src_base + off, stride, btype, ref_base, y_stride,
                                           hx, hy, fc.raw_ptr[plane], bs_dc, bs_sc);
            }
        }
    }
}

// Fast frame-hoisted intra MB
static inline void fast_decode_intra_mb(HvqmFrameCtx& fc) {
    for (uint32_t plane = 0; plane < 3u; plane++) {
        const uint32_t blk_base = fc.blk_cur[plane];
        const uint32_t blk_stride = fc.blk_stride[plane];
        const uint32_t dst_base = fc.dst_cur[plane];
        const uint32_t stride = fc.stride[plane];
        const uint32_t nb = fc.nb[plane];

        for (uint32_t i = 0; i < nb; i++) {
            const uint32_t idx = fc.idx[plane][i];
            const uint32_t off = fc.off[plane][i];
            const uint32_t cell = blk_base + (idx << 1);
            const uint8_t dc = g_mem[cell & 0x01FFFFFFu];
            const uint8_t btype = g_mem[(cell + 1u) & 0x01FFFFFFu] & 0xFu;
            const uint32_t daddr = dst_base + off;

            if (btype == 0u) {
                const uint32_t up_cell = blk_base + (((idx - blk_stride) << 1) & 0xFFFFFFFEu);
                const uint32_t dn_cell = blk_base + (((idx + blk_stride) << 1) & 0xFFFFFFFEu);
                const uint8_t top   = (g_mem[(up_cell + 1u) & 0x01FFFFFFu] & 0x77u) ? dc : g_mem[up_cell & 0x01FFFFFFu];
                const uint8_t left  = (g_mem[(cell - 1u) & 0x01FFFFFFu] & 0x77u) ? dc : g_mem[(cell - 2u) & 0x01FFFFFFu];
                const uint8_t right = (g_mem[(cell + 3u) & 0x01FFFFFFu] & 0x77u) ? dc : g_mem[(cell + 2u) & 0x01FFFFFFu];
                const uint8_t bot   = (g_mem[(dn_cell + 1u) & 0x01FFFFFFu] & 0x77u) ? dc : g_mem[dn_cell & 0x01FFFFFFu];
                do_hvqm_weight_im_block(daddr, stride, dc, top, bot, left, right);
            } else if (btype == 8u) {
                uint8_t* d = g_mem + (daddr & 0x01FFFFFFu);
                const uint32_t fill = (uint32_t)dc * 0x01010101u;
                memcpy(d, &fill, 4); d += stride;
                memcpy(d, &fill, 4); d += stride;
                memcpy(d, &fill, 4); d += stride;
                memcpy(d, &fill, 4);
            } else if (btype == 6u) {
                uint8_t* dst = g_mem + (daddr & 0x01FFFFFFu);
                const uint8_t* s = g_mem + (fc.raw_ptr[plane] & 0x01FFFFFFu);
                memcpy(dst, s + 0, 4); dst += stride;
                memcpy(dst, s + 4, 4); dst += stride;
                memcpy(dst, s + 8, 4); dst += stride;
                memcpy(dst, s + 12, 4);
                fc.raw_ptr[plane] += 16u;
            } else {
                HvqmBitStream& bs_sc = fc.get_scale(plane);
                do_hvqm_decode_intra_block_ex(fc.ctx, fc.w_stride, fc.flag_6260, fc.sh98,
                                              daddr, stride, dc, btype, fc.raw_ptr[plane], bs_sc);
            }
        }
    }
}

// Fast frame-hoisted MC-only skip MB
static inline void fast_mc_block(const HvqmFrameCtx& fc, int32_t mv_x, int32_t mv_y) {
    for (uint32_t p = 0; p < 3u; p++) {
        const uint32_t shx = fc.shx[p];
        const uint32_t shy = fc.shy[p];
        const int32_t sx = (shx >= 32u) ? (mv_x >> 31) : (mv_x >> shx);
        const int32_t sy = (shy >= 32u) ? (mv_y >> 31) : (mv_y >> shy);
        const uint32_t stride = fc.stride[p];
        const uint32_t hx = (uint32_t)sx & 1u;
        const uint32_t hy = (uint32_t)sy & 1u;
        const uint32_t ref_base = fc.ref_cur[p] + (uint32_t)((sy >> 1) * (int32_t)stride + (sx >> 1));
        const uint32_t dst_base = fc.dst_cur[p];
        const uint32_t nb = fc.nb[p];
        if (hy == 0u) {
            if (hx == 0u) {
                for (uint32_t i = 0; i < nb; i++) mc4x4_00(dst_base + fc.off[p][i], stride, ref_base + fc.off[p][i], stride);
            } else {
                for (uint32_t i = 0; i < nb; i++) mc4x4_10(dst_base + fc.off[p][i], stride, ref_base + fc.off[p][i], stride);
            }
        } else {
            if (hx == 0u) {
                for (uint32_t i = 0; i < nb; i++) mc4x4_01(dst_base + fc.off[p][i], stride, ref_base + fc.off[p][i], stride);
            } else {
                for (uint32_t i = 0; i < nb; i++) mc4x4_11(dst_base + fc.off[p][i], stride, ref_base + fc.off[p][i], stride);
            }
        }
    }
}

// Standalone wrappers (for any external guest callers)
static inline void do_hvqm_decode_pb_mb(uint32_t ctx, uint32_t state, int32_t mv_x, int32_t mv_y) {
    const uint32_t y_stride = ram_r16(ctx + 40u);
    const uint32_t y_ref0 = ram_r32(state + 24u);
    const uint32_t ref_base = (ram_r8(ctx + 0x6260u) != 0u)
        ? (y_ref0 + (uint32_t)((mv_x >> 1) + (((mv_y >> 1) - 16) * (int32_t)y_stride) - 32))
        : (y_ref0 + (uint32_t)((mv_x >> 1) + (((mv_y >> 1) - 32) * (int32_t)y_stride) - 16));

    uint32_t cp = ctx, sp = state;
    for (uint32_t plane = 0; plane < 3u; plane++, cp += 56u, sp += 52u) {
        const uint32_t shx = ram_r8(cp + 48u) & 0x3Fu;
        const uint32_t shy = ram_r8(cp + 49u) & 0x3Fu;
        const int32_t sx = (shx >= 32u) ? (mv_x >> 31) : (mv_x >> shx);
        const int32_t sy = (shy >= 32u) ? (mv_y >> 31) : (mv_y >> shy);
        const uint32_t stride = ram_r16(cp + 40u);
        const uint32_t hx = (uint32_t)sx & 1u;
        const uint32_t hy = (uint32_t)sy & 1u;
        const uint32_t src_base = ram_r32(sp + 24u) + (uint32_t)((sy >> 1) * (int32_t)stride + (sx >> 1));
        const uint32_t dst_base = ram_r32(sp + 20u);
        const uint32_t blk_base = ram_r32(sp + 8u);
        const uint32_t nb = ram_r8(cp + 52u);

        for (uint32_t i = 0; i < nb; i++) {
            const uint32_t idx = ram_r16(cp + 16u + (i << 1));
            const uint32_t off = ram_r32(cp + 24u + (i << 2));
            const uint32_t btype = g_mem[(blk_base + (idx << 1) + 1u) & 0x01FFFFFFu] & 0xFu;
            const uint32_t daddr = dst_base + off;
            if (btype == 6u) {
                const uint32_t ptr_slot = ctx + (plane << 4) + 0x61DCu;
                const uint32_t raw_addr = ram_r32(ptr_slot);
                const uint8_t* s = g_mem + (raw_addr & 0x01FFFFFFu);
                uint8_t* d = g_mem + (daddr & 0x01FFFFFFu);
                memcpy(d, s + 0, 4); d += stride;
                memcpy(d, s + 4, 4); d += stride;
                memcpy(d, s + 8, 4); d += stride;
                memcpy(d, s + 12, 4);
                ram_w32(ptr_slot, raw_addr + 16u);
            } else if (btype == 0u) {
                const uint32_t saddr = src_base + off;
                if (hy != 0u) {
                    if (hx != 0u) mc4x4_11(daddr, stride, saddr, stride);
                    else          mc4x4_01(daddr, stride, saddr, stride);
                } else {
                    if (hx != 0u) mc4x4_10(daddr, stride, saddr, stride);
                    else          mc4x4_00(daddr, stride, saddr, stride);
                }
            } else {
                do_hvqm_decode_pb_block(ctx, daddr, src_base + off, stride, btype,
                                        ref_base, y_stride, plane, hx, hy);
            }
        }
    }
}

static inline void do_hvqm_decode_intra_mb(uint32_t ctx, uint32_t state) {
    uint32_t cp = ctx, sp = state;
    for (uint32_t plane = 0; plane < 3u; plane++, cp += 56u, sp += 52u) {
        const uint32_t blk_base = ram_r32(sp + 8u);
        const uint32_t blk_stride = ram_r16(cp + 12u);
        const uint32_t dst_base = ram_r32(sp + 20u);
        const uint32_t stride = ram_r16(cp + 40u);
        const uint32_t nb = ram_r8(cp + 52u);

        for (uint32_t i = 0; i < nb; i++) {
            const uint32_t idx = ram_r16(cp + 16u + (i << 1));
            const uint32_t off = ram_r32(cp + 24u + (i << 2));
            const uint32_t cell = blk_base + (idx << 1);
            const uint8_t dc = g_mem[cell & 0x01FFFFFFu];
            const uint8_t btype = g_mem[(cell + 1u) & 0x01FFFFFFu] & 0xFu;
            const uint32_t daddr = dst_base + off;

            if (btype == 0u) {
                const uint32_t up_cell = blk_base + (((idx - blk_stride) << 1) & 0xFFFFFFFEu);
                const uint32_t dn_cell = blk_base + (((idx + blk_stride) << 1) & 0xFFFFFFFEu);
                const uint8_t top   = (g_mem[(up_cell + 1u) & 0x01FFFFFFu] & 0x77u) ? dc : g_mem[up_cell & 0x01FFFFFFu];
                const uint8_t left  = (g_mem[(cell - 1u) & 0x01FFFFFFu] & 0x77u) ? dc : g_mem[(cell - 2u) & 0x01FFFFFFu];
                const uint8_t right = (g_mem[(cell + 3u) & 0x01FFFFFFu] & 0x77u) ? dc : g_mem[(cell + 2u) & 0x01FFFFFFu];
                const uint8_t bot   = (g_mem[(dn_cell + 1u) & 0x01FFFFFFu] & 0x77u) ? dc : g_mem[dn_cell & 0x01FFFFFFu];
                do_hvqm_weight_im_block(daddr, stride, dc, top, bot, left, right);
            } else if (btype == 8u) {
                uint8_t* d = g_mem + (daddr & 0x01FFFFFFu);
                const uint32_t fill = (uint32_t)dc * 0x01010101u;
                memcpy(d, &fill, 4); d += stride;
                memcpy(d, &fill, 4); d += stride;
                memcpy(d, &fill, 4); d += stride;
                memcpy(d, &fill, 4);
            } else {
                do_hvqm_decode_intra_block(ctx, daddr, stride, dc, btype, plane);
            }
        }
    }
}

static inline void do_hvqm_mc_block(uint32_t ctx, uint32_t state, int32_t mv_x, int32_t mv_y) {
    for (int p = 0; p < 3; p++, ctx += 56u, state += 52u) {
        const uint32_t shx = ram_r8(ctx + 48u) & 0x3Fu;
        const uint32_t shy = ram_r8(ctx + 49u) & 0x3Fu;
        const int32_t sx = (shx >= 32u) ? (mv_x >> 31) : (mv_x >> shx);
        const int32_t sy = (shy >= 32u) ? (mv_y >> 31) : (mv_y >> shy);
        const uint32_t stride = ram_r16(ctx + 40u);
        const int32_t ix = sx >> 1;
        const int32_t iy = sy >> 1;
        const uint32_t hx = (uint32_t)sx & 1u;
        const uint32_t hy = (uint32_t)sy & 1u;
        const uint32_t ref_base = ram_r32(state + 24u) + (uint32_t)(iy * (int32_t)stride + ix);
        const uint32_t dst_base = ram_r32(state + 20u);
        const uint32_t nb = ram_r8(ctx + 52u);
        if (hy == 0u) {
            if (hx == 0u) {
                for (uint32_t i = 0; i < nb; i++) {
                    const uint32_t off = ram_r32(ctx + 24u + (i << 2));
                    mc4x4_00(dst_base + off, stride, ref_base + off, stride);
                }
            } else {
                for (uint32_t i = 0; i < nb; i++) {
                    const uint32_t off = ram_r32(ctx + 24u + (i << 2));
                    mc4x4_10(dst_base + off, stride, ref_base + off, stride);
                }
            }
        } else {
            if (hx == 0u) {
                for (uint32_t i = 0; i < nb; i++) {
                    const uint32_t off = ram_r32(ctx + 24u + (i << 2));
                    mc4x4_01(dst_base + off, stride, ref_base + off, stride);
                }
            } else {
                for (uint32_t i = 0; i < nb; i++) {
                    const uint32_t off = ram_r32(ctx + 24u + (i << 2));
                    mc4x4_11(dst_base + off, stride, ref_base + off, stride);
                }
            }
        }
    }
}

static inline void do_hvqm_decode_mc_types(uint32_t ctx, uint32_t state, uint32_t is_skip, uint32_t mb_type) {
    const uint8_t base_flag = (uint8_t)(((mb_type << 5) | (is_skip << 4)) & 0xFFu);
    if ((int32_t)is_skip == 1) {
        uint32_t cp = ctx, sp = state;
        for (int p = 0; p < 3; p++, cp += 56u, sp += 52u) {
            const uint32_t nb = ram_r8(cp + 52u);
            const uint32_t dst = ram_r32(sp + 8u);
            for (uint32_t i = 0; i < nb; i++) {
                const uint32_t idx = ram_r16(cp + 16u + (i << 1));
                g_mem[(dst + (idx << 1) + 1u) & 0x01FFFFFFu] = base_flag;
            }
        }
        return;
    }

    // Plane 0 (Y)
    {
        const uint32_t nb0 = ram_r8(ctx + 52u);
        if (nb0 > 0u) {
            const uint32_t dst0 = ram_r32(state + 8u);
            uint32_t run = ram_r32(state + 0u);
            bool by_loaded = false, ry_loaded = false;
            HvqmBitStream bs_by{}, bs_ry{};
            for (uint32_t i = 0; i < nb0; i++) {
                const uint32_t idx = ram_r16(ctx + 16u + (i << 1));
                if (run == 0u) {
                    if (!by_loaded) { bs_by.load(ctx + 24972u); by_loaded = true; }
                    const int32_t sym = (int16_t)bs_by.huff_decode();
                    if (sym == 0) {
                        g_mem[(dst0 + (idx << 1) + 1u) & 0x01FFFFFFu] = base_flag;
                        if (!ry_loaded) { bs_ry.load(ctx + 25012u); ry_loaded = true; }
                        run = bs_ry.huff_decode();
                    } else {
                        g_mem[(dst0 + (idx << 1) + 1u) & 0x01FFFFFFu] = (uint8_t)(base_flag | (uint8_t)sym);
                    }
                } else {
                    g_mem[(dst0 + (idx << 1) + 1u) & 0x01FFFFFFu] = base_flag;
                    run--;
                }
            }
            ram_w32(state + 0u, run);
            if (by_loaded) bs_by.store();
            if (ry_loaded) bs_ry.store();
        }
    }

    // Planes 1 & 2 (U & V)
    {
        const uint32_t nb1 = ram_r8(ctx + 108u);
        if (nb1 > 0u) {
            const uint32_t dst1 = ram_r32(state + 60u);
            const uint32_t dst2 = ram_r32(state + 112u);
            uint32_t run = ram_r32(state + 52u);
            bool buv_loaded = false, ruv_loaded = false;
            HvqmBitStream bs_buv{}, bs_ruv{};
            for (uint32_t i = 0; i < nb1; i++) {
                const uint32_t idx = ram_r16(ctx + 72u + (i << 1));
                const uint32_t off = (idx << 1) + 1u;
                if (run == 0u) {
                    if (!buv_loaded) { bs_buv.load(ctx + 24992u); buv_loaded = true; }
                    const int32_t sym = (int16_t)bs_buv.huff_decode();
                    if (sym == 0) {
                        g_mem[(dst1 + off) & 0x01FFFFFFu] = base_flag;
                        g_mem[(dst2 + off) & 0x01FFFFFFu] = base_flag;
                        if (!ruv_loaded) { bs_ruv.load(ctx + 25032u); ruv_loaded = true; }
                        run = bs_ruv.huff_decode();
                    } else {
                        g_mem[(dst1 + off) & 0x01FFFFFFu] = (uint8_t)(base_flag | ((uint32_t)sym & 0xFu));
                        g_mem[(dst2 + off) & 0x01FFFFFFu] = (uint8_t)(base_flag | (((uint32_t)sym >> 4) & 0xFu));
                    }
                } else {
                    g_mem[(dst1 + off) & 0x01FFFFFFu] = base_flag;
                    g_mem[(dst2 + off) & 0x01FFFFFFu] = base_flag;
                    run--;
                }
            }
            ram_w32(state + 52u, run);
            if (buv_loaded) bs_buv.store();
            if (ruv_loaded) bs_ruv.store();
        }
    }
}

// Fast frame-hoisted PB header pass (all 9 header streams hoisted across the entire frame; pure C++, thread-safe)
static inline void fast_decode_pb_header(HvqmFrameCtx& fc, int32_t width, int32_t height) {
    const uint32_t ctx = fc.ctx;
    uint32_t skip_val = 0u, skip_run = 0u;
    const bool has_skip = (ram_r32(ctx + 25140u) != 0u);
    HvqmBitStream bs_skip{};
    if (has_skip) {
        bs_skip.load(ctx + 25140u);
        skip_val = bs_skip.read_bit();
        skip_run = bs_skip.huff_decode_run255();
    }

    uint32_t mb_type = 0u, type_run = 0u;
    const bool has_type = (ram_r32(ctx + 25160u) != 0u);
    HvqmBitStream bs_type{};
    if (has_type) {
        bs_type.load(ctx + 25160u);
        const uint32_t b1 = bs_type.read_bit();
        const uint32_t b0 = bs_type.read_bit();
        mb_type = (b1 << 1) | b0;
        type_run = bs_type.huff_decode_run255();
    }

    HvqmBitStream bs_dc[3], bs_by{}, bs_ry{}, bs_buv{}, bs_ruv{};
    bool dc_loaded[3] = {false, false, false};
    bool by_loaded = false, ry_loaded = false, buv_loaded = false, ruv_loaded = false;
    uint32_t dc_acc[3] = {0x7Fu, 0x7Fu, 0x7Fu};
    uint32_t run_y = 0u, run_uv = 0u;

    auto flush_hdr = [&]() {
        if (has_skip) bs_skip.store();
        if (has_type) bs_type.store();
        for (int p = 0; p < 3; p++) if (dc_loaded[p]) bs_dc[p].store();
        if (by_loaded)  bs_by.store();
        if (ry_loaded)  bs_ry.store();
        if (buv_loaded) bs_buv.store();
        if (ruv_loaded) bs_ruv.store();
    };

    const uint32_t nb0 = fc.nb[0], nb1 = fc.nb[1], nb2 = fc.nb[2];
    const int32_t dc_min = fc.dc_min, dc_max = fc.dc_max;

    for (int32_t y = 0; y < height; y += 8) {
        uint32_t blk0 = fc.blk_row[0], blk1 = fc.blk_row[1], blk2 = fc.blk_row[2];
        for (int32_t x = 0; x < width; x += 8) {
            if (type_run == 0u) {
                const uint32_t b = bs_type.read_bit();
                mb_type = ram_r32(0x801DAB88u + b * 12u + (mb_type << 2));
                type_run = bs_type.huff_decode_run255();
            }
            type_run--;

            uint32_t is_skip = 0u;
            if (mb_type == 0u) {
                const uint32_t bcur[3] = {blk0, blk1, blk2};
                for (uint32_t p = 0; p < 3u; p++) {
                    const uint32_t nb = fc.nb[p];
                    if (nb > 0u) {
                        if (__builtin_expect(!dc_loaded[p], 0)) {
                            bs_dc[p].load(ctx + 24792u + p * 20u);
                            dc_loaded[p] = true;
                        }
                        uint32_t dc = dc_acc[p];
                        const uint32_t dst = bcur[p];
                        for (uint32_t i = 0; i < nb; i++) {
                            dc += (uint32_t)bs_dc[p].huff_decode_signed(dc_min, dc_max);
                            g_mem[(dst + (fc.idx[p][i] << 1)) & 0x01FFFFFFu] = (uint8_t)dc;
                        }
                        dc_acc[p] = dc;
                    }
                }
            } else {
                dc_acc[0] = dc_acc[1] = dc_acc[2] = 0x7Fu;
                if (skip_run == 0u) {
                    skip_val ^= 1u;
                    skip_run = bs_skip.huff_decode_run255();
                }
                skip_run--;
                is_skip = skip_val;
            }

            const uint8_t base_flag = (uint8_t)(((mb_type << 5) | (is_skip << 4)) & 0xFFu);
            if (is_skip == 1u) {
                for (uint32_t i = 0; i < nb0; i++) g_mem[(blk0 + (fc.idx[0][i] << 1) + 1u) & 0x01FFFFFFu] = base_flag;
                for (uint32_t i = 0; i < nb1; i++) g_mem[(blk1 + (fc.idx[1][i] << 1) + 1u) & 0x01FFFFFFu] = base_flag;
                for (uint32_t i = 0; i < nb2; i++) g_mem[(blk2 + (fc.idx[2][i] << 1) + 1u) & 0x01FFFFFFu] = base_flag;
            } else {
                for (uint32_t i = 0; i < nb0; i++) {
                    const uint32_t off = (fc.idx[0][i] << 1) + 1u;
                    if (run_y == 0u) {
                        if (__builtin_expect(!by_loaded, 0)) { bs_by.load(ctx + 24972u); by_loaded = true; }
                        const int32_t sym = (int16_t)bs_by.huff_decode();
                        if (sym == 0) {
                            g_mem[(blk0 + off) & 0x01FFFFFFu] = base_flag;
                            if (__builtin_expect(!ry_loaded, 0)) { bs_ry.load(ctx + 25012u); ry_loaded = true; }
                            run_y = bs_ry.huff_decode();
                        } else {
                            g_mem[(blk0 + off) & 0x01FFFFFFu] = (uint8_t)(base_flag | (uint8_t)sym);
                        }
                    } else {
                        g_mem[(blk0 + off) & 0x01FFFFFFu] = base_flag;
                        run_y--;
                    }
                }
                for (uint32_t i = 0; i < nb1; i++) {
                    const uint32_t off = (fc.idx[1][i] << 1) + 1u;
                    if (run_uv == 0u) {
                        if (__builtin_expect(!buv_loaded, 0)) { bs_buv.load(ctx + 24992u); buv_loaded = true; }
                        const int32_t sym = (int16_t)bs_buv.huff_decode();
                        if (sym == 0) {
                            g_mem[(blk1 + off) & 0x01FFFFFFu] = base_flag;
                            g_mem[(blk2 + off) & 0x01FFFFFFu] = base_flag;
                            if (__builtin_expect(!ruv_loaded, 0)) { bs_ruv.load(ctx + 25032u); ruv_loaded = true; }
                            run_uv = bs_ruv.huff_decode();
                        } else {
                            g_mem[(blk1 + off) & 0x01FFFFFFu] = (uint8_t)(base_flag | ((uint32_t)sym & 0xFu));
                            g_mem[(blk2 + off) & 0x01FFFFFFu] = (uint8_t)(base_flag | (((uint32_t)sym >> 4) & 0xFu));
                        }
                    } else {
                        g_mem[(blk1 + off) & 0x01FFFFFFu] = base_flag;
                        g_mem[(blk2 + off) & 0x01FFFFFFu] = base_flag;
                        run_uv--;
                    }
                }
            }

            blk0 += fc.bstep_x[0];
            blk1 += fc.bstep_x[1];
            blk2 += fc.bstep_x[2];
        }

        fc.blk_row[0] += fc.bstep_y[0];
        fc.blk_row[1] += fc.bstep_y[1];
        fc.blk_row[2] += fc.bstep_y[2];
    }

    flush_hdr();
}

static inline void do_hvqm_decode_pb_header(CPU* c, uint32_t seq, uint32_t state) {
    const uint32_t ctx = ram_r32(seq + 0u);
    const int32_t width  = (int32_t)ram_r16(seq + 4u);
    const int32_t height = (int32_t)ram_r16(seq + 6u);

    uint32_t skip_val = 0u, skip_run = 0u;
    bool has_skip = (ram_r32(ctx + 25140u) != 0u);
    HvqmBitStream bs_skip{};
    if (has_skip) {
        bs_skip.load(ctx + 25140u);
        skip_val = bs_skip.read_bit();
        skip_run = bs_skip.huff_decode_run255();
    }

    uint32_t mb_type = 0u, type_run = 0u;
    bool has_type = (ram_r32(ctx + 25160u) != 0u);
    HvqmBitStream bs_type{};
    if (has_type) {
        bs_type.load(ctx + 25160u);
        const uint32_t b1 = bs_type.read_bit();
        const uint32_t b0 = bs_type.read_bit();
        mb_type = (b1 << 1) | b0;
        type_run = bs_type.huff_decode_run255();
    }

    const int32_t dc_max = (int32_t)ram_r32(ctx + 0x8190u);
    const int32_t dc_min = (int32_t)ram_r32(ctx + 0x8194u);
    HvqmBitStream bs_dc[3];
    bool dc_loaded[3] = {false, false, false};

    for (int32_t y = 0; y < height; y += 8) {
        ram_w32(state + 20u,  ram_r32(state + 16u));
        ram_w32(state + 72u,  ram_r32(state + 68u));
        ram_w32(state + 124u, ram_r32(state + 120u));
        for (int32_t x = 0; x < width; x += 8) {
            if (type_run == 0u) {
                const uint32_t b = bs_type.read_bit();
                mb_type = ram_r32(0x801DAB88u + b * 12u + (mb_type << 2));
                type_run = bs_type.huff_decode_run255();
            }
            type_run--;

            if (mb_type == 0u) {
                uint32_t cp = ctx, sp = state;
                for (int p = 0; p < 3; p++, cp += 56u, sp += 52u) {
                    const uint32_t nb = ram_r8(cp + 52u);
                    if (nb > 0u) {
                        if (!dc_loaded[p]) { bs_dc[p].load(ctx + 24792u + (uint32_t)p * 20u); dc_loaded[p] = true; }
                        uint32_t dc = ram_r32(sp + 4u);
                        const uint32_t dst = ram_r32(sp + 8u);
                        for (uint32_t i = 0; i < nb; i++) {
                            const uint32_t idx = ram_r16(cp + 16u + (i << 1));
                            dc += (uint32_t)bs_dc[p].huff_decode_signed(dc_min, dc_max);
                            g_mem[(dst + (idx << 1)) & 0x01FFFFFFu] = (uint8_t)dc;
                        }
                        ram_w32(sp + 4u, dc);
                    }
                }
                do_hvqm_decode_mc_types(ctx, state, 0u, mb_type);
            } else {
                ram_w32(state + 4u,   0x7Fu);
                ram_w32(state + 56u,  0x7Fu);
                ram_w32(state + 108u, 0x7Fu);
                if (skip_run == 0u) {
                    skip_val ^= 1u;
                    skip_run = bs_skip.huff_decode_run255();
                }
                skip_run--;
                do_hvqm_decode_mc_types(ctx, state, skip_val, mb_type);
            }

            ram_w32(state + 20u,  ram_r32(state + 20u)  + ram_r16(state + 36u));
            ram_w32(state + 8u,   ram_r32(state + 8u)   + (ram_r32(state + 44u) << 1));
            ram_w32(state + 72u,  ram_r32(state + 72u)  + ram_r16(state + 88u));
            ram_w32(state + 60u,  ram_r32(state + 60u)  + (ram_r32(state + 96u) << 1));
            ram_w32(state + 124u, ram_r32(state + 124u) + ram_r16(state + 140u));
            ram_w32(state + 112u, ram_r32(state + 112u) + (ram_r32(state + 148u) << 1));
        }

        ram_w32(state + 16u, ram_r32(state + 16u) + ram_r32(state + 40u));
        const uint32_t b0 = ram_r32(state + 12u) + (ram_r32(state + 48u) << 1);
        ram_w32(state + 12u, b0); ram_w32(state + 8u, b0);

        ram_w32(state + 68u, ram_r32(state + 68u) + ram_r32(state + 92u));
        const uint32_t b1 = ram_r32(state + 64u) + (ram_r32(state + 100u) << 1);
        ram_w32(state + 64u, b1); ram_w32(state + 60u, b1);

        ram_w32(state + 120u, ram_r32(state + 120u) + ram_r32(state + 144u));
        const uint32_t b2 = ram_r32(state + 116u) + (ram_r32(state + 152u) << 1);
        ram_w32(state + 116u, b2); ram_w32(state + 112u, b2);
#ifdef __vita__
        g_vcount_lo += 64u;
        if (UNLIKELY(g_vcount_lo >= g_vlimit_lo)) {
            if (has_skip) bs_skip.store();
            if (has_type) bs_type.store();
            for (int p = 0; p < 3; p++) if (dc_loaded[p]) bs_dc[p].store();
            irq_poll_vita(c);
        }
#endif
    }

    if (has_skip) bs_skip.store();
    if (has_type) bs_type.store();
    for (int p = 0; p < 3; p++) {
        if (dc_loaded[p]) bs_dc[p].store();
    }
}

} // namespace

// fn_800AC6B8: YUV420 linear -> GX tiled I8 (Y 8x4) + IA8 (UV interleaved 4x4)
extern "C" void hle_fn_800AC6B8(CPU* c) {
    const uint32_t src_addr = c->r[3];
    const uint32_t dst_addr = c->r[4];
    const int32_t  w = (int32_t)c->r[5];
    const int32_t  h = (int32_t)c->r[6];
    if (w <= 0 || h <= 0) return;

    const uint8_t* const src_y = g_mem + (src_addr & 0x01FFFFFFu);
    const uint32_t y_bytes = (uint32_t)w * (uint32_t)h;
    const uint32_t uw = (uint32_t)w >> 1;
    const uint32_t uh = (uint32_t)h >> 1;
    const uint8_t* const src_u = src_y + y_bytes;
    const uint8_t* const src_v = src_u + ((uw * (uint32_t)h) >> 1);
#ifdef __vita__
    if (w >= 64 && (w & 7) == 0 && (h & 3) == 0) {
        const uint32_t y_phys  = dst_addr & 0x01FFFFFFu;
        const uint32_t uv_phys = (dst_addr + y_bytes) & 0x01FFFFFFu;
        gx::hvqm_fast_publish(y_phys, uv_phys, (uint32_t)w, (uint32_t)h, src_y, src_u, src_v);
        // Keep first 16 bytes of guest buffer updated for diagnostic logging
        memcpy(g_mem + y_phys, src_y, 16);
        uint8_t* uv0 = g_mem + uv_phys;
        for (uint32_t k = 0; k < 8u; k++) { uv0[k * 2] = src_u[k]; uv0[k * 2 + 1] = src_v[k]; }
        return;
    }
#endif
    uint8_t* dst = g_mem + (dst_addr & 0x01FFFFFFu);
    const uint32_t y_stride = (uint32_t)w & ~3u;
    const uint32_t y_tiles_x = (uint32_t)(w + 7) >> 3;

    // Part 1: Y plane -> GX TF_I8 (8x4 tiles, 32 bytes per tile)
    for (int32_t y = 0; y < h; y += 4) {
        const uint8_t* r0 = src_y + (uint32_t)y * (uint32_t)w;
        const uint8_t* r1 = r0 + y_stride;
        const uint8_t* r2 = r1 + y_stride;
        const uint8_t* r3 = r2 + y_stride;
        uint8_t* out = dst + (uint32_t)y * (uint32_t)w;
        for (uint32_t tx = 0; tx < y_tiles_x; tx++) {
            memcpy(out +  0, r0, 8); r0 += 8;
            memcpy(out +  8, r1, 8); r1 += 8;
            memcpy(out + 16, r2, 8); r2 += 8;
            memcpy(out + 24, r3, 8); r3 += 8;
            out += 32;
        }
    }

    // Part 2: U & V planes -> GX TF_IA8 (4x4 tiles, U in high/A byte, V in low/I byte)
    const uint32_t uv_tiles_x = (uw + 3u) >> 2;
    uint8_t* out_uv = dst + y_bytes;

    for (uint32_t y = 0; y < uh; y += 4u) {
        const uint8_t* u0 = src_u + y * uw;
        const uint8_t* u1 = u0 + uw;
        const uint8_t* u2 = u1 + uw;
        const uint8_t* u3 = u2 + uw;
        const uint8_t* v0 = src_v + y * uw;
        const uint8_t* v1 = v0 + uw;
        const uint8_t* v2 = v1 + uw;
        const uint8_t* v3 = v2 + uw;
        for (uint32_t tx = 0; tx < uv_tiles_x; tx++) {
#ifdef __ARM_NEON
            uint32_t ua, ub, va, vb;
            memcpy(&ua, u0, 4); memcpy(&ub, u1, 4);
            memcpy(&va, v0, 4); memcpy(&vb, v1, 4);
            uint32x2_t u01_32 = vset_lane_u32(ub, vdup_n_u32(ua), 1);
            uint32x2_t v01_32 = vset_lane_u32(vb, vdup_n_u32(va), 1);
            uint8x8x2_t uv01 = {{vreinterpret_u8_u32(u01_32), vreinterpret_u8_u32(v01_32)}};
            vst2_u8(out_uv + 0, uv01);

            memcpy(&ua, u2, 4); memcpy(&ub, u3, 4);
            memcpy(&va, v2, 4); memcpy(&vb, v3, 4);
            uint32x2_t u23_32 = vset_lane_u32(ub, vdup_n_u32(ua), 1);
            uint32x2_t v23_32 = vset_lane_u32(vb, vdup_n_u32(va), 1);
            uint8x8x2_t uv23 = {{vreinterpret_u8_u32(u23_32), vreinterpret_u8_u32(v23_32)}};
            vst2_u8(out_uv + 16, uv23);
#else
            out_uv[ 0] = u0[0]; out_uv[ 1] = v0[0]; out_uv[ 2] = u0[1]; out_uv[ 3] = v0[1];
            out_uv[ 4] = u0[2]; out_uv[ 5] = v0[2]; out_uv[ 6] = u0[3]; out_uv[ 7] = v0[3];
            out_uv[ 8] = u1[0]; out_uv[ 9] = v1[0]; out_uv[10] = u1[1]; out_uv[11] = v1[1];
            out_uv[12] = u1[2]; out_uv[13] = v1[2]; out_uv[14] = u1[3]; out_uv[15] = v1[3];
            out_uv[16] = u2[0]; out_uv[17] = v2[0]; out_uv[18] = u2[1]; out_uv[19] = v2[1];
            out_uv[20] = u2[2]; out_uv[21] = v2[2]; out_uv[22] = u2[3]; out_uv[23] = v2[3];
            out_uv[24] = u3[0]; out_uv[25] = v3[0]; out_uv[26] = u3[1]; out_uv[27] = v3[1];
            out_uv[28] = u3[2]; out_uv[29] = v3[2]; out_uv[30] = u3[3]; out_uv[31] = v3[3];
#endif
            u0 += 4; u1 += 4; u2 += 4; u3 += 4;
            v0 += 4; v1 += 4; v2 += 4; v3 += 4;
            out_uv += 32;
        }
    }
}

extern "C" void hle_fn_80131310(CPU* c) {
    do_hvqm_weight_im_block(c->r[3], c->r[4], c->r[5],
                            (uint8_t)c->r[6], (uint8_t)c->r[7],
                            (uint8_t)c->r[8], (uint8_t)c->r[9]);
}

extern "C" void hle_fn_801314C0(CPU* c) {
    do_hvqm_decode_intra_block(c->r[3], c->r[4], c->r[5],
                               (uint8_t)c->r[6], (uint8_t)c->r[7], c->r[8]);
}

extern "C" void hle_fn_80131AAC(CPU* c) {
    uint8_t out16[16];
    int32_t scale_acc = (int32_t)ram_r32(c->r[5]);
    const int32_t coeff = do_hvqm_decode_intra_basis(c->r[3], out16, scale_acc, c->r[6]);
    ram_w32(c->r[5], (uint32_t)scale_acc);
    memcpy(g_mem + (c->r[4] & 0x01FFFFFFu), out16, 16);
    c->r[3] = (uint32_t)coeff;
}

extern "C" void hle_fn_8013215C(CPU* c) {
    mc4x4_00(c->r[3], c->r[4], c->r[5], c->r[6]);
}

extern "C" void hle_fn_80132180(CPU* c) {
    mc4x4_10(c->r[3], c->r[4], c->r[5], c->r[6]);
}

extern "C" void hle_fn_801322A4(CPU* c) {
    mc4x4_01(c->r[3], c->r[4], c->r[5], c->r[6]);
}

extern "C" void hle_fn_801323B8(CPU* c) {
    mc4x4_11(c->r[3], c->r[4], c->r[5], c->r[6]);
}

extern "C" void hle_fn_8013252C(CPU* c) {
    do_hvqm_mc_block(c->r[3], c->r[4], (int32_t)c->r[5], (int32_t)c->r[6]);
}

extern "C" void hle_fn_8013262C(CPU* c) {
    do_hvqm_decode_mc_types(c->r[3], c->r[4], c->r[5], c->r[6]);
}

extern "C" void hle_fn_80132A20(CPU* c) {
    const uint32_t hx = ram_r32(c->r[1] + 8u);
    const uint32_t hy = ram_r32(c->r[1] + 12u);
    do_hvqm_decode_pb_block(c->r[3], c->r[4], c->r[5], c->r[6], c->r[7],
                            c->r[8], c->r[9], c->r[10], hx, hy);
}

extern "C" void hle_fn_80133420(CPU* c) {
    uint8_t out16[16];
    int32_t scale_acc = (int32_t)ram_r32(c->r[5]);
    const int32_t coeff = do_hvqm_decode_pb_basis(c->r[3], out16, scale_acc, c->r[6], c->r[7], c->r[8]);
    ram_w32(c->r[5], (uint32_t)scale_acc);
    memcpy(g_mem + (c->r[4] & 0x01FFFFFFu), out16, 16);
    c->r[3] = (uint32_t)coeff;
}

extern "C" void hle_fn_8013380C(CPU* c) {
    do_hvqm_decode_pb_mb(c->r[3], c->r[4], (int32_t)c->r[5], (int32_t)c->r[6]);
}

extern "C" void hle_fn_80133A14(CPU* c) {
    do_hvqm_decode_intra_mb(c->r[3], c->r[4]);
}

extern "C" void hle_fn_80133BC4(CPU* c) {
    g_huff_gen++;
    do_hvqm_decode_pb_header(c, c->r[3], c->r[4]);
}

static void hvqm_decode_pb_frame_impl(uint32_t seq, uint32_t dst, uint32_t ref0, uint32_t ref1) {
    const uint32_t ctx  = ram_r32(seq + 0u);
    const int32_t width  = (int32_t)ram_r16(seq + 4u);
    const int32_t height = (int32_t)ram_r16(seq + 6u);

    g_huff_gen++;
    g_huff_in_frame = true;

    HvqmFrameCtx fc{};
    fc.ctx       = ctx;
    fc.w_stride  = ram_r16(ctx + 0x625Cu);
    fc.flag_6260 = ram_r8(ctx + 0x6260u);
    fc.sh98      = ram_r8(ctx + 0x8198u) & 0x3Fu;
    fc.sh99      = ram_r8(ctx + 0x8199u) & 0x3Fu;
    fc.dc_max    = (int32_t)ram_r32(ctx + 0x8190u);
    fc.dc_min    = (int32_t)ram_r32(ctx + 0x8194u);

    uint32_t d_cur = dst, r0_cur = ref0, r1_cur = ref1;
    for (uint32_t p = 0; p < 3u; p++) {
        const uint32_t cp = ctx + p * 56u;
        fc.blk_init[p]   = ram_r32(cp + 4u);
        fc.blk_stride[p] = ram_r16(cp + 12u);
        fc.stride[p]     = ram_r16(cp + 40u);
        fc.psize[p]      = ram_r32(cp + 44u);
        fc.shx[p]        = ram_r8(cp + 48u) & 0x3Fu;
        fc.shy[p]        = ram_r8(cp + 49u) & 0x3Fu;
        fc.nb[p]         = ram_r8(cp + 52u);
        if (fc.nb[p] > 4u) fc.nb[p] = 4u;
        for (uint32_t i = 0; i < fc.nb[p]; i++) {
            fc.idx[p][i] = ram_r16(cp + 16u + (i << 1));
            fc.off[p][i] = ram_r32(cp + 24u + (i << 2));
        }
        fc.step_x[p]  = (fc.shx[p] >= 32u) ? 0u : (8u >> fc.shx[p]);
        fc.step_y[p]  = ((fc.shy[p] >= 32u) ? 0u : (8u >> fc.shy[p])) * fc.stride[p];
        fc.bstep_x[p] = (uint32_t)ram_r8(cp + 50u) << 1;
        fc.bstep_y[p] = (fc.blk_stride[p] * (uint32_t)ram_r8(cp + 51u)) << 1;

        fc.dst_row[p] = d_cur;
        fc.ref0[p]    = r0_cur;
        fc.ref1[p]    = r1_cur;
        fc.ref_cur[p] = r0_cur;
        fc.blk_row[p] = fc.blk_init[p];
        d_cur  += fc.psize[p];
        r0_cur += fc.psize[p];
        r1_cur += fc.psize[p];
    }

    // Pass 1: Decode PB header (fills block flags & intra DC cells)
    fast_decode_pb_header(fc, width, height);

    // Reset row pointers & load raw basis/copy pointers for Pass 2
    for (uint32_t p = 0; p < 3u; p++) {
        fc.blk_row[p] = fc.blk_init[p];
        fc.raw_ptr[p] = ram_r32(ctx + (p << 4) + 0x61DCu);
    }

    const uint32_t mv_sx[2] = { ram_r8(ctx + 0x819Au), ram_r8(ctx + 0x819Bu) };
    const uint32_t mv_sy[2] = { ram_r8(ctx + 0x819Cu), ram_r8(ctx + 0x819Du) };
    const int32_t  mv_rx[2] = { (mv_sx[0] + 5u < 32u) ? (int32_t)(1u << (mv_sx[0] + 5u)) : 0,
                                (mv_sx[1] + 5u < 32u) ? (int32_t)(1u << (mv_sx[1] + 5u)) : 0 };
    const int32_t  mv_ry[2] = { (mv_sy[0] + 5u < 32u) ? (int32_t)(1u << (mv_sy[0] + 5u)) : 0,
                                (mv_sy[1] + 5u < 32u) ? (int32_t)(1u << (mv_sy[1] + 5u)) : 0 };

    int32_t prev_ref = -1;
    int32_t mv_x = 0, mv_y = 0;
    HvqmBitStream bs_mvx{}, bs_mvy{};
    bool mv_loaded = false;
    auto ensure_mv_loaded = [&]() {
        if (__builtin_expect(!mv_loaded, 0)) {
            bs_mvx.load(ctx + 25100u);
            bs_mvy.load(ctx + 25120u);
            mv_loaded = true;
        }
    };
    auto flush_all = [&]() {
        if (mv_loaded) {
            bs_mvx.store();
            bs_mvy.store();
            mv_loaded = false;
        }
        fc.flush_streams();
    };

    int32_t my = 0;
    for (int32_t y = 0; y < height; y += 8, my += 16) {
        fc.dst_cur[0] = fc.dst_row[0]; fc.blk_cur[0] = fc.blk_row[0];
        fc.dst_cur[1] = fc.dst_row[1]; fc.blk_cur[1] = fc.blk_row[1];
        fc.dst_cur[2] = fc.dst_row[2]; fc.blk_cur[2] = fc.blk_row[2];
        int32_t mx = 0;
        for (int32_t x = 0; x < width; x += 8, mx += 16) {
            const uint8_t flag = g_mem[(fc.blk_cur[0] + 1u) & 0x01FFFFFFu];
            const uint32_t mtype = (flag >> 5) & 3u;
            if (mtype == 0u) {
                fast_decode_intra_mb(fc);
            } else {
                const int32_t ref_idx = (int32_t)mtype - 1;
                if (ref_idx != prev_ref) {
                    prev_ref = ref_idx;
                    if (ref_idx == 0) {
                        fc.ref_cur[0] = fc.ref0[0];
                        fc.ref_cur[1] = fc.ref0[1];
                        fc.ref_cur[2] = fc.ref0[2];
                    } else {
                        fc.ref_cur[0] = fc.ref1[0];
                        fc.ref_cur[1] = fc.ref1[1];
                        fc.ref_cur[2] = fc.ref1[2];
                    }
                    mv_x = 0;
                    mv_y = 0;
                }
                ensure_mv_loaded();
                // Decode mv_x delta
                {
                    const uint32_t sx = mv_sx[ref_idx];
                    const int32_t range = mv_rx[ref_idx];
                    uint32_t val = bs_mvx.huff_decode();
                    val = (sx < 32u) ? (val << sx) : 0u;
                    for (int32_t k = (int32_t)sx - 1; k >= 0; k--) {
                        val += bs_mvx.read_bit() << (uint32_t)k;
                    }
                    mv_x += (int32_t)val;
                    if (mv_x >= range)       mv_x -= (range << 1);
                    else if (mv_x < -range)  mv_x += (range << 1);
                }
                // Decode mv_y delta
                {
                    const uint32_t sy = mv_sy[ref_idx];
                    const int32_t range = mv_ry[ref_idx];
                    uint32_t val = bs_mvy.huff_decode();
                    val = (sy < 32u) ? (val << sy) : 0u;
                    for (int32_t k = (int32_t)sy - 1; k >= 0; k--) {
                        val += bs_mvy.read_bit() << (uint32_t)k;
                    }
                    mv_y += (int32_t)val;
                    if (mv_y >= range)       mv_y -= (range << 1);
                    else if (mv_y < -range)  mv_y += (range << 1);
                }

                if ((flag & 0x10u) == 0u) {
                    fast_decode_pb_mb(fc, mx + mv_x, my + mv_y);
                } else {
                    fast_mc_block(fc, mx + mv_x, my + mv_y);
                }
            }

            fc.dst_cur[0] += fc.step_x[0]; fc.blk_cur[0] += fc.bstep_x[0];
            fc.dst_cur[1] += fc.step_x[1]; fc.blk_cur[1] += fc.bstep_x[1];
            fc.dst_cur[2] += fc.step_x[2]; fc.blk_cur[2] += fc.bstep_x[2];
        }

        fc.dst_row[0] += fc.step_y[0]; fc.blk_row[0] += fc.bstep_y[0];
        fc.dst_row[1] += fc.step_y[1]; fc.blk_row[1] += fc.bstep_y[1];
        fc.dst_row[2] += fc.step_y[2]; fc.blk_row[2] += fc.bstep_y[2];
    }

    flush_all();
    g_huff_in_frame = false;
}

static void hvqm_decode_i_plane_impl(uint32_t ctx, uint32_t plane, uint32_t dst) {
    g_huff_gen++;
    g_huff_in_frame = true;

    const uint32_t pinfo   = ctx + plane * 56u;
    const uint32_t stride  = ram_r16(pinfo + 40u);
    const int32_t  bw      = (int32_t)ram_r16(pinfo + 8u);
    int32_t        bh      = (int32_t)ram_r16(pinfo + 10u);
    const uint32_t bstride = (uint32_t)ram_r16(pinfo + 12u) << 1;
    const uint32_t row_step = stride << 2;
    const uint32_t blk0    = ram_r32(pinfo + 4u);

    const uint32_t w_stride  = ram_r16(ctx + 0x625Cu);
    const uint8_t  flag_6260 = ram_r8(ctx + 0x6260u);
    const uint32_t sh98      = ram_r8(ctx + 0x8198u) & 0x3Fu;
    const uint32_t ptr_slot  = ctx + (plane << 4) + 0x61DCu;
    uint32_t raw_ptr         = ram_r32(ptr_slot);
    HvqmBitStream bs_scale{};
    bool scale_loaded = false;
    auto get_scale = [&]() -> HvqmBitStream& {
        if (__builtin_expect(!scale_loaded, 0)) {
            bs_scale.load(ctx + plane * 20u + 0x6150u);
            scale_loaded = true;
        }
        return bs_scale;
    };

    uint32_t row_prev = blk0;
    uint32_t row_cur  = blk0;
    uint32_t row_next = blk0 + bstride;

    auto decode_row = [&](uint32_t row_dst) {
        if (bw <= 0) return;
        const uint8_t* pcur = g_mem + (row_cur & 0x01FFFFFFu);
        uint8_t next_dc   = pcur[0];
        uint8_t next_flag = pcur[1];
        uint8_t prev_dc   = next_dc;

        auto decode_block = [&](uint32_t bdst, uint8_t cur_dc, uint8_t cur_flag) {
            if (cur_flag == 0u) {
                const uint8_t* pp = g_mem + (row_prev & 0x01FFFFFFu);
                const uint8_t* pn = g_mem + (row_next & 0x01FFFFFFu);
                const uint8_t top   = (pp[1] & 0x77u) ? cur_dc : pp[0];
                const uint8_t bot   = (pn[1] & 0x77u) ? cur_dc : pn[0];
                const uint8_t right = (next_flag & 0x77u) ? cur_dc : next_dc;
                do_hvqm_weight_im_block(bdst, stride, cur_dc, top, bot, prev_dc, right);
                prev_dc = cur_dc;
            } else if (cur_flag == 8u) {
                uint8_t* d = g_mem + (bdst & 0x01FFFFFFu);
                uint32_t fill32 = (uint32_t)cur_dc * 0x01010101u;
                memcpy(d, &fill32, 4); d += stride;
                memcpy(d, &fill32, 4); d += stride;
                memcpy(d, &fill32, 4); d += stride;
                memcpy(d, &fill32, 4);
                prev_dc = cur_dc;
            } else {
                if (cur_flag == 6u) {
                    uint8_t* d = g_mem + (bdst & 0x01FFFFFFu);
                    const uint8_t* s = g_mem + (raw_ptr & 0x01FFFFFFu);
                    memcpy(d, s +  0, 4); d += stride;
                    memcpy(d, s +  4, 4); d += stride;
                    memcpy(d, s +  8, 4); d += stride;
                    memcpy(d, s + 12, 4);
                    raw_ptr += 16u;
                } else {
                    do_hvqm_decode_intra_block_ex(ctx, w_stride, flag_6260, sh98,
                                                  bdst, stride, cur_dc, cur_flag, raw_ptr, get_scale());
                }
                prev_dc = next_dc;
            }
            row_prev += 2u;
            row_next += 2u;
        };

        for (int32_t col = 0; col < bw - 1; col++) {
            const uint8_t cur_dc   = next_dc;
            const uint8_t cur_flag = next_flag;
            row_cur += 2u;
            const uint8_t* pc = g_mem + (row_cur & 0x01FFFFFFu);
            next_dc   = pc[0];
            next_flag = pc[1];
            decode_block(row_dst, cur_dc, cur_flag);
            row_dst += 4u;
        }
        const uint8_t cur_dc   = next_dc;
        const uint8_t cur_flag = next_flag;
        row_cur += 6u;
        decode_block(row_dst, cur_dc, cur_flag);
        row_prev += 4u;
        row_next += 4u;
    };

    if (bh > 0) {
        decode_row(dst);
        dst += row_step;
        bh--;
    }
    row_prev = blk0;
    while (bh > 1) {
        decode_row(dst);
        dst += row_step;
        bh--;
    }
    if (bh > 0) {
        row_next = row_cur;
        decode_row(dst);
    }

    ram_w32(ptr_slot, raw_ptr);
    if (scale_loaded) bs_scale.store();
    g_huff_in_frame = false;
}

#ifdef __vita__
struct HvqmWorkerJob {
    uint8_t  kind; // 0 = PB frame, 1 = I plane
    uint32_t a, b, c, d;
};
static HvqmWorkerJob g_hvqm_job{};
static SceUID g_hvqm_work_sema = -1;
static SceUID g_hvqm_done_sema = -1;
static std::atomic<bool> g_hvqm_done{true};

static int hvqm_worker_thread(SceSize, void*) {
    for (;;) {
        if (sceKernelWaitSema(g_hvqm_work_sema, 1, nullptr) < 0) break;
        const HvqmWorkerJob j = g_hvqm_job;
        if (j.kind == 0u) {
            hvqm_decode_pb_frame_impl(j.a, j.b, j.c, j.d);
        } else {
            hvqm_decode_i_plane_impl(j.a, j.b, j.c);
        }
        g_hvqm_done.store(true, std::memory_order_release);
        sceKernelSignalSema(g_hvqm_done_sema, 1);
    }
    return 0;
}

static bool hvqm_worker_ensure_started() {
    static bool init_done = false;
    static bool init_ok = false;
    if (init_done) return init_ok;
    init_done = true;
    g_hvqm_work_sema = sceKernelCreateSema("hvqm_work", 0, 0, 4, nullptr);
    g_hvqm_done_sema = sceKernelCreateSema("hvqm_done", 0, 0, 4, nullptr);
    if (g_hvqm_work_sema < 0 || g_hvqm_done_sema < 0) return false;
    // Run on idle Core 1/2 via SCE_KERNEL_CPU_MASK_USER_ALL (never pin Core 0!)
    // Priority 0x68 ensures HVQM4 decode is never preempted behind low-priority OS tasks.
    SceUID th = sceKernelCreateThread("hvqm_worker", hvqm_worker_thread, 0x68,
                                      64 * 1024, 0, SCE_KERNEL_CPU_MASK_USER_ALL, nullptr);
    if (th < 0) return false;
    if (sceKernelStartThread(th, 0, nullptr) < 0) return false;
    init_ok = true;
    return true;
}

static inline bool hvqm_run_offloaded(CPU* c, const HvqmWorkerJob& job) {
    if (!hvqm_worker_ensure_started()) return false;
    while (sceKernelPollSema(g_hvqm_done_sema, 1) >= 0) {}
    g_hvqm_job = job;
    g_hvqm_done.store(false, std::memory_order_release);
    sceKernelSignalSema(g_hvqm_work_sema, 1);
    // Overlap Core 0 (main thread, script VM, MusyX audio) with Core 1/2 HVQM4 decode!
    // Only advance virtual clock when the next scheduled event is already due in real wall time.
    while (!g_hvqm_done.load(std::memory_order_acquire)) {
        int64_t wait_ns = clock_ns_until_next_event_wallclock();
        if (wait_ns <= 0) {
            idle_hint(c);
        } else {
            SceUInt tout = (SceUInt)(wait_ns / 1000);
            if (tout < 150u) tout = 150u;
            else if (tout > 1500u) tout = 1500u;
            sceKernelWaitSema(g_hvqm_done_sema, 1, &tout);
        }
    }
    return true;
}
#endif

extern "C" void hle_fn_80131D4C(CPU* c) {
    HvqmBitStream bs{};
    bs.load(c->r[3]);
    const uint32_t sym = bs.huff_decode();
    bs.store();
    c->r[3] = sym;
}

extern "C" void hle_fn_80131FDC(CPU* c) {
    const uint32_t ctx   = c->r[3];
    const uint32_t plane = c->r[4];
    const uint32_t dst   = c->r[5];
#ifdef __vita__
    if (hvqm_run_offloaded(c, {1u, ctx, plane, dst, 0u})) return;
#endif
    hvqm_decode_i_plane_impl(ctx, plane, dst);
}

extern "C" void hle_fn_8013418C(CPU* c) {
    const uint32_t seq  = c->r[3];
    const uint32_t dst  = c->r[4];
    const uint32_t ref0 = c->r[5];
    const uint32_t ref1 = c->r[6];
#ifdef __vita__
    if (hvqm_run_offloaded(c, {0u, seq, dst, ref0, ref1})) return;
#endif
    hvqm_decode_pb_frame_impl(seq, dst, ref0, ref1);
}

// fn_800A99CC: HVQM4 decoder thread waits for a free video frame buffer in queue (hnd + 100).
// Original game busy-spins calling fn_800A92DC until main thread releases a buffer at VI retrace,
// preventing gcn-recomp's virtual clock idle_hint() from firing and burning ~10 ms/frame.
extern "C" void hle_fn_800A99CC(CPU* c) {
    const uint32_t hnd = c->r[3];
    uint32_t buf = 0u;
    for (;;) {
        c->r[3] = ram_r32(hnd + 100u);
        fn_800A92DC(c);
        buf = c->r[3];
        if (buf != 0u) break;
        ram_w32(hnd + 932u, 0u);
        if (ram_r32(hnd + 928u) != 0u &&
            (ram_r32(hnd + 1000u) | ram_r32(hnd + 1004u)) == 0u) {
            c->r[3] = ram_r32(hnd + 0u);
            fn_800AB5FC(c);
            if ((int32_t)c->r[3] == 0) {
                ram_w32(hnd + 1004u, 1u);
                ram_w32(hnd + 1000u, 0u);
                ram_w32(hnd + 924u, 1u);
                const uint32_t cb = ram_r32(hnd + 1024u);
                if (cb != 0u) {
                    c->r[3] = hnd;
                    c->r[4] = ram_r32(hnd + 1028u);
                    call_indirect(c, cb);
                }
            }
        }
        idle_hint(c);
    }
    const uint32_t slot = ram_r32(hnd + 1040u);
    c->r[3] = ram_r32(hnd + 100u);
    c->r[4] = ram_r32(slot + 16u);
    fn_800A9270(c);
    ram_w32(slot + 16u, buf);
    ram_w32(slot + 12u, ram_r32(buf + 20u));
}

// GX FIFO command stream parser.
#include "../runtime.h"
#include "gx.h"
#include "texture.h"
#include <atomic>
#include <cmath>

const char* func_name(uint32_t addr);
void pe_signal_token(uint16_t token, bool interrupt);
void pe_signal_finish();

namespace gx {

#ifdef __vita__
bool renderer_try_display_list(uint32_t addr, uint32_t size);
void renderer_draw_shape_dl(uint32_t dl_addr, uint32_t dl_size, uint32_t pos_off,
                            uint32_t nrm_off, uint8_t flags, uint8_t tail_bytes);
#endif

State g_state;

static inline uint16_t be16(const uint8_t* p) { return (uint16_t)((p[0] << 8) | p[1]); }
static inline uint32_t be32(const uint8_t* p) { return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | p[3]; }

static const uint32_t kCompSize[8] = {1, 1, 2, 2, 4, 0, 0, 0};
static const uint32_t kColorSize[8] = {2, 3, 4, 2, 3, 4, 0, 0};

static inline uint32_t attr_size(uint32_t desc, uint32_t direct_size) {
    switch (desc) {
    case 1: return direct_size;
    case 2: return 1;
    case 3: return 2;
    default: return 0;
    }
}

bool g_fe_threaded = false;

static uint32_t vertex_size_from(const uint32_t* cp, int vat) {
    uint32_t vcd_lo = cp[0x50], vcd_hi = cp[0x60];
    uint32_t a = cp[0x70 + vat], b = cp[0x80 + vat], c = cp[0x90 + vat];
    uint32_t size = 0;
    if (vcd_lo & 1) size++;                      // PNMTXIDX
    for (int i = 0; i < 8; i++) if (vcd_lo & (2u << i)) size++;  // TEXnMTXIDX
    // position
    {
        uint32_t cnt = (a & 1) ? 3 : 2;
        size += attr_size((vcd_lo >> 9) & 3, cnt * kCompSize[(a >> 1) & 7]);
    }
    // normal
    {
        uint32_t desc = (vcd_lo >> 11) & 3;
        if (desc) {
            bool nbt = (a >> 9) & 1;
            bool idx3 = (a >> 31) & 1;
            uint32_t comp = kCompSize[(a >> 10) & 7];
            if (desc == 1) size += (nbt ? 9 : 3) * comp;
            else {
                uint32_t isz = desc == 2 ? 1 : 2;
                size += (nbt && idx3) ? 3 * isz : isz;
            }
        }
    }
    // colors
    size += attr_size((vcd_lo >> 13) & 3, kColorSize[(a >> 14) & 7]);
    size += attr_size((vcd_lo >> 15) & 3, kColorSize[(a >> 18) & 7]);
    // texcoords
    uint32_t tcnt[8], tfmt[8];
    tcnt[0] = (a >> 21) & 1; tfmt[0] = (a >> 22) & 7;
    tcnt[1] = b & 1;         tfmt[1] = (b >> 1) & 7;
    tcnt[2] = (b >> 9) & 1;  tfmt[2] = (b >> 10) & 7;
    tcnt[3] = (b >> 18) & 1; tfmt[3] = (b >> 19) & 7;
    tcnt[4] = (b >> 27) & 1; tfmt[4] = (b >> 28) & 7;
    tcnt[5] = (c >> 5) & 1;  tfmt[5] = (c >> 6) & 7;
    tcnt[6] = (c >> 14) & 1; tfmt[6] = (c >> 15) & 7;
    tcnt[7] = (c >> 23) & 1; tfmt[7] = (c >> 24) & 7;
    for (int i = 0; i < 8; i++) {
        uint32_t desc = (vcd_hi >> (2 * i)) & 3;
        size += attr_size(desc, (tcnt[i] ? 2 : 1) * kCompSize[tfmt[i]]);
    }
    return size;
}

static uint32_t vertex_size_uncached(int vat) { return vertex_size_from(g_state.cp, vat); }

static void load_cp(uint8_t reg, uint32_t v) {
#ifdef __vita__
    if (g_state.cp[reg] == v) return;
    g_state.cp[reg] = v;
    if (reg >= 0x50u) g_state.cp_gen++;
#else
    g_state.cp[reg] = v;
    g_state.cp_gen++;
#endif
}

static void load_xf(uint32_t addr, uint32_t n, const uint8_t* data) {
#ifdef GCN_CALL_TRACE
    // GCN_POSMTX_STACK=<x>,<y>,<z> prints the guest call stack the first few times a
    // position matrix with that view-space translation (within 0.5) is loaded, which
    // names the code placing the object. Needs a build with GCN_TRACE_CALLS; see
    // ENTER()/RET() in recomp.h.
    // The guest's call stack is only there to read while the front end runs inline
    // (GCN_GX_SYNC=1); on its own thread it is somewhere else entirely by now.
    static const char* want = getenv("GCN_POSMTX_STACK");
    if (want && !g_fe_threaded && n == 12 && (addr & 3) == 0 && addr < 0x100) {
        float wx = 0, wy = 0, wz = 0;
        sscanf(want, "%f,%f,%f", &wx, &wy, &wz);
        float tx, ty, tz;
        const uint32_t w0 = be32(data + 12), w1 = be32(data + 28), w2 = be32(data + 44);
        memcpy(&tx, &w0, 4);
        memcpy(&ty, &w1, 4);
        memcpy(&tz, &w2, 4);
        static int shown;
        if (fabsf(tx - wx) < 0.5f && fabsf(ty - wy) < 0.5f && fabsf(tz - wz) < 0.5f && shown++ < 3) {
            CPU* c = cpu_current();
            fprintf(stderr, "[posmtx] frame %u id=%u t=%.2f,%.2f,%.2f, guest call stack innermost first:\n",
                    g_frame_counter, addr / 4, (double)tx, (double)ty, (double)tz);
            const uint32_t have = c && c->depth < 256 ? c->depth : 0;
            for (uint32_t i = 1; i <= have; i++)
                fprintf(stderr, "[posmtx]   %08X %s\n", c->stack[have - i],
                        func_name(c->stack[have - i]));
        }
    }
#endif
#ifndef __vita__
    // With GCN_VTXLOG=<frame>, every position-matrix load of that frame is printed as
    // the game sent it, so a matrix that reaches a draw wrong can be traced to the load.
    static const uint32_t vtxlog = getenv("GCN_VTXLOG") ? (uint32_t)atoi(getenv("GCN_VTXLOG")) : 0;
    if (vtxlog && g_frame_counter == vtxlog && addr < 0x100) {
        fprintf(stderr, "[xfload] addr=%03X n=%u:", addr, n);
        for (uint32_t i = 0; i < n; i++) {
            const uint32_t w = be32(data + 4 * i);
            float f;
            memcpy(&f, &w, 4);
            fprintf(stderr, " %.2f", f);
        }
        fprintf(stderr, "\n");
    }
#endif
#ifdef __vita__
    if (addr + n <= 0x800u) {
        uint32_t first_chg = ~0u, last_chg = 0u;
        uint32_t* dst = g_state.xf_mem + addr;
        for (uint32_t i = 0; i < n; i++) {
            uint32_t v;
            memcpy(&v, data + 4u * i, 4u);
            v = GCN_BSWAP32(v);
            if (dst[i] != v) {
                dst[i] = v;
                if (first_chg == ~0u) first_chg = addr + i;
                last_chg = addr + i;
            }
        }
        if (first_chg != ~0u) xf_mem_written_range(first_chg, last_chg);
        return;
    }
    if (addr >= 0x1000u && addr + n <= 0x1100u) {
        uint32_t reg = addr - 0x1000u;
        for (uint32_t i = 0; i < n; i++, reg++) {
            uint32_t v;
            memcpy(&v, data + 4u * i, 4u);
            v = GCN_BSWAP32(v);
            uint32_t& r = g_state.xf_regs[reg];
            if (r == v) continue;
            r = v;
            xf_reg_written(reg);
            if (reg == 0x05u || reg == 0x09u || (reg >= 0x1Au && reg <= 0x26u) || reg == 0x3Fu) g_state.pixel_dirty = true;
        }
        return;
    }
#endif
    for (uint32_t i = 0; i < n; i++, addr++) {
        uint32_t v = be32(data + 4 * i);
        if (addr < 0x800) {
            if (g_state.xf_mem[addr] != v) {
                g_state.xf_mem[addr] = v;
                xf_mem_written(addr);
            }
        } else if (addr >= 0x1000 && addr < 0x1100) {
            const uint32_t reg = addr - 0x1000;
            uint32_t& r = g_state.xf_regs[reg];
            if (r == v) continue;
            r = v;
            xf_reg_written(reg);
            // The ones the pixel state is built from: clip mode, colour channel count,
            // viewport, projection, texgen count. The rest feed the vertex transform only.
            if (reg == 0x05 || reg == 0x09 || (reg >= 0x1A && reg <= 0x26) || reg == 0x3F) g_state.pixel_dirty = true;
        }
    }
}

static void load_indexed(int array, uint32_t w) {
    uint32_t index = w >> 16;
    uint32_t size = ((w >> 12) & 0xF) + 1;
    uint32_t addr = w & 0xFFF;
    uint32_t base = g_state.cp[0xA0 + array];
    uint32_t stride = g_state.cp[0xB0 + array];
    const uint8_t* src = phys_ptr(base + index * stride);
    for (uint32_t i = 0; i < size; i++) {
        if (addr + i < 0x800) {
            const uint32_t v = be32(src + 4 * i);
            if (g_state.xf_mem[addr + i] != v) {
                g_state.xf_mem[addr + i] = v;
                xf_mem_written(addr + i);
            }
        }
    }
}

static void load_bp(uint32_t w) {
    uint32_t reg = w >> 24;
    uint32_t v = w & 0xFFFFFF;
    if (reg == 0xFE) { g_state.bp_mask = v; return; }
    if (g_state.bp_mask != 0xFFFFFF) {
        v = (g_state.bp[reg] & ~g_state.bp_mask) | (v & g_state.bp_mask);
        g_state.bp_mask = 0xFFFFFF;
    }
    const uint32_t prev = g_state.bp[reg];
#ifdef __vita__
    if (reg == 0x65u) {
        g_state.bp[reg] = v;
        uint32_t src = (g_state.bp[0x64] & 0x1FFFFF) << 5;
        uint32_t tmem = (v & 0x3FF) << 9;
        uint32_t count = ((v >> 10) & 0x7FF) * 16 * 2;
        if (tlut_load(src, tmem, count)) {
            uint8_t idx_mask = 0u;
            for (uint32_t m = 0; m < 8u; m++) {
                const uint32_t img0 = g_state.bp[(m < 4u ? 0x88u : 0xA8u) + (m & 3u)];
                const uint32_t fmt = (img0 >> 20) & 0xFu;
                if (fmt == 8u || fmt == 9u || fmt == 10u) idx_mask |= (uint8_t)(1u << m);
            }
            if (idx_mask) {
                g_state.pixel_dirty = true;
                g_state.tex_bp_dirty |= idx_mask;
            }
        }
        return;
    }
    if (reg >= 0xE0u && reg <= 0xE7u) {
        g_state.bp[reg] = v;
        renderer_bp_write(reg, v);
        return;
    }
    if (prev != v) {
        g_state.bp[reg] = v;
        if (reg >= 0x80u && reg <= 0xBFu) {
            const uint32_t sub = reg & 0x1Cu;
            const uint32_t map = (reg >= 0xA0u ? 4u : 0u) + (reg & 3u);
            if (sub == 0x00u) {
                g_state.pixel_dirty = true;
                if ((prev ^ v) & 0x60u) g_state.tex_bp_dirty |= (uint8_t)(1u << map);
            } else if (sub == 0x08u || sub == 0x14u || sub == 0x18u) {
                g_state.pixel_dirty = true;
                g_state.tex_bp_dirty |= (uint8_t)(1u << map);
            } else if (sub == 0x04u) {
                const uint32_t base = (reg & 0xE0u) | (reg & 3u);
                if ((g_state.bp[base] >> 5) & 3u) {
                    g_state.pixel_dirty = true;
                    g_state.tex_bp_dirty |= (uint8_t)(1u << map);
                }
            }
            return;
        }
        if (reg == 0x64u) return;
        g_state.pixel_dirty = true;
        if ((reg >= 0xC0u && reg <= 0xDFu) ||
            (reg >= 0x28u && reg <= 0x2Fu) ||
            (reg == 0x00u && ((prev ^ v) & 0x003C00u)) ||
            (reg == 0xF3u && ((prev ^ v) & 0xFF0000u)) ||
            (reg >= 0xF6u && reg <= 0xFDu && ((prev ^ v) & 0xFu))) {
            g_state.bp_tev_serial++;
        }
    }
    if (__builtin_expect(reg == 0x52u, 0)) {
        uint32_t dest = (g_state.bp[0x4B] & 0x1FFFFF) << 5;
        renderer_efb_copy(dest, (v >> 14) & 1);
        g_state.pixel_dirty = true;
        g_state.tex_bp_dirty = 0xFFu;
    } else if (__builtin_expect(!g_fe_threaded, 0)) {
        if (reg == 0x45u && (v & 2)) pe_signal_finish();
        else if (reg == 0x47u) pe_signal_token((uint16_t)v, false);
        else if (reg == 0x48u) pe_signal_token((uint16_t)v, true);
    }
    return;
#endif
    if (prev != v) {
        g_state.pixel_dirty = true;
    }
    g_state.bp[reg] = v;
    switch (reg) {
    case 0x45:  // PE_DONE
        if ((v & 2) && !g_fe_threaded) pe_signal_finish();
        break;
    case 0x47: if (!g_fe_threaded) pe_signal_token((uint16_t)v, false); break;
    case 0x48: if (!g_fe_threaded) pe_signal_token((uint16_t)v, true); break;
    case 0x52: {  // copy execute
        uint32_t dest = (g_state.bp[0x4B] & 0x1FFFFF) << 5;
        renderer_efb_copy(dest, (v >> 14) & 1);
        // The copy may have minted a texture id for an address a draw samples.
        g_state.pixel_dirty = true;
        break;
    }
    case 0x65:
        g_state.pixel_dirty = true;  // TLUT load: palette contents changed
        break;
    }
    renderer_bp_write(reg, v);
}

// Cached against State::cp_gen, since it is derived from the CP registers alone. It is
// asked for once per draw command, and a race frame issues some 13,000 of those.
uint32_t vertex_size(int vat) {
    static uint32_t cached[8];
    static uint32_t valid, gen;
    if (gen != g_state.cp_gen) { valid = 0; gen = g_state.cp_gen; }
    if (!(valid & (1u << vat))) {
        cached[vat] = vertex_size_uncached(vat);
        valid |= 1u << vat;
    }
    return cached[vat];
}

// ---- skim (see gx.h) ----
#ifdef __vita__
extern "C" {
uint32_t g_vita_cp_shadow[256] = {};
uint32_t g_vita_cp_valid[8] = {};
uint32_t g_vita_cp_gen = 1;
}
#define s_cp g_vita_cp_shadow
#define s_cp_valid_mask g_vita_cp_valid
#define s_cp_gen g_vita_cp_gen
#else
static uint32_t s_cp[256];
static uint32_t s_cp_gen = 1;
#endif
static uint32_t s_bp[256];
static uint32_t s_bp_mask = 0xFFFFFF;

static uint32_t skim_vertex_size(int vat) {
    static uint32_t cached[8];
    static uint32_t valid, gen;
    if (gen != s_cp_gen) { valid = 0; gen = s_cp_gen; }
    if (!(valid & (1u << vat))) {
        cached[vat] = vertex_size_from(s_cp, vat);
        valid |= 1u << vat;
    }
    return cached[vat];
}

#ifdef __vita__
bool skim_bp_mask_is_full() { return s_bp_mask == 0xFFFFFFu; }
uint32_t skim_vertex_size_for_vat(int vat) { return skim_vertex_size(vat & 7); }

bool skim_try_set_cp(uint8_t reg, uint32_t val) {
    const uint32_t word = reg >> 5;
    const uint32_t bit  = 1u << (reg & 31u);
    if ((s_cp_valid_mask[word] & bit) && s_cp[reg] == val) return false;
    s_cp_valid_mask[word] |= bit;
    if (s_cp[reg] != val) {
        s_cp[reg] = val;
        if (reg >= 0x50u && reg < 0xA0u) s_cp_gen++;
    }
    return true;
}

void skim_invalidate_cp() {
    memset(s_cp_valid_mask, 0, sizeof(s_cp_valid_mask));
    s_cp_gen++;
}

bool skim_dl_is_pure(uint32_t addr, uint32_t size) {
    if (size < 16u || size > 0x200000u) return false;
    struct SkimDlCache {
        uint32_t addr, size, s0, s1, s2;
        uint32_t vsz;
        uint8_t  vat;
        uint8_t  pure;
    };
    static SkimDlCache* s_dl_cache = new SkimDlCache[2048]();
    const uint8_t* dp = phys_ptr(addr);
    uint32_t s0, s1, s2;
    memcpy(&s0, dp, 4);
    memcpy(&s1, dp + (size >> 1), 4);
    memcpy(&s2, dp + size - 4, 4);
    const uint32_t slot = ((addr >> 5) ^ (size >> 2) ^ (addr >> 16)) & 2047u;
    SkimDlCache& ce = s_dl_cache[slot];
    if (ce.addr == addr && ce.size == size && ce.s0 == s0 && ce.s1 == s1 && ce.s2 == s2 &&
        ce.vat < 8 && ce.vsz == skim_vertex_size(ce.vat)) {
        return ce.pure != 0;
    }
    bool pure_geom = true;
    uint32_t dpos = 0;
    uint32_t draws = 0;
    int single_vat = -1;
    bool multi_vat = false;
    while (dpos < size) {
        const uint8_t op = dp[dpos];
        if (op == 0x00 || op == 0x48 || op == 0x44) { dpos += 1; continue; }
        if ((op & 0xF8) >= 0x80 && (op & 0xF8) <= 0xA0) {
            if (dpos + 3 > size) { pure_geom = false; break; }
            const int v = op & 7;
            if (single_vat < 0) single_vat = v;
            else if (single_vat != v) multi_vat = true;
            const uint32_t cnt = be16(dp + dpos + 1);
            const uint32_t n = 3 + skim_vertex_size(v) * cnt;
            if (dpos + n > size) { pure_geom = false; break; }
            dpos += n;
            draws++;
            continue;
        }
        pure_geom = false;
        break;
    }
    if (draws == 0) pure_geom = false;
    if (!multi_vat && single_vat >= 0) {
        ce.addr = addr; ce.size = size;
        ce.s0 = s0; ce.s1 = s1; ce.s2 = s2;
        ce.vat = (uint8_t)single_vat;
        ce.vsz = skim_vertex_size(single_vat);
        ce.pure = pure_geom ? 1 : 0;
    }
    return pure_geom;
}
#endif

// The BP write's effect as far as the guest can see it, with the write mask applied the
// way load_bp applies it.
static void skim_bp(uint32_t w, std::vector<uint8_t>& out, SkimSyncFn sync) {
    const uint32_t reg = w >> 24;
    uint32_t v = w & 0xFFFFFF;
    if (reg == 0xFE) { s_bp_mask = v; return; }
    if (s_bp_mask != 0xFFFFFF) {
        v = (s_bp[reg] & ~s_bp_mask) | (v & s_bp_mask);
        s_bp_mask = 0xFFFFFF;
    }
    s_bp[reg] = v;
    switch (reg) {
    case 0x45: if (v & 2) sync(SkimSync::Finish, v, out); break;
    case 0x47: sync(SkimSync::Token, v, out); break;
    case 0x48: sync(SkimSync::TokenInt, v, out); break;
    case 0x52: if ((v >> 14) & 1) sync(SkimSync::Frame, v, out); break;  // display copy
    }
}

uint32_t skim(const uint8_t* data, uint32_t len, bool partial_ok, std::vector<uint8_t>& out, SkimSyncFn sync, uint32_t* need_out) {
    uint32_t pos = 0;
    uint32_t need = 0;
    uint32_t run = 0;
    auto flush_run = [&](uint32_t end_pos) {
        if (end_pos > run) {
            out.insert(out.end(), data + run, data + end_pos);
            run = end_pos;
        }
    };
    if (out.capacity() < out.size() + len) out.reserve(out.size() + std::max<size_t>(len, 4096u));
    while (pos < len) {
        const uint8_t* p = data + pos;
        const uint32_t avail = len - pos;
        const uint8_t cmd = p[0];
        need = 0;
        switch (cmd) {
        case 0x00: case 0x48: case 0x44: need = 1; break;
        case 0x08: {
            if (avail < 6) goto partial;
            const uint8_t reg = p[1];
            const uint32_t val = be32(p + 2);
#ifdef __vita__
            s_cp_valid_mask[reg >> 5] |= 1u << (reg & 31u);
#endif
            if (s_cp[reg] != val) {
                s_cp[reg] = val;
                if (reg >= 0x50u && reg < 0xA0u) s_cp_gen++;
            }
            need = 6;
            break;
        }
        case 0x10: {
            if (avail < 5) goto partial;
            const uint32_t n = (p[2] & 0xFu) + 1u;
            need = 5 + 4 * n;
            if (avail < need) goto partial;
            break;
        }
        case 0x20: case 0x28: case 0x30: case 0x38:
            if (avail < 5) goto partial;
            need = 5;
            break;
        case 0x40: {
            if (avail < 9) goto partial;
            const uint32_t addr = be32(p + 1) & 0x03FFFFFF, size = be32(p + 5);
#ifdef __vita__
            // Pure geometry display lists (only NOPs + draw prims, no CP/XF/BP/LOAD_INDX)
            // are forwarded as 9-byte 0x40 references instead of inlining megabytes into
            // g_skim_out, letting gx::process() hit the static GPU VBO cache in O(1).
            if (skim_dl_is_pure(addr, size)) {
                pos += 9;
                continue;
            }
#endif
            flush_run(pos);
            // Inlined: the list's memory may be rewritten before the front end reads it.
            skim(phys_ptr(addr), size, false, out, sync);
            pos += 9;
            run = pos;
            continue;
        }
#ifdef __vita__
        case 0x42:
            if (avail < 21) goto partial;
            need = 21;
            break;
#endif
        case 0x61: {
            if (avail < 5) goto partial;
            const uint8_t reg = p[1];
            if (__builtin_expect(reg != 0x45 && reg != 0x47 && reg != 0x48 && reg != 0x52 && reg != 0xFE, 1)) {
                s_bp_mask = 0xFFFFFF;
                pos += 5;
                while (pos + 5 <= len && data[pos] == 0x61) {
                    const uint8_t r2 = data[pos + 1];
                    if (__builtin_expect(r2 == 0x45 || r2 == 0x47 || r2 == 0x48 || r2 == 0x52 || r2 == 0xFE, 0)) break;
                    pos += 5;
                }
                continue;
            }
            const uint32_t w = be32(p + 1);
            if (reg == 0xFE) {
                s_bp_mask = w & 0xFFFFFF;
            } else {
                flush_run(pos + 5);
                skim_bp(w, out, sync);
            }
            pos += 5;
            continue;
        }
        default:
            if (cmd & 0x80) {
                if (avail < 3) goto partial;
                const uint32_t count = be16(p + 1);
                need = 3 + skim_vertex_size(cmd & 7) * count;
                if (avail < need) goto partial;
                break;
            }
            need = 1;  // process() logs it and skips a byte; so will the front end
            break;
        }
        pos += need;
        continue;
    partial:
        flush_run(pos);
        // A display list's truncated last command is dropped, as process() drops it.
        if (need_out) *need_out = need;
        return partial_ok ? pos : len;
    }
    flush_run(pos);
    return pos;
}

uint32_t process(const uint8_t* data, uint32_t len, bool partial_ok) {
    uint32_t pos = 0;
    while (pos < len) {
        const uint8_t* p = data + pos;
        uint32_t avail = len - pos;
        uint8_t cmd = p[0];
        uint32_t need;
        switch (cmd) {
        case 0x00: pos += 1; continue;           // NOP
        case 0x48: pos += 1; continue;           // invalidate vertex cache
        case 0x08:                               // LOAD_CP_REG
            if (avail < 6) goto partial;
            load_cp(p[1], be32(p + 2));
            pos += 6;
            continue;
        case 0x10: {                             // LOAD_XF_REG
            if (avail < 5) goto partial;
            uint32_t w = be32(p + 1);
            uint32_t n = ((w >> 16) & 0xF) + 1;
            need = 5 + 4 * n;
            if (avail < need) goto partial;
            load_xf(w & 0xFFFF, n, p + 5);
            pos += need;
            continue;
        }
        case 0x20: case 0x28: case 0x30: case 0x38:  // LOAD_INDX_A..D
            if (avail < 5) goto partial;
            load_indexed(12 + ((cmd - 0x20) >> 3), be32(p + 1));
            pos += 5;
            continue;
        case 0x40: {                             // CALL_DL
            if (avail < 9) goto partial;
            uint32_t addr = be32(p + 1) & 0x03FFFFFF, size = be32(p + 5);
#ifdef __vita__
            if (renderer_try_display_list(addr, size)) {
                pos += 9;
                continue;
            }
#endif
            process(phys_ptr(addr), size, false);
            pos += 9;
            continue;
        }
#ifdef __vita__
        case 0x42: {                             // VITA_SHAPE_DL (pre-morphed LE pos/nrm ring + static DL)
            if (avail < 21) goto partial;
            renderer_draw_shape_dl(be32(p + 1) & 0x03FFFFFFu, be32(p + 5),
                                   be32(p + 9), be32(p + 13), p[17], p[18]);
            pos += 21;
            continue;
        }
#endif
        case 0x44: pos += 1; continue;
        case 0x61:                               // LOAD_BP_REG
            if (avail < 5) goto partial;
            load_bp(be32(p + 1));
            pos += 5;
            continue;
        default:
            if (cmd & 0x80) {
                if (avail < 3) goto partial;
                int vat = cmd & 7;
                uint16_t count = be16(p + 1);
                uint32_t vsz = vertex_size(vat);
                // A draw in a format the game never set is the parser off its stream: the
                // bytes here are not a command. Said once; GCN_FEED_DUMP has the stream.
                if (!g_state.cp[0x70 + vat]) {
                    static bool warned;
                    if (!warned) { warned = true; LOG(LOG_GX, "draw %02X of %u vertices with VAT%d never set at +%u of %u: the command stream is misparsed", cmd, count, vat, pos, len); }
                }
                need = 3 + vsz * count;
                if (avail < need) goto partial;
                DrawCall dc{(uint8_t)(cmd & 0xF8), (uint8_t)vat, count, p + 3, vsz};
                renderer_draw(dc);
                pos += need;
                continue;
            }
            LOG(LOG_GX, "unknown GX opcode %02X at +%u of %u", cmd, pos, len);
            pos += 1;  // resync by skipping
            continue;
        }
    partial:
        if (!partial_ok) LOG(LOG_GX, "truncated command %02X in display list", cmd);
        return partial_ok ? pos : len;
    }
    return pos;
}


}  // namespace gx

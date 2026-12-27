// Native C++ HLE for Pokemon Channel (USA GPAE01) bytecode script VM (fn_800808D0)
// and its 5-byte tagged cell / stack / variable helpers (0x8007F484..0x8008127F).
// Eliminates per-byte stack copies, memcpy-to-stack unaligned loads, and binary-search
// opcode dispatch on Core 0 (~15-20x faster than recompiled PPC).
#include "runtime.h"
#include "recomp.h"
#include <cstdint>
#include <cstring>

extern "C" {
void fn_8007F8B8(CPU* c); // ScrCell_ToString (int/float sprintf fallback)
void fn_80084358(CPU* c); // ScrVM_CleanupOnHalt
void fn_800843E8(CPU* c); // ScrVM_OnReturn
void fn_80152DAC(CPU* c); // atoi
void call_indirect(CPU* c, uint32_t target);
void vita_devmenu_poll_guest(CPU* c) __attribute__((weak));
}

namespace {

static constexpr uint32_t kGlobalsAddr   = 0x802C49A8u;
static constexpr uint32_t kSyscallTbl    = 0x802282E0u;

static inline uint32_t bswap32(uint32_t v) { return __builtin_bswap32(v); }

static inline uint32_t ram_r32(uint32_t a) {
    uint32_t v;
    memcpy(&v, g_mem + (a & 0x01FFFFFFu), 4);
    return bswap32(v);
}
static inline void ram_w32(uint32_t a, uint32_t v) {
    v = bswap32(v);
    memcpy(g_mem + (a & 0x01FFFFFFu), &v, 4);
}
static inline uint8_t* ram_ptr(uint32_t a) {
    return g_mem + (a & 0x01FFFFFFu);
}

static inline uint32_t load_be32(const uint8_t* p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return bswap32(v);
}
static inline void store_be32(uint8_t* p, uint32_t v) {
    v = bswap32(v);
    memcpy(p, &v, 4);
}
static inline float load_be_f32(const uint8_t* p) {
    uint32_t u = load_be32(p);
    float f;
    memcpy(&f, &u, 4);
    return f;
}
static inline void store_be_f32(uint8_t* p, float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    store_be32(p, u);
}

static inline int32_t cell_to_int(const uint8_t* cell) {
    const uint8_t tag = cell[0];
    if (__builtin_expect(tag == 0u || tag == 2u, 1)) {
        return (int32_t)load_be32(cell + 1);
    }
    return FCTIWZ((double)load_be_f32(cell + 1));
}
static inline float cell_to_float(const uint8_t* cell) {
    if (cell[0] == 1u) {
        return load_be_f32(cell + 1);
    }
    return (float)(int32_t)load_be32(cell + 1);
}
static inline void cell_set_int(uint8_t* cell, int32_t v) {
    cell[0] = 0u;
    store_be32(cell + 1, (uint32_t)v);
}
static inline void cell_set_float(uint8_t* cell, float v) {
    cell[0] = 1u;
    store_be_f32(cell + 1, v);
}
static inline void cell_set_string(uint8_t* cell, uint32_t ptr) {
    cell[0] = 4u;
    store_be32(cell + 1, ptr);
}
static inline void copy5(uint8_t* dst, const uint8_t* src) {
    uint32_t w;
    memcpy(&w, src, 4);
    memcpy(dst, &w, 4);
    dst[4] = src[4];
}

static inline void cell_inc(uint8_t* cell) {
    const uint8_t tag = cell[0];
    if (tag == 0u || tag == 2u) {
        cell_set_int(cell, (int32_t)load_be32(cell + 1) + 1);
    } else if (tag == 1u) {
        cell_set_float(cell, load_be_f32(cell + 1) + 1.0f);
    }
}
static inline void cell_dec(uint8_t* cell) {
    const uint8_t tag = cell[0];
    if (tag == 0u || tag == 2u) {
        cell_set_int(cell, (int32_t)load_be32(cell + 1) - 1);
    } else if (tag == 1u) {
        cell_set_float(cell, load_be_f32(cell + 1) - 1.0f);
    }
}

static inline int32_t str_cell_to_int(CPU* c, uint32_t vm, const uint8_t* cell) {
    const uint8_t tag = cell[0];
    if (tag != 3u && tag != 4u) return 0;
    uint32_t str_ptr;
    if (tag == 4u) {
        str_ptr = load_be32(cell + 1);
    } else {
        const uint32_t idx = load_be32(cell + 1);
        const uint32_t str_tbl = ram_r32(ram_r32(vm + 8u) + 36u);
        str_ptr = ram_r32(str_tbl + (idx << 2));
    }
    c->r[3] = str_ptr;
    fn_80152DAC(c);
    return (int32_t)c->r[3];
}

static inline void coerce_str_cell(CPU* c, uint32_t vm, uint8_t* cell) {
    const uint8_t tag = cell[0];
    if (__builtin_expect(tag == 3u || tag == 4u, 0)) {
        cell_set_int(cell, str_cell_to_int(c, vm, cell));
    }
}

static inline int32_t ppc_divw(int32_t x, int32_t y) {
    if (__builtin_expect(y == 0 || (x == INT32_MIN && y == -1), 0)) {
        return x < 0 ? -1 : 0;
    }
    return x / y;
}

static inline void do_unary_op(CPU* c, uint32_t vm, uint8_t* cell, uint8_t op) {
    coerce_str_cell(c, vm, cell);
    if (cell[0] == 1u) {
        const float f = load_be_f32(cell + 1);
        if (op == 3u) {
            cell_set_float(cell, -f);
        } else if (op == 17u) {
            cell_set_float(cell, (f == 0.0f) ? 1.0f : 0.0f);
        } else if (op == 4u) {
            cell_set_int(cell, 0);
        }
    } else {
        const int32_t v = cell_to_int(cell);
        if (op == 3u) {
            cell_set_int(cell, (int32_t)(-(uint32_t)v));
        } else if (op == 17u) {
            cell_set_int(cell, v == 0 ? 1 : 0);
        } else if (op == 4u) {
            cell_set_int(cell, ~v);
        }
    }
}

static inline void do_bin_arith(CPU* c, uint32_t vm, uint8_t* lhs, uint8_t* rhs, uint8_t* out, uint8_t op) {
    coerce_str_cell(c, vm, rhs);
    coerce_str_cell(c, vm, lhs);
    if (rhs[0] == 1u || lhs[0] == 1u) {
        const float b = cell_to_float(rhs);
        const float a = cell_to_float(lhs);
        float res = 0.0f;
        switch (op) {
        case 5u: res = a + b; break;
        case 6u: res = a - b; break;
        case 7u: res = a * b; break;
        case 8u: res = a / b; break;
        case 9u: res = 0.0f; break;
        default: break;
        }
        cell_set_float(out, res);
    } else {
        const int32_t b = cell_to_int(rhs);
        const int32_t a = cell_to_int(lhs);
        int32_t res = 0;
        switch (op) {
        case 5u: res = (int32_t)((uint32_t)a + (uint32_t)b); break;
        case 6u: res = (int32_t)((uint32_t)a - (uint32_t)b); break;
        case 7u: res = (int32_t)((uint32_t)a * (uint32_t)b); break;
        case 8u: res = ppc_divw(a, b); break;
        case 9u: {
            const int32_t q = ppc_divw(a, b);
            res = (int32_t)((uint32_t)a - (uint32_t)((int32_t)((uint32_t)q * (uint32_t)b)));
            break;
        }
        default: break;
        }
        cell_set_int(out, res);
    }
}

static inline void do_bitwise(CPU* c, uint32_t vm, uint8_t* lhs, uint8_t* rhs, uint8_t* out, uint8_t op) {
    coerce_str_cell(c, vm, rhs);
    coerce_str_cell(c, vm, lhs);
    if (rhs[0] == 1u || lhs[0] == 1u) {
        cell_set_int(out, 0);
        return;
    }
    const uint32_t b = (uint32_t)cell_to_int(rhs);
    const uint32_t a = (uint32_t)cell_to_int(lhs);
    uint32_t res = 0u;
    switch (op) {
    case 20u: res = a & b; break;
    case 21u: res = a ^ b; break;
    case 22u: res = a | b; break;
    case 23u: {
        const int32_t sa = (int32_t)a;
        const uint32_t n = b & 0x3Fu;
        res = (n >= 32u) ? (uint32_t)(sa >> 31) : (uint32_t)(sa >> n);
        break;
    }
    case 24u:
        res = (b & 0x20u) ? 0u : (a << (b & 31u));
        break;
    default: break;
    }
    cell_set_int(out, (int32_t)res);
}

static inline void do_compare(CPU* c, uint32_t vm, uint8_t* lhs, uint8_t* rhs, uint8_t* out, uint8_t op) {
    coerce_str_cell(c, vm, rhs);
    coerce_str_cell(c, vm, lhs);
    int32_t res = 0;
    if (rhs[0] == 1u || lhs[0] == 1u) {
        const float b = cell_to_float(rhs);
        const float a = cell_to_float(lhs);
        switch (op) {
        case 11u: res = (b == a) ? 1 : 0; break;
        case 12u: res = (b != a) ? 1 : 0; break;
        case 13u: res = (a >  b) ? 1 : 0; break;
        case 14u: res = (a <  b) ? 1 : 0; break;
        case 15u: res = (a >= b) ? 1 : 0; break;
        case 16u: res = (a <= b) ? 1 : 0; break;
        case 18u: res = (FCTIWZ((double)b) != 0 && FCTIWZ((double)a) != 0) ? 1 : 0; break;
        case 19u: res = (FCTIWZ((double)b) != 0 || FCTIWZ((double)a) != 0) ? 1 : 0; break;
        default: break;
        }
    } else {
        const int32_t b = cell_to_int(rhs);
        const int32_t a = cell_to_int(lhs);
        switch (op) {
        case 11u: res = (a == b) ? 1 : 0; break;
        case 12u: res = (a != b) ? 1 : 0; break;
        case 13u: res = (a >  b) ? 1 : 0; break;
        case 14u: res = (a <  b) ? 1 : 0; break;
        case 15u: res = (a >= b) ? 1 : 0; break;
        case 16u: res = (a <= b) ? 1 : 0; break;
        case 18u: res = (b != 0 && a != 0) ? 1 : 0; break;
        case 19u: res = (b != 0 || a != 0) ? 1 : 0; break;
        default: break;
        }
    }
    cell_set_int(out, res);
}

static inline uint32_t resolve_var_ref(uint32_t vm, const uint8_t* code, uint32_t& pc, uint32_t stack_addr) {
    int32_t scope, idx;
    const uint8_t* p = code + pc;
    if (__builtin_expect(p[0] == 5u, 1)) {
        pc += 5u;
        scope = (int32_t)(int8_t)p[1];
        idx = ((int32_t)(int8_t)p[2] << 16) | ((int32_t)p[3] << 8) | (int32_t)p[4];
    } else {
        scope = cell_to_int(p);
        idx   = cell_to_int(p + 5);
        pc += 10u;
    }
    uint32_t addr = 0u;
    if (__builtin_expect(scope >= 0, 1)) {
        const int32_t base = (int32_t)ram_r32(vm + 548u + ((uint32_t)scope << 2));
        addr = stack_addr + (uint32_t)((base + idx) * 5);
    } else if (scope == -1) {
        addr = kGlobalsAddr + (uint32_t)(idx * 5);
    }
    ram_w32(vm + 720u, addr);
    return addr;
}

} // namespace

// ---------------------------------------------------------------------------
// Exported HLE entry points
// ---------------------------------------------------------------------------

extern "C" void hle_ScrStack_Push(CPU* c) {
    const uint32_t vm = c->r[3];
    const int32_t sp = (int32_t)ram_r32(vm + 20u);
    const uint32_t st = ram_r32(vm + 24u);
    copy5(ram_ptr(st + (uint32_t)(sp * 5)), ram_ptr(c->r[4]));
    ram_w32(vm + 20u, (uint32_t)(sp + 1));
}

extern "C" void hle_ScrStack_Pop(CPU* c) {
    const uint32_t vm = c->r[3];
    const int32_t sp = (int32_t)ram_r32(vm + 20u) - 1;
    ram_w32(vm + 20u, (uint32_t)sp);
    const uint32_t st = ram_r32(vm + 24u);
    copy5(ram_ptr(c->r[4]), ram_ptr(st + (uint32_t)(sp * 5)));
}

extern "C" void hle_fn_8007F58C(CPU* c) {
    const uint32_t vm = c->r[3];
    const int32_t depth = (int32_t)c->r[4];
    const int32_t sp = (int32_t)ram_r32(vm + 20u);
    const uint32_t st = ram_r32(vm + 24u);
    copy5(ram_ptr(c->r[5]), ram_ptr(st + (uint32_t)((sp - depth - 1) * 5)));
}

extern "C" void hle_fn_8007F61C(CPU* c) {
    const uint32_t vm = c->r[3];
    const int32_t sp = (int32_t)ram_r32(vm + 20u);
    const uint32_t st = ram_r32(vm + 24u);
    const uint8_t tag = *ram_ptr(st + (uint32_t)((sp - 1) * 5));
    c->r[3] = (tag == 0u || tag == 2u) ? 1u : 0u;
}

extern "C" void hle_fn_8007F65C(CPU* c) {
    const uint32_t vm = c->r[3];
    const int32_t sp = (int32_t)ram_r32(vm + 20u);
    const uint32_t st = ram_r32(vm + 24u);
    const uint8_t tag = *ram_ptr(st + (uint32_t)((sp - 1) * 5));
    c->r[3] = (tag == 1u) ? 1u : 0u;
}

extern "C" void hle_fn_8007F680(CPU* c) {
    const uint32_t vm = c->r[3];
    const int32_t sp = (int32_t)ram_r32(vm + 20u);
    const uint32_t st = ram_r32(vm + 24u);
    const uint8_t tag = *ram_ptr(st + (uint32_t)((sp - 1) * 5));
    c->r[3] = (tag == 3u || tag == 4u) ? 1u : 0u;
}

extern "C" void hle_fn_8007F6C0(CPU* c) {
    const uint32_t vm = c->r[3];
    const uint32_t fp_sp = ram_r32(vm + 28u);
    ram_w32(vm + 32u + (fp_sp << 2), ram_r32(vm + 20u));
    ram_w32(vm + 28u, fp_sp + 1u);
}

extern "C" void hle_fn_8007F6E4(CPU* c) {
    const uint32_t vm = c->r[3];
    const uint32_t fp_sp = ram_r32(vm + 28u) - 1u;
    ram_w32(vm + 28u, fp_sp);
    ram_w32(vm + 20u, ram_r32(vm + 32u + (fp_sp << 2)));
}

extern "C" void hle_fn_8007F708(CPU* c) {
    const uint32_t vm = c->r[3];
    const uint32_t cs = ram_r32(vm + 288u);
    ram_w32(vm + 292u + (cs << 2), ram_r32(vm + 16u));
    ram_w32(vm + 288u, cs + 1u);
}

extern "C" void hle_fn_8007F72C(CPU* c) {
    const uint32_t vm = c->r[3];
    const int32_t cs = (int32_t)ram_r32(vm + 288u);
    if (cs <= 0) return;
    const uint32_t ncs = (uint32_t)(cs - 1);
    ram_w32(vm + 288u, ncs);
    ram_w32(vm + 16u, ram_r32(vm + 292u + (ncs << 2)));
}

extern "C" void hle_ScrCell_ToInt(CPU* c) {
    c->r[3] = (uint32_t)cell_to_int(ram_ptr(c->r[3]));
}

extern "C" void hle_ScrCell_ToFloat(CPU* c) {
    c->f[1].d = (double)cell_to_float(ram_ptr(c->r[3]));
}

extern "C" void hle_ScrCell_SetFloat(CPU* c) {
    cell_set_float(ram_ptr(c->r[3]), (float)c->f[1].d);
}

extern "C" void hle_ScrCell_SetInt(CPU* c) {
    cell_set_int(ram_ptr(c->r[3]), (int32_t)c->r[4]);
}

extern "C" void hle_ScrCell_SetString(CPU* c) {
    cell_set_string(ram_ptr(c->r[3]), c->r[4]);
}

extern "C" void hle_fn_8007FA74(CPU* c) {
    c->r[3] = (uint32_t)str_cell_to_int(c, c->r[3], ram_ptr(c->r[4]));
}

extern "C" void hle_fn_8007FB20(CPU* c) {
    cell_inc(ram_ptr(c->r[3]));
}

extern "C" void hle_ScrCell_Decrement(CPU* c) {
    cell_dec(ram_ptr(c->r[3]));
}

extern "C" void hle_Scr_FetchInt(CPU* c) {
    const uint32_t vm = c->r[3];
    const uint32_t pc = ram_r32(vm + 16u);
    const uint32_t code = ram_r32(ram_r32(vm + 8u) + 32u);
    ram_w32(vm + 16u, pc + 5u);
    c->r[3] = (uint32_t)cell_to_int(ram_ptr(code + pc));
}

extern "C" void hle_fn_8007FC78(CPU* c) {
    const uint32_t vm = c->r[3];
    const uint32_t pc = ram_r32(vm + 16u);
    const uint32_t code = ram_r32(ram_r32(vm + 8u) + 32u);
    ram_w32(vm + 16u, pc + 5u);
    const uint8_t* p = ram_ptr(code + pc);
    if (c->r[4] != 0u) ram_w32(c->r[4], (uint32_t)(int32_t)(int8_t)p[1]);
    if (c->r[5] != 0u) {
        const int32_t idx = ((int32_t)(int8_t)p[2] << 16) | ((int32_t)p[3] << 8) | (int32_t)p[4];
        ram_w32(c->r[5], (uint32_t)idx);
    }
}

extern "C" void hle_fn_8007FCD0(CPU* c) {
    const uint32_t vm = c->r[3];
    uint32_t pc = ram_r32(vm + 16u);
    const uint8_t* code = ram_ptr(ram_r32(ram_r32(vm + 8u) + 32u));
    const uint32_t st = ram_r32(vm + 24u);
    const uint32_t addr = resolve_var_ref(vm, code, pc, st);
    ram_w32(vm + 16u, pc);
    c->r[3] = addr;
}

extern "C" void hle_fn_8007FD90(CPU* c) {
    const uint32_t vm = c->r[3];
    const uint8_t op = (uint8_t)c->r[4];
    const int32_t sp = (int32_t)ram_r32(vm + 20u);
    uint8_t* cell = ram_ptr(ram_r32(vm + 24u) + (uint32_t)((sp - 1) * 5));
    do_unary_op(c, vm, cell, op);
}

extern "C" void hle_fn_8007FF18(CPU* c) {
    const uint32_t vm = c->r[3];
    const uint8_t op = (uint8_t)c->r[4];
    int32_t sp = (int32_t)ram_r32(vm + 20u);
    uint8_t* st = ram_ptr(ram_r32(vm + 24u));
    uint8_t rhs[5], lhs[5];
    copy5(rhs, st + (sp - 1) * 5);
    copy5(lhs, st + (sp - 2) * 5);
    ram_w32(vm + 20u, (uint32_t)(sp - 2));
    uint8_t out[5];
    do_bin_arith(c, vm, lhs, rhs, out, op);
    sp = (int32_t)ram_r32(vm + 20u);
    copy5(ram_ptr(ram_r32(vm + 24u)) + sp * 5, out);
    ram_w32(vm + 20u, (uint32_t)(sp + 1));
}

extern "C" void hle_fn_80080140(CPU* c) {
    const uint32_t vm = c->r[3];
    const uint8_t op = (uint8_t)c->r[4];
    int32_t sp = (int32_t)ram_r32(vm + 20u);
    uint8_t* st = ram_ptr(ram_r32(vm + 24u));
    uint8_t rhs[5], lhs[5];
    copy5(rhs, st + (sp - 1) * 5);
    copy5(lhs, st + (sp - 2) * 5);
    ram_w32(vm + 20u, (uint32_t)(sp - 2));
    uint8_t out[5];
    do_bitwise(c, vm, lhs, rhs, out, op);
    sp = (int32_t)ram_r32(vm + 20u);
    copy5(ram_ptr(ram_r32(vm + 24u)) + sp * 5, out);
    ram_w32(vm + 20u, (uint32_t)(sp + 1));
}

extern "C" void hle_fn_800802D8(CPU* c) {
    const uint32_t vm = c->r[3];
    const uint8_t op = (uint8_t)c->r[4];
    int32_t sp = (int32_t)ram_r32(vm + 20u);
    uint8_t* st = ram_ptr(ram_r32(vm + 24u));
    uint8_t rhs[5], lhs[5];
    copy5(rhs, st + (sp - 1) * 5);
    copy5(lhs, st + (sp - 2) * 5);
    ram_w32(vm + 20u, (uint32_t)(sp - 2));
    uint8_t out[5];
    do_compare(c, vm, lhs, rhs, out, op);
    sp = (int32_t)ram_r32(vm + 20u);
    copy5(ram_ptr(ram_r32(vm + 24u)) + sp * 5, out);
    ram_w32(vm + 20u, (uint32_t)(sp + 1));
}

extern "C" void hle_Scr_PushCell(CPU* c) {
    hle_ScrStack_Push(c);
}

extern "C" void hle_Scr_PushInt(CPU* c) {
    const uint32_t vm = c->r[3];
    const int32_t sp = (int32_t)ram_r32(vm + 20u);
    cell_set_int(ram_ptr(ram_r32(vm + 24u) + (uint32_t)(sp * 5)), (int32_t)c->r[4]);
    ram_w32(vm + 20u, (uint32_t)(sp + 1));
}

extern "C" void hle_Scr_PushFloat(CPU* c) {
    const uint32_t vm = c->r[3];
    const int32_t sp = (int32_t)ram_r32(vm + 20u);
    cell_set_float(ram_ptr(ram_r32(vm + 24u) + (uint32_t)(sp * 5)), (float)c->f[1].d);
    ram_w32(vm + 20u, (uint32_t)(sp + 1));
}

extern "C" void hle_Scr_PushString(CPU* c) {
    const uint32_t vm = c->r[3];
    const int32_t sp = (int32_t)ram_r32(vm + 20u);
    cell_set_string(ram_ptr(ram_r32(vm + 24u) + (uint32_t)(sp * 5)), c->r[4]);
    ram_w32(vm + 20u, (uint32_t)(sp + 1));
}

extern "C" void hle_fn_80080710(CPU* c) {
    const uint32_t vm = c->r[3];
    const uint32_t dst = c->r[13] + (uint32_t)-23252;
    const int32_t sp = (int32_t)ram_r32(vm + 20u) - 1;
    ram_w32(vm + 20u, (uint32_t)sp);
    copy5(ram_ptr(dst), ram_ptr(ram_r32(vm + 24u) + (uint32_t)(sp * 5)));
    c->r[3] = dst;
}

extern "C" void hle_Scr_PopInt(CPU* c) {
    const uint32_t vm = c->r[3];
    const int32_t sp = (int32_t)ram_r32(vm + 20u) - 1;
    ram_w32(vm + 20u, (uint32_t)sp);
    c->r[3] = (uint32_t)cell_to_int(ram_ptr(ram_r32(vm + 24u) + (uint32_t)(sp * 5)));
}

extern "C" void hle_Scr_PopFloat(CPU* c) {
    const uint32_t vm = c->r[3];
    const int32_t sp = (int32_t)ram_r32(vm + 20u) - 1;
    ram_w32(vm + 20u, (uint32_t)sp);
    c->f[1].d = (double)cell_to_float(ram_ptr(ram_r32(vm + 24u) + (uint32_t)(sp * 5)));
}

extern "C" void hle_Scr_PopString(CPU* c) {
    const uint32_t vm = c->r[3];
    const int32_t sp = (int32_t)ram_r32(vm + 20u) - 1;
    ram_w32(vm + 20u, (uint32_t)sp);
    const uint32_t cell_addr = ram_r32(vm + 24u) + (uint32_t)(sp * 5);
    const uint8_t* cell = ram_ptr(cell_addr);
    const uint8_t tag = cell[0];
    if (__builtin_expect(tag == 4u, 1)) {
        c->r[3] = load_be32(cell + 1);
        return;
    }
    if (__builtin_expect(tag == 3u, 1)) {
        const uint32_t idx = load_be32(cell + 1);
        const uint32_t str_tbl = ram_r32(ram_r32(vm + 8u) + 36u);
        c->r[3] = ram_r32(str_tbl + (idx << 2));
        return;
    }
    c->r[3] = vm;
    c->r[4] = cell_addr;
    fn_8007F8B8(c);
}

extern "C" void hle_Scr_GetGlobalInt(CPU* c) {
    const int32_t idx = (int32_t)c->r[3];
    c->r[3] = (uint32_t)cell_to_int(ram_ptr(kGlobalsAddr + (uint32_t)(idx * 5)));
}

extern "C" void hle_Scr_GetGlobalFloat(CPU* c) {
    const int32_t idx = (int32_t)c->r[3];
    c->f[1].d = (double)cell_to_float(ram_ptr(kGlobalsAddr + (uint32_t)(idx * 5)));
}

extern "C" void hle_fn_8008082C(CPU* c) {
    const uint32_t vm = c->r[3];
    const int32_t idx = (int32_t)c->r[4];
    const uint32_t cell_addr = kGlobalsAddr + (uint32_t)(idx * 5);
    const uint8_t* cell = ram_ptr(cell_addr);
    const uint8_t tag = cell[0];
    if (tag == 4u) {
        c->r[3] = load_be32(cell + 1);
        return;
    }
    if (tag == 3u) {
        const uint32_t sidx = load_be32(cell + 1);
        const uint32_t str_tbl = ram_r32(ram_r32(vm + 8u) + 36u);
        c->r[3] = ram_r32(str_tbl + (sidx << 2));
        return;
    }
    c->r[3] = vm;
    c->r[4] = cell_addr;
    fn_8007F8B8(c);
}

extern "C" void hle_Scr_SetGlobalInt(CPU* c) {
    const int32_t idx = (int32_t)c->r[3];
    cell_set_int(ram_ptr(kGlobalsAddr + (uint32_t)(idx * 5)), (int32_t)c->r[4]);
}

extern "C" void hle_fn_8008088C(CPU* c) {
    const int32_t dst_idx = (int32_t)c->r[3];
    const int32_t src_idx = (int32_t)c->r[4];
    copy5(ram_ptr(kGlobalsAddr + (uint32_t)(dst_idx * 5)),
          ram_ptr(kGlobalsAddr + (uint32_t)(src_idx * 5)));
}

extern "C" void hle_fn_800808D0(CPU* c) {
    if (vita_devmenu_poll_guest) vita_devmenu_poll_guest(c);
    const uint32_t vm = c->r[3];
    const uint8_t stop_on_ret = (uint8_t)(c->r[4] & 0xFFu);
    int32_t init_call_sp = 0;
    if (stop_on_ret != 0u) {
        init_call_sp = (int32_t)ram_r32(vm + 288u);
    }
    uint8_t fallthrough = 0u;

    uint32_t pc = ram_r32(vm + 16u);
    int32_t  sp = (int32_t)ram_r32(vm + 20u);
    uint32_t stack_addr = ram_r32(vm + 24u);
    uint8_t* st = ram_ptr(stack_addr);
    const uint8_t* code = ram_ptr(ram_r32(ram_r32(vm + 8u) + 32u));

    auto flush_vm = [&]() {
        ram_w32(vm + 16u, pc);
        ram_w32(vm + 20u, (uint32_t)sp);
    };
    auto reload_vm = [&]() {
        pc = ram_r32(vm + 16u);
        sp = (int32_t)ram_r32(vm + 20u);
        stack_addr = ram_r32(vm + 24u);
        st = ram_ptr(stack_addr);
        code = ram_ptr(ram_r32(ram_r32(vm + 8u) + 32u));
    };
    auto fetch_int = [&]() -> int32_t {
        const int32_t v = cell_to_int(code + pc);
        pc += 5u;
        return v;
    };

    for (;;) {
#ifdef __vita__
        if (__builtin_expect(++g_vcount_lo >= g_vlimit_lo, 0)) {
            flush_vm();
            irq_poll_vita(c);
            reload_vm();
        }
#else
        if (__builtin_expect(++g_vcount >= g_vlimit, 0)) {
            flush_vm();
            irq_poll(c);
            reload_vm();
        }
#endif
        uint8_t op = code[pc];
        if (__builtin_expect(op == 1u, 0)) {
            pc += 7u;
            op = code[pc];
        }
        pc += 1u;

        switch (op) {
        case 0u:
        case 2u:
            continue;

        // Unary ops (3=neg, 4=bitnot, 17=lognot)
        case 3u:
        case 4u:
        case 17u: {
            uint8_t* top = st + (sp - 1) * 5;
            if (__builtin_expect(top[0] == 3u || top[0] == 4u, 0)) {
                flush_vm();
                do_unary_op(c, vm, top, op);
                reload_vm();
            } else {
                do_unary_op(c, vm, top, op);
            }
            continue;
        }

        // Binary arithmetic (5=+, 6=-, 7=*, 8=/, 9=%)
        case 5u:
        case 6u:
        case 7u:
        case 8u:
        case 9u: {
            uint8_t rhs[5], lhs[5];
            copy5(rhs, st + (sp - 1) * 5);
            copy5(lhs, st + (sp - 2) * 5);
            sp -= 2;
            if (__builtin_expect(rhs[0] == 3u || rhs[0] == 4u || lhs[0] == 3u || lhs[0] == 4u, 0)) {
                flush_vm();
                do_bin_arith(c, vm, lhs, rhs, st + sp * 5, op);
                reload_vm();
                sp += 1;
            } else {
                do_bin_arith(c, vm, lhs, rhs, st + sp * 5, op);
                sp += 1;
            }
            continue;
        }

        // Store variable (10, 57..66)
        case 10u:
        case 57u: case 58u: case 59u: case 60u: case 61u:
        case 62u: case 63u: case 64u: case 65u: case 66u: {
            const uint32_t dst_addr = resolve_var_ref(vm, code, pc, stack_addr);
            sp -= 1;
            copy5(ram_ptr(dst_addr), st + sp * 5);
            continue;
        }

        // Compare & logical binary (11..16, 18, 19)
        case 11u: case 12u: case 13u: case 14u: case 15u: case 16u:
        case 18u: case 19u: {
            uint8_t rhs[5], lhs[5];
            copy5(rhs, st + (sp - 1) * 5);
            copy5(lhs, st + (sp - 2) * 5);
            sp -= 2;
            if (__builtin_expect(rhs[0] == 3u || rhs[0] == 4u || lhs[0] == 3u || lhs[0] == 4u, 0)) {
                flush_vm();
                do_compare(c, vm, lhs, rhs, st + sp * 5, op);
                reload_vm();
                sp += 1;
            } else {
                do_compare(c, vm, lhs, rhs, st + sp * 5, op);
                sp += 1;
            }
            continue;
        }

        // Bitwise binary (20..24)
        case 20u: case 21u: case 22u: case 23u: case 24u: {
            uint8_t rhs[5], lhs[5];
            copy5(rhs, st + (sp - 1) * 5);
            copy5(lhs, st + (sp - 2) * 5);
            sp -= 2;
            if (__builtin_expect(rhs[0] == 3u || rhs[0] == 4u || lhs[0] == 3u || lhs[0] == 4u, 0)) {
                flush_vm();
                do_bitwise(c, vm, lhs, rhs, st + sp * 5, op);
                reload_vm();
                sp += 1;
            } else {
                do_bitwise(c, vm, lhs, rhs, st + sp * 5, op);
                sp += 1;
            }
            continue;
        }

        // Push immediate (25 / 0x19)
        case 25u: {
            const uint8_t* p = code + pc;
            const uint8_t b = p[0];
            if (b >= 6u && b < 22u) {
                cell_set_int(st + sp * 5, (int32_t)b - 6);
                sp += 1;
                pc += 1u;
            } else {
                copy5(st + sp * 5, p);
                sp += 1;
                pc += 5u;
            }
            continue;
        }

        // Load variable (+ optional pre/post inc/dec: 26, 36..39)
        case 26u:
        case 36u: case 37u: case 38u: case 39u: {
            uint8_t* varp = ram_ptr(resolve_var_ref(vm, code, pc, stack_addr));
            if (op == 36u) cell_inc(varp);
            else if (op == 38u) cell_dec(varp);
            copy5(st + sp * 5, varp);
            sp += 1;
            if (op == 37u) cell_inc(varp);
            else if (op == 39u) cell_dec(varp);
            continue;
        }

        // Direct script call (27 / 0x1B)
        case 27u: {
            const uint32_t target = (uint32_t)fetch_int();
            const uint32_t cs = ram_r32(vm + 288u);
            ram_w32(vm + 292u + (cs << 2), pc);
            ram_w32(vm + 288u, cs + 1u);
            pc = target;
            continue;
        }

        // Native syscall (28 / 0x1C, 50 / 0x32)
        case 28u:
        case 50u: {
            const int32_t id = fetch_int();
            const uint32_t fn = ram_r32(kSyscallTbl + (uint32_t)(id * 12));
            // Fast inline path for scr_AGet (0x800853F0): dense array lookup without VM flush/call_indirect/temp alloc
            if (fn == 0x800853F0u && code[pc] != 3u && code[pc] != 4u) {
                const int32_t argc = cell_to_int(code + pc);
                uint32_t cur = ram_r32(c->r[13] + (uint32_t)-23232);
                if (cur != 0u && argc >= 0 && argc <= 16 && sp >= argc) {
                    bool fast_ok = true;
                    const int32_t base = sp - argc;
                    for (int32_t i = 0; i < argc; i++) {
                        const uint8_t* ic = st + (base + i) * 5;
                        if (ic[0] == 3u || ic[0] == 4u || *ram_ptr(cur + 4u) != 4u) {
                            fast_ok = false;
                            break;
                        }
                        const uint32_t arr = ram_r32(cur);
                        if (arr == 0u) { fast_ok = false; break; }
                        const uint32_t len = ram_r32(arr + 4u);
                        const uint32_t idx = (uint32_t)cell_to_int(ic);
                        if (idx >= len) { fast_ok = false; break; }
                        cur = ram_r32(arr + 8u) + (idx << 3);
                    }
                    if (fast_ok) {
                        const uint8_t rtag = *ram_ptr(cur + 4u);
                        if (rtag != 3u) {
                            pc += 5u;
                            sp = base;
                            if (rtag == 1u) {
                                cell_set_int(st + sp * 5, (int32_t)ram_r32(cur));
                            } else if (rtag == 2u) {
                                cell_set_float(st + sp * 5, load_be_f32(ram_ptr(cur)));
                            } else {
                                cell_set_int(st + sp * 5, 0);
                            }
                            sp += 1;
                            continue;
                        }
                    }
                }
            }
            flush_vm();
            c->r[3] = vm;
            call_indirect(c, fn);
            const int32_t ret = (int32_t)c->r[3];
            if (ret == 1 || ret == 2) {
                c->r[3] = 2u;
                return;
            }
            if (__builtin_expect(ret == 0, 1)) {
                reload_vm();
                continue;
            }
            // Fall through to halt (L_80080D70)
            ram_w32(vm + 16u, 0u);
            ram_w32(vm + 20u, 0u);
            ram_w32(vm + 28u, 0u);
            ram_w32(vm + 288u, 0u);
            c->r[3] = vm;
            fn_80084358(c);
            c->r[3] = 3u;
            return;
        }

        // Unconditional jump (29 / 0x1D)
        case 29u:
            pc = (uint32_t)fetch_int();
            continue;

        // Conditional jump (30=jz, 44=jnz, 45=jz_keep, 46=jnz_keep)
        case 30u:
        case 44u: case 45u: case 46u: {
            sp -= 1;
            const uint8_t* cell = st + sp * 5;
            int32_t cond = cell_to_int(cell);
            if (op == 30u || op == 45u) cond = (cond == 0) ? 1 : 0;
            if (cond != 0) {
                if (op == 45u || op == 46u) {
                    // Re-push the same cell (already sitting at st + sp*5!)
                    sp += 1;
                }
                pc = (uint32_t)fetch_int();
            } else {
                pc += 5u;
            }
            continue;
        }

        // Return from script frame (31 / 0x1F)
        case 31u: {
            uint8_t ret_cell[5];
            sp -= 1;
            copy5(ret_cell, st + sp * 5);
            sp -= 1;
            const int32_t scope = cell_to_int(st + sp * 5);
            sp -= 1;
            const int32_t old_base = cell_to_int(st + sp * 5);
            const uint32_t fp_sp = ram_r32(vm + 28u) - 1u;
            ram_w32(vm + 28u, fp_sp);
            sp = (int32_t)ram_r32(vm + 32u + (fp_sp << 2));
            flush_vm();
            c->r[3] = vm;
            fn_800843E8(c);
            reload_vm();
            copy5(st + sp * 5, ret_cell);
            sp += 1;
            ram_w32(vm + 548u + ((uint32_t)scope << 2), (uint32_t)old_base);
            const int32_t cs = (int32_t)ram_r32(vm + 288u);
            if (cs > 0) {
                const uint32_t ncs = (uint32_t)(cs - 1);
                ram_w32(vm + 288u, ncs);
                pc = ram_r32(vm + 292u + (ncs << 2));
                if (stop_on_ret != 0u && (int32_t)ncs < init_call_sp) {
                    flush_vm();
                    c->r[3] = 2u;
                    return;
                }
            } else if (stop_on_ret != 0u && cs < init_call_sp) {
                flush_vm();
                c->r[3] = 2u;
                return;
            }
            continue;
        }

        // Pop / discard (32 / 0x20)
        case 32u:
            if (fallthrough != 0u) fallthrough = 0u;
            else sp -= 1;
            continue;

        // Enter script frame (33 / 0x21)
        case 33u: {
            const int32_t n_args   = fetch_int();
            const int32_t n_locals = fetch_int();
            const int32_t scope    = fetch_int();
            sp -= n_args;
            const uint32_t fp_sp = ram_r32(vm + 28u);
            ram_w32(vm + 32u + (fp_sp << 2), (uint32_t)sp);
            ram_w32(vm + 28u, fp_sp + 1u);
            const int32_t extra = n_locals - n_args;
            if (extra > 0) {
                memset(st + (sp + n_args) * 5, 0, (size_t)(extra * 5));
            }
            const uint32_t scope_off = vm + 548u + ((uint32_t)scope << 2);
            const int32_t old_base = (int32_t)ram_r32(scope_off);
            ram_w32(scope_off, (uint32_t)sp);
            sp += n_locals;
            cell_set_int(st + sp * 5, old_base);
            sp += 1;
            cell_set_int(st + sp * 5, scope);
            sp += 1;
            continue;
        }

        // Array load (+ optional pre/post inc/dec: 34, 40..43)
        case 34u:
        case 40u: case 41u: case 42u: case 43u: {
            const uint32_t base = resolve_var_ref(vm, code, pc, stack_addr);
            sp -= 1;
            const int32_t idx = cell_to_int(st + sp * 5);
            uint8_t* varp = ram_ptr(base + (uint32_t)(idx * 5));
            if (op == 40u) cell_inc(varp);
            else if (op == 42u) cell_dec(varp);
            copy5(st + sp * 5, varp);
            sp += 1;
            if (op == 41u) cell_inc(varp);
            else if (op == 43u) cell_dec(varp);
            continue;
        }

        // Array store (35, 67..72, 74..76)
        case 35u:
        case 67u: case 68u: case 69u: case 70u: case 71u: case 72u:
        case 74u: case 75u: case 76u: {
            const uint32_t base = resolve_var_ref(vm, code, pc, stack_addr);
            uint8_t val[5];
            sp -= 1;
            copy5(val, st + sp * 5);
            sp -= 1;
            const int32_t idx = cell_to_int(st + sp * 5);
            copy5(ram_ptr(base + (uint32_t)(idx * 5)), val);
            continue;
        }

        // Push external int pointer value (47 / 0x2F)
        case 47u: {
            const uint32_t ext_p = ram_r32(vm + 740u);
            const int32_t val = (ext_p != 0u) ? (int32_t)ram_r32(ext_p) : 0;
            cell_set_int(st + sp * 5, val);
            sp += 1;
            continue;
        }

        // Switch case equal (49 / 0x31)
        case 49u: {
            const int32_t cmp_val = fetch_int();
            const uint32_t target = (uint32_t)fetch_int();
            if (fallthrough != 0u) {
                fallthrough = 0u;
            } else {
                sp -= 1;
                const int32_t top = cell_to_int(st + sp * 5);
                if (top != cmp_val) {
                    cell_set_int(st + sp * 5, top);
                    sp += 1;
                    pc = target;
                }
            }
            continue;
        }

        // Switch case range (51 / 0x33)
        case 51u: {
            const int32_t lo = fetch_int();
            const int32_t hi = fetch_int();
            const uint32_t target = (uint32_t)fetch_int();
            if (fallthrough != 0u) {
                fallthrough = 0u;
            } else {
                sp -= 1;
                const int32_t top = cell_to_int(st + sp * 5);
                if (lo > top || top > hi) {
                    cell_set_int(st + sp * 5, top);
                    sp += 1;
                    pc = target;
                }
            }
            continue;
        }

        // Range check (52 / 0x34)
        case 52u: {
            uint8_t hi_c[5], lo_c[5], val_c[5];
            sp -= 1; copy5(hi_c,  st + sp * 5);
            sp -= 1; copy5(lo_c,  st + sp * 5);
            sp -= 1; copy5(val_c, st + sp * 5);
            if (__builtin_expect(val_c[0] == 3u || val_c[0] == 4u ||
                                 lo_c[0]  == 3u || lo_c[0]  == 4u ||
                                 hi_c[0]  == 3u || hi_c[0]  == 4u, 0)) {
                flush_vm();
                coerce_str_cell(c, vm, val_c);
                coerce_str_cell(c, vm, lo_c);
                coerce_str_cell(c, vm, hi_c);
                reload_vm();
            }
            int32_t res = 0;
            if (val_c[0] == 1u || lo_c[0] == 1u || hi_c[0] == 1u) {
                const float fhi  = cell_to_float(hi_c);
                const float flo  = cell_to_float(lo_c);
                const float fval = cell_to_float(val_c);
                res = ((flo <= fval && fval <= fhi) || (fhi <= fval && fval <= flo)) ? 1 : 0;
            } else {
                const int32_t ihi  = cell_to_int(hi_c);
                const int32_t ilo  = cell_to_int(lo_c);
                const int32_t ival = cell_to_int(val_c);
                res = ((ilo <= ival && ival <= ihi) || (ihi <= ival && ival <= ilo)) ? 1 : 0;
            }
            cell_set_int(st + sp * 5, res);
            sp += 1;
            continue;
        }

        // Set switch fallthrough flag (53 / 0x35)
        case 53u:
            fallthrough = 1u;
            continue;

        // Ternary select (54 / 0x36)
        case 54u: {
            uint8_t f_cell[5], t_cell[5];
            sp -= 1; copy5(f_cell, st + sp * 5);
            sp -= 1; copy5(t_cell, st + sp * 5);
            sp -= 1; const int32_t cond = cell_to_int(st + sp * 5);
            copy5(st + sp * 5, (cond != 0) ? t_cell : f_cell);
            sp += 1;
            continue;
        }

        // Dup top of stack (55 / 0x37)
        case 55u:
            copy5(st + sp * 5, st + (sp - 1) * 5);
            sp += 1;
            continue;

        // Indirect script call (56 / 0x38)
        case 56u: {
            const int32_t n_args = fetch_int() - 1;
            const uint32_t cs = ram_r32(vm + 288u);
            ram_w32(vm + 292u + (cs << 2), pc);
            ram_w32(vm + 288u, cs + 1u);
            if (n_args > 0) {
                const int32_t target_idx = sp - 1 - n_args;
                const uint32_t target = (uint32_t)cell_to_int(st + target_idx * 5);
                memmove(st + target_idx * 5, st + (target_idx + 1) * 5, (size_t)(n_args * 5));
                sp -= 1;
                pc = target;
            } else {
                sp -= 1;
                pc = (uint32_t)cell_to_int(st + sp * 5);
            }
            continue;
        }

        // Halt (254 / 0xFE)
        case 254u:
            ram_w32(vm + 16u, 0u);
            ram_w32(vm + 20u, 0u);
            ram_w32(vm + 28u, 0u);
            ram_w32(vm + 288u, 0u);
            c->r[3] = vm;
            fn_80084358(c);
            c->r[3] = 3u;
            return;

        default:
            flush_vm();
            c->r[3] = 4u;
            return;
        }
    }
}

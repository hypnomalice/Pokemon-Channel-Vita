// Native C++ HLE for Pokemon Mini S1C88 hot emulator functions (USA GPAE01).
// Eliminates ~50%+ of Core 0 overhead during live Pokemon Mini cartridge play
// (register save/restore, 72-byte stack table copies per opcode, signed divw
// on non-overflowing timer ticks, and per-byte fetch overhead).

#include "runtime.h"
#include "recomp.h"

#include <cstdint>
#include <cstring>

extern "C" {
void fn_80068678(CPU* c);
void fn_80069BE8(CPU* c);
void fn_8006A550(CPU* c);
void fn_800708D4(CPU* c);
}

namespace {

static inline uint32_t r32(uint32_t a) {
    uint32_t v;
    std::memcpy(&v, g_mem + (a & 0x01FFFFFFu), 4);
    return __builtin_bswap32(v);
}
static inline void w32(uint32_t a, uint32_t v) {
    v = __builtin_bswap32(v);
    std::memcpy(g_mem + (a & 0x01FFFFFFu), &v, 4);
}
static inline uint16_t r16(uint32_t a) {
    uint16_t v;
    std::memcpy(&v, g_mem + (a & 0x01FFFFFFu), 2);
    return __builtin_bswap16(v);
}
static inline void w16(uint32_t a, uint16_t v) {
    v = __builtin_bswap16(v);
    std::memcpy(g_mem + (a & 0x01FFFFFFu), &v, 2);
}
static inline uint8_t r8(uint32_t a) {
    return g_mem[a & 0x01FFFFFFu];
}
static inline void w8(uint32_t a, uint8_t v) {
    g_mem[a & 0x01FFFFFFu] = v;
}

static inline void raise_pmini_irq(CPU* c, uint32_t irq_ctrl, int32_t irq_num) {
    if (irq_num < 0) return;
    const uint32_t slot = irq_ctrl + (uint32_t)irq_num + 44u;
    const uint8_t b = r8(slot);
    if ((b & 0x8u) == 0u) {
        w8(slot, (uint8_t)(b | 0x8u));
        c->r[3] = irq_ctrl;
        c->r[4] = (uint32_t)irq_num;
        fn_800708D4(c);
    }
}

// 8-bit timer update (replaces fn_8006A0B0)
static void do_pmini_timer8(CPU* c, uint32_t tm, uint32_t idx, int32_t cycles,
                            int32_t irq_uf, int32_t irq_cmp, int32_t irq_alt) {
    const uint32_t slot = tm + (idx << 2);
    int32_t acc = (int32_t)r32(slot + 92u) + cycles;
    w32(slot + 92u, (uint32_t)acc);
    const int32_t div = (int32_t)r32(slot + 116u);
    if (__builtin_expect(div > 0 && acc >= 0 && acc < div, 1)) return;
    int32_t ticks = (div == 0 || (acc == INT32_MIN && div == -1)) ? (acc < 0 ? -1 : 0) : (acc / div);
    if (ticks == 0) return;

    const uint32_t ctrl_addr = tm + idx + 14u;
    uint8_t ctrl = r8(ctrl_addr);
    int32_t one_shot = 0;
    if ((ctrl & 0x10u) != 0u) {
        w8(ctrl_addr, (uint8_t)(ctrl & 0xEBu));
        w8(tm + 140u, (uint8_t)(r8(tm + 140u) & ~(1u << (idx & 31u))));
        w32(slot + 92u, 0u);
        c->r[3] = tm;
        fn_80068678(c);
        one_shot = 1;
    } else {
        w32(slot + 92u, (uint32_t)(acc - ticks * div));
    }
    if (one_shot != 0) ticks = 1;

    const int32_t cmp = (int32_t)r32(slot + 68u);
    const int32_t preset = (int32_t)r32(slot + 20u);
    if ((irq_cmp < 0 && irq_alt < 0) || cmp > preset) {
        int32_t cnt = (int32_t)r32(slot + 44u) - ticks;
        w32(slot + 44u, (uint32_t)cnt);
        if (cnt >= 0) return;
        const int32_t period = preset + 1;
        const int32_t q = (period == 0 || (cnt + 1 == INT32_MIN && period == -1))
                        ? ((cnt + 1) < 0 ? -1 : 0) : ((cnt + 1) / period);
        cnt += (1 - q) * period;
        w32(slot + 44u, (uint32_t)cnt);
        if (irq_uf >= 0) {
            raise_pmini_irq(c, r32(tm), irq_uf);
        }
        return;
    }

    int32_t cnt = (int32_t)r32(slot + 44u);
    const int32_t period = preset + 1;
    if (cmp <= cnt) {
        const int32_t dist = cnt - (cmp - 1);
        if (ticks < dist) {
            w32(slot + 44u, (uint32_t)(cnt - ticks));
            return;
        }
        if (irq_cmp >= 0) raise_pmini_irq(c, r32(tm), irq_cmp);
        ticks -= dist;
        cnt -= dist;
    }
    const int32_t to_zero = cnt + 1;
    if (ticks < to_zero) {
        w32(slot + 44u, (uint32_t)(cnt - ticks));
        return;
    }
    if (irq_uf >= 0) raise_pmini_irq(c, r32(tm), irq_uf);
    ticks -= to_zero;
    if (period != 0 && !(ticks == INT32_MIN && period == -1)) {
        const int32_t q = ticks / period;
        if (q != 0) ticks -= q * period;
    }
    w32(slot + 44u, (uint32_t)(preset - ticks));
}

// 16-bit timer update (replaces fn_8006A2BC)
static void do_pmini_timer16(CPU* c, uint32_t tm, uint32_t idx, int32_t cycles,
                             int32_t irq_uf, int32_t irq_cmp, int32_t irq_alt) {
    const uint32_t slot = tm + (idx << 2);
    int32_t acc = (int32_t)r32(slot + 92u) + cycles;
    w32(slot + 92u, (uint32_t)acc);
    const int32_t div = (int32_t)r32(slot + 116u);
    if (__builtin_expect(div > 0 && acc >= 0 && acc < div, 1)) return;
    int32_t ticks = (div == 0 || (acc == INT32_MIN && div == -1)) ? (acc < 0 ? -1 : 0) : (acc / div);
    if (ticks == 0) return;

    const uint32_t ctrl_addr = tm + idx + 14u;
    uint8_t ctrl = r8(ctrl_addr);
    int32_t one_shot = 0;
    if ((ctrl & 0x10u) != 0u) {
        w8(ctrl_addr, (uint8_t)(ctrl & 0xEBu));
        w8(tm + 140u, (uint8_t)(r8(tm + 140u) & ~(1u << (idx & 31u))));
        w32(slot + 92u, 0u);
        c->r[3] = tm;
        fn_80068678(c);
        one_shot = 1;
    } else {
        w32(slot + 92u, (uint32_t)(acc - ticks * div));
    }
    if (one_shot != 0) ticks = 1;

    const uint32_t pair = tm + ((idx << 2) & ~7u);
    const int32_t cmp    = ((int32_t)r32(pair + 72u) << 8) + (int32_t)r32(pair + 68u);
    const int32_t period = ((int32_t)r32(pair + 24u) << 8) + (int32_t)r32(pair + 20u) + 1;
    int32_t cnt16        = ((int32_t)r32(pair + 48u) << 8) + (int32_t)r32(pair + 44u);

    if ((irq_cmp < 0 && irq_alt < 0) || cmp >= period) {
        int32_t lo = (int32_t)r32(slot + 44u) - ticks;
        w32(slot + 44u, (uint32_t)lo);
        int32_t borrow = 0;
        if (lo < 0) {
            const int32_t lo_p = (int32_t)r32(slot + 20u) + 1;
            const int32_t q = (lo_p == 0 || (lo + 1 == INT32_MIN && lo_p == -1))
                            ? ((lo + 1) < 0 ? -1 : 0) : ((lo + 1) / lo_p);
            borrow = 1 - q;
            w32(slot + 44u, (uint32_t)(lo + borrow * lo_p));
        }
        if (borrow == 0) return;
        int32_t hi = (int32_t)r32(slot + 48u) - borrow;
        w32(slot + 48u, (uint32_t)hi);
        if (hi >= 0) return;
        const int32_t hi_p = (int32_t)r32(slot + 24u) + 1;
        const int32_t q = (hi_p == 0 || (hi + 1 == INT32_MIN && hi_p == -1))
                        ? ((hi + 1) < 0 ? -1 : 0) : ((hi + 1) / hi_p);
        hi += (1 - q) * hi_p;
        w32(slot + 48u, (uint32_t)hi);
        if (irq_uf >= 0) raise_pmini_irq(c, r32(tm), irq_uf);
        return;
    }

    int32_t out_cnt;
    if (cmp <= cnt16) {
        const int32_t dist = cnt16 - (cmp - 1);
        if (ticks < dist) {
            out_cnt = cnt16 - ticks;
            w32(slot + 48u, (uint32_t)(out_cnt >> 8));
            w32(slot + 44u, (uint32_t)(out_cnt & 0xFF));
            return;
        }
        if (irq_cmp >= 0) raise_pmini_irq(c, r32(tm), irq_cmp);
        ticks -= dist;
        cnt16 -= dist;
    }
    const int32_t to_zero = cnt16 + 1;
    if (ticks < to_zero) {
        out_cnt = cnt16 - ticks;
    } else {
        if (irq_uf >= 0) raise_pmini_irq(c, r32(tm), irq_uf);
        ticks -= to_zero;
        if (period != 0 && !(ticks == INT32_MIN && period == -1)) {
            const int32_t q = ticks / period;
            if (q != 0) ticks -= q * period;
        }
        out_cnt = (period - 1) - ticks;
    }
    w32(slot + 48u, (uint32_t)(out_cnt >> 8));
    w32(slot + 44u, (uint32_t)(out_cnt & 0xFF));
}

// All timers tick (replaces fn_80069ECC)
static void do_pmini_timers_tick(CPU* c, uint32_t tm, int32_t cycles) {
    static bool s_tbl_loaded = false;
    static int32_t s_irq_a[6], s_irq_b[6], s_irq_c[6];
    if (__builtin_expect(!s_tbl_loaded, 0)) {
        for (uint32_t k = 0; k < 6u; k++) {
            s_irq_a[k] = (int32_t)r32(0x801CDA60u + k * 4u);
            s_irq_b[k] = (int32_t)r32(0x801CDA78u + k * 4u);
            s_irq_c[k] = (int32_t)r32(0x801CDA90u + k * 4u);
        }
        s_tbl_loaded = true;
    }

    const int32_t tot = (int32_t)r32(tm + 156u) + cycles;
    w32(tm + 156u, (uint32_t)tot);
    if (__builtin_expect(tot < 0, 0)) {
        c->r[3] = tm;
        fn_80068678(c);
    }

    uint32_t mask = (uint32_t)(r8(tm + 140u) & r8(tm + 141u));
    if (mask != 0u) {
        const uint8_t cfg = r8(tm + 11u);
        if ((cfg & 0x10u) == 0u) {
            mask &= (uint32_t)(~r8(tm + 142u)) & 0xFFu;
        }
        if ((cfg & 0x20u) == 0u || (r32(r32(tm) + 8u) & 0x8u) == 0u) {
            mask &= (uint32_t)r8(tm + 142u);
        }
    }

    for (uint32_t i = 0; mask != 0u; mask >>= 2, i += 2u) {
        const uint8_t m = r8(tm + 14u + i);
        if ((m & 0x80u) != 0u) {
            if (mask & 1u) {
                do_pmini_timer16(c, tm, i, cycles, s_irq_a[i + 1u], s_irq_b[i + 1u], s_irq_c[i + 1u]);
            }
        } else {
            if (mask & 1u) {
                do_pmini_timer8(c, tm, i, cycles, s_irq_a[i], s_irq_b[i], s_irq_c[i]);
            }
            if (mask & 2u) {
                do_pmini_timer8(c, tm, i + 1u, cycles, s_irq_a[i + 1u], s_irq_b[i + 1u], s_irq_c[i + 1u]);
            }
        }
    }
}

// Peripherals/RTC/Timers/PRC update (replaces fn_8006988C)
static void do_pmini_peripherals_tick(CPU* c, uint32_t ctx, int32_t cycles) {
    const uint32_t base = ctx + 0x80000u;

    // 256 Hz timer (threshold 0x1E8480 = 2,000,000)
    int32_t a1 = (int32_t)r32(base + 26648u) + cycles;
    w32(base + 26648u, (uint32_t)a1);
    while (__builtin_expect(a1 >= 0x1E8480, 0)) {
        a1 -= 0x1E8480;
        w32(base + 26648u, (uint32_t)a1);
        uint8_t st = r8(base + 26644u);
        if ((st & 1u) == 0u) continue;
        if ((st & 4u) == 0u) w8(base + 26644u, (uint8_t)(st & 0xFEu));
        uint8_t cnt = (uint8_t)(r8(base + 26645u) + 1u);
        w8(base + 26645u, cnt);
        if ((cnt & 0x07u) == 0u) {
            raise_pmini_irq(c, r32(base + 26636u), 0xB);
            if ((cnt & 0x1Fu) == 0u) {
                raise_pmini_irq(c, r32(base + 26636u), 0xC);
                if ((cnt & 0x7Fu) == 0u) {
                    raise_pmini_irq(c, r32(base + 26636u), 0xD);
                    if (cnt == 0u) {
                        raise_pmini_irq(c, r32(base + 26636u), 0xE);
                    }
                }
            }
        }
    }

    // Sec/RTC clock (threshold 0x7A12000 = 128,000,000)
    int32_t a2 = (int32_t)r32(base + 26664u) + cycles;
    w32(base + 26664u, (uint32_t)a2);
    while (__builtin_expect(a2 >= 0x7A12000, 0)) {
        a2 -= 0x7A12000;
        w32(base + 26664u, (uint32_t)a2);
        uint8_t b = (uint8_t)(r8(base + 26660u) ^ 4u);
        w8(base + 26660u, b);
        if ((b & 1u) != 0u && (((b << 1) ^ b) & 8u) != 0u) {
            b = (uint8_t)(b + 8u);
            w8(base + 26660u, b);
            if (b >= 32u) {
                w8(base + 26660u, (uint8_t)(b - 32u));
                w32(base + 26668u, r32(base + 26668u) + 1u);
            }
        }
    }

    // Timers 1..3
    do_pmini_timers_tick(c, base + 26672u, cycles);

    // PRC / LCD fast-path (avoids ~30k/frame PPC calls to fn_80069BE8 when accumulator < divisor)
    const uint32_t prc = base + 26860u;
    const uint8_t prc_fl = r8(prc + 9u);
    if (__builtin_expect((prc_fl & 0x40u) != 0u, 0)) {
        w8(prc + 9u, (uint8_t)(prc_fl & 0xBFu));
    } else if ((prc_fl & 0x01u) != 0u) {
        const int32_t p_acc = (int32_t)r32(prc + 24u) + cycles;
        if (__builtin_expect(p_acc < (int32_t)r32(prc + 28u), 1)) {
            w32(prc + 24u, (uint32_t)p_acc);
        } else {
            c->r[3] = prc;
            c->r[4] = (uint32_t)cycles;
            fn_80069BE8(c);
        }
    }

    // Optional serial / IR tick
    const uint32_t base9 = ctx + 0x90000u;
    if (__builtin_expect(r32(base9 - 29568u) != 0u, 0)) {
        const int32_t thr = (int32_t)r32(c->r[13] + (uint32_t)-23400);
        if (thr > 0) {
            int32_t a3 = (int32_t)r32(base9 - 29564u) + cycles;
            w32(base9 - 29564u, (uint32_t)a3);
            if (a3 >= thr) {
                a3 %= thr;
                w32(base9 - 29564u, (uint32_t)a3);
                const uint32_t p1 = r32(base9 - 29588u);
                if (p1 != 0u) {
                    const int32_t v0 = (int32_t)r32(p1);
                    const int32_t v1 = (int32_t)r32(p1 + 4u);
                    const int32_t q = v0 / 0x1E848000;
                    w32(base9 - 29580u, (uint32_t)(v0 - q * 0x1E848000));
                    w32(base9 - 29576u, (uint32_t)(v1 + q));
                    raise_pmini_irq(c, p1, 0xF);
                }
                const uint32_t p2 = r32(base9 - 29572u);
                if (p2 != 0u) {
                    const uint32_t sub = r32(p2);
                    if (sub != 0u && (r32(sub + 8u) & 0x800u) != 0u) {
                        const int32_t v0 = (int32_t)r32(sub);
                        const int32_t v1 = (int32_t)r32(sub + 4u);
                        const int32_t q = v0 / 0x1E848000;
                        w32(p2 + 8u, (uint32_t)(v0 - q * 0x1E848000));
                        w32(p2 + 12u, (uint32_t)(v1 + q));
                        raise_pmini_irq(c, sub, 0xF);
                    }
                }
            }
        }
    }
}

} // namespace

// S1C88 fetch byte (replaces fn_8006A9A0)
extern "C" void hle_fn_8006A9A0(CPU* c) {
    const uint32_t cpu = c->r[3];
    const uint32_t dst = c->r[4];
    const uint16_t pc  = r16(cpu + 30u);
    uint32_t addr = pc;
    if (pc & 0x8000u) {
        addr = (pc & 0x7FFFu) + (r32(cpu + 32u) >> 1);
    }
    const uint32_t bus = r32(cpu + 8u);
    if (__builtin_expect(addr <= 0x1FFFu, 0)) {
        w8(dst, r8(bus + addr + 48u));
    } else if (__builtin_expect(addr <= 0x20FFu, 0)) {
        const uint8_t hidx = r8(bus + 0x80000u + addr - 7420u);
        uint32_t slot = bus + 0x80000u + 52u + (uint32_t)hidx * 36u;
        if (r32(slot) == 0u) {
            w8(dst, 0xFFu);
        } else {
            w8(dst, 0u);
            for (; ; slot += 4u) {
                const uint32_t obj = r32(slot);
                if (obj == 0u) break;
                const uint32_t fn = r32(r32(obj + 4u) + 24u);
                c->r[3] = obj;
                c->r[4] = addr - 0x2000u;
                c->r[5] = dst;
                call_indirect(c, fn);
            }
        }
    } else if (__builtin_expect(addr < r32(bus + 0x80030u), 1)) {
        const uint32_t sys = r32(bus);
        const uint32_t fl  = r32(sys + 8u);
        if (__builtin_expect((fl & 0x2u) == 0u && (fl & 0x200u) == 0u, 0)) {
            raise_pmini_irq(c, sys, 2);
        }
        w8(dst, r8(bus + addr + 48u));
    } else if (__builtin_expect(addr <= 0x1FFFFFu, 1)) {
        const uint32_t sys = r32(bus);
        const uint32_t fl  = r32(sys + 8u);
        if (__builtin_expect((fl & 0x2u) == 0u && (fl & 0x200u) == 0u, 0)) {
            raise_pmini_irq(c, sys, 2);
        }
        w8(dst, r8(bus + (addr & 0x7FFFFu) + 48u));
    } else {
        const uint32_t sys = r32(bus);
        w32(sys + 8u, r32(sys + 8u) | 0x20u);
        w32(sys + 20u, addr);
        w32(sys + 24u, 0u);
        w32(sys + 28u, 0u);
    }
    w16(cpu + 30u, (uint16_t)(pc + 1u));
}

extern "C" void hle_fn_8006A0B0(CPU* c) {
    do_pmini_timer8(c, c->r[3], c->r[4], (int32_t)c->r[5],
                    (int32_t)c->r[6], (int32_t)c->r[7], (int32_t)c->r[8]);
}

extern "C" void hle_fn_8006A2BC(CPU* c) {
    do_pmini_timer16(c, c->r[3], c->r[4], (int32_t)c->r[5],
                     (int32_t)c->r[6], (int32_t)c->r[7], (int32_t)c->r[8]);
}

extern "C" void hle_fn_80069ECC(CPU* c) {
    do_pmini_timers_tick(c, c->r[3], (int32_t)c->r[4]);
}

extern "C" void hle_fn_8006988C(CPU* c) {
    do_pmini_peripherals_tick(c, c->r[3], (int32_t)c->r[4]);
}

// Single S1C88 step + counters + peripherals (replaces fn_8006977C)
extern "C" void hle_fn_8006977C(CPU* c) {
    const uint32_t ctx = c->r[3];
    c->r[3] = ctx + 0x80000u + 26512u;
    fn_8006A550(c);
    const int32_t cycles = (int32_t)c->r[3];
    const int32_t raw_cyc = (int32_t)(int8_t)r8(ctx + 0x80000u + 26576u);
    w32(ctx + 12u, r32(ctx + 12u) + (uint32_t)raw_cyc);
    if (__builtin_expect(cycles < 0, 0)) {
        c->r[3] = 0u;
        return;
    }
    int32_t t0 = (int32_t)r32(ctx + 8u) + cycles;
    if (__builtin_expect(t0 >= 0x1E848000, 0)) {
        t0 -= 0x1E848000;
        w32(ctx + 4u, r32(ctx + 4u) + 1u);
    }
    w32(ctx + 8u, (uint32_t)t0);

    int32_t t1 = (int32_t)r32(ctx + 20u) + cycles;
    if (__builtin_expect(t1 >= 0x1E848000, 0)) {
        const int32_t q = t1 / 0x1E848000;
        w32(ctx + 24u, r32(ctx + 24u) + (uint32_t)q);
        t1 -= q * 0x1E848000;
    }
    w32(ctx + 20u, (uint32_t)t1);

    do_pmini_peripherals_tick(c, ctx, cycles);
    c->r[3] = (uint32_t)cycles;
}

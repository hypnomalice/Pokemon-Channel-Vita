// Playable PS Vita entry point for Pokémon Channel (GPAE01) static recomp.
// #define POKECHAN_ENABLE_C0_PROF 1
// #define POKECHAN_DEBUG_SHOTS 1
#include "runtime.h"
#include "platform.h"
#include "gx/gx.h"
#include "gx/render.h"
#include "hw/pad.h"
#include "vita_devmenu.h"
#include <vitainput/vitainput.h>
#include <psp2/ctrl.h>
#include <psp2/kernel/processmgr.h>
#include <psp2/kernel/sysmem.h>
#include <psp2/kernel/threadmgr.h>
#include <psp2/power.h>
#include <psp2/touch.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <malloc.h>
#include <new>
#include <string>
#include <unordered_map>
#include <vector>

unsigned int _newlib_heap_size_user = 96 * 1024 * 1024;
static uint32_t g_heap_block_bytes = 0;

static std::atomic<uint32_t> g_diag_drawn{0};

void* operator new(std::size_t sz) {
    if (sz == 0) sz = 1;
    void* p = std::malloc(sz);
    if (!p) {
        struct mallinfo mi = mallinfo();
        void* lr = __builtin_return_address(0);
        fprintf(stderr,
                "[OOM] operator new(%u bytes) FAILED! caller=%p drawn=%u submitted=%u "
                "arena=%u uord=%u ford=%u hblkhd=%u block=%u\n",
                (unsigned)sz, lr, g_diag_drawn.load(), gx::g_frames_submitted.load(),
                (unsigned)mi.arena, (unsigned)mi.uordblks, (unsigned)mi.fordblks,
                (unsigned)mi.hblkhd, g_heap_block_bytes);
        fflush(stderr);
        throw std::bad_alloc();
    }
    return p;
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

uint32_t boot_load(const char* iso_path);
void audio_open();
void audio_close();
void audio_ring_stats(int* underruns, int* min_fill_ms);
void audio_vita_start_wav_capture(const char* path, int seconds);
void audio_vita_poll_wav_flush();
uint32_t ai_dma_sample_rate();
extern uint64_t g_aid_frames_delivered;
extern uint32_t g_aid_dup_blocks;
extern uint32_t g_aid_unqueued_blocks;
extern std::atomic<uint64_t> g_vita_ax_us;
extern std::atomic<uint32_t> g_vita_ax_calls;
extern std::atomic<CPU*> g_vita_active_cpu;
const char* func_name(uint32_t addr);
extern "C" {
extern uint32_t g_vita_gp_flushes;
extern uint32_t g_vita_cp_drains;
extern uint32_t g_vita_dir_ok;
extern uint32_t g_vita_dir_fb;
extern uint32_t g_vita_dir_dedup;
extern uint32_t g_vita_tev_calls;
extern uint32_t g_vita_tev_stages;
extern uint32_t g_vita_dl_calls;
#ifdef POKECHAN_PGO_GENERATE
void pokechan_pgo_checkpoint(unsigned stage);
#endif
}

static int vita_pc_sampler_thread(SceSize, void*) {
    // Wait until windmill 3D steady state (drawn >= 795)
    while (g_diag_drawn.load(std::memory_order_relaxed) < 795) {
        sceKernelDelayThread(100000);
    }
    std::unordered_map<uint32_t, uint32_t> lr_hits, par_hits;
    uint32_t total = 0;
    while (g_diag_drawn.load(std::memory_order_relaxed) < 820 && total < 8000) {
        CPU* c = g_vita_active_cpu.load(std::memory_order_relaxed);
        if (c) {
            uint32_t lr = c->lr;
            if (lr >= 0x80003100u && lr < 0x80300000u) {
                lr_hits[lr & ~3u]++;
            }
            uint32_t sp = c->r[1];
            if ((sp & 0xFE000000u) == 0x80000000u && (sp & 3u) == 0) {
                uint32_t back = mem_r32(sp);
                if ((back & 0xFE000000u) == 0x80000000u && (back & 3u) == 0) {
                    uint32_t plr = mem_r32(back + 4u);
                    if (plr >= 0x80003100u && plr < 0x80300000u) {
                        par_hits[plr & ~3u]++;
                    }
                }
            }
            total++;
        }
        sceKernelDelayThread(250);
    }
    auto dump_top = [&](const char* tag, const std::unordered_map<uint32_t, uint32_t>& m) {
        std::vector<std::pair<uint32_t, uint32_t>> v(m.begin(), m.end());
        std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
        fprintf(stderr, "=== [c0-prof:%s] total=%u ===\n", tag, total);
        for (size_t i = 0; i < v.size() && i < 20; i++) {
            fprintf(stderr, "  #%02u %5.1f%% (%4u) 0x%08X %s\n",
                    (unsigned)(i + 1), 100.0 * v[i].second / (total ? total : 1),
                    v[i].second, v[i].first, func_name(v[i].first));
        }
    };
    dump_top("lr", lr_hits);
    dump_top("parent", par_hits);
    return 0;
}

namespace gx {
struct VitaRenderProfile {
    double vbuf_ms;
    double draw_ms;
    double swap_ms;
};
extern VitaRenderProfile g_vita_rprof;
uint32_t vita_take_xf_us();
uint32_t vita_take_ndraws();
uint32_t vita_take_fe_proc_us();
uint32_t vita_take_fe_idle_us();
uint32_t vita_take_guest_wait_us();
uint32_t vita_take_skim_us();
bool vita_render_init();
void vita_render_batch(const Batch& b);
void vita_render_idle_swap();
void vita_request_screenshot(const char* path);
void vita_show_fatal_error(const char* heading, const char* line1, const char* line2, const char* note);
}

static std::atomic<uint64_t> g_last_pad_poll_us{0};

static inline uint8_t axis_f_to_gc(float v, float sens) {
    float s = std::clamp(v * sens, -1.0f, 1.0f);
    int iv = (int)std::lround(128.0f + s * 127.0f);
    return (uint8_t)std::clamp(iv, 0, 255);
}

static inline uint32_t vinp_to_sce_buttons(uint32_t vb) {
    uint32_t sb = 0u;
    if (vb & VINP_BTN_SELECT)   sb |= SCE_CTRL_SELECT;
    if (vb & VINP_BTN_START)    sb |= SCE_CTRL_START;
    if (vb & VINP_BTN_UP)       sb |= SCE_CTRL_UP;
    if (vb & VINP_BTN_RIGHT)    sb |= SCE_CTRL_RIGHT;
    if (vb & VINP_BTN_DOWN)     sb |= SCE_CTRL_DOWN;
    if (vb & VINP_BTN_LEFT)     sb |= SCE_CTRL_LEFT;
    if (vb & (VINP_BTN_L1 | VINP_BTN_L2)) sb |= SCE_CTRL_LTRIGGER;
    if (vb & (VINP_BTN_R1 | VINP_BTN_R2)) sb |= SCE_CTRL_RTRIGGER;
    if (vb & VINP_BTN_TRIANGLE) sb |= SCE_CTRL_TRIANGLE;
    if (vb & VINP_BTN_CIRCLE)   sb |= SCE_CTRL_CIRCLE;
    if (vb & VINP_BTN_CROSS)    sb |= SCE_CTRL_CROSS;
    if (vb & VINP_BTN_SQUARE)   sb |= SCE_CTRL_SQUARE;
    return sb;
}

struct VitaTouchState {
    bool active = false;
    int max_fingers = 0;
    uint64_t down_us = 0;
    float start_sx = 0.0f, start_sy = 0.0f;
    float cur_sx = 0.0f, cur_sy = 0.0f;
    float max_dist2 = 0.0f;
    uint64_t tap_a_start_us = 0;
    uint64_t tap_a_until_us = 0;
    uint64_t tap_b_until_us = 0;
    float tap_sx = 480.0f, tap_sy = 272.0f;
};
static VitaTouchState g_vtouch{};
#ifdef POKECHAN_DEV_TOOLS
extern "C" int vita_p1_dev_log_enabled() { return 1; }
static std::atomic<bool> g_synth_touch_pending{false};
static float g_synth_sx = 480.0f, g_synth_sy = 272.0f;
static int g_synth_tap = 0; // 1 = A tap, 2 = B tap, 0 = move only
#endif

extern std::atomic<float> g_vita_cursor_aspect;

static inline bool apply_touch_cursor_screen(float sx, float sy, float* out_cx = nullptr, float* out_cy = nullptr) {
    // Map touch to full 16:9 (0..960 -> [-5.294, +5.294]) in 3D world scenes,
    // or centered 4:3 (117..843 -> [-4.0, +4.0]) in 4:3 menus/UI scenes.
    const uint32_t cursor = mem_r32(0x803504F8u);
    if (cursor < 0x80000000u || cursor + 0x44u > 0x81800000u) return false;
    const float aspect = g_vita_cursor_aspect.load(std::memory_order_relaxed);
    float nx;
    float half_w;
    if (aspect > 1.55f) {
        nx = (sx / 960.0f) * 2.0f - 1.0f;
        half_w = 3.0f * aspect;
    } else {
        nx = ((sx - 117.0f) / 726.0f) * 2.0f - 1.0f;
        half_w = 4.0f;
    }
    float ny = 1.0f - (sy / 544.0f) * 2.0f;
    nx = std::clamp(nx, -1.0f, 1.0f);
    ny = std::clamp(ny, -1.0f, 1.0f);
    const float cx = nx * half_w;
    const float cy = ny * 3.0f;
    uint32_t ux, uy;
    std::memcpy(&ux, &cx, 4);
    std::memcpy(&uy, &cy, 4);
    mem_w32(cursor + 0x08u, ux);
    mem_w32(cursor + 0x0Cu, uy);
    if (out_cx) *out_cx = cx;
    if (out_cy) *out_cy = cy;
    return true;
}

void vita_poll_pad_now() {
    uint64_t now = sceKernelGetProcessTimeWide();
    uint64_t prev = g_last_pad_poll_us.load(std::memory_order_relaxed);
    if (now - prev < 1500u) return;
    if (!g_last_pad_poll_us.compare_exchange_strong(prev, now, std::memory_order_relaxed)) return;

    float dt_sec = (prev > 0u) ? ((float)(now - prev) * 1e-6f) : (1.0f / 60.0f);
    if (dt_sec < 0.001f || dt_sec > 0.1f) dt_sec = 1.0f / 60.0f;
    vinp_poll(dt_sec);
    const VinpPadState* vp = vinp_get_state(0);
    const uint32_t vb = vp->buttons;

    if (vita_devmenu_handle_pad(vinp_to_sce_buttons(vb), now)) {
        PadState neutral{};
        neutral.connected = true;
        neutral.stick_x = 128; neutral.stick_y = 128;
        neutral.cstick_x = 128; neutral.cstick_y = 128;
        pad_set_state(0, neutral);
        return;
    }

    // Detect live Pokemon Mini cartridge play (USA GPAE01: g_pmini_ctx=0x80350600, ctrl_en=0x8035060D)
    const bool pmini_active = (g_mem != nullptr &&
                               mem_r32(0x80350600u) != 0u &&
                               mem_r8(0x8035060Du) != 0u);

    PadState p{};
    p.connected = true;
    uint16_t b = 0;
    if (pmini_active) {
        // Ergonomic native Vita layout for Pokemon Mini:
        //   D-Pad / Left Stick = Mini D-Pad
        //   Cross = Mini A, Circle = Mini B
        //   R Trigger / R2 / Select = Mini C (matches real handheld right-shoulder C button)
        //   Square = Zoom in/out (PAD_X), Triangle = Exit Pokemon Mini (PAD_Y)
        //   L Trigger / L2 / Right Stick = Shock Sensor (Shake)
        //   Start = Mini Power/Pause
        if (vb & VINP_BTN_CROSS)    b |= PAD_A;
        if (vb & VINP_BTN_CIRCLE)   b |= PAD_B;
        if (vb & (VINP_BTN_R1 | VINP_BTN_R2 | VINP_BTN_SELECT)) b |= PAD_Z;
        if (vb & VINP_BTN_SQUARE)   b |= PAD_X;
        if (vb & VINP_BTN_TRIANGLE) b |= PAD_Y;
        if (vb & VINP_BTN_START)    b |= PAD_START;
        if (vb & VINP_BTN_LEFT)     b |= PAD_LEFT;
        if (vb & VINP_BTN_RIGHT)    b |= PAD_RIGHT;
        if (vb & VINP_BTN_UP)       b |= PAD_UP;
        if (vb & VINP_BTN_DOWN)     b |= PAD_DOWN;

        p.stick_x  = axis_f_to_gc(vp->lx, 1.0f);
        p.stick_y  = axis_f_to_gc(vp->ly, 1.0f);
        p.cstick_x = axis_f_to_gc(vp->rx, 1.0f);
        p.cstick_y = axis_f_to_gc(vp->ry, 1.0f);
        if (vb & (VINP_BTN_L1 | VINP_BTN_L2)) {
            p.cstick_y = 255u; // Hold L -> push Shock Sensor; releasing L triggers Shake IRQ
            p.trig_l = 255u;
        }
        p.buttons = b;
        pad_set_state(0, p);
        return;
    }

    if (vb & VINP_BTN_CROSS)    b |= PAD_A;
    if (vb & VINP_BTN_CIRCLE)   b |= PAD_B;
    if (vb & VINP_BTN_SQUARE)   b |= PAD_X;
    if (vb & VINP_BTN_TRIANGLE) b |= PAD_Y;
    if (vb & VINP_BTN_START)    b |= PAD_START;
    if (vb & VINP_BTN_SELECT)   b |= PAD_Z;
    if (vb & (VINP_BTN_L1 | VINP_BTN_L2)) {
        b |= PAD_L;
        p.trig_l = (vp->l2_analog > 0.01f) ? (uint8_t)std::clamp((int)std::lround(vp->l2_analog * 255.0f), 0, 255) : 255u;
    }
    if (vb & (VINP_BTN_R1 | VINP_BTN_R2)) {
        b |= PAD_R;
        p.trig_r = (vp->r2_analog > 0.01f) ? (uint8_t)std::clamp((int)std::lround(vp->r2_analog * 255.0f), 0, 255) : 255u;
    }
    if (vb & VINP_BTN_LEFT)     b |= PAD_LEFT;
    if (vb & VINP_BTN_RIGHT)    b |= PAD_RIGHT;
    if (vb & VINP_BTN_UP)       b |= PAD_UP;
    if (vb & VINP_BTN_DOWN)     b |= PAD_DOWN;

    // VitaInput shapes sticks into [-1, +1] with +Y up (matching GameCube +Y = 255)
    const float sens = (float)vita_get_cursor_sensitivity_pct() * 0.01f;
    p.stick_x  = axis_f_to_gc(vp->lx, sens);
    p.stick_y  = axis_f_to_gc(vp->ly, sens);
    p.cstick_x = axis_f_to_gc(vp->rx, sens);
    p.cstick_y = axis_f_to_gc(vp->ry, sens);

    // Direct front touchscreen pointer & tap support (rear touchpad & gyro disabled)
    const bool stick_neutral = (p.stick_x == 128u && p.stick_y == 128u);
#ifdef POKECHAN_DEV_TOOLS
    if (g_synth_touch_pending.exchange(false, std::memory_order_acq_rel)) {
        float cx = 0.0f, cy = 0.0f;
        const bool ok = apply_touch_cursor_screen(g_synth_sx, g_synth_sy, &cx, &cy);
        g_vtouch.tap_sx = g_synth_sx;
        g_vtouch.tap_sy = g_synth_sy;
        if (g_synth_tap == 1) {
            g_vtouch.tap_a_start_us = now + 35000u;
            g_vtouch.tap_a_until_us = now + 115000u;
        } else if (g_synth_tap == 2) {
            g_vtouch.tap_b_until_us = now + 65000u;
        }
        fprintf(stderr, "[vita-touch] synth sx=%.1f sy=%.1f tap=%d ok=%d cur=(%.3f,%.3f)\n",
                g_synth_sx, g_synth_sy, g_synth_tap, ok ? 1 : 0, cx, cy);
    }
#endif

    if (vp->front_touch_count > 0u && vp->front_touch[0].valid) {
        const float sx = vp->front_touch[0].x * 960.0f;
        const float sy = vp->front_touch[0].y * 544.0f;
        const int ntouch = (int)vp->front_touch_count;
        if (!g_vtouch.active) {
            g_vtouch.active = true;
            g_vtouch.down_us = now;
            g_vtouch.max_fingers = ntouch;
            g_vtouch.start_sx = g_vtouch.cur_sx = sx;
            g_vtouch.start_sy = g_vtouch.cur_sy = sy;
            g_vtouch.max_dist2 = 0.0f;
        } else {
            if (ntouch > g_vtouch.max_fingers) g_vtouch.max_fingers = ntouch;
            g_vtouch.cur_sx = sx;
            g_vtouch.cur_sy = sy;
            const float dx = sx - g_vtouch.start_sx;
            const float dy = sy - g_vtouch.start_sy;
            const float d2 = dx * dx + dy * dy;
            if (d2 > g_vtouch.max_dist2) g_vtouch.max_dist2 = d2;
        }
        if (stick_neutral && g_vtouch.max_fingers == 1) {
            apply_touch_cursor_screen(sx, sy);
        }
    } else if (g_vtouch.active) {
        const uint64_t held_us = now - g_vtouch.down_us;
        if (g_vtouch.max_fingers >= 2 && held_us < 380000u) {
            g_vtouch.tap_b_until_us = now + 65000u;
        } else if (g_vtouch.max_fingers == 1 && held_us < 320000u && g_vtouch.max_dist2 < (26.0f * 26.0f)) {
            g_vtouch.tap_sx = g_vtouch.cur_sx;
            g_vtouch.tap_sy = g_vtouch.cur_sy;
            g_vtouch.tap_a_start_us = now + 35000u;
            g_vtouch.tap_a_until_us = now + 115000u;
        }
        g_vtouch.active = false;
        g_vtouch.max_fingers = 0;
    }

    if (now < g_vtouch.tap_a_until_us) {
        if (stick_neutral) apply_touch_cursor_screen(g_vtouch.tap_sx, g_vtouch.tap_sy);
        if (now >= g_vtouch.tap_a_start_us) b |= PAD_A;
    }
    if (now < g_vtouch.tap_b_until_us) {
        b |= PAD_B;
    }

    p.buttons = b;
    pad_set_state(0, p);
}

static void poll_vita_pad() {
    vita_poll_pad_now();
}

#ifdef POKECHAN_DEV_TOOLS
static std::atomic<bool> g_ondemand_prof_req{false};
static int vita_ondemand_prof_thread(SceSize, void*) {
    for (;;) {
        if (!g_ondemand_prof_req.exchange(false, std::memory_order_acq_rel)) {
            sceKernelDelayThread(100000);
            continue;
        }
        std::unordered_map<uint32_t, uint32_t> lr_hits, par_hits;
        uint32_t total = 0;
        const uint32_t f0 = g_diag_drawn.load(std::memory_order_relaxed);
        for (uint32_t s = 0; s < 4000; s++) {
            CPU* c = g_vita_active_cpu.load(std::memory_order_relaxed);
            if (c) {
                uint32_t lr = c->lr;
                if (lr >= 0x80003100u && lr < 0x80300000u) lr_hits[lr & ~3u]++;
                uint32_t sp = c->r[1];
                if ((sp & 0xFE000000u) == 0x80000000u && (sp & 3u) == 0) {
                    uint32_t back = mem_r32(sp);
                    if ((back & 0xFE000000u) == 0x80000000u && (back & 3u) == 0) {
                        uint32_t plr = mem_r32(back + 4u);
                        if (plr >= 0x80003100u && plr < 0x80300000u) par_hits[plr & ~3u]++;
                    }
                }
                total++;
            }
            sceKernelDelayThread(250);
        }
        auto dump_top = [&](const char* tag, const std::unordered_map<uint32_t, uint32_t>& m) {
            std::vector<std::pair<uint32_t, uint32_t>> v(m.begin(), m.end());
            std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
            fprintf(stderr, "=== [c0-prof-live:%s] f%u total=%u ===\n", tag, f0, total);
            for (size_t i = 0; i < v.size() && i < 15; i++) {
                fprintf(stderr, "  #%02u %5.1f%% (%4u) 0x%08X %s\n",
                        (unsigned)(i + 1), 100.0 * v[i].second / (total ? total : 1),
                        v[i].second, v[i].first, func_name(v[i].first));
            }
        };
        dump_top("lr", lr_hits);
        dump_top("parent", par_hits);
    }
    return 0;
}
#endif

static bool read_token_changed(const char* path, std::string& last_tok) {
    FILE* f = std::fopen(path, "rb");
    if (!f) return false;
    char buf[64] = {};
    size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
    std::fclose(f);
    std::string tok(buf, n);
    if (tok.empty() || tok == last_tok) return false;
    last_tok = tok;
    return true;
}

int main() {
    scePowerSetArmClockFrequency(444);
    scePowerSetBusClockFrequency(222);
    scePowerSetGpuClockFrequency(222);
    scePowerSetGpuXbarClockFrequency(166);

    {
        VinpDesc idesc{};
        vinp_desc_defaults(&idesc);
        idesc.enable_analog_wide = true;
        idesc.enable_front_touch = true;
        idesc.enable_back_touch  = false; // keep rear touchpad off so hand rests never fire input
        idesc.enable_motion      = false; // gyro disabled
        idesc.enable_pstv_multi  = true;
        idesc.initial_preset     = VINP_PRESET_DEFAULT;
        vinp_init(&idesc);
        vinp_set_touch_zones(nullptr, 0u);
        VinpStickConfig sc{};
        vinp_get_stick_config(false, &sc);
        sc.deadzone_mode  = VINP_DZ_SCALED_RADIAL;
        sc.curve          = VINP_CURVE_VITA_SHORT_THROW;
        sc.gate           = VINP_GATE_CIRCLE;
        sc.inner_deadzone = 0.115f;
        sc.outer_deadzone = 0.05f;
        sc.exponent       = 1.55f;
        sc.sensitivity    = 1.0f;
        vinp_set_stick_config(false, &sc);
        vinp_set_stick_config(true, &sc);
    }

    plat_make_dirs("ux0:data/pokechan");
    g_save_dir = "ux0:data/pokechan";
    freopen("ux0:data/pokechan/vita.log", "w", stderr);
#ifdef POKECHAN_DEV_TOOLS
    setvbuf(stderr, nullptr, _IONBF, 0);
#else
    setvbuf(stderr, nullptr, _IOLBF, 0);
#endif
    vita_settings_load();
    {
        void* probe = std::malloc(64);
        SceKernelMemBlockInfo mbi{};
        mbi.size = sizeof(mbi);
        if (probe && sceKernelGetMemBlockInfoByAddr(probe, &mbi) >= 0) {
            g_heap_block_bytes = (uint32_t)mbi.mappedSize;
        }
        std::free(probe);
    }
    int old_aff = sceKernelGetThreadCpuAffinityMask(0);
    sceKernelChangeThreadCpuAffinityMask(0, SCE_KERNEL_CPU_MASK_USER_ALL);
    int new_aff = sceKernelGetThreadCpuAffinityMask(0);
    fprintf(stderr, "[pokechan-vita] starting (444MHz, heap_req=96MB, actual=%uMB, memblocks=41MB, aff=0x%X->0x%X)...\n",
            g_heap_block_bytes >> 20, old_aff, new_aff);

    for (auto& e : g_log_enabled) e = false;
#ifdef POKECHAN_DEV_TOOLS
    g_log_enabled[LOG_OS] = true;
    g_log_enabled[LOG_CPU] = true;
#endif

    if (!gx::vita_render_init()) {
        fprintf(stderr, "[pokechan-vita] renderer init failed (verify ur0:data/libshacccg.suprx is installed)\n");
        fflush(stderr);
        plat_exit_now(1);
    }

    static const char* kIsoCandidates[] = {
        "ux0:data/pokechan/GPAE01.ciso",
        "ux0:data/pokechan/GPAE01.iso",
        "ux0:data/pokechan/game.ciso",
        "ux0:data/pokechan/game.iso",
    };
    std::string iso;
    for (const char* cand : kIsoCandidates) {
        if (plat_readable(cand)) {
            iso = cand;
            break;
        }
    }
    if (iso.empty()) {
        fprintf(stderr, "[pokechan-vita] missing disc image in ux0:data/pokechan/ (expected GPAE01.iso/.ciso or game.iso/.ciso)\n");
        fflush(stderr);
        gx::vita_show_fatal_error(
            "Disc image not found",
            "Place your USA (GPAE01) disc image at:",
            "ux0:data/pokechan/GPAE01.iso",
            "Also supports GPAE01.ciso, game.iso, or game.ciso");
        plat_exit_now(1);
    }
    fprintf(stderr, "[pokechan-vita] using disc image: %s\n", iso.c_str());

    mem_init();
    timing_init();
    audio_open();

    uint32_t entry = boot_load(iso.c_str());
    fprintf(stderr, "[pokechan-vita] boot_load ok, entry=0x%08X\n", entry);
    threads_start_boot(entry);
#ifdef POKECHAN_ENABLE_C0_PROF
    {
        SceUID tid = sceKernelCreateThread("c0_prof", vita_pc_sampler_thread, 0x10000100, 32 * 1024, 0,
                                           SCE_KERNEL_CPU_MASK_USER_ALL, nullptr);
        if (tid >= 0) sceKernelStartThread(tid, 0, nullptr);
    }
#endif

#ifdef POKECHAN_DEV_TOOLS
    {
        SceUID ptid = sceKernelCreateThread("c0_prof_live", vita_ondemand_prof_thread, 0x10000100, 32 * 1024, 0,
                                            SCE_KERNEL_CPU_MASK_USER_ALL, nullptr);
        if (ptid >= 0) sceKernelStartThread(ptid, 0, nullptr);
    }
#endif

    gx::set_copy_writeback([](uint32_t /*dest*/, uint32_t w, uint32_t h, uint32_t fmt, bool /*clear*/) {
        // Smeargle Paint (Nurie) captures the 640x480 RGB565 EFB screenshot to guest RAM
        // so fn_8000A424 can generate black-and-white Sobel outlines (skip 448x336 TV copies).
        return mem_r32(0x8035050Cu) != 0u && fmt == 4u && w == 640u && h == 480u;
    });

    uint32_t drawn = 0;
    uint32_t idle_ticks = 0;
#ifdef POKECHAN_DEV_TOOLS
    std::string last_shot_tok, last_prof_tok, last_wav_tok, last_touch_tok, last_dev_tok;
    read_token_changed("ux0:data/pokechan/shot.req", last_shot_tok);
    read_token_changed("ux0:data/pokechan/prof.req", last_prof_tok);
    read_token_changed("ux0:data/pokechan/wav.req", last_wav_tok);
    read_token_changed("ux0:data/pokechan/touch.req", last_touch_tok);
#endif
#ifdef POKECHAN_PGO_GENERATE
    std::string last_pgo_tok;
    read_token_changed("ux0:data/pokechan/pgo.req", last_pgo_tok);
    unsigned pgo_req_stage = 10u;
#endif
#ifdef POKECHAN_DEV_TOOLS
    auto t_win = std::chrono::steady_clock::now();
    uint32_t win_frames = 0;
    double sum_wait = 0, sum_vbuf = 0, sum_draw = 0, sum_swap = 0;
#endif
    for (;;) {
        poll_vita_pad();
#ifdef POKECHAN_DEV_TOOLS
        auto t0 = std::chrono::steady_clock::now();
#endif
        if (auto batch = gx::take_batch(16)) {
#ifdef POKECHAN_DEV_TOOLS
            auto t1 = std::chrono::steady_clock::now();
            sum_wait += std::chrono::duration<double, std::milli>(t1 - t0).count();
#endif
            idle_ticks = 0;
#ifdef POKECHAN_DEBUG_SHOTS
            if (drawn == 950) gx::vita_request_screenshot("ux0:data/pokechan/shot_pokemon.bmp");
            if (drawn == 1550) gx::vita_request_screenshot("ux0:data/pokechan/shot_late.bmp");
#endif
            if ((drawn & 7u) == 0u) {
                exi_poll_memcard(false);
            }
#ifdef POKECHAN_DEV_TOOLS
            if ((drawn & 15u) == 0u) {
                audio_vita_poll_wav_flush();
            }
            if ((drawn & 63u) == 0u) {
                if (read_token_changed("ux0:data/pokechan/shot.req", last_shot_tok)) {
                    gx::vita_request_screenshot("ux0:data/pokechan/shot_live.bmp");
                }
                if (read_token_changed("ux0:data/pokechan/prof.req", last_prof_tok)) {
                    g_ondemand_prof_req.store(true, std::memory_order_release);
                    vita_jobj_prof_trigger(60u);
                }
                if (read_token_changed("ux0:data/pokechan/dev.req", last_dev_tok)) {
                    vita_devmenu_exec_command(last_dev_tok.c_str());
                }
                if (read_token_changed("ux0:data/pokechan/wav.req", last_wav_tok)) {
                    audio_vita_start_wav_capture("ux0:data/pokechan/cap_live.wav", 5);
                }
                if (read_token_changed("ux0:data/pokechan/touch.req", last_touch_tok)) {
                    float tsx = 480.0f, tsy = 272.0f;
                    int tmode = 0;
                    if (std::sscanf(last_touch_tok.c_str(), "%f %f %d", &tsx, &tsy, &tmode) >= 2) {
                        g_synth_sx = tsx;
                        g_synth_sy = tsy;
                        g_synth_tap = tmode;
                        g_synth_touch_pending.store(true, std::memory_order_release);
                    }
                }
            }
#endif
#ifdef POKECHAN_PGO_GENERATE
            if ((drawn & 63u) == 0u) {
                if (read_token_changed("ux0:data/pokechan/pgo.req", last_pgo_tok)) {
                    pokechan_pgo_checkpoint(pgo_req_stage++);
                }
            }
#endif
            if (drawn % 60 == 0) sceKernelPowerTick(SCE_KERNEL_POWER_TICK_DEFAULT);
#ifdef POKECHAN_PGO_GENERATE
            if (drawn == 1350) pokechan_pgo_checkpoint(1);
            if (drawn == 2500) pokechan_pgo_checkpoint(2);
#endif
            gx::vita_render_batch(*batch);
#ifdef POKECHAN_DEV_TOOLS
            sum_vbuf += gx::g_vita_rprof.vbuf_ms;
            sum_draw += gx::g_vita_rprof.draw_ms;
            sum_swap += gx::g_vita_rprof.swap_ms;
            win_frames++;
#endif
            drawn++;
            g_diag_drawn.store(drawn, std::memory_order_relaxed);
#ifdef POKECHAN_DEV_TOOLS
            if (drawn <= 5 || drawn % 60 == 0) {
                auto now = std::chrono::steady_clock::now();
                double dt = std::chrono::duration<double>(now - t_win).count();
                double fps = (dt > 0.001 && win_frames > 0) ? (win_frames / dt) : 0.0;
                double inv = win_frames ? (1.0 / win_frames) : 0.0;
                struct mallinfo mi = mallinfo();
                double fe_tot = gx::vita_take_fe_proc_us() * 0.001 * inv;
                double fe_xf  = gx::vita_take_xf_us() * 0.001 * inv;
                double fe_idl = gx::vita_take_fe_idle_us() * 0.001 * inv;
                double g_wait = gx::vita_take_guest_wait_us() * 0.001 * inv;
                double g_skim = gx::vita_take_skim_us() * 0.001 * inv;
                uint32_t ndraws = gx::vita_take_ndraws();
                static uint32_t prev_fl = 0, prev_dr = 0, prev_tc = 0, prev_ts = 0, prev_dl = 0;
                static uint32_t prev_dok = 0, prev_dfb = 0, prev_dd = 0;
                uint32_t dfl = g_vita_gp_flushes - prev_fl; prev_fl = g_vita_gp_flushes;
                uint32_t ddr = g_vita_cp_drains  - prev_dr; prev_dr = g_vita_cp_drains;
                uint32_t dtc = g_vita_tev_calls  - prev_tc; prev_tc = g_vita_tev_calls;
                uint32_t dts = g_vita_tev_stages - prev_ts; prev_ts = g_vita_tev_stages;
                uint32_t ddl = g_vita_dl_calls   - prev_dl; prev_dl = g_vita_dl_calls;
                uint32_t dok = g_vita_dir_ok     - prev_dok; prev_dok = g_vita_dir_ok;
                uint32_t dfb = g_vita_dir_fb     - prev_dfb; prev_dfb = g_vita_dir_fb;
                uint32_t ddd = g_vita_dir_dedup  - prev_dd;  prev_dd  = g_vita_dir_dedup;
                if (drawn == 810) {
                    fprintf(stderr, "  [hle-diag] /frame: dl=%.0f tev=%.0f/%.0f gp_fl=%.0f cp_dr=%.1f dir_ok=%.0f dir_fb=%.0f dedup=%.0f\n",
                            ddl * inv, dtc * inv, dts * inv, dfl * inv, ddr * inv, dok * inv, dfb * inv, ddd * inv);
                }
                int aud_ur = 0, aud_min = -1;
                audio_ring_stats(&aud_ur, &aud_min);
                static uint64_t prev_aid_frames = 0;
                static uint32_t prev_dup = 0, prev_unq = 0;
                uint64_t cur_af = g_aid_frames_delivered;
                double akhz = (dt > 0.001) ? ((double)(cur_af - prev_aid_frames) / dt / 1000.0) : 0.0;
                prev_aid_frames = cur_af;
                uint32_t d_dup = g_aid_dup_blocks - prev_dup; prev_dup = g_aid_dup_blocks;
                uint32_t d_unq = g_aid_unqueued_blocks - prev_unq; prev_unq = g_aid_unqueued_blocks;
                double ax_ms = g_vita_ax_us.exchange(0, std::memory_order_relaxed) * 0.001 * inv;
                uint32_t ax_n = g_vita_ax_calls.exchange(0, std::memory_order_relaxed);
                vita_devmenu_set_stats((float)fps, (float)fe_tot, (float)(sum_draw * inv), aud_ur, (float)akhz);
                fprintf(stderr,
                        "[pokechan-vita] drawn=%u fps=%.1f wait=%.1f | fe_dec=%.1f fe_xf=%.1f fe_idl=%.1f g_wait=%.1f skim=%.1f | "
                        "vbuf=%.1f draw=%.1f swap=%.1f | nd=%u cmds=%u verts=%u heap=%u/%uMB aud=%uHz ur=%d min=%dms dup=%u/%u ax=%.1f(%u) akhz=%.1f\n",
                        drawn, fps, sum_wait * inv, fe_tot, fe_xf, fe_idl, g_wait, g_skim,
                        sum_vbuf * inv, sum_draw * inv, sum_swap * inv, ndraws,
                        (unsigned)batch->cmds.size(), (unsigned)batch->verts.size(),
                        (unsigned)(mi.uordblks >> 20), (unsigned)(mi.arena >> 20),
                        ai_dma_sample_rate(), aud_ur, aud_min, d_dup, d_unq, ax_ms, ax_n, akhz);
                {
                    auto in_ram = [](uint32_t a, uint32_t sz) -> bool {
                        return a >= 0x80000000u && a + sz <= 0x81800000u;
                    };
                    uint32_t mgr = mem_r32(0x803504E8u);
                    uint32_t hv_act = mem_r32(0x803504CCu);
                    uint32_t sobj = in_ram(mgr, 0x20u) ? mem_r32(mgr + 0x10u) : 0u;
                    if (hv_act != 0u || in_ram(sobj, 0x40u)) {
                        uint32_t dvd_st = in_ram(sobj, 0x40u) ? mem_r32(sobj + 0x00u) : 0u;
                        uint32_t mode   = in_ram(sobj, 0x40u) ? mem_r32(sobj + 0x04u) : 0u;
                        uint32_t hnd    = in_ram(sobj, 0x40u) ? mem_r32(sobj + 0x18u) : 0u;
                        uint32_t awr    = in_ram(sobj, 0x40u) ? mem_r32(sobj + 0x2Cu) : 0u;
                        uint32_t ardL   = in_ram(sobj, 0x40u) ? mem_r32(sobj + 0x30u) : 0u;
                        uint32_t ardR   = in_ram(sobj, 0x40u) ? mem_r32(sobj + 0x34u) : 0u;
                        uint32_t h_st = 0, h_pa = 0, h_fs = 0, h_dr = 0, h_vq = 0, h_aq = 0;
                        uint32_t h_ct = 0, h_nt = 0;
                        if (in_ram(hnd, 0x468u)) {
                            h_vq = mem_r32(hnd + 0x64u);
                            h_aq = mem_r32(hnd + 0x68u);
                            h_st = mem_r32(hnd + 0x39Cu);
                            h_pa = mem_r32(hnd + 0x3A4u);
                            h_fs = mem_r32(hnd + 0x3DCu);
                            h_ct = mem_r32(hnd + 0x3F0u);
                            h_nt = mem_r32(hnd + 0x3F8u);
                            h_dr = mem_r32(hnd + 0x45Cu);
                        }
                        uint32_t pic = mem_r32(0x80350558u);
                        uint16_t pw = 0, ph = 0;
                        uint8_t pyuv = 0;
                        uint32_t pbuf = 0, y0 = 0, uv0 = 0;
                        if (in_ram(pic, 0x48u)) {
                            pbuf = mem_r32(pic + 0x30u);
                            pw   = mem_r16(pic + 0x38u);
                            ph   = mem_r16(pic + 0x3Au);
                            pyuv = mem_r8(pic + 0x44u);
                            uint32_t ysz = (uint32_t)pw * (uint32_t)ph;
                            if (in_ram(pbuf, 4u)) y0 = mem_r32(pbuf);
                            if (ysz > 0u && ysz < 0x100000u && in_ram(pbuf + ysz, 4u)) uv0 = mem_r32(pbuf + ysz);
                        }
                        fprintf(stderr,
                                "  [hvqm] act=%u sobj=%08X dvd=%u mode=%u hnd=%08X st=%u pa=%u fs=%u "
                                "vq=%08X aq=%08X ct=%u nt=%u dr=%u aud=%u/%u/%u gop=%u/%u fl=%u/%u/%u/%u "
                                "pic=%08X(%ux%u yuv=%u buf=%08X y0=%08X uv0=%08X)\n",
                                hv_act, sobj, dvd_st, mode, hnd, h_st, h_pa, h_fs,
                                h_vq, h_aq, h_ct, h_nt, h_dr, awr, ardL, ardR,
                                mem_r32(0x8035077Cu), mem_r32(0x80350780u),
                                mem_r32(0x80350770u), mem_r32(0x80350778u),
                                mem_r32(0x80350788u), mem_r32(0x8035078Cu),
                                pic, (unsigned)pw, (unsigned)ph, (unsigned)pyuv, pbuf, y0, uv0);
                        // Walk Dolphin __OSActiveThreadQueue (0x800000DC) to locate HVQM4 decoder thread (prio 24) & its handle!
                        uint32_t th = mem_r32(0x800000DCu);
                        for (int ti = 0; ti < 16 && in_ram(th, 0x308u); ti++) {
                            uint16_t tst  = mem_r16(th + 0x2C8u);
                            int32_t  tpri = (int32_t)mem_r32(th + 0x2D0u);
                            uint32_t tsrr = mem_r32(th + 0x198u);
                            uint32_t tlr  = mem_r32(th + 0x84u);
                            uint32_t tr31 = mem_r32(th + 0x7Cu);
                            uint32_t tr30 = mem_r32(th + 0x78u);
                            if (tpri >= 20 || (tsrr >= 0x800A8000u && tsrr < 0x800AD000u)) {
                                fprintf(stderr, "    [hvqm-th] th=%08X prio=%d st=%u srr0=%08X lr=%08X r30=%08X r31=%08X\n",
                                        th, tpri, (unsigned)tst, tsrr, tlr, tr30, tr31);
                                // HVQM4 OSThread is embedded at handle + 0x78 -> ch = th - 0x78!
                                uint32_t cand[6] = { th - 0x78u, tr31, tr30, mem_r32(th + 0x74u), mem_r32(th + 0x70u), mem_r32(th + 0x0Cu) };
                                for (uint32_t ch : cand) {
                                    if (in_ram(ch, 0x468u) && mem_r32(ch + 4u) == 0x4856514Du) {
                                        uint32_t ds = mem_r32(ch + 0u);
                                        uint32_t d_st = in_ram(ds, 0x70u) ? mem_r32(ds + 0x64u) : 99u;
                                        uint32_t d_rd = in_ram(ds, 0x70u) ? mem_r32(ds + 0x54u) : 0u;
                                        uint32_t d_wr = in_ram(ds, 0x70u) ? mem_r32(ds + 0x60u) : 0u;
                                        uint32_t d_ln = in_ram(ds, 0x70u) ? mem_r32(ds + 0x50u) : 0u;
                                        fprintf(stderr,
                                                "    [hvqm-hnd] h=%08X st=%u pa=%u fs=%u fpar=%u ac=%u stop=%u endf=%d "
                                                "ct=%u nt=%u fp=%u dr=%u pbuf=%u vrem=%d arem=%d sk=%u/%u "
                                                "ds=%08X(st=%d rd=%u wr=%u ln=%u) vq=%08X aq=%08X\n",
                                                ch, mem_r32(ch + 0x39Cu), mem_r32(ch + 0x3A4u),
                                                mem_r32(ch + 0x3DCu), mem_r32(ch + 0x3E0u), mem_r32(ch + 0x3ACu),
                                                mem_r32(ch + 0x3C8u), (int32_t)mem_r32(ch + 0x3B4u),
                                                mem_r32(ch + 0x3ECu), mem_r32(ch + 0x3F4u), mem_r32(ch + 0x3FCu),
                                                mem_r32(ch + 0x45Cu), mem_r32(ch + 0x394u),
                                                (int32_t)mem_r32(ch + 0x454u), (int32_t)mem_r32(ch + 0x458u),
                                                mem_r32(ch + 0x3CCu), mem_r32(ch + 0x3D0u),
                                                ds, (int32_t)d_st, d_rd, d_wr, d_ln,
                                                mem_r32(ch + 0x64u), mem_r32(ch + 0x68u));
                                        break;
                                    }
                                }
                            }
                            th = mem_r32(th + 0x2FCu);
                        }
                    }
                }
                t_win = now;
                win_frames = 0;
                sum_wait = sum_vbuf = sum_draw = sum_swap = 0;
            }
#endif
        } else {
#ifdef POKECHAN_DEV_TOOLS
            sum_wait += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
#endif
            idle_ticks++;
            if (drawn == 0 && (idle_ticks % 10 == 0)) {
                gx::vita_render_idle_swap();
            }
#ifdef POKECHAN_DEV_TOOLS
            if (idle_ticks % 120 == 0) {
                fprintf(stderr, "[pokechan-vita] idle=%u drawn=%u submitted=%u edges=%llu\n",
                        idle_ticks, drawn, gx::g_frames_submitted.load(), (unsigned long long)g_vcount);
                fflush(stderr);
            }
#endif
        }
    }

    exi_poll_memcard(true);
    audio_close();
    vinp_shutdown();
    plat_exit_now(0);
}

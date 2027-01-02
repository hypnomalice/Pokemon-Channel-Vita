#include "vita_devmenu.h"
#include "runtime.h"
#include "recomp.h"

#include <psp2/ctrl.h>
#include <vitagxm/vitagxm_2d.h>
#include <vitagxm/vitagxm_debug.h>

#include <atomic>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>

extern "C" {
void fn_800146F0(CPU* c); // std::string::~string / delete
void fn_80005848(CPU* c); // operator new
void fn_80014798(CPU* c); // std::string::string(cstr, alloc)
void fn_80028334(CPU* c); // IsInitialModelsLoaded(mgr)
void fn_8008B6C0(CPU* c); // SetGlobalFlag(idx, val)
void fn_800A7338(CPU* c); // Scene::FindTV(scene, 0)
void fn_800A3244(CPU* c); // TV::StopCurrentProgram(tv)
void fn_80012CF8(CPU* c); // std::string::assign(str, cstr, len)
void fn_80151CC8(CPU* c); // strlen
}

namespace {

enum class ActionKind : int {
    None = 0,
    CursorSensitivity,
    ToggleHud,
    TriggerProf,
    UnlockNiceCards,
    UnlockPokemonMini,
    UnlockSmeargleArt,
    UnlockAll,
    TriggerNurie,
    StartStage,
    StartTvOrStage,
};

struct MenuEntry {
    const char* label;
    ActionKind kind;
    const char* arg;
};

static const MenuEntry kEntries[] = {
    { "Cursor Sensitivity",                  ActionKind::CursorSensitivity, "" },
    { "Performance HUD",                     ActionKind::ToggleHud,         "" },
#ifdef POKECHAN_DEV_TOOLS
    { "[Tool] Dump 60f JObj Subprofile",     ActionKind::TriggerProf,       "" },
    { "[Tool] Unlock All 330 Nice Cards",    ActionKind::UnlockNiceCards,   "" },
    { "[Tool] Unlock 6 Pokemon Mini+Colors", ActionKind::UnlockPokemonMini, "" },
    { "[Tool] Unlock Smeargle2 + Art Frames",ActionKind::UnlockSmeargleArt, "" },
    { "[Tool] Trigger Smeargle Paint",       ActionKind::TriggerNurie,      "" },
    { "Stage: Bedroom (My Room)",            ActionKind::StartStage,        "stage_myroom" },
    { "Stage: House Porch (Yard)",           ActionKind::StartStage,        "stage_niwa" },
    { "Stage: Windmill Meadow",              ActionKind::StartStage,        "stage_moegi" },
    { "Stage: Viridian Forest",              ActionKind::StartStage,        "stage_tokiwa" },
    { "Stage: Cobalt Coast",                 ActionKind::StartStage,        "stage_suou" },
    { "Stage: Mt. Snowfall",                 ActionKind::StartStage,        "stage_yukimi" },
    { "Stage: Camp Starlight",               ActionKind::StartStage,        "stage_camp" },
    { "Stage: Secret Ruins",                 ActionKind::StartStage,        "stage_iseki" },
    { "Feature: Nice Cards Album",           ActionKind::StartStage,        "nicecard" },
    { "Feature: Pokemon Mini Console",       ActionKind::StartStage,        "pokemonmini" },
    { "Feature: Title / Attract Loop",       ActionKind::StartStage,        "opening_demo" },
    { "Anime: Pichu Bros Ep 1",              ActionKind::StartTvOrStage,    "tv_anime_piece_01" },
    { "Anime: Pichu Bros Ep 2",              ActionKind::StartTvOrStage,    "tv_anime_piece_02" },
    { "Anime: Pichu Bros Ep 3",              ActionKind::StartTvOrStage,    "tv_anime_piece_03" },
    { "Anime: Pichu Bros Ep 4",              ActionKind::StartTvOrStage,    "tv_anime_piece_04" },
    { "Anime: Pichu Bros Ep 5",              ActionKind::StartTvOrStage,    "tv_anime_piece_05" },
    { "Anime: Pichu Bros Full Movie (EN)",   ActionKind::StartStage,        "tv_anime_fromtitle" },
    { "Anime: Pichu Bros Theater",           ActionKind::StartStage,        "stage_anime" },
    { "TV: Shop 'N Squirtle",                ActionKind::StartTvOrStage,    "tv_shopping_main" },
    { "TV: Quiz Wobbuffet",                  ActionKind::StartTvOrStage,    "tv_quiz_main" },
    { "TV: Smeargle Paint",                  ActionKind::StartTvOrStage,    "tv_gallery_main" },
    { "TV: PNN News",                        ActionKind::StartTvOrStage,    "tv_news_main" },
    { "TV: Report Channel",                  ActionKind::StartTvOrStage,    "tv_report_main" },
#endif
};
static constexpr int kNumEntries = (int)(sizeof(kEntries) / sizeof(kEntries[0]));

static std::atomic<bool> g_menu_open{false};
static std::atomic<bool> g_hud_open{false};
static std::atomic<int>  g_sel_idx{0};
static std::atomic<int>  g_scroll_top{0};
static uint32_t g_prev_btns = 0;
static uint64_t g_last_nav_us = 0;
static bool g_2d_inited = false;

static std::mutex g_act_mu;
static std::atomic<int> g_pending_kind{0};
static std::string g_pending_arg;
static std::string g_status_msg;
static uint64_t g_status_until_us = 0;

static std::atomic<float> g_hud_fps{0.0f};
static std::atomic<float> g_hud_fe{0.0f};
static std::atomic<float> g_hud_draw{0.0f};
static std::atomic<int>   g_hud_ur{0};
static std::atomic<float> g_hud_akhz{0.0f};
static std::atomic<int>   g_cursor_sens_pct{60};

static constexpr const char* kSettingsPath = "ux0:data/pokechan/settings.cfg";

static void settings_save_now(int sens_pct) {
    FILE* f = std::fopen(kSettingsPath, "w");
    if (!f) return;
    std::fprintf(f, "cursor_sensitivity=%d\n", sens_pct);
    std::fclose(f);
}

static int clamp_sens(int v) {
    if (v < 40) return 40;
    if (v > 150) return 150;
    return v;
}

static inline uint32_t ram_r32(uint32_t a) {
    uint32_t v;
    memcpy(&v, g_mem + (a & 0x01FFFFFFu), 4);
    return __builtin_bswap32(v);
}
static inline void ram_w32(uint32_t a, uint32_t v) {
    v = __builtin_bswap32(v);
    memcpy(g_mem + (a & 0x01FFFFFFu), &v, 4);
}

static void queue_action(ActionKind kind, const char* arg, const char* msg) {
    if (kind == ActionKind::ToggleHud) {
        bool v = !g_hud_open.load(std::memory_order_relaxed);
        g_hud_open.store(v, std::memory_order_relaxed);
#ifdef POKECHAN_DEV_TOOLS
        fprintf(stderr, "[devmenu] perf hud=%d\n", v ? 1 : 0);
#endif
        return;
    }
#ifdef POKECHAN_DEV_TOOLS
    if (kind == ActionKind::TriggerProf) {
        vita_jobj_prof_trigger(60u);
        fprintf(stderr, "[devmenu] triggered 60f jobj-subprof\n");
        return;
    }
    std::lock_guard<std::mutex> lk(g_act_mu);
    g_pending_arg = arg ? arg : "";
    g_pending_kind.store((int)kind, std::memory_order_release);
    if (msg) {
        g_status_msg = msg;
        g_status_until_us = 1;
    }
#else
    (void)arg;
    (void)msg;
#endif
}

static void set_status_banner(const char* msg, int frames = 180) {
    std::lock_guard<std::mutex> lk(g_act_mu);
    g_status_msg = msg ? msg : "";
    g_status_until_us = (uint64_t)(frames > 0 ? frames : 0);
}

static bool guest_initial_models_loaded(CPU* c) {
    const uint32_t mgr = ram_r32(c->r[13] + (uint32_t)-23664);
    if (mgr < 0x80000000u || mgr + 40u > 0x81800000u) return false;
    const uint32_t lst = ram_r32(mgr + 32u);
    if (lst < 0x80000000u || lst + 16u > 0x81800000u) return false;
    c->r[3] = mgr;
    fn_80028334(c);
    return (c->r[3] & 0xFFu) != 0u;
}

static void guest_start_stage(CPU* c, const char* name) {
    if (!name || !name[0]) return;
    const uint32_t len = (uint32_t)std::strlen(name);
    if (len >= 96u) return;

    const bool allow_before_save =
        (std::strcmp(name, "opening_demo") == 0 || std::strcmp(name, "tv_anime_fromtitle") == 0);
    if (!allow_before_save && !guest_initial_models_loaded(c)) {
        fprintf(stderr, "[devmenu] Blocked StartStage('%s'): load a save first!\n", name);
        set_status_banner("Load a save first before warping!", 180);
        return;
    }
    if (ram_r32(0x80350600u) != 0u && mem_r8(0x8035060Du) != 0u) {
        fprintf(stderr, "[devmenu] Blocked StartStage('%s'): exit Pokemon Mini first!\n", name);
        set_status_banner("Press Triangle to exit Pokemon Mini first!", 180);
        return;
    }
    if (ram_r32(0x80350600u) != 0u) {
        fprintf(stderr, "[devmenu] Blocked StartStage('%s'): Pokemon Mini S1C88 active!\n", name);
        set_status_banner("Exit Pokemon Mini (Triangle) first!", 180);
        return;
    }

    // Reserve aligned scratch space on guest stack:
    //   [sp+8]  = dummy alloc byte
    //   [sp+16] = null-terminated stage name
    const uint32_t old_sp = c->r[1];
    c->r[1] = old_sp - 128u;
    const uint32_t name_ea = c->r[1] + 16u;
    memcpy(g_mem + (name_ea & 0x01FFFFFFu), name, len + 1u);

    const uint32_t pending_slot = c->r[13] + (uint32_t)-23644;
    const uint32_t prev_str = ram_r32(pending_slot);
    if (prev_str != 0u) {
        c->r[3] = prev_str;
        c->r[4] = 1u;
        fn_800146F0(c);
    }
    c->r[3] = 4u;
    fn_80005848(c);
    uint32_t s = c->r[3];
    if (s != 0u) {
        c->r[3] = s;
        c->r[4] = name_ea;
        c->r[5] = c->r[1] + 8u;
        fn_80014798(c);
        s = c->r[3];
    }
    ram_w32(pending_slot, s);
    c->r[1] = old_sp;
    fprintf(stderr, "[devmenu] StartStage('%s') queued (str=0x%08X)\n", name, s);
}

static bool guest_start_tv_program(CPU* c, const char* name) {
    if (!name || !name[0]) return false;
    const uint32_t len = (uint32_t)std::strlen(name);
    if (len >= 96u) return false;

    const uint32_t stage = ram_r32(c->r[13] + (uint32_t)-23672);
    if (stage < 0x80000000u || stage + 640u > 0x81800000u) return false;
    const uint32_t scene = ram_r32(stage + 632u);
    if (scene < 0x80000000u || scene >= 0x81800000u) return false;

    const uint32_t old_sp = c->r[1];
    c->r[1] = old_sp - 128u;
    const uint32_t name_ea = c->r[1] + 16u;
    memcpy(g_mem + (name_ea & 0x01FFFFFFu), name, len + 1u);

    c->r[3] = scene;
    c->r[4] = 0u;
    fn_800A7338(c);
    const uint32_t tv = c->r[3];
    if (tv < 0x80000000u || tv + 512u > 0x81800000u) {
        c->r[1] = old_sp;
        return false;
    }

    c->r[3] = tv;
    fn_800A3244(c);
    c->r[3] = tv + 492u;
    c->r[4] = name_ea;
    c->r[5] = len;
    fn_80012CF8(c);

    c->r[1] = old_sp;
    fprintf(stderr, "[devmenu] StartTvProgram('%s') on tv=0x%08X\n", name, tv);
    return true;
}

static void guest_unlock_all_nice_cards(CPU* c) {
    for (uint32_t f = 84u; f < 414u; f++) {
        c->r[3] = f;
        c->r[4] = 1u;
        fn_8008B6C0(c);
    }
    fprintf(stderr, "[devmenu] Unlocked all 330 Nice Cards (GlobalFlags 84..413)\n");
    set_status_banner("Unlocked all 330 Nice Cards!", 150);
}

static void guest_unlock_all_pokemon_mini(CPU* c) {
    // USA GPAE01 valid cartridge GlobalFlags (25 + rom_idx for Rom1..4, PinBall_E, Puzzle_E)
    static constexpr uint32_t kCartFlags[] = { 25u, 26u, 27u, 28u, 31u, 32u };
    for (uint32_t f : kCartFlags) {
        c->r[3] = f;
        c->r[4] = 1u;
        fn_8008B6C0(c);
    }
    // All 5 Pokemon Mini console colors (GlobalFlags 580..584)
    for (uint32_t f = 580u; f <= 584u; f++) {
        c->r[3] = f;
        c->r[4] = 1u;
        fn_8008B6C0(c);
    }
    fprintf(stderr, "[devmenu] Unlocked all 6 USA Pokemon Mini carts + 5 colors\n");
    set_status_banner("Unlocked 6 Pokemon Mini carts + 5 colors!", 150);
}

static void guest_unlock_smeargle_art(CPU* c) {
    // GlobalFlag 59 (0x3B) = Smeargle2 figure; GlobalFlags 185..193 (0xB9..0xC1) = 9 bedroom wall art frames
    c->r[3] = 59u;
    c->r[4] = 1u;
    fn_8008B6C0(c);
    for (uint32_t f = 185u; f <= 193u; f++) {
        c->r[3] = f;
        c->r[4] = 1u;
        fn_8008B6C0(c);
    }
    fprintf(stderr, "[devmenu] Unlocked Smeargle2 figure (flag 59) + 9 art frames (flags 185..193)\n");
    set_status_banner("Unlocked Smeargle2 + Art Frames (RAM only)!", 180);
}

} // namespace

bool vita_devmenu_handle_pad(uint32_t raw_buttons, uint64_t now_us) {
    const uint32_t pressed = raw_buttons & ~g_prev_btns;
    g_prev_btns = raw_buttons;

    // Toggle Dev Menu on L + R + SELECT
    constexpr uint32_t kCombo = SCE_CTRL_LTRIGGER | SCE_CTRL_RTRIGGER | SCE_CTRL_SELECT;
    if ((raw_buttons & kCombo) == kCombo && (pressed & kCombo) != 0u) {
        bool now_open = !g_menu_open.load(std::memory_order_relaxed);
        g_menu_open.store(now_open, std::memory_order_relaxed);
        g_last_nav_us = now_us;
        return now_open;
    }

    if (!g_menu_open.load(std::memory_order_relaxed)) {
        return false;
    }

    const bool can_repeat = (now_us - g_last_nav_us) > 140000u;
    int sel = g_sel_idx.load(std::memory_order_relaxed);
    if ((pressed & SCE_CTRL_UP) || ((raw_buttons & SCE_CTRL_UP) && can_repeat)) {
        sel = (sel + kNumEntries - 1) % kNumEntries;
        g_sel_idx.store(sel, std::memory_order_relaxed);
        g_last_nav_us = now_us;
    } else if ((pressed & SCE_CTRL_DOWN) || ((raw_buttons & SCE_CTRL_DOWN) && can_repeat)) {
        sel = (sel + 1) % kNumEntries;
        g_sel_idx.store(sel, std::memory_order_relaxed);
        g_last_nav_us = now_us;
    } else if (pressed & SCE_CTRL_CIRCLE) {
        g_menu_open.store(false, std::memory_order_relaxed);
        return true;
    } else if (kEntries[sel].kind == ActionKind::CursorSensitivity &&
               ((pressed & SCE_CTRL_LEFT) || ((raw_buttons & SCE_CTRL_LEFT) && can_repeat))) {
        int v = clamp_sens(g_cursor_sens_pct.load(std::memory_order_relaxed) - 10);
        g_cursor_sens_pct.store(v, std::memory_order_relaxed);
        settings_save_now(v);
        g_last_nav_us = now_us;
    } else if (kEntries[sel].kind == ActionKind::CursorSensitivity &&
               ((pressed & SCE_CTRL_RIGHT) || ((raw_buttons & SCE_CTRL_RIGHT) && can_repeat))) {
        int v = clamp_sens(g_cursor_sens_pct.load(std::memory_order_relaxed) + 10);
        g_cursor_sens_pct.store(v, std::memory_order_relaxed);
        settings_save_now(v);
        g_last_nav_us = now_us;
    } else if (kEntries[sel].kind == ActionKind::ToggleHud &&
               ((pressed & SCE_CTRL_LEFT) || (pressed & SCE_CTRL_RIGHT))) {
        queue_action(ActionKind::ToggleHud, "", nullptr);
        g_last_nav_us = now_us;
    } else if (pressed & SCE_CTRL_CROSS) {
        const auto& e = kEntries[sel];
        if (e.kind == ActionKind::CursorSensitivity) {
            int cur = g_cursor_sens_pct.load(std::memory_order_relaxed);
            int nxt = (cur >= 150) ? 40 : clamp_sens(cur + 10);
            g_cursor_sens_pct.store(nxt, std::memory_order_relaxed);
            settings_save_now(nxt);
        } else {
            queue_action(e.kind, e.arg, e.label);
            if (e.kind == ActionKind::StartStage || e.kind == ActionKind::StartTvOrStage ||
                e.kind == ActionKind::TriggerNurie) {
                g_menu_open.store(false, std::memory_order_relaxed);
            }
        }
    }

    // Keep scroll window centered on selection (16 visible rows)
    constexpr int kVisible = 16;
    int top = g_scroll_top.load(std::memory_order_relaxed);
    if (sel < top) top = sel;
    if (sel >= top + kVisible) top = sel - kVisible + 1;
    g_scroll_top.store(top, std::memory_order_relaxed);

    return true;
}

void vita_devmenu_exec_command(const char* cmd) {
    if (!cmd) return;
    std::string s(cmd);
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
    if (s.empty()) return;

    fprintf(stderr, "[devmenu] remote cmd: '%s'\n", s.c_str());
    if (s.rfind("stage:", 0) == 0) {
        queue_action(ActionKind::StartStage, s.c_str() + 6, s.c_str());
    } else if (s.rfind("tv:", 0) == 0) {
        queue_action(ActionKind::StartTvOrStage, s.c_str() + 3, s.c_str());
    } else if (s == "unlock:cards") {
        queue_action(ActionKind::UnlockNiceCards, "", "Unlocked 330 Nice Cards");
    } else if (s == "unlock:mini") {
        queue_action(ActionKind::UnlockPokemonMini, "", "Unlocked 6 Pokemon Mini + Colors");
    } else if (s == "unlock:smeargle") {
        queue_action(ActionKind::UnlockSmeargleArt, "", "Unlocked Smeargle2 + Art Frames");
    } else if (s == "unlock:all") {
        queue_action(ActionKind::UnlockAll, "", "Unlocked Nice Cards + Pokemon Mini");
    } else if (s == "nurie:start") {
        queue_action(ActionKind::TriggerNurie, "", "Triggered Smeargle Paint (Nurie)");
    } else if (s == "hud:on") {
        g_hud_open.store(true, std::memory_order_relaxed);
    } else if (s == "hud:off") {
        g_hud_open.store(false, std::memory_order_relaxed);
    } else if (s == "hud:toggle") {
        queue_action(ActionKind::ToggleHud, "", nullptr);
    } else if (s == "menu:open") {
        g_menu_open.store(true, std::memory_order_relaxed);
    } else if (s == "menu:close") {
        g_menu_open.store(false, std::memory_order_relaxed);
    } else if (s.rfind("jprof:", 0) == 0) {
        int n = std::atoi(s.c_str() + 6);
        vita_jobj_prof_trigger(n > 0 ? (uint32_t)n : 60u);
    } else if (s.rfind("sens:", 0) == 0) {
        int v = clamp_sens(std::atoi(s.c_str() + 5));
        g_cursor_sens_pct.store(v, std::memory_order_relaxed);
        settings_save_now(v);
        char buf[64];
        std::snprintf(buf, sizeof(buf), "Cursor Sensitivity: %d%%", v);
        set_status_banner(buf, 120);
    }
}

void vita_settings_load() {
    FILE* f = std::fopen(kSettingsPath, "r");
    if (f) {
        char line[128];
        while (std::fgets(line, sizeof(line), f)) {
            int v = 0;
            if (std::sscanf(line, "cursor_sensitivity=%d", &v) == 1) {
                g_cursor_sens_pct.store(clamp_sens(v), std::memory_order_relaxed);
            }
        }
        std::fclose(f);
        fprintf(stderr, "[settings] loaded cursor_sensitivity=%d%%\n",
                g_cursor_sens_pct.load(std::memory_order_relaxed));
    }
    set_status_banner("Settings (Cursor Sensitivity & HUD): Press L + R + SELECT", 300);
}

int vita_get_cursor_sensitivity_pct() {
    return g_cursor_sens_pct.load(std::memory_order_relaxed);
}

void vita_devmenu_set_stats(float fps, float fe_ms, float draw_ms, int ur, float akhz) {
    g_hud_fps.store(fps, std::memory_order_relaxed);
    g_hud_fe.store(fe_ms, std::memory_order_relaxed);
    g_hud_draw.store(draw_ms, std::memory_order_relaxed);
    g_hud_ur.store(ur, std::memory_order_relaxed);
    g_hud_akhz.store(akhz, std::memory_order_relaxed);
}

void vita_devmenu_draw() {
    const bool show_menu = g_menu_open.load(std::memory_order_relaxed);
    const bool show_hud  = g_hud_open.load(std::memory_order_relaxed);
    std::string banner;
    {
        std::lock_guard<std::mutex> lk(g_act_mu);
        if (g_status_until_us > 0u && !g_status_msg.empty()) {
            banner = g_status_msg;
            g_status_until_us--;
        }
    }
    if (!show_menu && !show_hud && banner.empty()) return;

    if (!g_2d_inited) {
        if (vgxm_2d_init() == VGXM_OK) g_2d_inited = true;
        else return;
    }

    if (show_hud) {
        vgxm_debug_draw_hud(VGXM_DEBUG_TOP_LEFT);
    }

    vgxm_2d_begin();
    if (!banner.empty()) {
        const float bw = std::max(520.0f, (float)banner.size() * 12.0f + 24.0f);
        const float bx = (960.0f - bw) * 0.5f;
        vgxm_2d_rect(bx, 10.0f, bw, 24.0f, vgxm_rgba8(16, 28, 56, 225));
        vgxm_2d_rect_outline(bx, 10.0f, bw, 24.0f, 1.0f, vgxm_rgba8(255, 220, 90, 255));
        vgxm_2d_text(bx + 12.0f, 16.0f, 1.5f, vgxm_rgba8(255, 235, 130, 255), banner.c_str());
    }
#ifdef POKECHAN_DEV_TOOLS
    if (show_hud) {
        vgxm_2d_rect(8.0f, 514.0f, 560.0f, 22.0f, vgxm_rgba8(10, 14, 24, 195));
        vgxm_2d_printf(14.0f, 519.0f, 1.5f, vgxm_rgba8(120, 255, 160, 255),
                       "FPS %.1f / C1 %.1fms / GPU %.1fms / UR %d / %.1fkHz",
                       g_hud_fps.load(std::memory_order_relaxed),
                       g_hud_fe.load(std::memory_order_relaxed),
                       g_hud_draw.load(std::memory_order_relaxed),
                       g_hud_ur.load(std::memory_order_relaxed),
                       g_hud_akhz.load(std::memory_order_relaxed));
    }
#endif

    if (show_menu) {
        constexpr int kMaxVisible = 16;
        const int vis_rows = (kNumEntries < kMaxVisible) ? kNumEntries : kMaxVisible;
        const float pw = 540.0f;
        const float ph = 88.0f + (float)vis_rows * 23.0f;
        const float px = (960.0f - pw) * 0.5f;
        const float py = (544.0f - ph) * 0.5f;
        vgxm_2d_rect(px, py, pw, ph, vgxm_rgba8(10, 14, 28, 228));
        vgxm_2d_rect_outline(px, py, pw, ph, 2.0f, vgxm_rgba8(90, 180, 255, 255));

        vgxm_2d_rect(px + 2.0f, py + 2.0f, pw - 4.0f, 34.0f, vgxm_rgba8(24, 48, 96, 245));
#ifdef POKECHAN_DEV_TOOLS
        vgxm_2d_text(px + 14.0f, py + 11.0f, 2.0f, vgxm_rgba8(255, 230, 90, 255),
                     "POKEMON CHANNEL VITA - DEV MENU");
#else
        vgxm_2d_text(px + 14.0f, py + 11.0f, 2.0f, vgxm_rgba8(255, 230, 90, 255),
                     "POKEMON CHANNEL VITA - SETTINGS");
#endif

        const int sel = g_sel_idx.load(std::memory_order_relaxed);
        const int top = g_scroll_top.load(std::memory_order_relaxed);
        for (int i = 0; i < vis_rows && (top + i) < kNumEntries; i++) {
            const int idx = top + i;
            const float ry = py + 44.0f + i * 23.0f;
            if (idx == sel) {
                vgxm_2d_rect(px + 8.0f, ry - 2.0f, pw - 16.0f, 21.0f, vgxm_rgba8(48, 110, 210, 230));
            }
            const uint32_t col = (idx == sel)
                ? vgxm_rgba8(255, 255, 255, 255)
                : vgxm_rgba8(205, 218, 238, 255);
            if (kEntries[idx].kind == ActionKind::CursorSensitivity) {
                vgxm_2d_printf(px + 18.0f, ry + 2.0f, 1.5f, col,
                               "%c %s: < %d%% >", (idx == sel) ? '>' : ' ',
                               kEntries[idx].label,
                               g_cursor_sens_pct.load(std::memory_order_relaxed));
            } else if (kEntries[idx].kind == ActionKind::ToggleHud) {
                vgxm_2d_printf(px + 18.0f, ry + 2.0f, 1.5f, col,
                               "%c %s: < %s >", (idx == sel) ? '>' : ' ',
                               kEntries[idx].label,
                               show_hud ? "ON" : "OFF");
            } else {
                vgxm_2d_printf(px + 18.0f, ry + 2.0f, 1.5f, col,
                               "%c %s", (idx == sel) ? '>' : ' ', kEntries[idx].label);
            }
        }

        vgxm_2d_text(px + 14.0f, py + ph - 26.0f, 1.5f, vgxm_rgba8(160, 195, 230, 255),
                     "Left/Right: Adjust   X: Select   O: Close");
    }
    vgxm_2d_end();
}

extern "C" void vita_devmenu_poll_guest(CPU* c) {
    const int k = g_pending_kind.load(std::memory_order_acquire);
    if (__builtin_expect(k == 0, 1)) return;

    ActionKind kind = ActionKind::None;
    std::string arg;
    {
        std::lock_guard<std::mutex> lk(g_act_mu);
        kind = (ActionKind)g_pending_kind.exchange(0, std::memory_order_acq_rel);
        arg = g_pending_arg;
    }
    if (kind == ActionKind::None) return;

    // Preserve volatile guest PPC registers across our synthetic call
    uint32_t saved_r[13];
    for (int i = 0; i < 13; i++) saved_r[i] = c->r[i];
    uint32_t saved_lr = c->lr;
    uint32_t saved_ctr = c->ctr;
    uint8_t saved_cr[8];
    memcpy(saved_cr, c->cr, sizeof(saved_cr));

    if (kind == ActionKind::UnlockNiceCards) {
        guest_unlock_all_nice_cards(c);
    } else if (kind == ActionKind::UnlockPokemonMini) {
        guest_unlock_all_pokemon_mini(c);
    } else if (kind == ActionKind::UnlockSmeargleArt) {
        guest_unlock_smeargle_art(c);
    } else if (kind == ActionKind::UnlockAll) {
        guest_unlock_all_nice_cards(c);
        guest_unlock_all_pokemon_mini(c);
    } else if (kind == ActionKind::TriggerNurie) {
        ram_w32(c->r[13] + (uint32_t)-23636, 1u);
        fprintf(stderr, "[devmenu] Set DoNurieFlag = 1\n");
        set_status_banner("Starting Smeargle Paint...", 120);
    } else if (kind == ActionKind::StartStage) {
        guest_start_stage(c, arg.c_str());
    } else if (kind == ActionKind::StartTvOrStage) {
        if (!guest_start_tv_program(c, arg.c_str())) {
            // If we aren't in a room with a TV, fall back to booting stage_myroom or full stage
            guest_start_stage(c, arg.c_str());
        }
    }

    for (int i = 0; i < 13; i++) c->r[i] = saved_r[i];
    c->lr = saved_lr;
    c->ctr = saved_ctr;
    memcpy(c->cr, saved_cr, sizeof(saved_cr));
}

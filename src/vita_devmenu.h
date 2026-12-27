#pragma once
#include <cstdint>

struct CPU;

// Called from vita_poll_pad_now() with raw Vita SceCtrlData buttons.
// Returns true if the Dev Menu is open (caller should zero game buttons/sticks).
bool vita_devmenu_handle_pad(uint32_t raw_buttons, uint64_t now_us);

// Remote trigger command parser (called from vita_main.cpp when ux0:data/pokechan/dev.req changes).
void vita_devmenu_exec_command(const char* cmd);

// Render the Dev Menu / Perf HUD inside the active VitaGXM 960x544 swapchain pass.
void vita_devmenu_draw();

// Update live telemetry snapshot for the Perf HUD.
void vita_devmenu_set_stats(float fps, float fe_ms, float draw_ms, int ur, float akhz);

// Guest-thread safe executor (called at entry of hle_fn_800808D0 on Core 0).
extern "C" void vita_devmenu_poll_guest(CPU* c);

// Trigger an on-demand 60-frame [jobj-subprof] dump in hle_gx.cpp.
extern "C" void vita_jobj_prof_trigger(uint32_t frames);

// Load persisted user settings (cursor sensitivity, etc.) from ux0:data/pokechan/settings.cfg.
void vita_settings_load();

// Active analog stick / cursor sensitivity percentage (40..150, default 80).
int vita_get_cursor_sensitivity_pct();

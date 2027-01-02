<p align="center">
  <img src="docs/logo.png" width="280" alt="Pokémon Channel Vita">
</p>

# Pokemon Channel Vita

Unofficial native PlayStation Vita static recompilation port of **Pokémon Channel** (GameCube, USA `GPAE01`, Title ID `PKCH00001`).

Built on **[gcn-recomp](https://github.com/Ethannicholas/gcn-recomp)** (by Ethan Nicholas), **[VitaGXM](https://github.com/hypnomalice/VitaGXM)** (`v1.5.1` `sceGxm` renderer), and **[VitaInput](https://github.com/hypnomalice/VitaInput)** (short-throw Vita analog/touch input), with custom C++ ARM NEON high-level emulations for Dolphin `GX`, HAL `sysdolphin` (`HSD`), `HVQM4` video playback, the game's script VM, and the embedded Pokémon Mini (`S1C88`) emulator.

> [!IMPORTANT]
> **No game files or copyrighted assets are included in this repository.**
> You must supply your own legally dumped **Pokémon Channel (USA `GPAE01`)** GameCube disc image to compile and run this project.

---

## Current Features & Status

- **Native 16:9 Hor+ Widescreen (`960×544`):**
  - Expanded 3D widescreen viewport with full-width edge-to-edge cutscene letterbox bars, crisp 4:3 UI/menus/in-game TV handling (no parked transition Pokéballs leaking into widescreen margins), and unclipped cursor & action badges (`Say Hi`, `Go`, etc.) across the full `[0..960]` display.
  - Native widescreen backdrops for Pokémon Mini mode.
- **Native PlayStation Vita Button Glyphs & Controls:**
  - Procedural anti-aliased PS Vita button replacements (`×`, `○`, `□`, `△`, `L`, `R`, `SELECT`, `START`, analog stick, and Pokémon Mini control guide) across HUD textures and inline dialog fonts (`src/vita_glyphs.cpp`).
  - Direct front-touchscreen pointer & tap support (touch/drag to aim, quick tap = `A`, two-finger tap = `B`).
  - Tuned radial deadzone + smooth response curve on both analog sticks, plus an in-game **Settings Menu (`L + R + SELECT`)** with persistent **Cursor Sensitivity (`40%–150%`)** and an optional **Performance HUD**.
  - Dedicated ergonomic PS Vita control layout for live **Pokémon Mini** cartridge play (`R / SELECT = C`, `L / Right Stick = Shake`, `□ = Zoom`, `△ = Exit`).
- **Full-Speed *Pichu Bros.* Anime Playback (`HVQM4` `.h4m`):**
  - Custom C++ `HVQM4` decoder (`src/hle_hvqm4.cpp`) offloaded to a background worker thread with native VitaGXM planar YUV420 (`VGXM_TEX_YUV420P3_BT601`) presentation — **locked 30.0 FPS fullscreen (`1.000×` real-time, `0` frame drops)** and **locked 60.0 FPS bedroom with synced 30 FPS TV when zoomed out**.
- **Memory Card Saves, Vita Real-Time Clock & Persistent SRAM:**
  - Persistent GameCube Memory Card A (`ux0:data/pokechan/memcard_a.raw`).
  - Reads the Vita's local clock (`sceRtcGetCurrentClockLocalTime`) on boot, initializes GameCube `__OSStartTime` (`0x800030D8`), and persists EXI RTC/SRAM edits to `ux0:data/pokechan/sram.bin`.
- **Clean Audio & Async DVD I/O:**
  - High-priority Vita audio thread (`src/audio_vita.cpp`) with inaudible pitch-trim bounds (`±0.5%` max — no audio stretching/warble) and asynchronous DVD reads (`gcn-recomp/runtime/hw/di.cpp`) to prevent I/O hitches.
- **3-Core PS Vita Architecture + Partitioned `StaticTree` Caching + Freestanding GCC PGO:**
  - Core 0: Recompiled PowerPC + C++ `GX`/`HSD` partitioned scene-graph GP-stream caching (`src/hle_gx.cpp`), script VM HLE (`src/hle_script.cpp`), and Pokémon Mini `S1C88` HLE (`src/hle_pmini.cpp`).
  - Core 1: GX FIFO frontend decode & static display-list VBO cache (`gcn-recomp/runtime/gx/`).
  - Core 2: `VitaGXM` (`sceGxm`) GPU-side XF vertex shaders & FP16 TEV fragment shaders (`src/render_vitagxm.cpp`).
  - Dual-stage freestanding GCC 15.2 Vita PGO (`cmake/VitaPGO.cmake`, `src/vita_pgo.c`, `tools/finish_vita_pgo.py`) adapted from [Super-Vita-Ball-2](https://github.com/hypnomalice/Super-Vita-Ball-2).

### Measured Hardware Performance (PS Vita `PCH-2003`, Stock `444 MHz`, PGO Build)

| Scene / Mode | Measured FPS | Notes |
| --- | ---: | --- |
| **Bedroom (`stage_myroom`)** | **59.9 – 60.0 FPS** | Locked 60 FPS, `0` audio underruns |
| **House Porch (`stage_niwa`)** | **58.9 – 60.1 FPS** | Locked 60 FPS, `0` audio underruns |
| **Windmill Meadow (`stage_moegi`)** | **58.0 – 61.6 FPS** | Locked 60 FPS, verified clean 5s WAV PCM |
| **Viridian Forest (`stage_tokiwa`)** | **59.9 – 60.0 FPS** | Locked 60 FPS, `0` audio underruns |
| **Mt. Snowfall (`stage_yukimi`)** | **59.7 – 60.2 FPS** | Locked 60 FPS, `0` audio underruns |
| **Camp Starlight (`stage_camp`)** | **59.8 – 60.0 FPS** | Locked 60 FPS, `0` audio underruns |
| **Secret Ruins (`stage_iseki`)** | **59.8 – 60.0 FPS** | Locked 60 FPS, `0` audio underruns |
| **Nice Cards Album (`nicecard`)** | **59.6 – 60.2 FPS** | Locked 60 FPS, `0` audio underruns |
| **Pokémon Mini (`pokemonmini`)** | **59.7 – 60.2 FPS** | Locked 60 FPS, `S1C88` C++ HLE |
| **Cobalt Coast (`stage_suou`)** | **59.5 – 60.6 FPS** | Locked 60 FPS via direct NEON ocean-wave ring (`0x42`), `0` audio underruns |
| **Pichu Bros. (`HVQM4` FMV)** | **30.0 FPS / 60.0 FPS** | Locked 30 FPS fullscreen (`0` drops), locked 60 FPS room zoomed out |

---

## Controls

### Standard Gameplay

| PS Vita Input | Action |
| --- | --- |
| **`L + R + SELECT`** | Open / Close **Vita Settings Menu** (Cursor Sensitivity `40%–150%`, Performance HUD) |
| **Front Touchscreen (Touch / Drag)** | Direct cursor positioning |
| **Front Touchscreen (Quick Tap)** | `A` (Select / Interact / Click) |
| **Front Touchscreen (Two-Finger Tap)** | `B` (Cancel / Back) |
| **Left Stick** | Main Analog Stick (Cursor / Movement, scaled by Sensitivity) |
| **Right Stick** | C-Stick (Camera / Look, scaled by Sensitivity) |
| **D-Pad** | D-Pad |
| **Cross (`×`)** | `A` (Select / Interact) |
| **Circle (`○`)** | `B` (Cancel / Back) |
| **Square (`□`)** | `X` |
| **Triangle (`△`)** | `Y` |
| **L / R** | `L` / `R` Triggers |
| **SELECT** | `Z` (Call Pikachu / Info) |
| **START** | `START` (Pause / Menu) |

### Pokémon Mini Mode (Active Automatically While Playing a Cartridge)

| PS Vita Input | Pokémon Mini Action |
| --- | --- |
| **D-Pad / Left Stick** | Mini D-Pad |
| **Cross (`×`)** | Mini `A` Button |
| **Circle (`○`)** | Mini `B` Button |
| **R Trigger / SELECT** | Mini `C` Button |
| **L Trigger / Right Stick** | Shock Sensor (Shake) |
| **Square (`□`)** | Zoom In / Out |
| **Triangle (`△`)** | Exit Pokémon Mini |
| **START** | Mini Power / Pause |

---

## Screenshots

<p align="center">
  <img src="docs/screenshots/bedroom-tv.png" width="420" alt="Bedroom with live TV in 16:9">
  <img src="docs/screenshots/cobalt-coast.png" width="420" alt="Cobalt Coast at 60 FPS">
  <img src="docs/screenshots/mt-snowfall.png" width="420" alt="Mt. Snowfall in 16:9">
  <img src="docs/screenshots/pokemon-mini.png" width="420" alt="Playable Pokemon Mini on PS Vita">
</p>

---

## Installation (v1.0.2)

1. On a [homebrew-enabled PS Vita](https://vita.hacks.guide/), install `Pokemon.Channel.vpk` from the [v1.0.2 Release](https://github.com/hypnomalice/Pokemon-Channel-Vita/releases/tag/v1.0.2) with VitaShell.
2. Ensure `ur0:data/libshacccg.suprx` is installed (run [ShaRKBR33D](https://github.com/Rinnegatamante/ShaRKBR33D) once if missing).
3. Dump your own **Pokémon Channel (USA `GPAE01`)** GameCube disc (for example with [CleanRip](https://wii.hacks.guide/dump-games)) and copy it to `ux0:data/pokechan/GPAE01.iso` (also accepts `GPAE01.ciso`, `game.iso`, or `game.ciso`).
4. Launch **Pokémon Channel** from LiveArea. The VPK bundles 204 pre-compiled GXP shaders (`app0:vgxm_cache/`) pre-warmed at boot.

---

## Verified Disc Image & Runtime Setup

| Field | Value |
| --- | --- |
| **Game** | Pokémon Channel (GameCube) |
| **Region** | USA / NTSC-U |
| **Disc ID** | `GPAE01` |
| **Format** | Full uncompressed `.iso` (or `.ciso` created via `tools/make_ciso.py`) |
| **Extracted `main.dol` SHA-1** | `3523501ee45ea3d84e12096616cb05c1b9733c21` |
| **PS Vita Runtime Path** | `ux0:data/pokechan/GPAE01.iso` (also accepts `GPAE01.ciso`, `game.iso`, or `game.ciso`) |

Runtime requirements on the PS Vita:
- `ur0:data/libshacccg.suprx` installed (needed for runtime TEV/XF shader compilation via `vitaShaRK`; use [ShaRKBR33D](https://github.com/Rinnegatamante/ShaRKBR33D) once if missing).
- Your legally dumped `GPAE01` disc image placed at `ux0:data/pokechan/GPAE01.iso` (or `.ciso` / `game.iso` / `game.ciso`).
- Memory Card A saves (`memcard_a.raw`), SRAM (`sram.bin`), user settings (`settings.cfg`), shader cache (`vgxm_cache/`), and boot/error log (`vita.log`) are stored in `ux0:data/pokechan/`.

---

## Building from Source

### Prerequisites

1. **[VitaSDK](https://vitasdk.org/)** (tested with GCC 15.2 `arm-vita-eabi-gcc`) with `VITASDK` exported.
2. **CMake 3.20+**, **Ninja**, and **Python 3**.
3. **[VitaGXM](https://github.com/hypnomalice/VitaGXM)** (`v1.5.1+`) and **[VitaInput](https://github.com/hypnomalice/VitaInput)** cloned next to this repository (defaults: `../VitaGXM` and `../VitaInput`, or override with `-DVITAGXM_SOURCE_DIR=...` / `-DVITAINPUT_SOURCE_DIR=...`).
4. **PS Vita shader & math libraries** installed in `VITA_RENDERER_SDK` (defaults to `$VITASDK/arm-vita-eabi`, or override with `-DVITA_RENDERER_SDK=/path/to/prefix`):
   - `libvitashark.a` ([vitaShaRK](https://github.com/Rinnegatamante/vitaShaRK))
   - `libSceShaccCgExt.a` ([SceShaccCgExt](https://github.com/bythos14/SceShaccCgExt))
   - `libmathneon.a` ([math-neon](https://github.com/Rinnegatamante/math-neon))
   - *(Optional, only if building with `-DPOKECHAN_USE_VITAGXM=OFF`)*: `libvitaGL.a` ([vitaGL](https://github.com/Rinnegatamante/vitaGL))
5. Your own **Pokémon Channel (USA `GPAE01`)** `.iso` (placed in `rom/` or passed via `-DGAME_ISO=/path/to/GPAE01.iso`).

### Configure & Build (`pokechan.vpk`)

```bash
export VITASDK=/path/to/vitasdk
export PATH="$VITASDK/bin:$PATH"

cmake -S . -B build-vita -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="$VITASDK/share/vita.toolchain.cmake" \
  -DCMAKE_BUILD_TYPE=Release \
  -DPOKECHAN_USE_VITAGXM=ON \
  -DPOKECHAN_DEV_TOOLS=OFF \
  -DPOKECHAN_PGO=OFF \
  -DGCN_BENCH_ONLY=ON \
  -DGAME_ISO="/path/to/Pokemon Channel (USA).iso" \
  -DVITAGXM_SOURCE_DIR="/path/to/VitaGXM" \
  -DVITAINPUT_SOURCE_DIR="/path/to/VitaInput" \
  -DVITA_RENDERER_SDK="/path/to/renderer-sdk"

cmake --build build-vita --target pokechan.vpk --parallel 8
```

Pass `-DPOKECHAN_DEV_TOOLS=ON` to enable the developer menu (stage warps, unlock helpers, live profiler, per-second telemetry logs, and remote `*.req` triggers).

### Optional: Dual-Stage Vita PGO Build

1. Configure with `-DPOKECHAN_PGO=GENERATE` (and `-DPOKECHAN_DEV_TOOLS=ON`) and build `pokechan.vpk`.
2. Play through representative scenes (Bedroom, outdoor 3D stages, Nice Cards, Pokémon Mini, and Pichu Bros.) on the Vita so `ux0:data/pokechan/pgo/*.gcov` streams are written (you can also trigger manual checkpoints by updating `ux0:data/pokechan/pgo.req`).
3. Download the `.gcov` files and merge them into `build-vita/pgo-data/` using `tools/finish_vita_pgo.py`.
4. Reconfigure with `-DPOKECHAN_PGO=USE -DPOKECHAN_DEV_TOOLS=OFF` and rebuild `pokechan.vpk`.

---

## Known Limitations

- **Game Boy Advance Link Cable / Jirachi transfer:** Not implemented.
- **Cobalt Coast fishing minigame at stock 444 MHz:** Heavy multi-layer ocean/fishing views (~50k vertices/frame) can briefly dip to ~56–59 FPS at stock `444 MHz`; standard Cobalt Coast exploration and all other stages hold 60 FPS.
- **Shader pre-warming:** Release VPKs bundle pre-compiled TEV shaders (`app0:vgxm_cache/`) pre-warmed at boot; any uncommon shaders encountered later compile via `libshacccg.suprx` and cache to `ux0:data/pokechan/vgxm_cache/`.

---

## Credits & Licensing

All original **Pokemon Channel Vita** source code in this repository is licensed under the **[MIT License](LICENSE)** — open and free to use, modify, fork, and share under MIT terms. *(LiveArea packaging artwork in `packaging/sce_sys/` is excluded from the MIT license; see [THIRD_PARTY.md](THIRD_PARTY.md).)*

This port stands on the shoulders of many open-source projects and community efforts. See **[THIRD_PARTY.md](THIRD_PARTY.md)** and **[LICENSES/](LICENSES/)** for complete attributions, upstream links, and full verbatim dependency licenses:

- **[gcn-recomp](https://github.com/Ethannicholas/gcn-recomp)** by **Ethan Nicholas** (`MIT`) — GameCube static recompiler & hardware runtime (vendored with PS Vita adaptations).
- **[VitaGXM](https://github.com/hypnomalice/VitaGXM)** by **hypnomalice & contributors** (`MIT`) — Clean-room PS Vita `sceGxm` graphics library.
- **[VitaInput](https://github.com/hypnomalice/VitaInput)** by **hypnomalice & contributors** (`MIT`) — Clean-room PS Vita ergonomic analog stick & touchscreen input library.
- **[Super-Vita-Ball-2](https://github.com/hypnomalice/Super-Vita-Ball-2)** (`MIT`) — Freestanding GCC 15.2 PS Vita PGO pipeline (`cmake/VitaPGO.cmake`, `src/vita_pgo.c`, `tools/finish_vita_pgo.py`).
- **[VitaSDK](https://vitasdk.org/)** — PS Vita open-source toolchain, headers, and stubs.
- **[vitaShaRK](https://github.com/Rinnegatamante/vitaShaRK)** (`LGPL-3.0`) & **[math-neon](https://github.com/Rinnegatamante/math-neon)** (`MIT`) by **Rinnegatamante** (original `math-neon` by **Lachlan Tychsen-Smith**), **[SceShaccCgExt](https://github.com/bythos14/SceShaccCgExt)** (`GPL-3.0`) by **bythos14**, and optional fallback **[vitaGL](https://github.com/Rinnegatamante/vitaGL)** (`LGPL-3.0` / `GPL-3.0`).
- **[Pokemon-Channel-Decomp](https://github.com/imyourhuckleberryponcho/Pokemon-Channel-Decomp)** (`imyourhuckleberryponcho` & contributors), **[PokemonChannelGCNRecomp](https://github.com/mstan/PokemonChannelGCNRecomp)** (`mstan`), **[doldecomp/melee](https://github.com/doldecomp/melee)**, **[doldecomp/kar](https://github.com/doldecomp/kar)**, **[decomp-toolkit](https://github.com/encounter/decomp-toolkit)**, and **[Dolphin Emulator](https://github.com/dolphin-emu/dolphin)** — symbol naming, `sysdolphin` / HVQM4 / hardware documentation, and reverse-engineering references.

*Note on compiled VPK binaries:* While all original port source code in this repository is purely **MIT**, a compiled Vita VPK built with runtime Cg compilation enabled statically links `SceShaccCgExt` (`GPL-3.0`) and `vitaShaRK` (`LGPL-3.0`), making the combined distributed VPK binary subject to **[GPL-3.0](LICENSES/GPL-3.0.txt)** terms.

# Pokemon Channel Vita

Unofficial native PlayStation Vita static recompilation port of **Pokémon Channel** (GameCube, USA `GPAE01`, Title ID `PKCH00001`).

Built on **[gcn-recomp](https://github.com/Ethannicholas/gcn-recomp)** (by Ethan Nicholas) and **[VitaGXM](https://github.com/hypnomalice/VitaGXM)** (`sceGxm` renderer), with custom C++ ARM NEON high-level emulations for Dolphin `GX`, HAL `sysdolphin` (`HSD`), `HVQM4` video playback, and the game's script VM.

> [!IMPORTANT]
> **No game files or copyrighted assets are included in this repository.**
> You must supply your own legally dumped **Pokémon Channel (USA `GPAE01`)** GameCube disc image to compile and run this project.

---

## Current Features & Status

- **Native 16:9 Widescreen (`960×544`)** with full-width edge-to-edge cutscene letterbox bars and clean 4:3 UI handling (no parked transition Pokéballs leaking into widescreen margins).
- **Direct Front-Touch Controls + Tuned Vita Sticks:**
  - Touch and drag anywhere on the screen to position the in-game cursor directly under your finger (works across rooms, TV channels, menus, and Name Entry).
  - Quick tap to click (`A`); two-finger tap to cancel/back (`B`).
  - Smooth radial deadzone + response curve on both Vita analog sticks.
- **Full-Speed *Pichu Bros.* Anime Playback (`HVQM4` `.h4m`):**
  - Custom C++ `HVQM4` decoder (`src/hle_hvqm4.cpp`) offloaded to a background worker thread with native VitaGXM planar YUV420 (`VGXM_TEX_YUV420P3_BT601`) presentation — **locked 30.0 FPS (`1.000×` real-time, `0` frame drops)** with clean synced audio.
- **Vita Real-Time Clock & Persistent SRAM:** Reads the Vita's local clock (`sceRtcGetCurrentClockLocalTime`) on boot, initializes GameCube `__OSStartTime` (`0x800030D8`), and persists EXI RTC/SRAM edits to `ux0:data/pokechan/sram.bin`.
- **Clean Low-Latency Audio & Async DVD I/O:** High-priority Vita audio thread (`src/audio_vita.cpp`), smooth dynamic rate/ring management, and asynchronous DVD reads (`gcn-recomp/runtime/hw/di.cpp`) to avoid I/O hitches.
- **3-Core PS Vita Architecture + Freestanding GCC PGO:**
  - Core 0: Recompiled PowerPC + C++ `GX`/`HSD`/script HLE (`src/hle_gx.cpp`, `src/hle_script.cpp`)
  - Core 1: GX FIFO frontend decode & static display-list VBO cache (`gcn-recomp/runtime/gx/`)
  - Core 2: `VitaGXM` (`sceGxm`) GPU-side XF vertex shaders & TEV fragment shaders (`src/render_vitagxm.cpp`)
  - Dual-stage freestanding GCC 15.2 Vita PGO (`cmake/VitaPGO.cmake`, `src/vita_pgo.c`, `tools/finish_vita_pgo.py`) adapted from [Super-Vita-Ball-2](https://github.com/hypnomalice/Super-Vita-Ball-2).

### Measured Hardware Performance (PS Vita `PCH-2003`, Stock `444 MHz`, PGO Build)

| Scene / Mode | Measured FPS | Notes |
| --- | ---: | --- |
| **Windmill Valley** | **58.8 – 61.0 FPS** | Locked 60 FPS |
| **Name Entry** | **59.3 – 62.0 FPS** | Locked 60 FPS, direct touch typing verified |
| **Magnemite Cutscene** | **58.5 – 63.9 FPS** | Locked 60 FPS, full-width 16:9 letterbox bars |
| **House Porch (Light Angle)** | **59.2 – 61.4 FPS** | Locked 60 FPS |
| **Oak TV / Indoor 3D** | **60.0 FPS** | Locked 60 FPS |
| **Name Confirm** | **57.3 – 58.2 FPS** | Near-60 FPS |
| **House Porch (Heavy Angle)** | **53.1 – 55.2 FPS** | Heavy 3D draw/traversal angle |
| **Pikachu Close-Up** | **49.0 – 55.5 FPS** | Heavy skinned bone/envelope traversal |
| **Pichu Bros. (`HVQM4` FMV)** | **30.0 FPS locked** | `1.000×` real-time, `0` drops, `0` audio underruns |

---

## Controls

| PS Vita Input | GameCube Action |
| --- | --- |
| **Front Touchscreen (Touch / Drag)** | Direct cursor positioning |
| **Front Touchscreen (Quick Tap)** | `A` (Select / Interact / Click) |
| **Front Touchscreen (Two-Finger Tap)** | `B` (Cancel / Back) |
| **Left Stick** | Main Analog Stick (Cursor / Movement, with deadzone) |
| **Right Stick** | C-Stick (Camera / Look, with deadzone) |
| **D-Pad** | D-Pad |
| **Cross (`×`)** | `A` (Select / Interact) |
| **Circle (`○`)** | `B` (Cancel / Back) |
| **Square (`□`)** | `X` |
| **Triangle (`△`)** | `Y` |
| **L / R** | `L` / `R` Triggers |
| **SELECT** | `Z` |
| **START** | `START` (Pause / Menu) |

---

## Verified Disc Image

| Field | Value |
| --- | --- |
| **Game** | Pokémon Channel (GameCube) |
| **Region** | USA / NTSC-U |
| **Disc ID** | `GPAE01` |
| **Format** | Full uncompressed `.iso` (or `.ciso` created via `tools/make_ciso.py`) |
| **Extracted `main.dol` SHA-1** | `3523501ee45ea3d84e12096616cb05c1b9733c21` |
| **PS Vita Runtime Path** | `ux0:data/pokechan/game.iso` (or `game.ciso`) |

Runtime requirements on the PS Vita:
- `ur0:data/libshacccg.suprx` installed (needed for runtime TEV/XF shader compilation via `vitaShaRK`; use [ShaRKBR33D](https://github.com/Rinnegatamante/ShaRKBR33D) once if missing).
- Your legally dumped `GPAE01` disc image placed at `ux0:data/pokechan/game.iso` (or `.ciso`).
- Saves, SRAM, shader cache, and logs are stored in `ux0:data/pokechan/`.

---

## Building from Source

### Prerequisites

1. **[VitaSDK](https://vitasdk.org/)** (tested with GCC 15.2 `arm-vita-eabi-gcc`) with `VITASDK` exported.
2. **CMake 3.20+**, **Ninja**, and **Python 3**.
3. **[VitaGXM](https://github.com/hypnomalice/VitaGXM)** cloned next to this repository (default: `../VitaGXM`, or override with `-DVITAGXM_SOURCE_DIR=/path/to/VitaGXM`).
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
  -DPOKECHAN_PGO=OFF \
  -DGCN_BENCH_ONLY=ON \
  -DGAME_ISO="/path/to/Pokemon Channel (USA).iso" \
  -DVITAGXM_SOURCE_DIR="/path/to/VitaGXM" \
  -DVITA_RENDERER_SDK="/path/to/renderer-sdk"

cmake --build build-vita --target pokechan.vpk --parallel 8
```

### Optional: Dual-Stage Vita PGO Build

1. Configure with `-DPOKECHAN_PGO=GENERATE` and build `pokechan.vpk`.
2. Play through representative scenes (menus, outdoor 3D, indoor room, Pichu Bros.) on the Vita so `ux0:data/pokechan/pgo/*.gcov` streams are written (you can also trigger manual checkpoints by updating `ux0:data/pokechan/pgo.req`).
3. Download the `.gcov` files and merge them into `build-vita/pgo-data/` using `tools/finish_vita_pgo.py`.
4. Reconfigure with `-DPOKECHAN_PGO=USE` and rebuild `pokechan.vpk`.

---

## Known Limitations

- **Game Boy Advance Link Cable / Jirachi transfer:** Not implemented.
- **Two heaviest 3D angles at stock 444 MHz:** *Pikachu Close-Up* (`49–55.5 FPS`) and *Heavy House Porch* (`53–55 FPS`) dip slightly below 60 FPS at stock 444 MHz; overclocking to 500 MHz (e.g., via PSVshell) provides extra Core 0 headroom.
- **First-run shader compilation:** Shaders compile via `libshacccg.suprx` on first encounter and cache to `ux0:data/pokechan/vgxm_cache/` for subsequent runs.

---

## Credits & Licensing

All original **Pokemon Channel Vita** code in this repository is licensed under the **[MIT License](LICENSE)** — open and free to use, modify, fork, and share under MIT terms.

This port stands on the shoulders of many open-source projects and community efforts. See **[THIRD_PARTY.md](THIRD_PARTY.md)** and **[LICENSES/](LICENSES/)** for complete attributions, upstream links, and full verbatim dependency licenses:

- **[gcn-recomp](https://github.com/Ethannicholas/gcn-recomp)** by **Ethan Nicholas** (`MIT`) — GameCube static recompiler & hardware runtime (vendored with PS Vita adaptations).
- **[VitaGXM](https://github.com/hypnomalice/VitaGXM)** by **hypnomalice & contributors** (`MIT`) — Clean-room PS Vita `sceGxm` graphics library.
- **[Super-Vita-Ball-2](https://github.com/hypnomalice/Super-Vita-Ball-2)** (`MIT`) — Freestanding GCC 15.2 PS Vita PGO pipeline (`cmake/VitaPGO.cmake`, `src/vita_pgo.c`, `tools/finish_vita_pgo.py`).
- **[VitaSDK](https://vitasdk.org/)** — PS Vita open-source toolchain, headers, and stubs.
- **[vitaShaRK](https://github.com/Rinnegatamante/vitaShaRK)** (`LGPL-3.0`) & **[math-neon](https://github.com/Rinnegatamante/math-neon)** (`MIT`) by **Rinnegatamante** (original `math-neon` by **Lachlan Tychsen-Smith**), **[SceShaccCgExt](https://github.com/bythos14/SceShaccCgExt)** (`GPL-3.0`) by **bythos14**, and optional fallback **[vitaGL](https://github.com/Rinnegatamante/vitaGL)** (`LGPL-3.0` / `GPL-3.0`).
- **[Pokemon-Channel-Decomp](https://github.com/imyourhuckleberryponcho/Pokemon-Channel-Decomp)** (`imyourhuckleberryponcho` & contributors), **[PokemonChannelGCNRecomp](https://github.com/mstan/PokemonChannelGCNRecomp)** (`mstan`), **[doldecomp/melee](https://github.com/doldecomp/melee)**, **[doldecomp/kar](https://github.com/doldecomp/kar)**, **[decomp-toolkit](https://github.com/encounter/decomp-toolkit)**, and **[Dolphin Emulator](https://github.com/dolphin-emu/dolphin)** — symbol naming, `sysdolphin` / HVQM4 / hardware documentation, and reverse-engineering references.

*Note on compiled VPK binaries:* While all original port source code in this repository is purely **MIT**, a compiled Vita VPK built with runtime Cg compilation enabled statically links `SceShaccCgExt` (`GPL-3.0`) and `vitaShaRK` (`LGPL-3.0`), making the combined distributed VPK binary subject to **[GPL-3.0](LICENSES/GPL-3.0.txt)** terms.

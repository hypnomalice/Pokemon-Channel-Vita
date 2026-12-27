# Third-Party Credits & Licensing

All original **Pokemon Channel Vita** port code in this repository is licensed under the **[MIT License](LICENSE)** — free and open for anyone to use, modify, fork, and build upon, provided upstream license terms are respected.

Upstream dependencies and referenced projects retain their own licenses and copyrights. **This repository contains no copyrighted Nintendo, The Pokémon Company, Creatures, GAME FREAK, Ambrella, or HAL Laboratory game code, disc images, or assets.** Users must supply their own legally obtained *Pokémon Channel* (USA `GPAE01`) GameCube disc image to build and run the port.

> [!IMPORTANT]
> **Combined VPK Binary Licensing Notice:**
> All original source code in this repository (`src/`, `cmake/`, `tools/`, `recomp/`) and our vendored `gcn-recomp` modifications are **MIT-licensed**. However, when building a playable Vita VPK with runtime Cg shader compilation enabled (`VITAGXM_ENABLE_RUNTIME_CG=ON`, or using the optional `vitaGL` fallback), the linked binary statically incorporates **SceShaccCgExt** (**GPL-3.0**) and **vitaShaRK** (**LGPL-3.0**). Any distributed VPK binary built in that configuration must comply with **[GPL-3.0](LICENSES/GPL-3.0.txt)** (source availability, license texts, and attribution).

---

## 1. Vendored & Direct Code Dependencies

| Component | Author / Upstream | Role in This Project | License |
| --- | --- | --- | --- |
| **[gcn-recomp](https://github.com/Ethannicholas/gcn-recomp)** (base commit `8f55f2f`) | Ethan Nicholas | Core GameCube PowerPC-to-C static recompiler (`recomp/`) and GameCube hardware runtime (`runtime/`), vendored in `gcn-recomp/` with PS Vita threading, audio, EXI/RTC, async DI, GPU-XF, and display-list VBO cache adaptations | [MIT](LICENSES/gcn-recomp-MIT.txt) (also in [gcn-recomp/LICENSE](gcn-recomp/LICENSE)) |
| **[VitaGXM](https://github.com/hypnomalice/VitaGXM)** | hypnomalice and VitaGXM contributors | Clean-room C11 `sceGxm` renderer library used by `src/render_vitagxm.cpp` (external CMake dependency) | [MIT](LICENSES/VitaGXM-MIT.txt) |
| **[VitaInput](https://github.com/hypnomalice/VitaInput)** | hypnomalice and VitaInput contributors | Clean-room C11 ergonomic PS Vita / PSTV input & short-throw stick shaping library used by `src/vita_main.cpp` (external CMake dependency) | [MIT](LICENSES/VitaInput-MIT.txt) |
| **[Super-Vita-Ball-2](https://github.com/hypnomalice/Super-Vita-Ball-2)** Vita PGO pipeline | hypnomalice and Super Vita Ball 2 contributors | Freestanding GCC 15.2 PS Vita PGO infrastructure adapted in `cmake/VitaPGO.cmake`, `cmake/VitaProfileInfo.ld`, `src/vita_pgo.c`, and `tools/finish_vita_pgo.py` | [MIT](LICENSES/Super-Vita-Ball-2-MIT.txt) |
| **[glad 2.0.8](https://glad.sh/)** | David Herberth / Khronos Registry | OpenGL / OpenGL ES loader headers bundled inside upstream `gcn-recomp/runtime/gx/glad*` | `(WTFPL OR CC0-1.0) AND Apache-2.0` ([CC0-1.0](LICENSES/CC0-1.0.txt)) |
| **[M PLUS Rounded 1c](https://github.com/coz-m/MPLUS_FONTS)** | The M+ FONTS Project Authors | Rounded anti-aliased UI font rasterized into `src/vita_ui_font.h` for the missing-ISO error screen | [SIL OFL-1.1](LICENSES/MPLUSRounded1c-OFL.txt) |

---

## 2. External Build Toolchain & Linked Vita Libraries

These external libraries and tools are **not** bundled in this repository and are linked/used at build time:

| Component | Author / Upstream | Role | License |
| --- | --- | --- | --- |
| **[VitaSDK](https://vitasdk.org/)** (`vita-headers`, `vita-toolchain`) | VitaSDK Contributors | `arm-vita-eabi-gcc` cross-compiler, CMake toolchain, `psp2/*` system headers, and PS Vita system stub libraries | Permissive (BSD / MIT / Zlib depending on component; see [github.com/vitasdk](https://github.com/vitasdk)) |
| **[vitaShaRK](https://github.com/Rinnegatamante/vitaShaRK)** | [Rinnegatamante](https://x.com/Rinnegatamante) | Runtime Cg-to-GXP shader compilation wrapper using `ur0:data/libshacccg.suprx` (linked via `VitaGXM` when `VITAGXM_ENABLE_RUNTIME_CG=ON`) | [LGPL-3.0](LICENSES/LGPL-3.0.txt) |
| **[SceShaccCgExt](https://github.com/bythos14/SceShaccCgExt)** | [bythos14](https://github.com/bythos14) | Runtime `SceShaccCg` extension patches used alongside `vitaShaRK` | [GPL-3.0](LICENSES/GPL-3.0.txt) |
| **[math-neon](https://github.com/Rinnegatamante/math-neon)** | Lachlan Tychsen-Smith (Vita port by Rinnegatamante) | ARM NEON math library linked on PS Vita | [MIT](LICENSES/math-neon.txt) |
| **[vitaGL](https://github.com/Rinnegatamante/vitaGL)** *(optional fallback)* | [Rinnegatamante](https://x.com/Rinnegatamante) | Optional legacy OpenGL renderer fallback when building with `-DPOKECHAN_USE_VITAGXM=OFF` (`src/render_vita.cpp`) | [LGPL-3.0](LICENSES/LGPL-3.0.txt) / [GPL-3.0](LICENSES/GPL-3.0.txt) |
| **[decomp-toolkit (dtk)](https://github.com/encounter/decomp-toolkit)** | Luke Street (`encounter`) & contributors | DOL splitting & symbol metadata format (`analysis/symbols.txt`) used during setup (downloaded separately via `gcn-recomp/tools/fetch_dtk.sh`) | MIT / Apache-2.0 |

---

## 3. Reverse-Engineering, Decompilation & Technical Credits

Our native C++ high-level emulations (`src/hle_gx.cpp`, `src/hle_hvqm4.cpp`, `src/hle_script.cpp`), symbol layout (`analysis/symbols.txt`), and hardware emulation fixes benefited enormously from the open GameCube decompilation and emulation community:

- **[Pokemon-Channel-Decomp](https://github.com/imyourhuckleberryponcho/Pokemon-Channel-Decomp)** (`imyourhuckleberryponcho` & contributors) — `GPAE01` function naming and symbol layout (`analysis/symbols.txt`), plus structural reference for Pokémon Channel's 2003 `sysdolphin` build, HVQM4 video player, cursor system, and script VM.
- **[PokemonChannelGCNRecomp](https://github.com/mstan/PokemonChannelGCNRecomp)** (`mstan`) — Reference for Pokémon Channel static recompilation behavior and quirks.
- **[doldecomp/melee](https://github.com/doldecomp/melee)** and **[doldecomp/kar](https://github.com/doldecomp/kar)** — Open-source HAL `sysdolphin` (`HSD_JObj`, `HSD_DObj`, `HSD_MObj`, `HSD_PObj`, `HSD_TObj`, `HSD_AObj`) documentation and struct/behavior reference used to design clean-room C++ HLE replacements.
- **[Dolphin Emulator](https://github.com/dolphin-emu/dolphin)** & **YAGCD** — Authoritative GameCube hardware documentation (GX BP/CP/XF/TEV registers, EXI/RTC/SRAM, AI/DSP/AX audio, and HVQM4).
- **[Rinnegatamante](https://x.com/Rinnegatamante)** — Foundational PS Vita homebrew graphics tooling (`vitaGL`, `vitaShaRK`, `ShaRKBR33D`) and ecosystem inspiration behind `VitaGXM`.

---

## 4. Trademark & Packaging Artwork Disclaimer

*Pokémon*, *Pokémon Channel*, *Pikachu*, *Pichu*, and *Nintendo GameCube* are registered trademarks of Nintendo, Creatures Inc., and GAME FREAK inc. *PlayStation Vita* is a registered trademark of Sony Interactive Entertainment Inc. LiveArea packaging artwork under `packaging/sce_sys/` incorporates promotional/disc artwork and platform branding belonging to their respective trademark and copyright holders and is **excluded from this repository's MIT License**. This is an unofficial, non-commercial fan preservation/porting project and is not affiliated with or endorsed by any of the above companies.

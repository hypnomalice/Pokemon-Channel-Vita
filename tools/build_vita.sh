#!/usr/bin/env bash
set -euo pipefail
export VITASDK="${VITASDK:-/usr/local/vitasdk}"
export PATH="$VITASDK/bin:$PATH"
cd "$(dirname "$0")/.."
TARGET="${1:-pokechan.vpk}"
BUILD_DIR="${2:-build-vita}"
EXTRA_CMAKE_ARGS=()
if [ -n "${VITA_RENDERER_SDK:-}" ]; then
  EXTRA_CMAKE_ARGS+=("-DVITA_RENDERER_SDK=${VITA_RENDERER_SDK}")
fi
if [ -n "${VITAGXM_SOURCE_DIR:-}" ]; then
  EXTRA_CMAKE_ARGS+=("-DVITAGXM_SOURCE_DIR=${VITAGXM_SOURCE_DIR}")
fi
cmake -S . -B "$BUILD_DIR" -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="$VITASDK/share/vita.toolchain.cmake" \
  -DCMAKE_BUILD_TYPE=Release \
  -DPOKECHAN_USE_VITAGXM="${POKECHAN_USE_VITAGXM:-ON}" \
  -DPOKECHAN_PGO="${POKECHAN_PGO:-OFF}" \
  -DGCN_BENCH_ONLY=ON \
  "${EXTRA_CMAKE_ARGS[@]}"
cmake --build "$BUILD_DIR" --target "$TARGET" --parallel 8
mkdir -p dist
if [ -f "$BUILD_DIR/eboot.bin" ]; then cp "$BUILD_DIR/eboot.bin" dist/; fi
if [ -f "$BUILD_DIR/pokechan.vpk" ]; then cp "$BUILD_DIR/pokechan.vpk" dist/; fi
if [ -f "$BUILD_DIR/pokechan_bench.vpk" ]; then cp "$BUILD_DIR/pokechan_bench.vpk" dist/; fi
ls -lh dist/*.vpk dist/eboot.bin 2>/dev/null || true

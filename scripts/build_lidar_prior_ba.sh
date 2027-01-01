#!/usr/bin/env bash
# Build the Ceres solver of scripts/lidar_prior_ba.py (native/lidar_prior_ba) with the COLMAP conda env's
# toolchain and Ceres. Output: ${XDG_CACHE_HOME:-$HOME/.cache}/atlasengine/lidar-prior-ba-build/lidar_prior_ba
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/scripts/runtime.sh"
PREFIX="${SCANNER_CERES_PREFIX:-${SCANNER_CONDA_BASE:-$HOME/miniforge3}/envs/colmap-cuda}"
BUILD="${SCANNER_LIDAR_PRIOR_BA_BUILD:-${XDG_CACHE_HOME:-$HOME/.cache}/atlasengine/lidar-prior-ba-build}"
if [[ ! -d "$PREFIX/lib/cmake/Ceres" ]]; then
  echo "Ceres not found under $PREFIX (set SCANNER_CERES_PREFIX to an env with lib/cmake/Ceres)" >&2
  exit 1
fi
CXX="$PREFIX/bin/x86_64-conda-linux-gnu-c++"; CC="$PREFIX/bin/x86_64-conda-linux-gnu-cc"
[[ -x "$CXX" && -x "$CC" ]] || { CXX="$(command -v g++)"; CC="$(command -v gcc)"; }
CMAKE="$(PATH="$PREFIX/bin:$PATH" command -v cmake || true)"
[[ -n "$CMAKE" ]] || CMAKE="${SCANNER_CONDA_BASE:-$HOME/miniforge3}/envs/scanner-ros/bin/cmake"
GENERATOR=()
PATH="$PREFIX/bin:$PATH" command -v ninja >/dev/null && GENERATOR=(-G Ninja)
PATH="$PREFIX/bin:$PATH" "$CMAKE" -S "$ROOT/native/lidar_prior_ba" -B "$BUILD" "${GENERATOR[@]}" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER="$CC" -DCMAKE_CXX_COMPILER="$CXX" -DCMAKE_PREFIX_PATH="$PREFIX" \
  -DCMAKE_EXE_LINKER_FLAGS="-Wl,-rpath-link,$PREFIX/lib -Wl,-rpath,$PREFIX/lib -L$PREFIX/lib"
PATH="$PREFIX/bin:$PATH" "$CMAKE" --build "$BUILD" --parallel
echo "$BUILD/lidar_prior_ba"

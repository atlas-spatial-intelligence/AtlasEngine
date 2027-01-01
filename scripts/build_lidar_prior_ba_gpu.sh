#!/usr/bin/env bash
# Build the optional FP64 Schur backend with the GPU worker's Python and CUDA toolkit.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="$ROOT/native/lidar_prior_ba"
PREFIX="${SCANNER_CERES_PREFIX:-${SCANNER_CONDA_BASE:-$HOME/miniforge3}/envs/colmap-cuda}"
OUT="${SCANNER_LIDAR_PRIOR_BA_GPU_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/atlasengine/lidar-prior-ba-gpu}"
PY="${SCANNER_LIDAR_PRIOR_BA_GPU_PYTHON:-python3}"
ARCH="${CUDA_ARCH:-$("$PY" -c 'import torch; print("sm_%d%d" % torch.cuda.get_device_capability())')}"
mkdir -p "$OUT"
tmp="$(mktemp -d "$OUT/.build-XXXXXX")"
trap 'rm -rf "$tmp"' EXIT
"$PY" -c 'import torch, scipy, numpy, pycolmap, sys; print(sys.executable)' >"$tmp/python.path"
"${CXX:-g++}" -std=c++17 -O3 -fPIC -shared -fopenmp -DGLOG_USE_GLOG_EXPORT \
    -I"$PREFIX/include" -I"$PREFIX/include/eigen3" "$SRC/gpu_priors.cc" \
    -L"$PREFIX/lib" -Wl,-rpath,"$PREFIX/lib" -lglog -o "$tmp/prior.so"
"${NVCC:-nvcc}" -O3 -arch="$ARCH" -std=c++17 --shared -Xcompiler -fPIC \
    "$SRC/gpu_schur.cu" -o "$tmp/schur.so"
mv "$tmp"/{prior.so,schur.so,python.path} "$OUT/"
echo "LiDAR BA GPU backend ($ARCH) installed in $OUT"

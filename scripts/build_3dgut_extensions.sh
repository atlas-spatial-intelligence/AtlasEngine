#!/usr/bin/env bash
# Pre-build the 3DGS V4/V5 CUDA extensions in scripts/ (and optionally fused-ssim).
# Extensions also JIT-compile automatically on first use, so pre-building is optional
# but speeds up first-run startup.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCRIPTS="$ROOT/scripts"
PY="${1:-${SCANNER_GUT_PYTHON:-$(command -v python3 || command -v python)}}"

if [ -z "${CUDA_HOME:-}" ]; then
  PREFIX="$(dirname "$(dirname "$(readlink -f "$PY")")")"
  if [ -x "$PREFIX/bin/nvcc" ]; then
    export CUDA_HOME="$PREFIX"
    export PATH="$PREFIX/bin:$PATH"
  fi
fi

export MAX_JOBS="${MAX_JOBS:-4}"

echo "[build_3dgut_extensions] Using Python: $PY"
echo "[build_3dgut_extensions] CUDA_HOME=${CUDA_HOME:-<system>}"

cd "$SCRIPTS"
for setup in setup_rade_depth.py setup_shape_fused.py setup_spirula_optim.py; do
  echo "[build_3dgut_extensions] Building $setup ..."
  "$PY" "$setup" build_ext --inplace
done
rm -rf "$SCRIPTS/build"

if [ "${BUILD_FUSED_SSIM:-0}" = "1" ] || [ -d "$ROOT/vendor/fused-ssim" ]; then
  FUSED_DIR="$ROOT/vendor/fused-ssim"
  if [ ! -d "$FUSED_DIR" ]; then
    mkdir -p "$ROOT/vendor"
    git clone https://github.com/rahul-goel/fused-ssim.git "$FUSED_DIR"
    git -C "$FUSED_DIR" checkout a7c48d6
  fi
  echo "[build_3dgut_extensions] Installing fused-ssim from $FUSED_DIR ..."
  "$PY" -m pip install --no-build-isolation -e "$FUSED_DIR"
fi

echo "[build_3dgut_extensions] Done."

#!/usr/bin/env bash
# Prefer Scanner's isolated conda environment, including in detached tmux shells.
SCANNER_CONDA_ENV="${SCANNER_CONDA_ENV:-scanner}"
if command -v conda >/dev/null 2>&1; then
  SCANNER_CONDA_BASE="$(conda info --base)"
elif [[ -n "${CONDA_EXE:-}" ]]; then
  SCANNER_CONDA_BASE="$("$CONDA_EXE" info --base)"
else
  SCANNER_CONDA_BASE=""
fi
if [[ -n "$SCANNER_CONDA_BASE" && -x "$SCANNER_CONDA_BASE/envs/$SCANNER_CONDA_ENV/bin/python" ]]; then
  export PATH="$SCANNER_CONDA_BASE/envs/$SCANNER_CONDA_ENV/bin:$PATH"
fi
export SCANNER_BACKEND_PORT="${SCANNER_BACKEND_PORT:-8001}"
export SCANNER_FRONTEND_PORT="${SCANNER_FRONTEND_PORT:-5174}"

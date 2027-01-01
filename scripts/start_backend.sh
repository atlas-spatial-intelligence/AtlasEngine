#!/usr/bin/env bash
# 启动 Scanner 后端（FastAPI）
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/scripts/runtime.sh"
cd "$ROOT/backend"
if python -c 'import uvicorn, fastapi, pydantic_settings, aiofiles, multipart, numpy, scipy' >/dev/null 2>&1; then
  exec python -m uvicorn app.main:app --host 0.0.0.0 --port "$SCANNER_BACKEND_PORT" --timeout-keep-alive 600
fi
if [[ ! -d .venv ]]; then
  python3 -m venv .venv
  .venv/bin/pip install -r requirements.txt
fi
exec .venv/bin/uvicorn app.main:app --host 0.0.0.0 --port "$SCANNER_BACKEND_PORT" --timeout-keep-alive 600

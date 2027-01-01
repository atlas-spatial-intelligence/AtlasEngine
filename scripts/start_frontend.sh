#!/usr/bin/env bash
# 启动 Scanner 前端（Vite dev）
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/scripts/runtime.sh"
cd "$ROOT/frontend"
if [[ ! -d node_modules ]]; then
  npm ci --prefer-offline
fi
# 确保 SuperSplat Viewer 静态资源在 public/viewer
VIEWER_SRC="node_modules/@playcanvas/supersplat-viewer/public"
VIEWER_DST="public/viewer"
mkdir -p "$VIEWER_DST"
cp -f "$VIEWER_SRC/index.html" "$VIEWER_SRC/index.css" "$VIEWER_SRC/index.js" "$VIEWER_DST/"
exec npm run dev -- --host 0.0.0.0 --port "$SCANNER_FRONTEND_PORT" --strictPort

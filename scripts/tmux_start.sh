#!/usr/bin/env bash
# 用 tmux 挂载 Scanner 后端 / 前端（会话名：scanner）
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/scripts/runtime.sh"
SESSION="${SCANNER_TMUX_SESSION:-scanner}"
LOG_DIR="$ROOT/data/logs"
mkdir -p "$LOG_DIR"

if ! command -v tmux >/dev/null 2>&1; then
  echo "未找到 tmux，请先安装" >&2
  exit 1
fi

chmod +x "$ROOT/scripts/start_backend.sh" "$ROOT/scripts/start_frontend.sh"

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "会话 \"$SESSION\" 已存在。"
  echo "  附着: tmux attach -t $SESSION"
  echo "  重启: bash $ROOT/scripts/tmux_stop.sh && bash $0"
  exit 0
fi

# Refuse occupied ports without stopping unrelated projects.
python - <<'PY'
import os
import socket
for key in ('SCANNER_BACKEND_PORT', 'SCANNER_FRONTEND_PORT'):
    port = int(os.environ[key])
    with socket.socket() as sock:
        try:
            sock.bind(('0.0.0.0', port))
        except OSError as exc:
            raise SystemExit(f'{key}={port} 不可用，请选择空闲端口：{exc}')
PY

tmux new-session -d -s "$SESSION" -n backend \
  "cd '$ROOT' && SCANNER_BACKEND_PORT='$SCANNER_BACKEND_PORT' SCANNER_CONDA_ENV='$SCANNER_CONDA_ENV' bash scripts/start_backend.sh 2>&1 | tee -a '$LOG_DIR/backend.log'; echo; echo '[backend exited]'; exec bash"

tmux new-window -t "$SESSION:" -n frontend \
  "cd '$ROOT' && SCANNER_BACKEND_PORT='$SCANNER_BACKEND_PORT' SCANNER_FRONTEND_PORT='$SCANNER_FRONTEND_PORT' SCANNER_CONDA_ENV='$SCANNER_CONDA_ENV' bash scripts/start_frontend.sh 2>&1 | tee -a '$LOG_DIR/frontend.log'; echo; echo '[frontend exited]'; exec bash"

tmux select-window -t "$SESSION:backend"

echo "已启动 tmux 会话 \"$SESSION\""
echo "  后端: http://127.0.0.1:$SCANNER_BACKEND_PORT   (窗口 backend)"
echo "  前端: http://127.0.0.1:$SCANNER_FRONTEND_PORT   (窗口 frontend)"
echo "  日志: $LOG_DIR/"
echo "  附着: tmux attach -t $SESSION"
echo "  切窗: Ctrl+b 再按 n / p  或  Ctrl+b w"
echo "  停止: bash $ROOT/scripts/tmux_stop.sh"

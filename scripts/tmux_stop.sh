#!/usr/bin/env bash
# 停止 Scanner tmux 会话
set -euo pipefail

SESSION="${SCANNER_TMUX_SESSION:-scanner}"

if tmux has-session -t "$SESSION" 2>/dev/null; then
  tmux kill-session -t "$SESSION"
  echo "已停止会话 \"$SESSION\""
else
  echo "会话 \"$SESSION\" 不存在"
fi

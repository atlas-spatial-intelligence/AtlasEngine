#!/usr/bin/env bash
# 将 vendor/supersplat 构建产物同步到 frontend/public/editor
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="$ROOT/vendor/supersplat"
DST="$ROOT/frontend/public/editor"

if [[ ! -d "$SRC" ]]; then
  echo "缺少 $SRC，请先: git clone https://github.com/playcanvas/supersplat.git vendor/supersplat"
  exit 1
fi

cd "$SRC"
if [[ ! -d node_modules ]]; then
  env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY \
    npm install --registry=https://registry.npmmirror.com
fi
npm run build

rm -rf "$DST"
mkdir -p "$DST"
rsync -a --exclude='*.map' "$SRC/dist/" "$DST/"

python3 - <<PY
from pathlib import Path
p = Path("$DST/index.html")
html = p.read_text()
html = html.replace('<base href="">', '<base href="/editor/">')
import re
html = re.sub(
    r"\s*<!-- Service worker -->.*?/</script>",
    "\n        <!-- Service worker disabled for Scanner embed -->",
    html,
    count=1,
    flags=re.S,
)
p.write_text(html)
print("synced editor ->", p.parent)
PY

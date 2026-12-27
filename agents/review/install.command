#!/bin/sh
# User-local install. Existing clients and packages are left in place.
set -e
umask 022
ROOT=$(CDPATH= cd -P "$(dirname "$0")" && pwd)
GP="$HOME/CrystallographyPrograms"
PREFIX="$GP/AriadnePro-Agent-0.8.0-resolution"
BOOT=no
if [ "$1" = "--bootstrap" ]; then BOOT=yes; shift; fi
if [ -n "$1" ]; then PREFIX="$1"; shift; fi
if [ "$#" != 0 ]; then echo 'install.command [--bootstrap] [安装目录]' >&2; exit 2; fi
case "$PREFIX" in /*) ;; *) PREFIX="$PWD/$PREFIX";; esac
if [ -e "$PREFIX" ] || [ -L "$PREFIX" ]; then
  echo "目录已存在，保留原内容。请使用已有入口或指定一个新目录。$PREFIX" >&2
  exit 2
fi
if [ -n "$ARIADNE_PRO_PYTHON" ]; then
  PY="$ARIADNE_PRO_PYTHON"
elif [ "$BOOT" = no ] && [ -x "$GP/ariadne-pro/venv/bin/python" ]; then
  PY="$GP/ariadne-pro/venv/bin/python"
else
  export PATH="/opt/homebrew/bin:$PATH"
  PY=$(command -v python3.12 || true)
fi
if [ ! -x "$PY" ]; then echo '请设置 ARIADNE_PRO_PYTHON 为 arm64 CPython 3.12 的绝对路径。' >&2; exit 2; fi
case "$PY" in /*) ;; *) PY="$PWD/$PY";; esac
"$PY" -c 'import sys,platform
if (sys.platform,platform.machine(),sys.implementation.name,sys.version_info[:2])!=("darwin","arm64","cpython",(3,12)):sys.exit("需要 macOS arm64 CPython 3.12。")'
if [ "$BOOT" = no ]; then
  if ! "$PY" -c 'import importlib.util as u,sys
missing=[n for n in ("numpy","scipy","threadpoolctl","gemmi","mcp") if u.find_spec(n) is None]
if missing:sys.exit("需安装依赖 "+", ".join(missing))'; then
    echo '使用已有科学环境，或运行 /bin/sh install.command --bootstrap 新建隔离环境。' >&2
    exit 2
  fi
fi
mkdir -p "$(dirname "$PREFIX")"
mkdir "$PREFIX"
for ITEM in ariadne-pro macos lib examples prompts docs licenses LICENSE LICENSE-MIT NOTICE.md LICENSING.md requirements.txt README.md PROMPT.txt; do
    cp -R "$ROOT/$ITEM" "$PREFIX/"
done
chmod +x "$PREFIX/ariadne-pro" "$PREFIX/macos/ariadne-pro-env"
if [ "$BOOT" = yes ]; then
  "$PY" -m venv "$PREFIX/.venv"
  PY="$PREFIX/.venv/bin/python"
  "$PY" -m pip install --only-binary=:all: -r "$PREFIX/requirements.txt"
fi
printf '%s\n' "$PY" > "$PREFIX/python.path"
export ARIADNE_PRO_PYTHON="$PY"
"$PREFIX/ariadne-pro" doctor
"$PREFIX/ariadne-pro" config > "$PREFIX/mcp.json"
"$PY" - "$PREFIX" <<'PY'
import json,sys
from pathlib import Path
d=Path(sys.argv[1])
cfg=json.loads((d/'mcp.json').read_text())['mcpServers']['ariadne-pro']
(d/'codex-mcp.toml').write_text('[mcp_servers.ariadne-pro]\ncommand = "/bin/sh"\nargs = '+json.dumps(cfg['args'],ensure_ascii=False)+'\nstartup_timeout_sec = 90\ntool_timeout_sec = 180\n')
p=d/'PROMPT.txt'
p.write_text(p.read_text().replace('从随附安装包或当前工作区定位可执行文件 ariadne-pro，记为 AP。','将 '+str(d/'ariadne-pro')+' 作为可执行文件 AP。'))
PY
echo "已安装 $PREFIX/ariadne-pro"
echo "Agent 配置见 $PREFIX/mcp.json 和 $PREFIX/codex-mcp.toml"
echo "可直接交给 Agent 的指令见 $PREFIX/PROMPT.txt"

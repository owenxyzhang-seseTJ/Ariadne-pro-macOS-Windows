#!/bin/sh
set -eu
ROOT=$(CDPATH= cd -P "$(dirname "$0")" && pwd)
PREFIX="${1:-$HOME/CrystallographyPrograms/ariadne-pro-twins-2.3.1}"
if [ -e "$PREFIX" ]; then echo "已有目录 $PREFIX，原文件保留。可换用新目录或直接运行其中的 ariadne-twin。" >&2;exit 1;fi
PY=${ARIADNE_PRO_PYTHON:-"$HOME/CrystallographyPrograms/ariadne-pro/venv/bin/python"}
if [ ! -x "$PY" ];then PY=$(command -v python3.12 || true);fi
if [ -z "$PY" ];then echo '需要 Apple 芯片的 Python 3.12。' >&2;exit 2;fi
"$PY" -c 'import sys,platform
if sys.platform!="darwin" or platform.machine()!="arm64" or sys.version_info[:2]!=(3,12):sys.exit("需要 Apple 芯片 macOS 和 Python 3.12。")'
umask 077
mkdir -p "$(dirname "$PREFIX")"
mkdir "$PREFIX"
for ITEM in ariadne-twin cli.py hkl5.py demo.py install.command code indexed common shared guest native example docs client requirements.txt README.md PROMPT.txt LICENSE LICENSE-MIT NOTICE.md LICENSING.md licenses;do cp -R "$ROOT/$ITEM" "$PREFIX/";done
chmod +x "$PREFIX/ariadne-twin"
if "$PY" -c 'import numpy,scipy,networkx,gemmi,threadpoolctl' 2>/dev/null;then printf '%s\n' "$PY" >"$PREFIX/python.path"
else "$PY" -m venv "$PREFIX/.venv";"$PREFIX/.venv/bin/python" -m pip install --only-binary=:all: -r "$PREFIX/requirements.txt";fi
K="${KIMI_BINARY:-$(command -v kimi || true)}"
if [ -n "$K" ] && [ -x "$K" ];then printf '%s\n' "$K" > "$PREFIX/kimi.path"
elif command -v npm >/dev/null 2>&1;then npm install --prefix "$PREFIX/client" --no-fund --no-audit --ignore-scripts --save-exact @moonshot-ai/kimi-code@2.11.0
else echo 'Kimi Code CLI 需要 Node.js 和 npm，也可用 KIMI_BINARY 指定现有版本。';fi
"$PREFIX/ariadne-twin" doctor
echo "本机入口 $PREFIX/ariadne-twin"

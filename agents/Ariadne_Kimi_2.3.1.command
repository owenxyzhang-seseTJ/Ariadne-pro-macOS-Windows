#!/bin/bash
set -euo pipefail
umask 077
HERE=$(cd "$(dirname "$0")" && pwd)
A="${ARIADNE_TWIN_HOME:-$HOME/CrystallographyPrograms/ariadne-pro-twins-2.3.1}"
CLI="$A/ariadne-twin"
if [[ ! -x "$CLI" ]]; then
  PKG="$HERE/Ariadne_Pro_Twins_2.3.1_macOS_arm64"
  if [[ ! -x "$PKG/install.command" && -f "$PKG.zip" ]]; then /usr/bin/unzip -qn "$PKG.zip" -d "$HERE"; fi
  "$PKG/install.command" "$A"
fi
# A new private directory prevents accidental reuse of a previous answer.
OUT="${ARIADNE_RESULTS:-$HOME/Documents/Ariadne-runs}"
mkdir -p "$OUT"
BASE=$(mktemp -d "$OUT/Kimi-XXXXXXXX")
J="$BASE/initial"
R="$BASE/review"
echo "输出文件夹 $BASE"
if [[ $# = 0 ]]; then
  set -- --hklf 5 --case B03 --hkl "$A/example/overlap.hkl" --meta "$A/example/overlap.json"
elif [[ $# = 1 && "$1" != --* ]]; then
  set -- --cif "$1"
fi
for ARG in "$@"; do
  case "$ARG" in --out|--out=*) echo '请用 ARIADNE_RESULTS 指定输出根目录' >&2; exit 2;; esac
done
run_solver() {
  local job="$1" attempt
  for attempt in 1 2; do
    if "$CLI" run "$job" --route "${KIMI_ROUTE:-magpie/kimi/kimi-k3.1-pro}" >"$job/session-$attempt.log" 2>&1; then return 0; fi
    if grep -Eiq '"status": (401|402|403|429)|another client|authentication|credential|not configured|unavailable|unsupported effort' "$job"/run/*/requests.jsonl "$job/session-$attempt.log" 2>/dev/null; then break; fi
  done
  echo "作业未提交，完整保留 $job" >&2
  return 1
}
"$CLI" prepare "$@" --out "$J"
"$CLI" prompt "$J" > "$J/issued_prompt.txt"
run_solver "$J"
"$CLI" status "$J" > "$J/status.json"
SELECTED="$J"
if grep -Eq '"hklf"[[:space:]]*:[[:space:]]*5' "$J/manifest.json" && grep -Eq '"status"[[:space:]]*:[[:space:]]*"candidate"' "$J/status.json"; then
  "$CLI" review "$J" --out "$R"
  "$CLI" prompt "$R" > "$R/issued_prompt.txt"
  if run_solver "$R"; then
    "$CLI" status "$R" > "$R/status.json"
    if grep -Eq '"status"[[:space:]]*:[[:space:]]*"candidate"' "$R/status.json"; then SELECTED="$R"; fi
  fi
fi
# Choose without inspecting either withheld partition, then audit immutable submissions.
echo "${SELECTED##*/}" > "$BASE/selected.txt"
"$CLI" audit "$J" > "$J/validation.log"
if [[ -f "$R/status.json" ]]; then "$CLI" audit "$R" > "$R/validation.log"; fi
cat "$SELECTED/status.json"
if grep -Eq '"status"[[:space:]]*:[[:space:]]*"candidate"' "$SELECTED/status.json"; then
  for CIF in "$SELECTED"/run/*/final.cif; do cp "$CIF" "$BASE/candidate.cif"; done
  echo "已保存候选结构 $BASE/candidate.cif"
else
  echo "保留未解判定 $SELECTED/status.json"
fi

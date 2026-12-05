#!/usr/bin/env bash
# Assemble the browser demo from built wheels.
#
#   scripts/build_site.sh <dist-dir> <out-dir> [local-pyodide-dir]
#
# <dist-dir> must hold exactly one ragevallab-*.whl and gradecore-0.10.3-py3-none-any.whl
# (the PyPI wheel; its sha256 is checked here). With a third argument the Pyodide files are
# copied from that directory and the page loads them from ./pyodide/ instead of the CDN, so the
# site can be checked with no network. CI runs this once; Pages publishes that output as is.
set -euo pipefail
DIST=${1:?usage: build_site.sh <dist-dir> <out-dir> [local-pyodide-dir]}
OUT=${2:?usage: build_site.sh <dist-dir> <out-dir> [local-pyodide-dir]}
PYO=${3:-}
HERE=$(cd "$(dirname "$0")/.." && pwd)
GRADECORE=gradecore-0.10.3-py3-none-any.whl
GRADECORE_SHA=9ab5634e74dda8213a0c2ba49afc9821f180c145eddcfc581f7345769233ff7c
CDN=https://cdn.jsdelivr.net/pyodide/v314.0.2/full/

PIN=$(python3 - "$HERE/pyproject.toml" <<'PY'
import sys, tomllib
deps = tomllib.load(open(sys.argv[1], "rb"))["project"]["dependencies"]
print(next(d for d in deps if d.startswith("gradecore")))
PY
)
test "$PIN" = "gradecore==0.10.3" || { echo "pyproject pins $PIN; update build_site.sh" >&2; exit 1; }
echo "$GRADECORE_SHA  $DIST/$GRADECORE" | sha256sum -c - >/dev/null
shopt -s nullglob
wheels=("$DIST"/ragevallab-*.whl)
test ${#wheels[@]} -eq 1 || { echo "expected one ragevallab wheel in $DIST, found ${#wheels[@]}" >&2; exit 1; }
WHEEL=$(basename "${wheels[0]}")

rm -rf "$OUT"; mkdir -p "$OUT"
cp "$HERE/demo/index.html" "$HERE/demo/app.js" "$OUT/"
cp "$DIST/$WHEEL" "$DIST/$GRADECORE" "$OUT/"
printf "window.WHEEL_URL = './%s';\nwindow.GRADECORE_WHEEL_URL = './%s';\nwindow.PINNED_GRADECORE = '0.10.3';\n" \
  "$WHEEL" "$GRADECORE" > "$OUT/wheel.js"
grep -q "$CDN" "$OUT/index.html" && grep -q "$CDN" "$OUT/app.js" \
  || { echo "the Pyodide URL in demo/ is not $CDN; update build_site.sh" >&2; exit 1; }
if [ -n "$PYO" ]; then
  mkdir -p "$OUT/pyodide"
  cp "$PYO"/{pyodide.js,pyodide.mjs,pyodide.asm.mjs,pyodide.asm.wasm,python_stdlib.zip,pyodide-lock.json} "$OUT/pyodide/"
  cp "$PYO"/micropip-*.whl "$OUT/pyodide/"
  sed -i "s#$CDN#./pyodide/#g" "$OUT/index.html" "$OUT/app.js"
fi
echo "site: $OUT ($WHEEL + $GRADECORE${PYO:+, Pyodide vendored})"

#!/usr/bin/env bash
# The kit for a rented GPU: one git bundle with two heads, release-fixes and big-gpu, and nothing else, made from
# their trees only (a new two-commit history: the base, then big-gpu on top), so that no earlier history leaves this
# machine. Plus the run script and a README, next to it.
#
#     bash tools/make_big_gpu_bundle.sh [repo] [out dir]      (defaults: this checkout's repository, big-gpu-kit beside it)
#
# Then copy the folder to the rented machine and there:  bash big_gpu_run.sh egj-big-gpu.bundle
set -eu
REPO=${1:-$(git rev-parse --show-toplevel)}
OUT=${2:-$(dirname "$REPO")/big-gpu-kit}
G="git -c safe.directory=* -C $REPO"
BASE=$($G rev-parse --verify release-fixes)
BIG=$($G rev-parse --verify big-gpu)
TMP=$(mktemp -d)
mkdir -p "$OUT"
git init -q "$TMP/kit"
K="git -c safe.directory=* -c user.name=kit -c user.email=kit@localhost -C $TMP/kit"
$G archive "$BASE" | tar x -C "$TMP/kit"
$K add -A && $K commit -q -m "release-fixes tree (${BASE:0:8})" && $K branch -M release-fixes
$K checkout -q -b big-gpu
find "$TMP/kit" -mindepth 1 -maxdepth 1 ! -name .git -exec rm -rf {} +
$G archive "$BIG" | tar x -C "$TMP/kit"
$K add -A && $K commit -q -m "big-gpu tree (${BIG:0:8})"
$K bundle create "$OUT/egj-big-gpu.bundle" release-fixes big-gpu
$G show "$BIG:tools/big_gpu_run.sh" > "$OUT/big_gpu_run.sh"
cat > "$OUT/README.txt" <<EOF
Rented-GPU kit for exact-gpu-jpeg (private; no credentials needed on the rented machine).
  egj-big-gpu.bundle   two heads: release-fixes (${BASE:0:8}) and big-gpu (${BIG:0:8}), trees only, no history
  big_gpu_run.sh       the run: bash big_gpu_run.sh egj-big-gpu.bundle   (writes big_gpu_<time>.tar.gz to copy back)
EOF
rm -rf "$TMP"
ls -la "$OUT"

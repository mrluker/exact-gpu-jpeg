#!/usr/bin/env bash
# The quick-loop kit for a rented GPU: a git bundle of one branch's tree (a new one-commit history, so no earlier
# history leaves this machine, and no credentials are needed on the pod), pod_setup.sh, pod_loop.sh and a README.
#
#     bash tools/pod/make_kit.sh [branch] [out dir]       (defaults: bigcard-tune, egj-bigcard-kit beside the repository)
#
# On the pod:  bash pod_setup.sh <kit dir>   once, then   bash pod_loop.sh <kit dir> quick|full|exact [label]
# A new build: make the kit again and copy only egj-bigcard.bundle; pod_setup.sh fetches it into the same clone.
set -eu
BR=${1:-bigcard-tune}
REPO=$(git -c safe.directory=* rev-parse --show-toplevel)
OUT=${2:-$(dirname "$REPO")/egj-bigcard-kit}
G="git -c safe.directory=* -c maintenance.auto=false -c gc.auto=0 -C $REPO"
SHA=$($G rev-parse --verify "$BR")
TMP=$(mktemp -d)
mkdir -p "$OUT"
git init -q "$TMP/kit"
K="git -c safe.directory=* -c maintenance.auto=false -c gc.auto=0 -c user.name=kit -c user.email=kit@localhost -C $TMP/kit"
$G archive "$SHA" | tar x -C "$TMP/kit"
$K add -A && $K commit -q -m "$BR tree (${SHA:0:8})" && $K branch -M bigcard-tune
$K bundle create "$OUT/egj-bigcard.bundle" bigcard-tune 2>/dev/null
KSHA=$($K rev-parse HEAD)
for f in pod_setup.sh pod_loop.sh; do $G show "$SHA:tools/pod/$f" > "$OUT/$f"; done
cat > "$OUT/README.txt" <<EOF
exact-gpu-jpeg quick-loop kit (private; no credentials on the pod)
  egj-bigcard.bundle   branch $BR at ${SHA:0:12}, as one commit ${KSHA:0:12} (tree only, no history)
  pod_setup.sh         once per pod:   bash pod_setup.sh <this dir>        (venv, CPUs, THP probe, public set)
  pod_loop.sh          each build:     bash pod_loop.sh <this dir> quick   (or full, or exact)
                       -> <this dir>/out/<label>_<time>.tar.gz to copy back
A new build: copy the new egj-bigcard.bundle over the old one and run pod_setup.sh again (it fetches the bundle
into the same clone and keeps the venv), then pod_loop.sh.
EOF
(cd "$OUT" && sha256sum egj-bigcard.bundle pod_setup.sh pod_loop.sh README.txt > SHA256SUMS)
rm -rf "$TMP"
echo "kit: $OUT  ($BR ${SHA:0:12} -> bundle commit ${KSHA:0:12})"
cat "$OUT/SHA256SUMS"

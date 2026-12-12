#!/usr/bin/env bash
# One run on a rented Linux GPU, from a kit made by tools/make_big_gpu_bundle.sh: no GitHub, no credentials.
#
#     bash big_gpu_run.sh <egj-big-gpu.bundle | source.tar.gz> [out dir]
#
# A bundle holds two heads, release-fixes (the base) and big-gpu; both are run on the same card, interleaved, and
# every decoded image and encoded file is checked against libjpeg-turbo / Pillow. A tarball holds one source tree
# and is run alone. pip downloads (CuPy for CUDA 12, NumPy, Pillow, simplejpeg, pytest, torch + torchvision for
# nvJPEG) and the public image set (about 350 MB, bench/public_set.py) go into this throwaway machine only.
# Needs: an NVIDIA driver, Python 3.10+ with venv, git (for a bundle), curl or Python for the public set.
# The archive written at the end (copy it back) has host and GPU names, and no paths of this machine.
set -u
KIT=$(readlink -f "$1")
OUT=$(readlink -f "${2:-big_gpu_$(date +%Y%m%d_%H%M%S)}")
WORK=$(mktemp -d)
mkdir -p "$OUT"
log() { echo "== $(date +%T) $*" | tee -a "$OUT/run.log"; }

log "sources"
if [[ "$KIT" == *.bundle ]]; then
  git clone -q "$KIT" "$WORK/repo" || { log "could not clone the bundle"; exit 1; }
  HEADS="base big"
  git -C "$WORK/repo" worktree add -q "$WORK/base" release-fixes
  git -C "$WORK/repo" worktree add -q "$WORK/big" big-gpu
  { echo "release-fixes $(git -C "$WORK/base" rev-parse HEAD)"; echo "big-gpu $(git -C "$WORK/big" rev-parse HEAD)"; } > "$OUT/heads.txt"
else
  HEADS="big"
  mkdir -p "$WORK/big" && tar xzf "$KIT" -C "$WORK/big" --strip-components=1
  echo "one tree from $(basename "$KIT")" > "$OUT/heads.txt"
fi
TOOLS="$WORK/big"                              # the measurement scripts come from the big-gpu head

log "machine"
{ nvidia-smi; nvidia-smi -q -d CLOCK,POWER,PCIE,MEMORY 2>/dev/null | head -120; lscpu | head -25; free -g; uname -a; } > "$OUT/machine.txt" 2>&1

log "install (into a venv here)"
python3 -m venv "$WORK/venv" && . "$WORK/venv/bin/activate"
pip install -q --upgrade pip >/dev/null
pip install -q cupy-cuda12x numpy pillow simplejpeg pytest >/dev/null || { log "install failed"; exit 1; }
pip install -q torch torchvision >/dev/null 2>&1 && TORCH=1 || { TORCH=0; log "torch not installed: no nvJPEG rows"; }
pip freeze > "$OUT/pip_freeze.txt"

for h in $HEADS; do
  log "$h: self-check and device report"
  (cd "$WORK/$h" && PYTHONPATH=src python -c "import json, exact_gpu_jpeg as e; e.self_check(); print(json.dumps(e.device_report(), default=str, indent=1))") > "$OUT/$h.device_report.json" 2>&1
  log "$h: exactness tests"
  (cd "$WORK/$h" && PYTHONPATH=src EGJ_SMALL_CPU_PIXELS=200000 python -m pytest -q -p no:cacheprovider tests/test_exact.py tests/test_api.py tests/test_batch.py) > "$OUT/$h.tests.txt" 2>&1
  tail -1 "$OUT/$h.tests.txt" | tee -a "$OUT/run.log"
done

for round in 1 2; do                           # interleaved: base, big, base, big
  for h in $HEADS; do
    log "round $round, $h: big_gpu.py (stages, chunk sweep, 1/2/4/8 threads)"
    (cd "$TOOLS" && EGJ_SRC="$WORK/$h/src" python bench/big_gpu.py "$OUT/$h.big_gpu.r$round.json") > "$OUT/$h.big_gpu.r$round.txt" 2>&1
    tail -2 "$OUT/$h.big_gpu.r$round.txt" | tee -a "$OUT/run.log"
    log "round $round, $h: reproduce.py"
    (cd "$WORK/$h" && PYTHONPATH=src python bench/reproduce.py --out "$OUT/$h.reproduce.r$round.json") > "$OUT/$h.reproduce.r$round.txt" 2>&1
    tail -2 "$OUT/$h.reproduce.r$round.txt" | tee -a "$OUT/run.log"
  done
done

if [ "$TORCH" = 1 ]; then
  log "nvJPEG through its C API, every back end the card accepts (big-gpu head)"
  mkdir -p "$WORK/photos"
  (cd "$TOOLS" && PYTHONPATH=src:bench python -c "
import sys
from reproduce import jpeg, synthetic_photo
for k, (w, h) in enumerate([(6000, 4000)] * 4 + [(4240, 2832)] * 4):
    open(f'$WORK/photos/gen{k:02d}.jpg', 'wb').write(jpeg(synthetic_photo(w, h, seed=100 + k)))
") >> "$OUT/run.log" 2>&1
  (cd "$TOOLS" && python bench/nvjpeg_direct.py "$OUT/nvjpeg_direct.json" "$WORK/photos") > "$OUT/nvjpeg_direct.txt" 2>&1
  tail -3 "$OUT/nvjpeg_direct.txt" | tee -a "$OUT/run.log"
fi

for h in $HEADS; do
  log "$h: the public image set (downloaded once into a cache here, checked by SHA-256)"
  (cd "$WORK/$h" && PYTHONPATH=src timeout 2400 python bench/public_set.py "$OUT/$h.public_set.json" --cache "$WORK/public_cache") > "$OUT/$h.public_set.txt" 2>&1
  tail -2 "$OUT/$h.public_set.txt" | tee -a "$OUT/run.log"
done

log "packing (paths of this machine removed)"
grep -rlZ -e "$WORK" -e "$HOME" "$OUT" 2>/dev/null | xargs -0 -r sed -i -e "s#$WORK#<work>#g" -e "s#$HOME#<home>#g"
tar czf "$OUT.tar.gz" -C "$(dirname "$OUT")" "$(basename "$OUT")" && log "done: $OUT.tar.gz (copy this file back)"

#!/usr/bin/env bash
# One iteration of the quick loop on a rented GPU, after pod_setup.sh: exactness first, then the throughput run.
#
#     bash pod_loop.sh <kit dir> [focus|quick|full|exact|tunesweep] [label]
#
# tunesweep: egj.tune() timed, then bench/max_throughput.py --sweep (0.01 to 100 MP, latency and throughput, the
# tuned sizes, and at every size the fixed rule (EGJ_TUNE=off) A/B in the same process), then a short exactness check (the
# tuner, big-card, batch and exact tests, tools/public_exact.py, 20 batches of fuzz_batch). The sweep runs every cell
# EGJ_ROUNDS times (default 3), interleaved, each reported as its median with the min and max (the README's figures
# are taken that way). Otherwise:
#
# 1. device report (work sizing, cpus, self-check);
# 2. the whole test suite (pytest tests);
# 3. the public set, every JPEG of bench/public_set.py's 6 settings, one at a time and in batches, against
#    libjpeg-turbo (tools/public_exact.py);
# 4. a fuzz sample: tools/fuzz.py 800 mutated files, tools/fuzz_batch.py 40 batches (guard bands on);
# 5. bench/max_throughput.py (quick: 0.25/2/6/24 MP + the public images, B 1/16/64, S 1/2/4; full: every size and
#    the whole sweep; focus: 2 and 6 MP only, 64 a set, B 8/16/32/64 x S 1/2/4/8 against nvJPEG's batched back
#    ends, the A100's HARDWARE included; its fuzz sample is halved); skipped with "exact".
# Everything runs under taskset to the cgroup's CPU count on the GPU's NUMA node, and writes into
# <kit dir>/out/<label>_<time>/, packed to <kit dir>/out/<label>_<time>.tar.gz (paths of this machine removed).
set -u
KIT=$(readlink -f "${1:-.}")
MODE=${2:-quick}
. "$KIT/pod.env" || exit 1
LABEL=${3:-$(echo "$EGJ_HEAD" | cut -c1-8)}
OUT="$KIT/out/${LABEL}_$(date -u +%Y%m%d_%H%M%S)"
mkdir -p "$OUT"
cd "$EGJ_REPO" || exit 1
export PYTHONPATH="$EGJ_REPO/src"
TS="taskset -c $EGJ_TASKSET"
log() { echo "== $(date -u +%T) $*" | tee -a "$OUT/run.log"; }
step() {                                     # step <name> <timeout s> <command...>: status and seconds in phases.tsv
  local name=$1 to=$2; shift 2
  local t0=$(date +%s)
  log "$name"
  timeout "$to" "$@" > "$OUT/$name.txt" 2>&1
  local rc=$?
  printf '%s\t%s\t%s\n' "$name" "$rc" "$(( $(date +%s) - t0 ))" >> "$OUT/phases.tsv"
  tail -3 "$OUT/$name.txt" | sed 's/^/   /' | tee -a "$OUT/run.log"
  return $rc
}
{ echo "head $EGJ_HEAD mode $MODE"; cat "$KIT/pod.env"; nvidia-smi; nvidia-smi -q -d CLOCK,POWER,PCIE 2>/dev/null | head -80; } > "$OUT/machine.txt" 2>&1

if [ "$MODE" = tunesweep ]; then
  # the tuner (timed, its table kept in the settings file and in the archive), then the size sweep with the tuned
  # sizes and, at every size, the fixed rule (EGJ_TUNE=off) A/B in the same process, then a short exactness check
  step tune 600 $TS $EGJ_PY -c "import json, time, exact_gpu_jpeg as e; e.self_check(); t = time.time(); r = e.tune(force=True); print(json.dumps(r, indent=1)); print('tune seconds', round(time.time() - t, 2))"
  ROUNDS=${EGJ_ROUNDS:-3}
  case "$ROUNDS" in ''|*[!0-9]*|0) echo "EGJ_ROUNDS must be a whole number of at least 1, not '$ROUNDS'" >&2; exit 2 ;; esac
  step sweep $(( 5400 * ROUNDS )) $TS $EGJ_PY bench/max_throughput.py "$OUT/sweep.json" --sweep --rounds $ROUNDS --public-cache "$EGJ_PUBLIC_CACHE" --no-download
  step pytest 1200 $TS $EGJ_PY -m pytest -q -p no:cacheprovider tests/test_tune.py tests/test_bigcard.py tests/test_batch.py tests/test_exact.py
  step public_exact 1800 $TS $EGJ_PY tools/public_exact.py "$OUT/public_exact.json" --cache "$EGJ_PUBLIC_CACHE" --no-download
  step fuzz_batch 900 $TS $EGJ_PY tools/fuzz_batch.py "$OUT/fuzz_batch.json" --batches 20 --seed $(( $(date +%s) % 100000 + 1 ))
else
step device_report 300 $TS $EGJ_PY -c "import json, exact_gpu_jpeg as e; e.self_check(); print(json.dumps(e.device_report(), default=str, indent=1))"
step pytest 1800 $TS $EGJ_PY -m pytest -q -p no:cacheprovider tests
step public_exact 1800 $TS $EGJ_PY tools/public_exact.py "$OUT/public_exact.json" --cache "$EGJ_PUBLIC_CACHE" --no-download
FZ=800; FB=40; [ "$MODE" = focus ] && { FZ=400; FB=20; }
step fuzz 900 $TS $EGJ_PY tools/fuzz.py "$OUT/fuzz" --iters $FZ --seed $(( $(date +%s) % 100000 ))
step fuzz_batch 900 $TS $EGJ_PY tools/fuzz_batch.py "$OUT/fuzz_batch.json" --batches $FB --seed $(( $(date +%s) % 100000 + 1 ))
fi
case "$MODE" in
  focus) step max_throughput 2400 $TS $EGJ_PY bench/max_throughput.py "$OUT/max_throughput.json" --sizes 2,6               --sets 2mp_q90_420,6mp_q90_420 --batches 8,16,32,64 --streams 1,2,4,8 --seconds 3 --no-host               --public-cache "$EGJ_PUBLIC_CACHE" --no-download ;;
  quick) step max_throughput 3600 $TS $EGJ_PY bench/max_throughput.py "$OUT/max_throughput.json" --quick \
              --public-cache "$EGJ_PUBLIC_CACHE" --no-download ;;
  full)  step max_throughput 10800 $TS $EGJ_PY bench/max_throughput.py "$OUT/max_throughput.json" \
              --public-cache "$EGJ_PUBLIC_CACHE" --no-download ;;
esac
log "packing"
grep -rlZ -e "$KIT" -e "$HOME" "$OUT" 2>/dev/null | xargs -0 -r sed -i -e "s#$KIT#<kit>#g" -e "s#$HOME#<home>#g"
tar czf "$OUT.tar.gz" -C "$(dirname "$OUT")" "$(basename "$OUT")" && log "done: $OUT.tar.gz"
cat "$OUT/phases.tsv"

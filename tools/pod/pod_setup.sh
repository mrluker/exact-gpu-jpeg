#!/usr/bin/env bash
# One-time setup on a rented Linux GPU (the RunPod image used for the 2026-12-04 rental), for the quick loop.
#
#     bash pod_setup.sh <kit dir>          (the kit dir holds egj-bigcard.bundle; writes <kit dir>/pod.env)
#
# - the source: a clone of the bundle (trees only, no credentials), branch bigcard-tune, in <kit dir>/repo;
# - a venv: the rental's (/root/rental/venv, or $EGJ_VENV) when it already has CuPy, else a new one with the
#   rental's pins (CuPy 14.2.0 with the CUDA 12 toolkit wheels, NumPy, Pillow, pytest, simplejpeg; torch 2.11.0 +
#   torchvision 0.26.0 for CUDA 12.8, whose nvJPEG is the comparison);
# - nvJPEG: torchvision's Linux wheels keep it as torchvision.libs/libnvjpeg.<hash>.so.12; bench/nvjpeg_direct.py
#   looks there, and the old symlink is made too (scripts from before the fix);
# - the CPUs: the cgroup quota (os.cpu_count() is the host's), and the first that many CPUs of the GPU's NUMA node,
#   for taskset;
# - host allocations: 120 MB of new NumPy memory with NumPy's huge-page advice on and off; if "on" is more than 3x
#   slower (and over 50 ms), NUMPY_MADVISE_HUGEPAGE=0 (one A100 host stalled 7.6 s against 0.065 s);
# - the public image set (bench/public_set.py's two archives): found under /root if the rental fetched it, else
#   fetched with curl (libjpeg-turbo.org refuses urllib) and checked by SHA-256.
set -u
KIT=$(readlink -f "${1:-.}")
OUTENV="$KIT/pod.env"
log() { echo "== $(date -u +%T) $*"; }

log "source"
if [ ! -d "$KIT/repo/.git" ]; then
  git clone -q -b bigcard-tune "$KIT/egj-bigcard.bundle" "$KIT/repo" || { log "clone failed"; exit 1; }
else
  git -C "$KIT/repo" fetch -q "$KIT/egj-bigcard.bundle" bigcard-tune && git -C "$KIT/repo" checkout -q -f FETCH_HEAD
fi
HEAD=$(git -C "$KIT/repo" rev-parse HEAD)
log "head $HEAD"

log "venv"
VENV=${EGJ_VENV:-}
for v in "$VENV" /root/rental/venv "$KIT/venv"; do
  if [ -n "$v" ] && [ -x "$v/bin/python" ] && "$v/bin/python" -c "import cupy, simplejpeg, PIL, pytest" 2>/dev/null; then
    VENV=$v; break
  fi
  VENV=""
done
if [ -z "$VENV" ]; then
  VENV="$KIT/venv"
  python3 -m venv "$VENV" || exit 1
  "$VENV/bin/pip" install -q --upgrade pip
  "$VENV/bin/pip" install -q "cupy-cuda12x[ctk]==14.2.0" "numpy==2.5.4" "pillow==13.0.0" "pytest==9.2.0" "simplejpeg==1.9.0" || exit 1
  "$VENV/bin/pip" install -q "torch==2.11.0" "torchvision==0.26.0" --index-url https://download.pytorch.org/whl/cu128 \
    || log "torch not installed: no nvJPEG rows"
fi
PY="$VENV/bin/python"
log "venv $VENV: $($PY -c 'import cupy, numpy; print("cupy", cupy.__version__, "numpy", numpy.__version__)')"
SP=$($PY -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
if [ -d "$SP/torchvision" ] && [ ! -e "$SP/torchvision/libnvjpeg.so.12" ]; then
  L=$(ls "$SP"/torchvision.libs/libnvjpeg*.so.12 2>/dev/null | head -1)
  [ -n "$L" ] && ln -s "../torchvision.libs/$(basename "$L")" "$SP/torchvision/libnvjpeg.so.12" && log "nvJPEG symlink -> $(basename "$L")"
fi

log "CPUs"
K=$(cd "$KIT/repo" && PYTHONPATH=src $PY -c "from exact_gpu_jpeg import _cpus; print(_cpus.cpus())")
WHY=$(cd "$KIT/repo" && PYTHONPATH=src $PY -c "from exact_gpu_jpeg import _cpus; print(_cpus.cpus_info()[1])")
BUS=$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader | head -1 | tr 'A-F' 'a-f' | tr -d ' ')
BUS=${BUS: -12}                                  # 00000000:41:00.0 -> 0000:41:00.0 (the sysfs name)
NODE=$(cat "/sys/bus/pci/devices/$BUS/numa_node" 2>/dev/null || echo -1)
if [ "$NODE" -ge 0 ] 2>/dev/null && [ -r "/sys/devices/system/node/node$NODE/cpulist" ]; then
  LIST=$(cat "/sys/devices/system/node/node$NODE/cpulist")
else
  LIST="0-$(( $(nproc --all) - 1 ))"
fi
ALLOWED=$($PY - "$LIST" "$K" <<'P'
import os, sys
spec, k = sys.argv[1], int(sys.argv[2])
cpus = []
for part in spec.split(","):
    a, _, b = part.partition("-")
    cpus += list(range(int(a), int(b or a) + 1))
mine = os.sched_getaffinity(0)
cpus = [c for c in cpus if c in mine] or sorted(mine)
print(",".join(map(str, cpus[:k])))
P
)
log "cpus() $K ($WHY); GPU NUMA node $NODE ($LIST) -> taskset -c $ALLOWED"

log "allocation probe"
probe() { NUMPY_MADVISE_HUGEPAGE=$1 $PY -c "
import numpy as np, time
best = 9e9
for _ in range(3):
    t = time.perf_counter(); a = np.empty(120 << 20, np.uint8); a.fill(1); best = min(best, time.perf_counter() - t); del a
print(f'{best:.4f}')"; }
ON=$(probe 1); OFF=$(probe 0)
MAD=""
if $PY -c "import sys; on, off = float('$ON'), float('$OFF'); sys.exit(0 if on > 3 * off and on > 0.05 else 1)"; then
  MAD=0
fi
log "120 MB new + fill: madvise on ${ON} s, off ${OFF} s -> NUMPY_MADVISE_HUGEPAGE=${MAD:-(unset)}"
cat /sys/kernel/mm/transparent_hugepage/enabled /sys/kernel/mm/transparent_hugepage/defrag 2>/dev/null | sed 's/^/   THP: /'

log "public image set"
CACHE=""
Z=$(find /root -name rgb8bit.zip -size +300M 2>/dev/null | head -1)
T=$(find /root -name 3dtestimages.tar.bz2 2>/dev/null | head -1)
if [ -n "$Z" ] && [ -n "$T" ]; then
  CACHE="$KIT/public"
  mkdir -p "$CACHE/imagecompression_info" "$CACHE/libjpeg_turbo_3dtest"
  ln -sf "$Z" "$CACHE/imagecompression_info/rgb8bit.zip"
  ln -sf "$T" "$CACHE/libjpeg_turbo_3dtest/3dtestimages.tar.bz2"
  log "found the archives: $Z, $T"
else
  CACHE="$KIT/public"
  mkdir -p "$CACHE/imagecompression_info" "$CACHE/libjpeg_turbo_3dtest"
  curl -sfL -o "$CACHE/imagecompression_info/rgb8bit.zip" https://imagecompression.info/test_images/rgb8bit.zip
  curl -sfL -o "$CACHE/libjpeg_turbo_3dtest/3dtestimages.tar.bz2" https://libjpeg-turbo.org/pmwiki/uploads/About/3dtestimages.tar.bz2
fi
(cd "$KIT/repo" && PYTHONPATH=src:bench $PY -c "import public_set; print(len(public_set.fetch('$CACHE', False)), 'public images ready')") || { log "public set not ready"; exit 1; }

{
  echo "export EGJ_KIT='$KIT'"
  echo "export EGJ_REPO='$KIT/repo'"
  echo "export EGJ_HEAD='$HEAD'"
  echo "export EGJ_PY='$PY'"
  echo "export EGJ_TASKSET='$ALLOWED'"
  echo "export EGJ_PUBLIC_CACHE='$CACHE'"
  [ -n "$MAD" ] && echo "export NUMPY_MADVISE_HUGEPAGE=$MAD"
  echo "# cpus $K ($WHY), node $NODE, probe on $ON off $OFF"
} > "$OUTENV"
log "written $OUTENV"
cat "$OUTENV"

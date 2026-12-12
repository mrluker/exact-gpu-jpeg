"""Maximum sustained decode throughput on one GPU: exact-gpu-jpeg against libjpeg-turbo and nvJPEG at its best, with
the measurements that show whether the GPU is saturated (busy time, SM use, power, PCIe, CPU use).

usage: python bench/max_throughput.py <out.json> [--public-cache DIR] [--no-download] [--photos DIR]
       [--sizes 0.25,0.5,1,2,6,12,24] [--n 64] [--batches 1,8,16,32,64,128] [--streams 1,2,4,8] [--seconds 3]
       [--quick] [--no-nvjpeg] [--no-hybrid] [--no-host] [--sets NAME,...]

The images (benchmark-image-range rule: by megapixels and bytes per pixel, real content, a public set):
  ladder sets  "<mp>mp_q90_420": n different JPEGs a size, made from imagecompression.info's 14 photos (the public
               set, bench/public_set.py downloads and checks it) resized to <mp> megapixels with different crops,
               quality 90, 4:2:0 (libjpeg-turbo through Pillow); at 2 MP also quality 75 4:2:0 and quality 95 4:4:4
               (fewer and more bytes per pixel);
  "public_q95_420": the 17 public images at their own sizes (1.2 to 39 MP), quality 95, 4:2:0;
  "camera":    the JPEGs in --photos as they are (a camera's own encoder), if given; reported without file names.
Every configuration first decodes the whole set once in its own pattern (batches, threads) and every output is
compared with libjpeg-turbo's pixels (simplejpeg, accurate IDCT, fancy upsampling): exact-gpu-jpeg must be
byte-identical in every image, or the script stops; nvJPEG's difference is recorded and a result more than 3 levels
off on average gets no speed. That pass is also the warm-up. Then the timed run: every worker pulls work from one
shared counter until --seconds have passed; the count covers every call finished.

Configurations, per set:
  (a) exact-gpu-jpeg on the GPU alone, output on the device: S streams (threads, each with its own Decoder and CUDA
      stream) x batch size B (B images per decode_batch call; B = 1 is decode()). Every (B, S) of the sweep.
  (b) the GPU and the CPU together: the best (B, S) of (a) plus C libjpeg-turbo threads on single files, all pulling
      from the same counter (bench/hybrid_throughput.py's split), for C = egj.cpus() - S and egj.cpus() // 2.
  (c) libjpeg-turbo alone (simplejpeg) on egj.cpus() threads and on 1, output in host memory.
  (d) nvJPEG at its best: nvjpegDecodeBatched with every back end the card accepts (DEFAULT, HYBRID, GPU_HYBRID,
      HARDWARE: the A100's JPEG engines), batch 32 and 64 (and n), 1 and 2 streams, its output buffers made
      beforehand and its decoder initialised before the clock (in its favour); torchvision's batched decode_jpeg.
  host output (--no-host turns it off): the best (B, S) of (a), each image copied to host memory, into a new NumPy
      array (img.get()) and into a page-locked array made once and reused (img.get(out=...)).
Each run reports images/s, megapixels/s, JPEG MB/s; GPU busy as NVML's utilisation (the share of time a kernel was
running), sampled every 0.1 s through the driver's own library, with memory-controller %, power W, SM clock, PCIe
tx/rx MB/s and the JPEG engines' % where the driver reports them; nvidia-smi dmon's one-second means of the same; the
share of time some stream had a call under way (CUDA events around every call: gaps between calls show there); the
CPU cores the process used (process CPU time / wall time), and for exact-gpu-jpeg the chunk size and any image
that went one by one. The JSON is written after every set; a text summary goes to stdout and <out>_summary.txt.
Run it alone on the machine (it times). The CPU count is egj.cpus(): the cgroup quota in a container.
"""
import argparse
import ctypes as C
import io
import itertools
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("EGJ_SRC") or os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import simplejpeg  # noqa: E402
from PIL import Image  # noqa: E402
import cupy as cp  # noqa: E402
import cupyx  # noqa: E402

import exact_gpu_jpeg as egj  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
WRONG = 3.0                       # nvJPEG: mean levels off libjpeg-turbo beyond which a result is not a decode
SIZES_N = {0.01: 64, 0.05: 64, 0.25: 64, 0.5: 64, 1: 64, 2: 64, 6: 64, 12: 16, 24: 12, 48: 6, 100: 4}      # 64 a set up to 6 MP: the rental's sets


class Declined(Exception):
    """exact-gpu-jpeg returned no image where it must: the run stops (raised in a worker thread, it is re-raised after
    the join; a SystemExit there would be dropped)."""


def ref_decode(data):
    return simplejpeg.decode_jpeg(data, colorspace="RGB", fastdct=False, fastupsample=False)


# ---------------------------------------------------------------------------------------------------- the images
def public_photos(cache, download):
    import public_set
    return public_set.fetch(cache, download)


def make_ladder(bases, mp, n, quality, sub):
    """n JPEGs of about mp megapixels (3:2), each from one of the photos with its own crop."""
    w = int(round((mp * 1e6 * 1.5) ** 0.5 / 8)) * 8
    h = int(round(w / 1.5 / 8)) * 8
    out = []
    for k in range(n):
        im = bases[k % len(bases)]
        j = k // len(bases)
        s = 1 - 0.05 * j                                   # a smaller crop for each round over the photos,
        cw, ch = int(im.width * s), int(im.height * s)     # from a different corner
        x0, y0 = (im.width - cw) * (j % 2), (im.height - ch) * ((j // 2) % 2)
        im2 = im.crop((x0, y0, x0 + cw, y0 + ch)).resize((w, h), Image.BILINEAR, reducing_gap=2.0)
        b = io.BytesIO()
        im2.save(b, "JPEG", quality=quality, subsampling=sub)
        out.append(b.getvalue())
    return out


def build_sets(a):
    sets = []
    names = set(a.sets.split(",")) if a.sets else None
    ppms = public_photos(a.public_cache, not a.no_download)
    big = [p for p in ppms if "libjpeg_turbo" not in p.replace("\\", "/")]
    print(f"public set: {len(ppms)} images ({len(big)} photos)", flush=True)

    def want(name):
        return names is None or name in names
    bases = None
    for mp in a.sizes:
        n = min(a.n, SIZES_N.get(mp, 16)) if a.n_auto else a.n
        variants = [(90, 2)] + ([(75, 2), (95, 0)] if mp == 2 and not a.quick else [])
        for q, sub in variants:
            name = f"{mp:g}mp_q{q}_{'420' if sub == 2 else '444'}"
            if not want(name):
                continue
            if bases is None:
                bases = [Image.open(p).convert("RGB") for p in big]
            t0 = time.time()
            sets.append((name, make_ladder(bases, mp, n, q, sub)))
            print(f"made {name}: {n} files in {time.time() - t0:.1f} s", flush=True)
    bases = None
    if want("public_q95_420"):
        files = []
        for p in ppms:
            b = io.BytesIO()
            Image.open(p).convert("RGB").save(b, "JPEG", quality=95, subsampling=2)
            files.append(b.getvalue())
        sets.append(("public_q95_420", files))
    if a.photos and want("camera"):
        fs = sorted(f for f in os.listdir(a.photos) if f.lower().endswith((".jpg", ".jpeg")))
        sets.append(("camera", [open(os.path.join(a.photos, f), "rb").read() for f in fs]))
    return sets


# ---------------------------------------------------------------------------------------------- the measurements
class Dmon:
    """nvidia-smi dmon (-s puct: power, utilisation incl. the JPEG engines, clocks, PCIe), one line a second with
    its own time stamp, read in the background; window() averages the lines inside a run."""

    def __init__(self, index):
        self.lines, self.cols, self.p = [], None, None
        exe = shutil.which("nvidia-smi")
        if exe is None:
            return
        cmd = [exe, "dmon", "-i", str(index), "-s", "puct", "-d", "1", "-o", "T"]
        if shutil.which("stdbuf"):
            cmd = ["stdbuf", "-oL"] + cmd
        try:
            self.p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        except OSError:
            return
        self.day = time.mktime(time.localtime()[:3] + (0, 0, 0, 0, 0, -1))
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.p.stdout:
            if line.startswith("#"):
                f = line[1:].split()
                if self.cols is None and "sm" in f:
                    self.cols = f
                continue
            f = line.split()
            if not f or self.cols is None or len(f) != len(self.cols):
                continue
            try:
                hh, mm, ss = (int(x) for x in f[0].split(":"))
            except ValueError:
                continue
            t = self.day + hh * 3600 + mm * 60 + ss
            if t > time.time() + 30:                       # (yesterday's line, just after midnight)
                t -= 86400
            row = {}
            for c, v in zip(self.cols[1:], f[1:]):
                try:
                    row[c] = float(v)
                except ValueError:
                    pass
            self.lines.append((t, row))

    def window(self, t0, t1):
        """Means of the lines stamped inside (t0 + 1, t1] (a line covers the second before its stamp)."""
        rows = [r for t, r in list(self.lines) if t0 + 1 <= t <= t1 + 0.5]
        if not rows:
            return None
        out = {"samples": len(rows)}
        for k in ("sm", "mem", "pwr", "jpg", "dec", "rxpci", "txpci", "pclk", "mclk"):
            v = [r[k] for r in rows if k in r]
            if v:
                out[k] = round(statistics.mean(v), 1)
        return out

    def stop(self):
        if self.p is not None:
            self.p.terminate()


class Nvml:
    """NVML read directly (ctypes on the driver's own library, nothing installed), every 0.1 s on a thread: GPU
    utilisation (the share of time a kernel was running: NVML's "gpu", dmon's "sm"), memory-controller
    utilisation, power, SM clock, PCIe tx/rx and, where the driver has it, the JPEG engines' utilisation."""

    def __init__(self, dev_id, period=0.1):
        self.rows, self.ok, self.stop_flag = [], False, False
        names = ["nvml.dll"] if os.name == "nt" else ["libnvidia-ml.so.1", "libnvidia-ml.so"]
        lib = None
        for n in names:
            try:
                lib = C.CDLL(n)
                break
            except OSError:
                continue
        if lib is None or lib.nvmlInit_v2() != 0:
            return
        self.lib, h = lib, C.c_void_p()
        bus = cp.cuda.runtime.deviceGetPCIBusId(dev_id).encode()
        if lib.nvmlDeviceGetHandleByPciBusId_v2(C.c_char_p(bus), C.byref(h)) != 0:
            return
        self.h, self.ok, self.period = h, True, period
        self.jpg = getattr(lib, "nvmlDeviceGetJpgUtilization", None)
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        lib, h = self.lib, self.h

        class Util(C.Structure):
            _fields_ = [("gpu", C.c_uint), ("memory", C.c_uint)]
        while not self.stop_flag:
            t = time.time()
            u, p, clk, tx, rx, j, per = Util(), C.c_uint(), C.c_uint(), C.c_uint(), C.c_uint(), C.c_uint(), C.c_uint()
            row = {"t": t}
            if lib.nvmlDeviceGetUtilizationRates(h, C.byref(u)) == 0:
                row["sm"], row["mem"] = u.gpu, u.memory
            if lib.nvmlDeviceGetPowerUsage(h, C.byref(p)) == 0:
                row["pwr"] = p.value / 1000
            if lib.nvmlDeviceGetClockInfo(h, 1, C.byref(clk)) == 0:
                row["pclk"] = clk.value
            if self.jpg is not None and self.jpg(h, C.byref(j), C.byref(per)) == 0:
                row["jpg"] = j.value
            if lib.nvmlDeviceGetPcieThroughput(h, 0, C.byref(tx)) == 0:      # KB/s over 20 ms
                row["txpci"] = tx.value / 1000
            if lib.nvmlDeviceGetPcieThroughput(h, 1, C.byref(rx)) == 0:
                row["rxpci"] = rx.value / 1000
            self.rows.append(row)
            time.sleep(max(0.0, self.period - (time.time() - t)))

    def window(self, t0, t1):
        """Means over the samples inside the run, the first 0.3 s left out (NVML's utilisation looks back up to a
        sixth of a second or more, and the run starts at once)."""
        rows = [r for r in list(self.rows) if t0 + 0.3 <= r["t"] <= t1]
        if not rows:
            return None
        out = {"samples": len(rows)}
        for k in ("sm", "mem", "pwr", "jpg", "rxpci", "txpci", "pclk"):
            v = [r[k] for r in rows if k in r]
            if v:
                out[k] = round(statistics.mean(v), 1)
        out["sm_min"] = min((r["sm"] for r in rows if "sm" in r), default=None)
        return out

    def stop(self):
        self.stop_flag = True


class Timeline:
    """CUDA events around every call (recorded on its stream as the call starts and ends): busy() is the union of
    the spans over the GPU time from the first event, the share of time some stream had a call under way. It counts
    the host's work inside a call too, so it says whether the calls follow each other without gaps, not whether
    kernels ran all the time (that is NVML's "sm")."""

    def __init__(self):
        self.spans, self.lock = [], threading.Lock()
        cp.cuda.Device().synchronize()
        self.ref = cp.cuda.Event()
        self.ref.record(cp.cuda.Stream.null)

    def add(self, e0, e1):
        with self.lock:
            self.spans.append((e0, e1))

    def busy(self, end_event):
        cp.cuda.Device().synchronize()
        el = cp.cuda.get_elapsed_time
        iv = sorted((el(self.ref, a), el(self.ref, b)) for a, b in self.spans)
        if not iv:
            return None
        total = max(e for _, e in iv) - iv[0][0]           # from the first call's start to the last one's end
        if total <= 0:
            return None
        u, cs, ce = 0.0, iv[0][0], iv[0][1]
        for s, e in iv[1:]:
            if s > ce:
                u += ce - cs
                cs, ce = s, e
            else:
                ce = max(ce, e)
        u += ce - cs
        return dict(stream_busy_pct=round(100 * u / total, 1), gpu_ms=round(total, 1), calls=len(iv),
                    first_start_ms=round(iv[0][0], 2))


def run_timed(workers, seconds, timeline=None):
    """workers: callables step(stop) -> images done (False: stop). Runs them on threads until `seconds` have passed;
    returns (images, wall s, process CPU s, per worker kind counts)."""
    counts = [0] * len(workers)
    go = threading.Barrier(len(workers) + 1)
    stop_at = [0.0]
    err = []

    def body(k):
        try:
            go.wait()
            while time.perf_counter() < stop_at[0]:
                counts[k] += workers[k]()
        except BaseException as e:                       # noqa: BLE001 - raised after the run (SystemExit in a
            err.append(e)                                # thread would be dropped silently)
    ts = [threading.Thread(target=body, args=(k,)) for k in range(len(workers))]
    for t in ts:
        t.start()
    c0, w0 = time.process_time(), time.time()
    t0 = time.perf_counter()
    stop_at[0] = t0 + seconds
    go.wait()
    for t in ts:
        t.join()
    cp.cuda.Device().synchronize()
    el = time.perf_counter() - t0
    if err:
        raise err[0]
    return counts, el, time.process_time() - c0, w0, w0 + el


class Shared:
    """The one counter every worker takes its next files from."""

    def __init__(self, n):
        self.n, self.it, self.lock = n, itertools.count(), threading.Lock()

    def take(self, k):
        with self.lock:
            return [next(self.it) % self.n for _ in range(k)]


NVML = None


def metrics(name, counts, el, cpu_s, w0, w1, files, mps, dmon, tl=None, end=None, extra=None):
    imgs = sum(counts)
    mean_mp = statistics.mean(mps)
    mean_b = statistics.mean(len(f) for f in files)
    r = dict(config=name, images=imgs, seconds=round(el, 3), images_per_s=round(imgs / el, 1),
             megapixels_per_s=round(imgs * mean_mp / el, 1), jpeg_mb_per_s=round(imgs * mean_b / el / 1e6, 1),
             cpu_cores_used=round(cpu_s / el, 2), per_worker=counts)
    if tl is not None and end is not None:
        r["timeline"] = tl.busy(end)
    d = dmon.window(w0, w1) if dmon else None
    if d:
        r["dmon"] = d
    v = NVML.window(w0, w1) if NVML and NVML.ok else None
    if v:
        r["nvml"] = v
    if extra:
        r.update(extra)
    return r


def free():
    cp.get_default_memory_pool().free_all_blocks()
    try:
        import torch
        torch.cuda.empty_cache()
    except ImportError:
        pass


# ------------------------------------------------------------------------------------------------ exact-gpu-jpeg
def ours_config(decs, files, refs, B, S, seconds, dmon, out_mode="device", pins=None):
    """S threads (Decoders), B files a call. Verify pass, then the timed run."""
    n = len(files)
    notes = {}

    def call(dec, idx):
        got = dec.decode_batch([files[i] for i in idx]) if B > 1 else [dec.decode(files[idx[0]])]
        for k, g in enumerate(got):
            if g is None:
                raise Declined(f"exact-gpu-jpeg declined an image: {dec.reasons or dec.reason}")
        if B > 1:
            for w, c in dec.stats.get("one_by_one", {}).items():
                notes[w] = notes.get(w, 0) + c
        return got
    # verify: the set once, split over the threads in this pattern, every output against libjpeg-turbo
    sh = Shared(n)
    bad = []
    bits = set()

    verr = []

    def verify(t):
        try:
            verify_one(t)
        except BaseException as e:                       # noqa: BLE001 - raised after the join
            verr.append(e)

    def verify_one(t):
        dec = decs[t]
        while True:
            with sh.lock:
                start = next(sh.it) * B
            if start >= n:
                return
            idx = list(range(start, min(n, start + B)))
            got = call(dec, idx)
            if B > 1:
                bits.update(dec.stats.get("batch_chunk_bits", []))
            bits.add(dec.stats.get("chunk_bits") if B == 1 else None)
            for i, g in zip(idx, got):
                if not np.array_equal(g.get(), refs[i]):
                    bad.append(i)
            del got
    ts = [threading.Thread(target=verify, args=(t,)) for t in range(S)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    if verr:
        raise verr[0]
    if bad:
        raise SystemExit(f"exact-gpu-jpeg: {len(bad)} images differ from libjpeg-turbo (B={B}, S={S}): {bad[:10]}")
    notes.clear()
    tl = Timeline()
    sh = Shared(n)

    def worker(t):
        dec = decs[t]
        pin = pins[t] if pins else None

        def step():
            idx = sh.take(B)
            e0, e1 = cp.cuda.Event(), cp.cuda.Event()
            e0.record(dec.stream)
            got = call(dec, idx)
            e1.record(dec.stream)
            tl.add(e0, e1)
            if out_mode == "host_new":
                for g in got:
                    g.get(stream=dec.stream)
            elif out_mode == "host_pinned":
                for g in got:
                    g.get(stream=dec.stream, out=pin[:g.size].reshape(g.shape))
            return len(idx)
        return step
    counts, el, cpu_s, w0, w1 = run_timed([worker(t) for t in range(S)], seconds)
    end = cp.cuda.Event()
    end.record(cp.cuda.Stream.null)
    mps = [r.shape[0] * r.shape[1] / 1e6 for r in refs]
    r = metrics(f"exact-gpu-jpeg B={B} S={S} {out_mode}", counts, el, cpu_s, w0, w1, files, mps, dmon, tl, end,
                dict(kind="ours", batch=B, streams=S, output=out_mode, verified=f"{n}/{n} identical",
                     chunk_bits=sorted(b for b in bits if b), one_by_one=notes))
    free()
    return r


def hybrid_config(decs, files, refs, B, S, Ccpu, seconds, dmon):
    n = len(files)
    sh = Shared(n)
    # verify the CPU side (the GPU side was verified in the same pattern by ours_config)
    for i in range(min(n, 8)):
        assert np.array_equal(ref_decode(files[i]), refs[i])
    tl = Timeline()

    def gpu_worker(t):
        dec = decs[t]

        def step():
            idx = sh.take(B)
            e0, e1 = cp.cuda.Event(), cp.cuda.Event()
            e0.record(dec.stream)
            got = dec.decode_batch([files[i] for i in idx]) if B > 1 else [dec.decode(files[idx[0]])]
            e1.record(dec.stream)
            tl.add(e0, e1)
            if any(g is None for g in got):
                raise Declined("exact-gpu-jpeg declined an image in the hybrid run")
            return len(idx)
        return step

    def cpu_worker():
        def step():
            ref_decode(files[sh.take(1)[0]])
            return 1
        return step
    workers = [gpu_worker(t) for t in range(S)] + [cpu_worker() for _ in range(Ccpu)]
    counts, el, cpu_s, w0, w1 = run_timed(workers, seconds)
    end = cp.cuda.Event()
    end.record(cp.cuda.Stream.null)
    mps = [r.shape[0] * r.shape[1] / 1e6 for r in refs]
    r = metrics(f"hybrid B={B} S={S} + {Ccpu} CPU threads", counts, el, cpu_s, w0, w1, files, mps, dmon, tl, end,
                dict(kind="hybrid", batch=B, streams=S, cpu_threads=Ccpu, gpu_images=sum(counts[:S]),
                     cpu_images=sum(counts[S:])))
    free()
    return r


def cpu_config(files, refs, threads, seconds, dmon):
    n = len(files)
    for i in range(min(n, 4)):
        assert np.array_equal(ref_decode(files[i]), refs[i])
    sh = Shared(n)

    def worker():
        def step():
            ref_decode(files[sh.take(1)[0]])
            return 1
        return step
    counts, el, cpu_s, w0, w1 = run_timed([worker() for _ in range(threads)], seconds)
    mps = [r.shape[0] * r.shape[1] / 1e6 for r in refs]
    return metrics(f"libjpeg-turbo {threads} threads", counts, el, cpu_s, w0, w1, files, mps, dmon, None, None,
                   dict(kind="cpu", threads=threads, verified="reference"))


# -------------------------------------------------------------------------------------------------------- nvJPEG
def nvjpeg_setup():
    try:
        import nvjpeg_direct as nd
        nv, ver, lib = nd.load_nvjpeg()
    except (ImportError, SystemExit, OSError) as e:
        return None, dict(error=f"{type(e).__name__}: {e}")
    acc, ref = {}, {}
    for name, b in nd.BACKENDS.items():
        h = C.c_void_p()
        s = nv.nvjpegCreateEx(b, None, None, 0, C.byref(h))
        if s == 0:
            acc[name] = b
            nv.nvjpegDestroy(h)
        else:
            ref[name] = int(s)
    return (nv, nd, acc), dict(version=ver, library=lib, backends_accepted=list(acc), backends_refused=ref)


def nvjpeg_config(nvs, backend, files, refs, B, S, seconds, dmon, ncpu):
    """nvjpegDecodeBatched, back end `backend`, B images a call, S threads (a handle, state and stream each)."""
    nv, nd, acc = nvs
    n = len(files)
    keep = [C.c_char_p(x) for x in files]
    allp = [C.cast(p, C.c_void_p) for p in keep]
    lens_all = [len(x) for x in files]
    outs = [cp.empty(r.shape, cp.uint8) for r in refs]
    imgs_all = (nd.Img * n)()
    for k, o in enumerate(outs):
        imgs_all[k].channel[0] = o.data.ptr
        imgs_all[k].pitch[0] = o.shape[1] * 3
    ctx = []
    for t in range(S):
        h, st = C.c_void_p(), C.c_void_p()
        s = nv.nvjpegCreateEx(acc[backend], None, None, 0, C.byref(h)) or nv.nvjpegJpegStateCreate(h, C.byref(st))
        s = s or nv.nvjpegDecodeBatchedInitialize(h, st, B, ncpu, nd.RGBI)
        if s:
            return dict(config=f"nvJPEG batched {backend} B={B} S={S}", kind="nvjpeg", backend=backend, batch=B,
                        streams=S, status=int(s))
        ctx.append((h, st, cp.cuda.Stream(non_blocking=True)))

    def call(t, idx):
        h, st, stream = ctx[t]
        ptrs = (C.c_void_p * B)(*[allp[i] for i in idx])
        lens = (C.c_size_t * B)(*[lens_all[i] for i in idx])
        imgs = (nd.Img * B)(*[imgs_all[i] for i in idx])
        s = nv.nvjpegDecodeBatched(h, st, ptrs, lens, imgs, C.c_void_p(stream.ptr))
        if s:
            raise RuntimeError(int(s))
        return stream
    res = dict(config=f"nvJPEG batched {backend} B={B} S={S}", kind="nvjpeg", backend=backend, batch=B, streams=S)
    try:
        for start in range(0, n, B):                      # verify: every image once (the last call wraps around)
            call(0, [(start + k) % n for k in range(B)]).synchronize()
        d = [np.abs(o.get().astype(np.int16) - r) for o, r in zip(outs, refs)]
        res.update(identical_images=int(sum(int(x.max()) == 0 for x in d)), max_abs_diff=int(max(int(x.max()) for x in d)),
                   mean_abs_diff=round(float(np.mean([x.mean() for x in d])), 3))
        del d
        if res["mean_abs_diff"] > WRONG:
            res["status"] = "wrong pixels"
            return res
        sh = Shared(n)
        tl = Timeline()

        def worker(t):
            def step():
                idx = sh.take(B)
                stream = ctx[t][2]
                e0, e1 = cp.cuda.Event(), cp.cuda.Event()
                e0.record(stream)
                call(t, idx)
                e1.record(stream)
                stream.synchronize()
                tl.add(e0, e1)
                return B
            return step
        counts, el, cpu_s, w0, w1 = run_timed([worker(t) for t in range(S)], seconds)
        end = cp.cuda.Event()
        end.record(cp.cuda.Stream.null)
        mps = [r.shape[0] * r.shape[1] / 1e6 for r in refs]
        res.update(metrics(res["config"], counts, el, cpu_s, w0, w1, files, mps, dmon, tl, end))
    except RuntimeError as e:
        res["status"] = int(e.args[0])
    finally:
        for h, st, _ in ctx:
            nv.nvjpegJpegStateDestroy(st)
            nv.nvjpegDestroy(h)
        del outs
        free()
    return res


def torchvision_config(files, refs, B, seconds, dmon):
    try:
        import torch
        from torchvision.io import decode_jpeg
    except ImportError as e:
        return dict(config=f"torchvision batched B={B}", kind="torchvision", status=f"not installed ({e})")
    n = len(files)
    tens = [torch.frombuffer(bytearray(x), dtype=torch.uint8) for x in files]
    res = dict(config=f"torchvision decode_jpeg batched B={B}", kind="torchvision", batch=B, streams=1)
    try:
        diffs = []
        for start in range(0, n, B):
            got = decode_jpeg(tens[start:start + B], device="cuda")
            for k, g in enumerate(got):
                a = g.permute(1, 2, 0).cpu().numpy().astype(np.int16)
                diffs.append(np.abs(a - refs[start + k]))
        res.update(identical_images=int(sum(int(x.max()) == 0 for x in diffs)),
                   max_abs_diff=int(max(int(x.max()) for x in diffs)),
                   mean_abs_diff=round(float(np.mean([x.mean() for x in diffs])), 3))
        del diffs
        if res["mean_abs_diff"] > WRONG:
            res["status"] = "wrong pixels"
            return res
        sh = Shared(n)

        def step():
            idx = sh.take(B)
            decode_jpeg([tens[i] for i in idx], device="cuda")
            torch.cuda.synchronize()
            return B
        counts, el, cpu_s, w0, w1 = run_timed([step], seconds)
        mps = [r.shape[0] * r.shape[1] / 1e6 for r in refs]
        res.update(metrics(res["config"], counts, el, cpu_s, w0, w1, files, mps, dmon))
    except RuntimeError as e:
        res["status"] = f"error: {e}"[:300]
    free()
    return res


# ---------------------------------------------------------------------------------------------------------- main
# ------------------------------------------------------------------------------------------ latency (the sweep)
def _lat(fn, files, budget=0.8, min_reps=5):
    """One image a call, each call finished before the next: (median ms, 90th percentile ms, calls)."""
    for f in files:
        fn(f)                                            # warm (every file once)
    ts, k, t_end = [], 0, time.perf_counter() + budget
    while k < min_reps or time.perf_counter() < t_end:
        f = files[k % len(files)]
        t0 = time.perf_counter()
        fn(f)
        ts.append((time.perf_counter() - t0) * 1e3)
        k += 1
        if k >= 2000:
            break
    ts.sort()
    _lat.mean = round(statistics.mean(ts), 3)                 # (read by latency_rows: the mean next to the median)
    return round(statistics.median(ts), 3), round(ts[int(0.9 * (len(ts) - 1))], 3), len(ts)


def latency_rows(dec, nvs, files, refs, budget):
    """Latency of one image at a time, on up to 4 files of the set: exact-gpu-jpeg on the GPU (Decoder.decode) and
    by its default route (egj.decode: the CPU decoder for a small image), libjpeg-turbo on one thread, nvJPEG's
    single-image call with each back end that has one, torchvision's decode_jpeg. Outputs on the device for the GPU
    decoders, checked once against libjpeg-turbo first."""
    fs, rs = files[:4], refs[:4]
    rows = []
    for f, r in zip(fs, rs):
        g = dec.decode(f)
        if g is None or not np.array_equal(g.get(), r):
            raise SystemExit(f"exact-gpu-jpeg (latency): not identical to libjpeg-turbo ({dec.reason})")

    def ours(f):
        if dec.decode(f) is None:                         # a declined call must never count as a fast decode
            raise SystemExit(f"exact-gpu-jpeg declined an image in the latency loop: {dec.reason}")
        dec.stream.synchronize()

    def route(f):
        if egj.decode(f) is None:
            raise SystemExit("egj.decode returned None in the latency loop")
        cp.cuda.Device().synchronize()
    info = {}
    egj.decode(fs[0], info=info)                 # which route the default call takes for this size, and why
    route_info = dict(route=info.get("path"), reason=info.get("reason"),
                      cpu_below=egj.device_report().get("cpu_below"))
    for name, fn in (("exact-gpu-jpeg, GPU (Decoder.decode)", ours), ("exact-gpu-jpeg, default route (egj.decode)", route),
                     ("libjpeg-turbo, 1 thread", ref_decode)):
        med, p90, k = _lat(fn, fs, budget)
        rows.append(dict(config=name, kind="latency", engine=name.split(",")[0], ms=med, ms_mean=_lat.mean,
                         ms_p90=p90, calls=k,
                         images_per_s=round(1000 / _lat.mean, 1), **(route_info if "default route" in name else {})))
    free()
    if nvs is not None:
        nv, nd, acc = nvs
        stream = cp.cuda.Stream(non_blocking=True)
        outs = [cp.empty(r.shape, cp.uint8) for r in rs]
        imgs = (nd.Img * len(rs))()
        for k, o in enumerate(outs):
            imgs[k].channel[0] = o.data.ptr
            imgs[k].pitch[0] = o.shape[1] * 3
        idx = {id(f): k for k, f in enumerate(fs)}
        for backend, b in acc.items():
            h, st = C.c_void_p(), C.c_void_p()
            s = nv.nvjpegCreateEx(b, None, None, 0, C.byref(h)) or nv.nvjpegJpegStateCreate(h, C.byref(st))
            row = dict(config=f"nvJPEG nvjpegDecode {backend}", kind="latency", engine="nvjpeg", backend=backend)
            if s:
                row["status"] = int(s)
                rows.append(row)
                continue

            def one(f):
                k = idx[id(f)]
                s = nv.nvjpegDecode(h, st, f, len(f), nd.RGBI, C.byref(imgs[k]), C.c_void_p(stream.ptr))
                if s:
                    raise RuntimeError(int(s))
                stream.synchronize()
            try:
                for f in fs:
                    one(f)
                d = [np.abs(o.get().astype(np.int16) - r) for o, r in zip(outs, rs)]
                row.update(identical_images=int(sum(int(x.max()) == 0 for x in d)),
                           max_abs_diff=int(max(int(x.max()) for x in d)))
                if float(np.mean([x.mean() for x in d])) > WRONG:
                    row["status"] = "wrong pixels"
                else:
                    med, p90, k = _lat(one, fs, budget)
                    row.update(ms=med, ms_mean=_lat.mean, ms_p90=p90, calls=k, images_per_s=round(1000 / _lat.mean, 1))
            except RuntimeError as e:
                row["status"] = int(e.args[0])
            nv.nvjpegJpegStateDestroy(st)
            nv.nvjpegDestroy(h)
            rows.append(row)
        del outs
        try:
            import torch
            from torchvision.io import decode_jpeg
            tens = {id(f): torch.frombuffer(bytearray(f), dtype=torch.uint8) for f in fs}

            def tv(f):
                decode_jpeg(tens[id(f)], device="cuda")
                torch.cuda.synchronize()
            med, p90, k = _lat(tv, fs, budget)
            rows.append(dict(config="torchvision decode_jpeg, one image", kind="latency", engine="torchvision", ms=med,
                             ms_mean=_lat.mean,
                             ms_p90=p90, calls=k, images_per_s=round(1000 / _lat.mean, 1)))
        except (ImportError, RuntimeError) as e:
            rows.append(dict(config="torchvision decode_jpeg, one image", kind="latency", status=str(e)[:200]))
        free()
    return rows


def curve_lines(res):
    """One line a size: latency (ms, one image) and throughput (images/s, saturated) of each decoder."""
    L = ["", "== size curve: latency ms, mean (one image at a time; 'c': the default route took the CPU decoder) | "
         "throughput img/s (saturated)",
         f"{'set':>16} {'MP':>6} {'B/px':>5} | {'ours GPU':>8} {'ours rt':>8} {'ljt 1':>8} {'nvJPEG':>8} | "
         f"{'ours':>8} {'hybrid':>8} {'ljt all':>8} {'nvJPEG':>8} {'nvJ HW':>8} {'tv':>8} | nvJPEG best back end"]
    for name, s in res["sets"].items():
        rows = s["runs"]
        lat = {r["config"]: r for r in rows if r.get("kind") == "latency" and "ms" in r}

        def ms(prefix):                       # the mean: one image at a time, back to back, is 1000 / mean a second
            v = [r.get("ms_mean", r["ms"]) for c, r in lat.items() if c.startswith(prefix)]
            return f"{min(v):8.2f}" if v else f"{'-':>8}"

        def thr(kind, cond=lambda r: True):
            v = [r for r in rows if r.get("kind") == kind and "images_per_s" in r and cond(r)]
            return max(v, key=lambda r: r["images_per_s"]) if v else None

        def f(r):
            return f"{r['images_per_s']:8,.0f}" if r else f"{'-':>8}"
        nb = thr("nvjpeg")
        cpu_all = thr("cpu", lambda r: r.get("threads", 0) > 1) or thr("cpu")
        rt = next((r.get("route") for r in rows if r.get("route")), None)
        L.append(f"{name:>16} {s['megapixels']:6.2f} {s['bytes_per_pixel']:5.2f} | {ms('exact-gpu-jpeg, GPU')} "
                 f"{ms('exact-gpu-jpeg, default')}{'c' if rt == 'cpu' else ' '}{ms('libjpeg-turbo')} {ms('nvJPEG')} | {f(thr('ours'))} "
                 f"{f(thr('hybrid'))} {f(cpu_all)} {f(nb)} {f(thr('nvjpeg', lambda r: r.get('backend') == 'HARDWARE'))} "
                 f"{f(thr('torchvision'))} | {(nb or {}).get('backend', '-')}")
    return L


def best(rows, kind):
    rs = [r for r in rows if r.get("kind") == kind and "images_per_s" in r]
    return max(rs, key=lambda r: r["images_per_s"]) if rs else None


def summary_lines(name, s):
    rows = s["runs"]
    L = [f"== {name}: {s['files']} files, {s['megapixels']} MP (median), {s['bytes_per_pixel']} bytes/pixel"]

    def fmt(r):
        if r is None:
            return "-"
        t = r.get("timeline") or {}
        d = r.get("nvml") or r.get("dmon") or {}
        x = f"{r['images_per_s']:,.0f} img/s, {r['megapixels_per_s']:,.0f} MP/s"
        if t:
            x += f", streams busy {t['stream_busy_pct']}%"
        if d.get("sm") is not None:
            x += f", sm {d['sm']}%"
        if d.get("pwr") is not None:
            x += f", {d['pwr']:.0f} W"
        if d.get("jpg"):
            x += f", jpg {d['jpg']}%"
        x += f", cpu {r['cpu_cores_used']}"
        return f"{r['config']}: {x}"
    for kind in ("ours", "auto", "auto_rule", "hybrid", "cpu", "nvjpeg", "torchvision"):
        b = best(rows, kind)
        if b:
            extra = ""
            if kind in ("nvjpeg", "torchvision"):
                extra = f" (identical {b.get('identical_images')}/{s['files']}, max diff {b.get('max_abs_diff')})"
            L.append(f"  best {kind:11s} {fmt(b)}{extra}")
    for r in rows:
        if r.get("kind") == "host":
            L.append(f"  host output  {fmt(r)}")
    ours = [r for r in rows if r.get("kind") == "ours"]
    if ours:
        grid = {}
        for r in ours:
            grid.setdefault(r["streams"], {})[r["batch"]] = r["images_per_s"]
        bs = sorted({r["batch"] for r in ours})
        L.append("  exact-gpu-jpeg img/s, streams x batch: " + " ".join(f"B{b}" for b in bs))
        for S in sorted(grid):
            L.append(f"    S{S}: " + " ".join(f"{grid[S][b]:,.0f}" if b in grid[S] else "-" for b in bs))
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--public-cache", default=os.environ.get("EGJ_PUBLIC_CACHE") or os.path.join(
        __import__("tempfile").gettempdir(), "public-images"))
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--photos")
    ap.add_argument("--sizes", default="0.25,0.5,1,2,6,12,24")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--batches", default="1,8,16,32,64,128")
    ap.add_argument("--streams", default="1,2,4,8")
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-nvjpeg", action="store_true")
    ap.add_argument("--no-hybrid", action="store_true")
    ap.add_argument("--no-host", action="store_true")
    ap.add_argument("--sets")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--rounds", type=int, default=1, help="every cell this many times, interleaved (at least 1)")
    a = ap.parse_args()
    if a.rounds < 1:
        ap.error("--rounds must be at least 1")
    if a.sweep:
        if a.sizes == ap.get_default("sizes"):
            a.sizes = "0.01,0.05,0.25,1,2,6,12,24,48,100"
        if a.batches == ap.get_default("batches"):
            a.batches = "1,16,64"
        if a.streams == ap.get_default("streams"):
            a.streams = "1,2,4"
        a.no_host = a.no_hybrid = True
    if a.quick:
        if a.sizes == ap.get_default("sizes"):
            a.sizes = "0.25,2,6,24"
        if a.batches == ap.get_default("batches"):
            a.batches = "1,16,64"
        if a.streams == ap.get_default("streams"):
            a.streams = "1,2,4"
        a.seconds = min(a.seconds, 2.0)
    a.n_auto = a.n == 0
    a.n = a.n or 64
    a.sizes = [float(x) for x in a.sizes.split(",")]
    batches = [int(x) for x in a.batches.split(",")]
    streams = [int(x) for x in a.streams.split(",")]
    egj.self_check()
    if os.environ.get("EGJ_TUNE", "background").strip().lower() != "off" and hasattr(egj, "tune"):
        t0 = time.time()
        egj.tune()                     # the measured chunk sizes (or the saved ones) before anything is timed, so
        print(f"tuning ready in {time.time() - t0:.1f} s", flush=True)  # no background tuning runs between runs
    rep = egj.device_report()
    ncpu = egj.cpus()
    dev = cp.cuda.Device()
    try:
        aff = len(os.sched_getaffinity(0))
    except AttributeError:
        aff = None
    res = dict(measured=time.strftime("%Y-%m-%d %H:%M:%S"), script="bench/max_throughput.py",
               args={k: v for k, v in vars(a).items() if k not in ("photos", "public_cache")},
               env=dict(gpu=rep.get("gpu"), compute_capability=rep.get("compute_capability"),
                        memory_mb=rep.get("total_memory_mb"), cpus=rep.get("cpus"), affinity=aff,
                        cpu=platform.processor() or platform.machine(), python=platform.python_version(),
                        exact_gpu_jpeg=egj.__version__, cupy=cp.__version__, simplejpeg=simplejpeg.__version__,
                        egj_env={k: v for k, v in os.environ.items() if k.startswith("EGJ_")},
                        numpy_madvise_hugepage=os.environ.get("NUMPY_MADVISE_HUGEPAGE")),
               device_report=rep, sets={})
    nvs = None
    if not a.no_nvjpeg:
        nvs, info = nvjpeg_setup()
        res["nvjpeg"] = info
        try:
            import torch
            import torchvision
            res["env"].update(torch=torch.__version__, torchvision=torchvision.__version__)
        except ImportError:
            pass
    print(json.dumps(res["env"]), flush=True)
    dmon = Dmon(dev.id)
    global NVML
    NVML = Nvml(dev.id)
    res["env"]["nvml_sampler"] = NVML.ok
    decs = [egj.Decoder() for _ in range(max(streams))]
    nmaxs = max(streams)
    pins = None
    text = []
    try:
        for name, files in build_sets(a):
            n = len(files)
            refs = [ref_decode(f) for f in files]
            mps = [r.shape[0] * r.shape[1] / 1e6 for r in refs]
            s = dict(files=n, megapixels=round(statistics.median(mps), 2),
                     bytes_per_pixel=round(sum(len(f) for f in files) / sum(r.shape[0] * r.shape[1] for r in refs), 3),
                     jpeg_bytes=sum(len(f) for f in files), runs=[])
            res["sets"][name] = s
            print(f"\n== {name}: {n} files, {s['megapixels']} MP, {s['bytes_per_pixel']} B/px", flush=True)

            def add(r):
                s["runs"].append(r)
                t = (r.get("timeline") or {}).get("stream_busy_pct")
                d = r.get("nvml") or r.get("dmon") or {}
                print(f"  {r['config']}: {r.get('images_per_s', r.get('status'))} img/s"
                      + (f", streams busy {t}%" if t is not None else "") + (f", sm {d.get('sm')}%" if d else "")
                      + (f", {d.get('pwr'):.0f} W" if d.get("pwr") is not None else "")
                      + (f", jpg {d.get('jpg')}%" if d.get("jpg") else "")
                      + (f", diff max {r['max_abs_diff']}" if "max_abs_diff" in r else ""), flush=True)
            if a.sweep:
                for r in latency_rows(decs[0], nvs, files, refs, min(a.seconds, 1.0)):
                    s["runs"].append(r)
                    print(f"  latency {r['config']}: " + (f"{r['ms']} ms (p90 {r['ms_p90']})" if "ms" in r
                                                          else str(r.get("status")))
                          + (f", route {r['route']} ({r.get('reason')}; cpu_below "
                             f"{(r.get('cpu_below') or {}).get('pixels')} px, {(r.get('cpu_below') or {}).get('source')})"
                             if "route" in r else ""), flush=True)
            # batch sizes over the set's size become the set's size (a set of 12 24 MP photos is measured as one
            # batch of 12, not skipped: the first sweep measured only one image a call from 24 MP up)
            bset = sorted({min(B, n) for B in batches})
            # --rounds R: the whole grid R times over, interleaved (every cell once a round), each cell reported as
            # the median of its rounds with the min and max (a host-bound path varied 10-35% run to run on the A100)
            per = {}
            for rnd in range(a.rounds):
                for S in streams:
                    for B in bset:
                        r = ours_config(decs, files, refs, B, S, a.seconds, dmon)
                        if a.rounds == 1:
                            add(r)
                        else:
                            r["round"] = rnd
                            per.setdefault((B, S), []).append(r)
            for (B, S), rs in per.items():
                v = sorted(x["images_per_s"] for x in rs)
                m = dict(sorted(rs, key=lambda x: x["images_per_s"])[len(rs) // 2])   # (the median round's own metrics)
                m.update(images_per_s=v[len(v) // 2], images_per_s_min=v[0], images_per_s_max=v[-1],
                         rounds=[x["images_per_s"] for x in rs],
                         megapixels_per_s=round(m["megapixels_per_s"] * v[len(v) // 2] / m["images_per_s"], 1),
                         config=m["config"] + f" (median of {len(rs)} rounds, {v[0]:,.0f}-{v[-1]:,.0f})")
                add(m)
            # what a program gets without choosing: the whole set in one call, on suggested_in_flight() streams (the
            # tuner's sets and count where it has run)
            # The tuner's gain, measured A/B in this process (runs minutes apart, in other processes, differed by
            # 10-16% on the RTX 5090 with the same chunk sizes): tuned, fixed rule (EGJ_TUNE=off), tuned again, and
            # with --rounds N that triple N times over; each side reported as its median with min and max.
            sug = min(egj.suggested_in_flight(), len(decs))
            ab = os.environ.get("EGJ_TUNE", "background").strip().lower() != "off"
            from exact_gpu_jpeg import _decoder as _dd
            sug_r = min(_dd.suggested_in_flight(dev.id, rule=True), len(decs))
            tuned_runs, rule_runs = [], []
            for rnd in range(a.rounds):
                tuned_runs.append(ours_config(decs, files, refs, n, sug, a.seconds, dmon))
                if ab:
                    os.environ["EGJ_TUNE"] = "off"
                    try:
                        rule_runs.append(ours_config(decs, files, refs, n, sug_r, a.seconds, dmon))
                    finally:
                        os.environ.pop("EGJ_TUNE")
                    tuned_runs.append(ours_config(decs, files, refs, n, sug, a.seconds, dmon))   # A B A

            def summed(rs, kind, config):
                v = sorted(x["images_per_s"] for x in rs)
                m = dict(sorted(rs, key=lambda x: x["images_per_s"])[len(rs) // 2])
                m.update(kind=kind, images_per_s=v[len(v) // 2], images_per_s_min=v[0], images_per_s_max=v[-1],
                         rounds=[x["images_per_s"] for x in rs],
                         config=config + (f" (median of {len(rs)} runs, {v[0]:,.0f}-{v[-1]:,.0f})" if len(rs) > 1
                                          else ""))
                return m
            add(summed(tuned_runs, "auto", f"exact-gpu-jpeg auto: all {n} in one call x {sug} (suggested_in_flight)"))
            if rule_runs:
                add(summed(rule_runs, "auto_rule",
                           f"exact-gpu-jpeg auto, fixed rule (EGJ_TUNE=off): all {n} in one call x {sug_r}"))
            b = best(s["runs"], "ours")
            if b and not a.no_host:
                big = max(r.size for r in refs)
                if pins is None or pins[0].size < big:
                    pins = [cupyx.empty_pinned(big, np.uint8) for _ in range(nmaxs)]
                for mode in ("host_new", "host_pinned"):
                    r = ours_config(decs, files, refs, b["batch"], b["streams"], a.seconds, dmon, mode, pins)
                    r["kind"] = "host"
                    add(r)
            if b and not a.no_hybrid:
                for Ccpu in sorted({max(1, ncpu - b["streams"]), max(1, ncpu // 2)}):
                    add(hybrid_config(decs, files, refs, b["batch"], b["streams"], Ccpu, a.seconds, dmon))
            # The others' cells too, with --rounds R: each cell R times over (one round of all of them after another),
            # reported as its median with the min and max, as ours are
            cells = [lambda th=th: cpu_config(files, refs, th, a.seconds, dmon) for th in sorted({1, ncpu})]
            if nvs is not None:
                for backend in nvs[2]:
                    for B in (sorted({min(64, n)}) if a.sweep else sorted({min(32, n), min(64, n), n})):
                        for S in (1, 2):
                            cells.append(lambda backend=backend, B=B, S=S:
                                         nvjpeg_config(nvs, backend, files, refs, B, S, a.seconds, dmon, ncpu))
                for B in sorted({min(32, n), min(64, n)}):
                    cells.append(lambda B=B: torchvision_config(files, refs, B, a.seconds, dmon))
            got = [[] for _ in cells]
            for rnd in range(a.rounds):
                for k, cell in enumerate(cells):
                    got[k].append(cell())
            for rs in got:
                ok = [x for x in rs if x.get("images_per_s") is not None]
                if not ok:                                 # no round ran: shown as it is
                    add(rs[0])
                    continue
                if a.rounds == 1:
                    add(rs[0])
                    continue
                v = sorted(x["images_per_s"] for x in ok)
                m = dict(sorted(ok, key=lambda x: x["images_per_s"])[len(ok) // 2])   # (the median round's own metrics)
                m.update(images_per_s_min=v[0], images_per_s_max=v[-1], rounds=[x["images_per_s"] for x in ok],
                         config=m["config"] + f" (median of {len(ok)} rounds, {v[0]:,.0f}-{v[-1]:,.0f}"
                         + (f"; {len(rs) - len(ok)} of {len(rs)} rounds did not run" if len(ok) < len(rs) else "")
                         + ")")
                if len(ok) < len(rs):
                    m["rounds_failed"] = [x.get("status") for x in rs if x.get("images_per_s") is None]
                add(m)
            text += summary_lines(name, s)
            print("\n".join(summary_lines(name, s)), flush=True)
            with open(a.out, "w") as f:
                json.dump(res, f, indent=1)
            del refs, files
            free()
    finally:
        dmon.stop()
        NVML.stop()
        res["dmon_lines"] = len(dmon.lines)
        res["nvml_samples"] = len(NVML.rows)
        text += curve_lines(res)
        print("\n".join(curve_lines(res)), flush=True)
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
        with open(os.path.splitext(a.out)[0] + "_summary.txt", "w") as f:
            f.write("\n".join([f"max_throughput {res['measured']} | {res['env'].get('gpu')} | cpus {res['env'].get('cpus')}"]
                              + text) + "\n")


if __name__ == "__main__":
    main()

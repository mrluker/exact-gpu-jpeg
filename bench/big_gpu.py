"""How exact-gpu-jpeg uses a GPU, for a run on a big card (an RTX 4090 / 5090 / 5070 Ti rented for an hour, say).
Generated images only (bench/reproduce.py's synthetic_photo, quality 90, 4:2:0); nothing is downloaded or read.

usage: python bench/big_gpu.py <out.json> [--seconds 1.5] [--quick]
(EGJ_SRC=<a src folder> measures that copy of the library with this script, as tools/big_gpu_run.sh does for two heads)

For 2, 12 and 24 MP images it records:
  - one decode at a time: the median ms a call (pixels in GPU memory, the call waits), every result compared with
    libjpeg-turbo (simplejpeg if installed, else Pillow);
  - where a call's time goes: the GPU time of each stage (profile=True, CUDA events) and the host's time to queue
    each step and to wait (profile="host");
  - a chunk sweep: EGJ_CHUNK_BITS = 512 .. 16384 bits a chunk (the Huffman decode's unit of parallel work), the
    median ms a call at each, and the chunks a file gets (against the card's SMs x resident threads);
  - throughput with 1, 2, 4 and 8 threads, one Decoder each (images a second);
  - device_report() and the card's SM count and resident-thread capacity.
Run it alone on the card (it times).
"""
import argparse
import json
import os
import platform
import statistics
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("EGJ_SRC") or os.path.join(HERE, "..", "src"))   # EGJ_SRC: another head's src
sys.path.insert(0, HERE)
import cupy as cp  # noqa: E402

import exact_gpu_jpeg as egj  # noqa: E402
from exact_gpu_jpeg import _decoder  # noqa: E402
from exact_gpu_jpeg._header import parse  # noqa: E402
from reproduce import cpu_decode, jpeg, synthetic_photo  # noqa: E402

SIZES = {"2mp": (1728, 1152), "12mp": (4240, 2832), "24mp": (6000, 4000)}
CHUNKS = [512, 1024, 2048, 4096, 8192, 16384]


def sync():
    cp.cuda.Device().synchronize()


def per_call(fn, seconds):
    fn()
    sync()
    ts, t_end = [], time.perf_counter() + seconds
    while time.perf_counter() < t_end or len(ts) < 7:
        t = time.perf_counter()
        fn()
        sync()
        ts.append((time.perf_counter() - t) * 1e3)
    return dict(median_ms=round(statistics.median(ts), 3), calls=len(ts), min_ms=round(min(ts), 3))


def throughput(data, threads, seconds):
    decs = [egj.Decoder() for _ in range(threads)]
    for d in decs:
        d.decode(data)
    sync()
    stop, counts = [False], [0] * threads
    go = threading.Barrier(threads + 1)

    def work(i):
        d = decs[i]
        go.wait()
        while not stop[0]:
            d.decode(data)
            d.stream.synchronize()
            counts[i] += 1
    ts = [threading.Thread(target=work, args=(i,)) for i in range(threads)]
    for t in ts:
        t.start()
    go.wait()
    t0 = time.perf_counter()
    time.sleep(seconds)
    stop[0] = True
    for t in ts:
        t.join()
    sync()
    return round(sum(counts) / (time.perf_counter() - t0), 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--seconds", type=float, default=1.5)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    secs = 0.4 if a.quick else a.seconds
    egj.self_check()
    attrs = cp.cuda.Device().attributes
    sms = attrs["MultiProcessorCount"]
    per_sm = attrs["MaxThreadsPerMultiProcessor"]
    res = dict(measured=time.strftime("%Y-%m-%d %H:%M"), exact_gpu_jpeg=egj.__version__, cupy=cp.__version__,
               python=platform.python_version(), os=platform.platform(), cpu=platform.processor(),
               cpu_threads=os.cpu_count(), device_report=egj.device_report(), sms=sms, threads_per_sm=per_sm,
               resident_threads=sms * per_sm, sizes={})
    print(f"{res['device_report'].get('gpu')}: {sms} SMs x {per_sm} threads = {sms * per_sm} resident threads",
          flush=True)
    bad = 0
    for name, (w, h) in SIZES.items():
        data = jpeg(synthetic_photo(w, h, seed=7))
        ref = cpu_decode(data)
        img = egj.decode(data, cpu_below=0)
        exact = bool(np.array_equal(img.get(), ref))
        bad += not exact
        r = dict(width=w, height=h, jpeg_bytes=len(data), exact=exact)
        r["one_at_a_time"] = per_call(lambda: egj.decode(data, cpu_below=0), secs)
        dec = egj.Decoder()
        dec.profile = True
        for _ in range(3):
            dec.decode(data)
        r["gpu_stages_ms"] = dec.stats.get("profile_ms")
        dec.profile = "host"
        for _ in range(3):
            dec.decode(data)
        r["host_steps_ms"] = dec.stats.get("host_ms")
        ne = len(data) - parse(np.frombuffer(data, np.uint8)).scan_start      # entropy-coded bytes, as chunking() sees
        S, ncp = _decoder.chunking(ne)
        r["chunking_default"] = dict(bits=S, checkpoints=ncp, chunks=ne * 8 // S)
        sweep = {}
        for bits in ([1024, 8192] if a.quick else CHUNKS):
            os.environ["EGJ_CHUNK_BITS"] = str(bits)
            try:
                out = egj.decode(data, cpu_below=0)
                ok = bool(np.array_equal(out.get(), ref))
                bad += not ok
                sweep[bits] = dict(per_call(lambda: egj.decode(data, cpu_below=0), secs), exact=ok,
                                   chunks=ne * 8 // bits)
            finally:
                os.environ.pop("EGJ_CHUNK_BITS", None)
        r["chunk_sweep"] = sweep
        r["throughput_images_per_s"] = {t: throughput(data, t, secs * 2) for t in ([1, 2, 4] if a.quick else
                                                                                  [1, 2, 4, 8])}
        res["sizes"][name] = r
        print(name, json.dumps({k: r[k] for k in ("one_at_a_time", "chunking_default", "throughput_images_per_s")}),
              flush=True)
    res["all_exact"] = bad == 0
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1, default=str)
    print("all exact" if bad == 0 else f"{bad} results NOT identical", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

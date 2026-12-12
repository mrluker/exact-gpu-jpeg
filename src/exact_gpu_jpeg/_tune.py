"""The auto-tuner: the Huffman chunk size measured on this GPU, for one image at a time and for batches.

The chunk sizes chunking() starts from were measured on one card, a GTX 1070, and scaled to others by their
resident threads (card_shift). That rule is the fallback; this module measures instead, once per GPU, driver and
library version, and keeps the result in the library's one settings file (_route.settings_path(), section "tuning").

What is measured. A built-in set of generated images (photo-like: low-resolution noise, upsampled, with fine noise
on top), made at tune time by the library's own GPU encoder: 0.05 to 100 MP, at quality 75 4:2:0 and quality 95
4:4:4, so 10 KB to tens of MB of entropy-coded data. Sizes whose decode would not fit the GPU memory budget are
skipped (their bands keep the rule).
- single: the wall time of one whole decode, waited for, per band of entropy-coded bytes (SINGLE_BANDS), the median
  of REPS decodes of each image of the band, for each candidate size.
- batch: the wall time of decode_batch() of a set of generated images (the flow sets below), per band of the median
  image's entropy-coded bytes (BATCH_BANDS, the same bands as FLOW_BANDS). The batch planner counts chunks with the
  same size the set is decoded with, so no candidate can make a set go one by one for its chunk count.
Search: from the rule's size, x2 and /2, then on in the better direction while it gains more than GAIN; a band keeps
the rule unless a size is GAIN faster. Then the confirmation: a choice replaces the rule only when a side-by-side run,
CONFIRM_ROUNDS rounds interleaved (the rule, the choice, the order alternating), beats the rule by more than GAIN and
more than the noise of those rounds; one image at a time, the band's images; for batches, whole decode_batch calls of
the band's set with everything chosen for the band at once (the chunk size, the set size, the decodes in flight: the
batch slice times the chunk size alone and the flow slice the sets at the rule's chunk size, and on the GTX 1070 the
two together did no better than the rule). Otherwise the rule stays, and device_report() says why. Every output of every candidate is compared, on the GPU, with the rule's
output of the same image (and the rule's with libjpeg-turbo, up to 4 MP): a difference turns the GPU path off, as a
failed self-check does. The pixels are the same at any chunk size; the check is there because the claim is.

When. EGJ_TUNE=background (the default): after the caller's first decode, a background thread measures one band at
a time (a slice, well under a second), only while the caller is not decoding or encoding; a slice the caller's work
overlapped is thrown away and tried again later. Until a band is measured the rule applies to it. EGJ_TUNE=now: the
first decode on a GPU tunes it all first (blocking). EGJ_TUNE=off: the rule, nothing measured. egj.tune() runs it
all now; force=True measures again. Pins win over the table: EGJ_CHUNK_BITS, EGJ_CHUNK_SHIFT, Decoder(chunk_bits=).
Each slice prints one line to stderr when it starts and when it ends (EGJ_TUNE_LOG=0: none), so a program timing its
own work can see it. device_report()["tuning"] shows the table, the gains and the state.
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import threading
import time

from ._header import env_int

SCHEMA = 3                # 3: every choice confirmed side by side; 2: the batch chunk size by band of the median
#                           image (1: of the set's total)
SINGLE_BANDS = (32_768, 131_072, 524_288, 2_097_152, 8_388_608, 33_554_432)     # entropy-coded bytes: 7 bands
# A batch's chunk size is tuned by band of its median image's entropy-coded bytes (FLOW_BANDS below), not of the
# set's total: tuned on 16 1 MP images, 16,384-bit chunks won the 4 to 16 MB band, and then 64 0.25 MP images (4.2 MB
# in all, 66 KB each: 33 chunks an image instead of 260) decoded 11% slower than at the rule's 2048 (GTX 1070).
BATCH_BANDS = (262_144, 2_097_152, 8_388_608)
CANDIDATES = (512, 1024, 2048, 4096, 8192, 16384)
GAIN = 0.03
REPS = 3
BUDGET_S = 90.0           # measuring seconds (the GTX 1070: about 51 before the confirmation, 65 with it)
CONFIRM_ROUNDS = 3        # the side-by-side rounds of a choice against the rule
IDLE_S = 0.05
SIZES_MP = (0.05, 0.25, 1, 4, 16, 48, 100)
VARIANTS = ((75, "420", 4), (95, "444", 10), (90, "420", 6))   # quality, subsampling, fine-noise amplitude
# Throughput: the size of the sets decode_batch splits a call into, and how many decodes to keep in flight, by band
# of entropy-coded bytes per image (about 1, 2 and 6+ MP at quality 90). On the A100 neither is monotonic: at 6 MP
# sets of 16 with 4 in flight beat sets of 64 at every count, at 2 MP 4 in flight did 8,517 with sets of 32 and 5,770
# with 64. So they are measured, a grid per band, and the top cells measured again.
FLOW_BANDS = BATCH_BANDS   # (the batch slice is measured on the flow sets of its band) (over 2 MB split at 8 MB: on the A100 one in-flight count for both,
#   chosen on 6 MP images, lost to the rule at 12 and 24 MP: 1,345 against 2,137 and 550 against 936 images/s)
# images, MP, variant (their band: by the median size). The large band's set is a camera's kind of file (16 MP,
# quality 90, 4:2:0, about 2.4 MB): chosen from 6 MP at quality 95 4:4:4, the in-flight count was 1 where 24 MP
# photos at quality 90 want 2 (4% fewer images/s than the rule on the GTX 1070).
FLOW_SETS = ((64, 0.5, 0), (64, 3.0, 2), (16, 16.0, 2), (8, 64.0, 2))   # (the middle band: a camera's 2-3 MP quality 90 files,
#   about 0.4 MB; tuned on 2 MP at quality 95 4:4:4, about 1 MB, whose sets the data limit splits at any cap, the A100
#   got a cap of 32 that split its 2 MP quality 90 calls: 19% fewer images/s)
SET_SIZES = (1, 8, 16, 32, 64)        # 1: one by one, through decode() (faster for large images on the GTX 1070:
#                                       24 MP, 145 images/s one by one against 98 in sets of 12)
FLIGHTS = (1, 2, 4)
CELL_S = 0.5                          # (host-bound sizes vary 10-35% run to run on a rented A100)

_lock = threading.Lock()
_run_lock = threading.Lock()   # one measurement at a time in a process (two at once would time each other)
_cancel = set()                # devices whose background measurement is to stop (egj.tune() takes over)
_state = {}                # device id -> dict(single={band: S}, batch={band: S}, source, ...)
_threads = {}
_tl = threading.local()


def mode():
    m = os.environ.get("EGJ_TUNE", "background").strip().lower()
    return m if m in ("background", "now", "off") else "background"


def _log(text):
    if os.environ.get("EGJ_TUNE_LOG", "1") != "0":
        print(f"exact_gpu_jpeg tuning: {text}", file=sys.stderr, flush=True)


def band(edges, n):
    return sum(n >= e for e in edges)


def band_names(edges):
    def f(x):
        return f"{x / 1e6:g} MB" if x >= 1e6 else f"{x / 1e3:g} KB"
    out = [f"under {f(edges[0])}"]
    out += [f"{f(a)} to {f(b)}" for a, b in zip(edges, edges[1:])]
    return out + [f"{f(edges[-1])} and more"]


def key(dev):
    import cupy as cp
    from . import __version__, _selfcheck
    a = cp.cuda.Device(dev).attributes
    cc = cp.cuda.Device(dev).compute_capability
    return " | ".join([_selfcheck.gpu_name(dev), f"cc {cc}", f"{a['MultiProcessorCount']} SMs",
                       f"exact-gpu-jpeg {__version__}", f"tune {SCHEMA}"])


def _load(dev):
    from . import _route
    try:
        with open(_route.settings_path(), encoding="utf-8") as f:
            e = json.load(f)["tuning"][key(dev)]
        conv = {name: {int(k): int(v) for k, v in e.get(name, {}).items()} for name in ("single", "batch", "sets", "flight")}
        return dict(e, **conv, source="saved")
    except Exception:
        return None


def _save(dev, entry):
    """Into the settings file, next to _route's section (the same atomic replace)."""
    from . import _route
    tmp = None
    try:
        p = _route.settings_path()
        os.makedirs(os.path.dirname(p), exist_ok=True)
        try:
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
            if not isinstance(d, dict):
                d = {}
        except Exception:
            d = {}
        if not isinstance(d.get("tuning"), dict):
            d["tuning"] = {}
        d["tuning"][key(dev)] = {k: v for k, v in entry.items() if k != "source"}
        tmp = p + f".{os.getpid()}.tune.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(d, f, indent=1)
        for k in range(8):
            try:
                os.replace(tmp, p)
                return True
            except PermissionError:
                if k == 7:
                    raise
                time.sleep(min(0.4, 0.025 * 2 ** k))
    except Exception:
        if tmp is not None:
            try:
                os.remove(tmp)
            except OSError:
                pass
    return False


_generation = 0           # clear() moves it on: a run that began before keeps nothing and writes no file


def clear():
    global _generation
    with _lock:
        _generation += 1
        _state.clear()
        _partial.clear()
        _threads.clear()                       # (a run going on now sees the new generation, stops, keeps nothing)


def table(dev, start=True):
    """The tuned sizes in use on this device ({'single': {band: S}, 'batch': {...}}), or None (the rule). The first
    call loads a saved table; without one, it starts the background tuning (EGJ_TUNE=background) or tunes now."""
    if getattr(_tl, "measuring", False):
        return None                          # the tuner's own decodes: the candidate given by chunk_bits, or the rule
    m = mode()
    if m == "off":
        return None                          # (even after egj.tune(): off is the fixed rule)
    s = _state.get(dev)
    if s is not None:
        return s
    with _lock:
        s = _state.get(dev)
        if s is None:
            saved = _load(dev)
            if saved is not None:
                s = _state[dev] = saved
                return s
    if not start:
        return _partial.get(dev)
    if m == "now":
        tune(dev)
        return _state.get(dev)
    with _lock:
        if dev not in _threads:
            t = _threads[dev] = threading.Thread(target=_background, args=(dev,), name="exact-gpu-jpeg tune",
                                                 daemon=True)
            t.start()
    return _partial.get(dev)


_partial = {}              # device id -> the bands measured so far by the background tuning (used at once)


# ------------------------------------------------------------------------------------------------- the images
def _images(dev, budget):
    """[(mp, variant, data, ne)] of the built-in set, made on the GPU; sizes over the memory budget are skipped."""
    import cupy as cp
    import numpy as np
    from . import encode
    from ._header import parse
    out, skipped = [], []
    rng = np.random.default_rng(20261204)
    for mp in SIZES_MP:
        w = int(round((mp * 1e6 * 1.5) ** 0.5 / 16)) * 16
        h = int(round(w / 1.5 / 16)) * 16
        if w * h * 3 * 6 > budget:               # (the image, its encode and its decode at once, with room)
            skipped.append(f"{mp:g} MP (GPU memory)")
            continue
        for vi, (q, sub, amp) in enumerate(VARIANTS):
            low = cp.asarray(rng.integers(0, 256, (h // 16 + 1, w // 16 + 1, 3), dtype=np.uint8))
            img = cp.repeat(cp.repeat(low, 16, axis=0), 16, axis=1)[:h, :w]
            noise = cp.random.default_rng(int(rng.integers(1 << 30))).integers(-amp, amp + 1, img.shape, dtype=cp.int16)
            img = cp.clip(img.astype(cp.int16) + noise, 0, 255).astype(cp.uint8)
            data = encode(img, quality=q, subsampling=sub, device=dev)
            del img, low, noise
            out.append((mp, vi, data, len(data) - parse(data).scan_start))
    cp.get_default_memory_pool().free_all_blocks()
    return out, skipped


# ---------------------------------------------------------------------------------------------- the measuring
class _Cancelled(Exception):
    """egj.tune() was called while the background measurement ran: it stops, and tune() measures."""


class _Overlap(Exception):
    """The caller decoded or encoded during a slice: its timings are not kept."""


def _rule_single(ne, dev):
    from . import _decoder
    return _decoder.chunking(ne, dev, kind="rule")[0]


class _Unavailable(Exception):
    """A decode of the tuner's was declined (GPU memory held by the caller's decodes, out of memory, the GPU path
    off): nothing is known about the candidate; the slice is measured again later, like an overlapped one."""


def _confirm(rule, tuned, rate):
    """The side-by-side check of a choice: CONFIRM_ROUNDS rounds of rule() and tuned(), interleaved, the order
    alternating. rate: the values are images/s (else seconds). Kept only when the choice's median beats the rule's by
    more than GAIN and more than the noise: the larger spread (max - min over the median) of the two sides."""
    rs, ts = [], []
    for k in range(CONFIRM_ROUNDS):
        if k % 2 == 0:
            rs.append(rule())
            ts.append(tuned())
        else:
            ts.append(tuned())
            rs.append(rule())
    mr, mt = statistics.median(rs), statistics.median(ts)
    gain = (mt / mr - 1) if rate else (mr / mt - 1)
    noise = max((max(v) - min(v)) / statistics.median(v) for v in (rs, ts))
    kept = gain > max(GAIN, noise)
    unit, f = ("images/s", lambda x: round(x, 1)) if rate else ("ms", lambda x: round(x * 1e3, 3))
    why = (f"side by side, {CONFIRM_ROUNDS} interleaved rounds: {100 * gain:+.1f}% against the rule, noise "
           f"{100 * noise:.1f}%: " + ("kept" if kept else f"not more than the noise and {100 * GAIN:.0f}%, the rule "
                                                            f"stays"))
    return dict(kept=kept, gain=round(gain, 4), noise=round(noise, 4), why=why, unit=unit,
                rule=[f(x) for x in rs], tuned=[f(x) for x in ts])


def _check_same(dev, got, want, what):
    """The pixels of a candidate against the rule's. A missing image (a declined decode) says nothing about the
    pixels: _Unavailable. Only two images that differ turn the GPU path off."""
    import cupy as cp
    if got is None or want is None:
        raise _Unavailable(what)
    if got.shape != want.shape or not bool(cp.array_equal(got, want)):
        from . import _selfcheck
        why = f"the tuner: {what} gave other pixels than the rule's chunk size"
        _selfcheck._off(dev, f"self-check failed on {_selfcheck.gpu_name(dev)}: {why}")
        raise RuntimeError(why)


def _time_single(dec, data, S):
    """The whole decode, wall time, waited for: on a card whose host is the limit (the RTX 5090) a size that makes
    the Huffman stage's GPU time 23-30% shorter made one-at-a-time decodes 9% slower, so the GPU stage alone is not
    the measure."""
    dec.S = S
    t0 = time.perf_counter()
    img = dec.decode(data)
    dec.stream.synchronize()
    return time.perf_counter() - t0, img


def _search(measure, start, valid):
    """The size with the least time: start, x2 and /2, then on while it gains more than GAIN. measure(S) -> seconds
    (or None: not a valid candidate). Returns (best S, its time, the start's time, {S: time})."""
    seen = {}

    def m(S):
        if S not in seen:
            seen[S] = measure(S) if valid(S) else None
        return seen[S]
    t0 = m(start)
    best, bt = start, t0
    if t0 is None:                              # (the rule's own size not measurable: nothing to compare with)
        return best, None, None, seen
    for step in (2, 0.5):
        S = int(start * step)
        while S in CANDIDATES:
            t = m(S)
            if t is None or t > bt * (1 - GAIN):
                break
            best, bt = S, t
            S = int(S * step)
        if best != start:
            break
    return best, bt, t0, seen


def _measure_single(dev, dec, imgs, b, refs, activity0):
    """One band of the single-image table: (S, gain, detail, confirmation) or None when the band has no image. The
    decoder's chunk size is set back however it ends."""
    try:
        return _measure_single_at(dev, dec, imgs, b, refs, activity0)
    finally:
        dec.S = None


def _measure_single_at(dev, dec, imgs, b, refs, activity0):
    from . import _route
    mine = [x for x in imgs if band(SINGLE_BANDS, x[3]) == b]
    if not mine:
        return None
    start = _rule_single(mine[0][3], dev)
    ref_out = {}
    for x in mine:                                  # the rule's output of each image: the reference
        dec.S = None
        ref_out[id(x)] = dec.decode(x[2])
        if x[0] <= 4 and refs is not None:
            refs(x[2], ref_out[id(x)])

    def measure(S):
        tot = 0.0
        for x in mine:
            ts = []
            for _ in range(REPS):
                t, img = _time_single(dec, x[2], S)
                _check_same(dev, img, ref_out[id(x)], f"one image at {S}-bit chunks")
                ts.append(t)
            tot += sorted(ts)[REPS // 2]
            if _route.activity != activity0:
                raise _Overlap()
        return tot
    best, bt, t0, seen = _search(measure, start, lambda S: True)
    gain = (t0 - bt) / t0 if t0 and bt is not None else 0.0
    conf = None
    if best != start and gain >= GAIN:              # the choice against the rule, side by side
        conf = _confirm(lambda: measure(start), lambda: measure(best), rate=False)
        gain = conf["gain"] if conf["kept"] else 0.0
    dec.S = None
    return best, gain, {str(k): round(v * 1e3, 3) for k, v in seen.items() if v is not None}, conf


def _measure_batch(dev, dec, sets, b, activity0):
    """One band of the batch table, on the band's own set (FLOW_SETS: files of that size, one call). The decoder's
    chunk size is set back however it ends."""
    try:
        return _measure_batch_at(dev, dec, sets, b, activity0)
    finally:
        dec.S = None


def _measure_batch_at(dev, dec, sets, b, activity0):
    from . import _route
    files = sets.get(b)
    if not files:
        return None
    total = sum(len(f) for f in files)
    from . import _decoder
    start = _decoder.chunking(total, dev, kind="rule")[0]
    dec.S = None
    ref = dec.decode_batch(files)
    if any(r is None for r in ref):
        raise _Unavailable("the batch reference decode")

    def measure(S):
        dec.S = S
        ts = []
        for _ in range(REPS):
            t = time.perf_counter()
            got = dec.decode_batch(files)
            dec.stream.synchronize()
            ts.append(time.perf_counter() - t)
            for g, r in zip(got, ref):
                _check_same(dev, g, r, f"a batch at {S}-bit chunks")
            if dec.stats.get("batched") != len(files):
                return None                           # (not a candidate that keeps the set together)
        if _route.activity != activity0:
            raise _Overlap()
        return sorted(ts)[REPS // 2]
    best, bt, t0, seen = _search(measure, start, lambda S: True)
    dec.S = None
    return best, (t0 - bt) / t0 if t0 and bt is not None else 0.0, {str(k): round(v * 1e3, 3) for k, v in seen.items()
                                                                     if v is not None}, None   # (confirmed with the
    #                                                                                            band's flow choice)


def _reference_check(dev):
    """For images up to 4 MP: the rule's GPU output against libjpeg-turbo (simplejpeg), when installed."""
    try:
        import simplejpeg
    except ImportError:
        return None

    def check(data, img):
        want = simplejpeg.decode_jpeg(data, colorspace="RGB", fastdct=False, fastupsample=False)
        import numpy as np
        if img is None or not np.array_equal(img.get(), want):
            from . import _selfcheck
            why = "the tuner: a generated image differs from libjpeg-turbo"
            _selfcheck._off(dev, f"self-check failed on {_selfcheck.gpu_name(dev)}: {why}")
            raise RuntimeError(why)
    return check


def _slices(dev):
    """The work, as slices: ('single', band) for every band, then for each batch band ('batch', band), ('flow', band)
    and ('confirm', band): the band's batch and flow choices together, side by side with the rule, right after they
    are measured (a run over its time budget loses whole bands, not every band's confirmation)."""
    assert BATCH_BANDS == FLOW_BANDS
    return ([("single", b) for b in range(len(SINGLE_BANDS) + 1)]
            + [(kind, b) for b in range(len(FLOW_BANDS) + 1) for kind in ("batch", "flow", "confirm")])


def _flow_sets(dev, budget):
    """{band: [files]} of FLOW_SETS (generated, as _images), each set in the band of its median image."""
    import cupy as cp
    import numpy as np
    from . import encode
    from ._header import parse
    out = {}
    rng = np.random.default_rng(11)
    for n, mp, vi in FLOW_SETS:
        q, sub, amp = VARIANTS[vi]
        w = int(round((mp * 1e6 * 1.5) ** 0.5 / 16)) * 16
        h = int(round(w / 1.5 / 16)) * 16
        if n * w * h * 3 * 4 > budget:
            continue
        files = []
        for k in range(n):
            low = cp.asarray(rng.integers(0, 256, (h // 16 + 1, w // 16 + 1, 3), dtype=np.uint8))
            img = cp.repeat(cp.repeat(low, 16, axis=0), 16, axis=1)[:h, :w]
            noise = cp.random.default_rng(1000 + k).integers(-amp, amp + 1, img.shape, dtype=cp.int16)
            files.append(encode(cp.clip(img.astype(cp.int16) + noise, 0, 255).astype(cp.uint8), quality=q,
                                subsampling=sub, device=dev))
        nes = sorted(len(f) - parse(f).scan_start for f in files)
        out.setdefault(band(FLOW_BANDS, nes[len(nes) // 2]), files)
    cp.get_default_memory_pool().free_all_blocks()
    return out


def _rate(decs, files, n, activity0, S=None, k=None):
    """images/s of decode_batch(files) on decs[:n], one thread each, for CELL_S: chunk size S (None: the rule) and
    sets of k (None: as many as fit); the decoders are set back after."""
    from . import _route
    for d in decs[:n]:
        d.S, d.set_images = S, k
    counts = [0] * n
    err = []
    stop = time.perf_counter() + CELL_S

    def body(j):
        _tl.measuring = _route._tl.measuring = True     # (thread-local: this thread's decodes are the tuner's)
        try:
            d = decs[j]
            while time.perf_counter() < stop:
                got = d.decode_batch(files)
                d.stream.synchronize()
                if any(g is None for g in got):      # (a declined decode: the run says nothing; measured again later)
                    raise _Unavailable("a decode of a timed run")
                counts[j] += len(got)
        except Exception as e:                   # noqa: BLE001
            err.append(e)
    t0 = time.perf_counter()
    try:
        ts = [threading.Thread(target=body, args=(j,)) for j in range(n)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
    finally:
        for d in decs[:n]:
            d.S, d.set_images = None, None
    el = time.perf_counter() - t0
    if err:
        raise err[0]
    if _route.activity != activity0:
        raise _Overlap()
    return sum(counts) / el


def _confirm_flow(dev, decs, files, activity0, rule_flight, S, k, flight):
    """The band's choices together (chunk size S, sets of k, flight decodes in flight; None: the rule's) against the
    rule (its chunk size, whole calls, its in-flight count), side by side in whole decode_batch calls (_confirm)."""
    for d in decs:
        d.S, d.set_images = None, None
    ref = decs[0].decode_batch(files)
    if any(r is None for r in ref):
        raise _Unavailable("the confirmation's reference decode")
    decs[0].S, decs[0].set_images = S, k
    try:
        got = decs[0].decode_batch(files)
    finally:
        decs[0].S, decs[0].set_images = None, None
    for g, r in zip(got, ref):
        _check_same(dev, g, r, f"a batch at {S}-bit chunks in sets of {k}")
    del got, ref
    nr = min(rule_flight, len(decs))
    nt = min(flight or rule_flight, len(decs))
    return _confirm(lambda: _rate(decs, files, nr, activity0),
                    lambda: _rate(decs, files, nt, activity0, S=S, k=k), rate=True)


def _measure_flow(dev, decs, files, activity0, rule_flight):
    """(set size, in flight, gain over the rule, {cell: images/s}) for one band: every cell of SET_SIZES x FLIGHTS
    (and the rule's: whole calls as one set, its in-flight count), each a CELL_S run of decode_batch(files) on that
    many Decoders on as many threads; the top 3 measured again; the smallest set and fewest in flight within GAIN of
    the best. Every first call of a cell is compared with the rule's output."""
    import cupy as cp
    from . import _route
    for d in decs:
        d.S, d.set_images = None, None
    ref = decs[0].decode_batch(files)
    if any(r is None for r in ref):
        raise _Unavailable("the flow reference decode")
    n = len(files)

    checked = set()

    def cell(k, S):
        if k not in checked:                          # the output depends on the set size, not on the count
            decs[0].set_images = k
            try:
                got = decs[0].decode_batch(files)
            finally:
                decs[0].set_images = None
            for g, r in zip(got, ref):
                _check_same(dev, g, r, f"a batch in sets of {k}")
            del got
            checked.add(k)
        return _rate(decs, files, S, activity0, k=k)
    rates = {}
    for S in FLIGHTS:
        for k in SET_SIZES:
            if k <= n:
                rates[(k, S)] = cell(k, S)
    base_key = (n, rule_flight)
    base = rates.get(base_key) or cell(n, min(rule_flight, len(decs)))
    top = sorted(rates, key=rates.get, reverse=True)[:3]
    for key_ in top:                                  # measured twice more: the median of the three runs
        rates[key_] = sorted((rates[key_], cell(*key_), cell(*key_)))[1]
    best = max(rates.values())
    fastest = max(rates, key=rates.get)
    k, S = min((c for c in rates if rates[c] >= best * (1 - GAIN)), key=lambda c: (c[1], c[0]))
    for d in decs:
        d.set_images = None
    times = {f"{c[0]} a set x {c[1]}": round(v, 1) for c, v in sorted(rates.items())}
    times["fastest"] = f"{fastest[0]} a set x {fastest[1]}: {best:.0f} images/s"
    if (k, S) != fastest:                       # the tie-break, kept for the log line and the report
        times["chosen"] = (f"{k} a set x {S}: {rates[(k, S)]:.0f} images/s, within {100 * GAIN:.0f}% of the fastest:"
                           f" fewer in flight, then smaller sets")
    return k, S, rates[(k, S)] / base - 1 if base else 0.0, times


IDLE_GIVE_UP_S = 600.0    # a background run whose caller is never idle this long stops (nothing saved; it tries again
#                           in the next process)
TRIES = 3                 # a slice overlapped (or declined) this many times is left out (and the run is not saved)


def _wait_idle(dev, background, gen=None):
    """Background: wait until the caller has been idle IDLE_S (never measure under its load); _Cancelled when
    egj.tune() takes over, clear_settings() was called, the interpreter is ending, or the caller was never idle for
    IDLE_GIVE_UP_S."""
    from . import _route
    if not background:
        return
    t_end = time.perf_counter() + IDLE_GIVE_UP_S

    def stop():
        return dev in _cancel or _route._stop or (gen is not None and gen != _generation)
    while _route._inflight or time.perf_counter() - _route._last_activity < IDLE_S:
        if stop() or time.perf_counter() > t_end:
            raise _Cancelled()
        time.sleep(0.01)
    if stop():
        raise _Cancelled()


def _run(dev, background, gen=None):
    """Measure every band; returns the entry. In the background, each slice (and the making of the test images)
    waits for the caller to be idle, and a slice the caller's work overlapped, or whose decodes were declined, is
    measured again later (TRIES a slice). BUDGET_S counts the measuring, not the waiting. entry["complete"] is False
    when a band was left out: such a table is used by this process and not saved."""
    import cupy as cp
    from . import Decoder, _route, _selfcheck
    t_start = time.perf_counter()
    measuring_s = 0.0
    entry = dict(single={}, batch={}, sets={}, flight={}, gains={}, times_ms={}, skipped=[], confirm={},
                 measured=time.strftime("%Y-%m-%d %H:%M"),
                 schema=SCHEMA, key=key(dev))
    _tl.measuring = True
    _route._tl.measuring = True                 # the tuner's own decodes are not the caller's activity
    try:
        with cp.cuda.Device(dev):
            _wait_idle(dev, background, gen)
            budget = _selfcheck.budget(dev)
            _log(f"{_selfcheck.gpu_name(dev)}: making the test images")
            imgs, skipped = _images(dev, budget)
            entry["skipped"] = skipped
            dec = Decoder(device=dev)
            refs = _reference_check(dev)
            flows = _flow_sets(dev, budget)
            from . import _decoder
            rule_flight = _decoder.suggested_in_flight(dev, rule=True)
            decs = [dec] + [Decoder(device=dev) for _ in range(max(max(FLIGHTS), rule_flight) - 1)]
            for kind, b in _slices(dev):
                if background and dev in _cancel:
                    raise _Cancelled()
                name = band_names({"single": SINGLE_BANDS, "batch": BATCH_BANDS, "flow": FLOW_BANDS,
                                   "confirm": FLOW_BANDS}[kind])[b]
                if kind == "confirm" and not (b in entry["batch"] or b in entry["sets"] or b in entry["flight"]):
                    continue                               # (nothing chosen for the band: the rule, nothing to confirm)
                for attempt in range(TRIES + 1):
                    if attempt == TRIES:
                        entry["skipped"].append(f"{kind} {name} (the caller was busy, or decodes were declined, "
                                                f"{TRIES} times)")
                        break
                    _wait_idle(dev, background, gen)
                    if measuring_s > BUDGET_S:
                        entry["skipped"].append(f"{kind} {name} (time budget)")
                        break
                    cp.get_default_memory_pool().free_all_blocks()    # each band from a clean pool (the blocks
                    t0 = time.perf_counter()                           # of the band before, 100 MP images among
                    _log(f"{kind} {name}: measuring")                  # them, made the 1070 page at 16 MP)
                    try:
                        if kind == "confirm":
                            r = _confirm_flow(dev, decs, flows[b], _route.activity, rule_flight,
                                              entry["batch"].get(b), entry["sets"].get(b), entry["flight"].get(b))
                        elif kind == "flow":
                            r = (_measure_flow(dev, decs, flows[b], _route.activity, rule_flight) if b in flows
                                 else None)
                        else:
                            r = (_measure_single(dev, dec, imgs, b, refs, _route.activity) if kind == "single"
                                 else _measure_batch(dev, dec, flows, b, _route.activity))
                    except (_Overlap, _Unavailable) as e:
                        measuring_s += time.perf_counter() - t0
                        _log(f"{kind} {name}: " + ("the caller was busy" if isinstance(e, _Overlap)
                                                   else "a decode was declined") + ", again later")
                        time.sleep(0.2)
                        continue
                    took = time.perf_counter() - t0
                    measuring_s += took
                    if r is None:
                        _log(f"{kind} {name}: no test image in this band ({took:.2f} s)")
                        break
                    if kind == "confirm":
                        entry["confirm"][f"batch {name}"] = r
                        chosen = ((f"{entry['batch'][b]}-bit chunks" if b in entry["batch"] else "the rule's chunks")
                                  + f", sets of {entry['sets'].get(b) or 'all'}, "
                                  f"{entry['flight'].get(b) or rule_flight} in flight")
                        if r["kept"]:
                            with _lock:              # (in use from now on, in this process)
                                p = _partial.setdefault(dev, dict(single={}, batch={}, source="tuning"))
                                for field in ("batch", "sets", "flight"):
                                    if b in entry[field]:
                                        p.setdefault(field, {})[b] = entry[field][b]
                        else:
                            for field in ("batch", "sets", "flight"):
                                entry[field].pop(b, None)
                        _log(f"batch {name}: {chosen}: {r['why']} ({took:.2f} s)")
                        break
                    if kind == "flow":
                        k, S, gain, times = r
                        entry["times_ms"][f"flow {name} (images/s)"] = times
                        entry["gains"][f"flow {name}"] = round(gain, 3)
                        if gain >= GAIN:
                            entry["sets"][b], entry["flight"][b] = k, S   # (used once confirmed)
                        _log(f"flow {name}: " + (f"sets of {k}, {S} in flight, {100 * gain:.0f}% more images/s than the "
                                                 f"rule (to be confirmed)" if gain >= GAIN else "the rule stays")
                             + f"; fastest {times['fastest']}" + (f"; chose {times['chosen']}" if "chosen" in times else "")
                             + f" ({took:.2f} s)")
                        break
                    S, gain, times, conf = r
                    candidate = S
                    if conf is not None:
                        entry["confirm"][f"{kind} {name}"] = conf
                    if gain < GAIN:
                        S = None                       # (the rule stays)
                    entry["times_ms"][f"{kind} {name}"] = times
                    entry["gains"][f"{kind} {name}"] = round(gain, 3)
                    if S is not None:
                        entry[kind][b] = S
                    if kind == "single" and S is not None:   # (a batch choice waits for its band's confirmation)
                        with _lock:
                            p = _partial.setdefault(dev, dict(single={}, batch={}, source="tuning"))
                            p[kind][b] = S
                    _log(f"{kind} {name}: " + (f"{S}-bit chunks, {100 * gain:.0f}% faster than the rule"
                                               + (" (to be confirmed)" if kind == "batch" else "") if S
                                               else f"{candidate}-bit chunks" if conf is not None
                                               else "the rule stays")
                         + (f"; {conf['why']}" if conf is not None else "") + f" ({took:.2f} s)")
                    break
            for b, name in enumerate(band_names(FLOW_BANDS)):   # a choice whose band was not confirmed: the rule
                if f"batch {name}" not in entry["confirm"] and any(b in entry[f] for f in ("batch", "sets", "flight")):
                    entry["confirm"][f"batch {name}"] = dict(
                        kept=False, why=f"not confirmed side by side (left out: the time budget, or the caller busy "
                                        f"or decodes declined {TRIES} times): the rule stays")
                    _log(f"batch {name}: {entry['confirm'][f'batch {name}']['why']}")
                    for field in ("batch", "sets", "flight"):
                        entry[field].pop(b, None)
    finally:
        _tl.measuring = False
        _route._tl.measuring = False
    entry["seconds"] = round(time.perf_counter() - t_start, 2)
    entry["measuring_seconds"] = round(measuring_s, 2)
    entry["complete"] = not any("time budget" in x or "times)" in x for x in entry["skipped"])
    return entry


def _keep(dev, entry, gen):
    """Use the entry in this process; save it only when complete, and only if clear_settings() did not come
    between (a table with bands left out would stop every later process from measuring them)."""
    with _lock:
        if gen != _generation:
            return False
        _state[dev] = dict(entry, source="tuned")
        _partial.pop(dev, None)
    if entry.get("complete", True):
        _save(dev, entry)
    else:
        _log("not saved: bands were left out (" + "; ".join(entry["skipped"]) + "); the next process measures again")
    return True


def tune(dev, force=False):
    """Measure every band now (blocking) and keep the result; returns it. force=False: a table measured or saved
    before is used (a failed or incomplete one is measured again)."""
    if not force:
        s = _state.get(dev) or _load(dev)
        if s is not None and s.get("source") in ("saved", "tuned") and s.get("complete", True):
            _state[dev] = s
            return s
    t = _threads.get(dev)
    if t is not None and t.is_alive() and t is not threading.current_thread():
        _cancel.add(dev)
        t.join(60)
    gen = _generation
    with _run_lock:
        _cancel.discard(dev)
        entry = _run(dev, background=False)
    _keep(dev, entry, gen)
    _log(f"done in {entry['seconds']} s")
    return _state.get(dev, dict(entry, source="tuned"))


def _background(dev):
    gen = _generation
    try:
        with _run_lock:
            if _state.get(dev) is not None and _state[dev].get("source") in ("tuned", "saved"):
                return                          # (egj.tune() measured meanwhile)
            entry = _run(dev, background=True, gen=gen)
    except _Cancelled:
        _log("background measurement stopped (egj.tune(), clear_settings(), the caller never idle, or the end of "
             "the process)")
        return
    except Exception as e:                       # noqa: BLE001 - the rule stays; device_report says why
        with _lock:
            _state[dev] = dict(single={}, batch={}, source="failed", why=f"{type(e).__name__}: {e}")
        _log(f"gave up: {type(e).__name__}: {e}")
        return
    if _keep(dev, entry, gen):
        _log(f"done in {entry['seconds']} s")


def _sources(dev, s):
    """Every value the library uses that the tuner can set, with its source: pinned (and by what), measured (in this
    process), cached (the settings file), or default (the fixed rule)."""
    from . import _decoder
    src = {"tuned": "measured", "saved": "cached", "tuning": "measured"}.get((s or {}).get("source"), None)
    off = mode() == "off"
    out = {}
    conf = (s or {}).get("confirm", {})

    def rule_why(k):                            # the rule, and why when a choice lost the side-by-side run
        c = None if off else conf.get(k)
        return "default (the fixed rule)" + (f": {c['why']}" if isinstance(c, dict) and not c.get("kept") else "")
    pin_bits = os.environ.get("EGJ_CHUNK_BITS") and "pinned (EGJ_CHUNK_BITS)"
    pin_shift = os.environ.get("EGJ_CHUNK_SHIFT") and "pinned (EGJ_CHUNK_SHIFT)"
    for kind, edges, rule_ne in (("single", SINGLE_BANDS, None), ("batch", BATCH_BANDS, None)):
        names = band_names(edges)
        lo = [0] + list(edges)
        for b, name in enumerate(names):
            ne = max(1, lo[b])
            got = None if off else (s or {}).get(kind, {}).get(b)
            if pin_bits or pin_shift:
                v, where = _decoder.chunking(ne, dev, kind="rule")[0], pin_bits or pin_shift
            elif got:
                v, where = got, src
            else:
                v, where = _decoder.chunking(ne, dev, kind="rule")[0], rule_why(f"{kind} {name}")
            out[f"{kind} chunk bits, {name}"] = dict(value=v, source=where)
    pin_set = env_int("EGJ_SET_IMAGES", 0, 1, 1024) or None
    pin_flight = env_int("EGJ_IN_FLIGHT", 0, 1, 64) or None
    for b, name in enumerate(band_names(FLOW_BANDS)):
        k = None if off else (s or {}).get("sets", {}).get(b)
        f = None if off else (s or {}).get("flight", {}).get(b)
        out[f"batch set images, {name}"] = (dict(value=int(pin_set), source="pinned (EGJ_SET_IMAGES; "
                                                 "Decoder.set_images pins one decoder)") if pin_set
                                            else dict(value=k, source=src) if k
                                            else dict(value="as many as fit", source="default" + rule_why(
                                                f"batch {name}")[len("default (the fixed rule)"):]))
        out[f"in flight, {name}"] = (dict(value=int(pin_flight), source="pinned (EGJ_IN_FLIGHT)") if pin_flight
                                     else dict(value=f, source=src) if f
                                     else dict(value=_decoder.suggested_in_flight(dev, rule=True),
                                               source="default (the rule)" + rule_why(
                                                   f"batch {name}")[len("default (the fixed rule)"):]))
    return out


def report(dev):
    """For device_report()."""
    pinned = [v for v in ("EGJ_CHUNK_BITS", "EGJ_CHUNK_SHIFT", "EGJ_SET_IMAGES", "EGJ_IN_FLIGHT") if os.environ.get(v)]
    s = _state.get(dev) or _partial.get(dev)
    r = dict(mode=mode(), pinned_by=pinned or None, key=key(dev))
    if mode() == "off":
        r["state"] = "off: the fixed rule (EGJ_TUNE=off)"
    elif s is None:
        r["state"] = "not measured yet: the fixed rule"
    else:
        r["state"] = {"saved": "measured earlier (settings file)", "tuned": "measured in this process",
                      "tuning": "being measured: the bands done so far are in use",
                      "failed": f"gave up: {s.get('why')}"}.get(s.get("source"), s.get("source"))
        names_s, names_b = band_names(SINGLE_BANDS), band_names(BATCH_BANDS)
        r["single"] = {names_s[b]: S for b, S in sorted(s.get("single", {}).items())}
        r["batch"] = {names_b[b]: S for b, S in sorted(s.get("batch", {}).items())}
        names_f = band_names(FLOW_BANDS)
        r["sets_and_in_flight"] = {names_f[b]: dict(set_images=k, in_flight=s.get("flight", {}).get(b))
                                   for b, k in sorted(s.get("sets", {}).items())}
        for k in ("gains", "confirm", "times_ms", "skipped", "seconds", "measured"):
            if k in s:
                r[k] = s[k]
    try:
        r["values"] = _sources(dev, s)
    except Exception as e:                     # noqa: BLE001 (a report must not raise)
        r["values"] = f"not available ({type(e).__name__}: {e})"
    return r

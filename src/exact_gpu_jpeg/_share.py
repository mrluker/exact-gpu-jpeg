"""One GPU memory budget per device for the whole process, shared by every Decoder.

Each decode plans its peak GPU memory before it allocates anything, against a budget of 90% of the GPU memory that
is free (plus what CuPy's pool holds). That budget was each decoder's own: two Decoders on two threads both saw
the same free memory and planned with all of it. When the card's memory is short, the two together can ask for more
than there is; Linux raises (the decode falls back), and Windows pages GPU memory out to system RAM, without a word.
Seen inside the tuner, whose test images held part of a GTX 1070's 8 GB: two decoders of 6 MP images ran 13 times
slower than one (16 against 209 images/s). A plain program with the card to itself did not show it (32 6 MP
quality 95 4:4:4 images: one decoder 261 images/s, two 326 with the shared budget off and 328 with it on, medians of
three rounds); the budget is a safeguard for programs whose own data shares the card.

Now a decode reserves what it plans to use from one per-device budget before it allocates, and gives it back when
its GPU work has concluded. The budget is measured afresh whenever nothing is reserved (so the memory the caller
holds, its images, is counted out), and kept while something is. A decode that needs more than is left waits for
the others to give back (WAIT_S at most; then it is declined, and decode() falls back to the CPU decoder); a batch
plans its sets within what is left instead of waiting, unless less is left than its largest image needs. When a
decode gets less than it would have alone, one line says so on stderr, the first time in a process
(EGJ_SHARE_LOG=0: never), and the decoder's stats count it ("memory_shared"). Decoder(max_gpu_bytes=) is a budget of
that decoder's own, outside the shared one, as before.
"""
from __future__ import annotations

import os
import sys
import threading
import time

WAIT_S = 30.0
_cond = threading.Condition()
_held = {}                 # device id -> bytes reserved now
_cap = {}                  # device id -> the budget, measured when nothing was reserved
_parked = {}               # device id -> bytes of _held reserved by queued decode_async jobs (see acquire)
_logged = set()


def enabled():
    """EGJ_SHARE=0 turns the shared budget off (each decoder plans with all the free memory, as before): for A/B
    measurements only."""
    return os.environ.get("EGJ_SHARE", "1") != "0"


def _cap_now(dev, h):
    """The budget: measured again whenever nothing is reserved (programs and tests change the free memory between
    calls), else the last one."""
    if h == 0 or dev not in _cap:
        _cap[dev] = _measure(dev)
    return _cap[dev]


def _measure(dev):
    from . import _selfcheck
    return _selfcheck.budget(dev)


def held(dev):
    return _held.get(dev, 0)


def acquire(dev, want, least=None, wait_s=None):
    """Reserve between `least` (default: want) and `want` bytes on device dev: (granted bytes, budget, held by the
    others when granted), or (None, budget, held) when even `least` is more than the budget, or when the others
    did not give back enough within wait_s."""
    least = want if least is None else min(least, want)
    t_end = time.monotonic() + (WAIT_S if wait_s is None else wait_s)
    with _cond:
        while True:
            h = _held.get(dev, 0)
            cap = _cap_now(dev, h)
            if least > cap:
                return None, cap, h
            if cap - h >= least:
                g = min(want, cap - h)
                _held[dev] = h + g
                r = g, cap, h
                break
            if cap - (h - _parked.get(dev, 0)) >= least:
                # What is short is held by queued decode_async jobs, which only their caller can conclude, often
                # the very thread that waits here (decode_async on several Decoders in turn): waiting would stall
                # 30 s an image. The decode goes ahead, as it did before the budget was shared.
                _held[dev] = h + least
                r = least, cap, h
                break
            left = t_end - time.monotonic()
            if left <= 0:
                return None, cap, h
            _cond.wait(min(left, 0.5))
    try:
        _room(dev, r[0])                       # (outside the lock: a free waits for the GPU, others need not)
    except BaseException:
        release(dev, r[0])
        raise
    return r


def _room(dev, g):
    """The budget counts the blocks CuPy's pool holds as free; blocks of other sizes than the next arrays cannot be
    reused, so the pool grows past the card. Linux then fails the allocation (CuPy frees its blocks and tries again);
    Windows pages GPU memory to system RAM instead, and a GTX 1070 decoded 16 MP photos at 8 images/s instead of 270.
    So when a grant is more than the driver has free, the pool's unused blocks go back first (only then: doing it at
    every call costs 40% of the throughput in allocations). Called after the grant, without the lock (cudaFree waits
    for the device, as CuPy's own retry after an out-of-memory error relies on)."""
    try:
        from . import _selfcheck
        if _selfcheck.free_memory(dev) < g:
            import cupy as cp
            with cp.cuda.Device(dev):
                cp.get_default_memory_pool().free_all_blocks()
    except Exception:                          # noqa: BLE001 (best effort)
        pass


def release(dev, granted, parked=False):
    if not granted:
        return
    with _cond:
        _held[dev] = max(0, _held.get(dev, 0) - granted)
        if parked:
            _parked[dev] = max(0, _parked.get(dev, 0) - granted)
        _cond.notify_all()


def park(dev, granted):
    """A reservation now held by a queued decode_async job (given back by release(..., parked=True))."""
    with _cond:
        _parked[dev] = _parked.get(dev, 0) + granted
        _cond.notify_all()


def unpark(dev, granted):
    """The job's reservation goes back to its decoder (it is being concluded)."""
    with _cond:
        _parked[dev] = max(0, _parked.get(dev, 0) - granted)


def note_shared(dec, got, alone):
    """A decode got `got` bytes where it would have had `alone`: count it, and say so once per process."""
    dec.stats["memory_shared"] = dec.stats.get("memory_shared", 0) + 1
    dev = dec.device.id
    if dev in _logged or os.environ.get("EGJ_SHARE_LOG", "1") == "0":
        return
    _logged.add(dev)
    print(f"exact_gpu_jpeg: GPU memory is shared by this process's decoders: a decode on device {dev} planned within "
          f"{got >> 20} MB, not {alone >> 20} MB (other decodes hold the rest); its batches are split smaller, or it "
          f"waits. Fewer decoders in flight avoid this (egj.suggested_in_flight()). This line is printed once.",
          file=sys.stderr, flush=True)


def available(dev):
    """(bytes free to plan with now, the budget, held by others): for a batch that plans within what is left."""
    with _cond:
        h = _held.get(dev, 0)
        cap = _cap_now(dev, h)
        return max(0, cap - h), cap, h

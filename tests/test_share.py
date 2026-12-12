"""One GPU memory budget for the whole process (_share): two Decoders on two threads no longer each plan with all of
the free memory (they could together plan more than the card has; Windows pages GPU memory instead of failing,
which inside the tuner made two decoders of large images 13 times slower than one on a GTX 1070)."""
import threading
import time

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

import exact_gpu_jpeg as egj  # noqa: E402
from exact_gpu_jpeg import _share  # noqa: E402
from conftest import reference  # noqa: E402


def _big_set(n, w, h, seed=5):
    """n large photo-like JPEGs (quality 95, 4:4:4: about 3 MB each), made on the GPU."""
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n):
        low = cp.asarray(rng.integers(0, 256, (h // 16 + 1, w // 16 + 1, 3), dtype=np.uint8))
        img = cp.repeat(cp.repeat(low, 16, axis=0), 16, axis=1)[:h, :w]
        noise = cp.random.default_rng(k).integers(-10, 11, img.shape, dtype=cp.int16)
        out.append(egj.encode(cp.clip(img.astype(cp.int16) + noise, 0, 255).astype(cp.uint8), quality=95,
                              subsampling="444"))
    cp.get_default_memory_pool().free_all_blocks()
    return out


def _rate(decs, files, seconds=2.0):
    counts = [0] * len(decs)
    stop = time.perf_counter() + seconds
    errors = []

    def body(j):
        try:
            while time.perf_counter() < stop:
                got = decs[j].decode_batch(files)
                if any(g is None for g in got):                 # (checked in the main thread below: an assert
                    errors.append(decs[j].reasons)              # here would not fail the test)
                decs[j].stream.synchronize()
                counts[j] += len(files)
        except BaseException as e:                              # noqa: BLE001
            errors.append(e)
    t0 = time.perf_counter()
    ts = [threading.Thread(target=body, args=(j,)) for j in range(len(decs))]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert not errors, errors[:3]
    return sum(counts) / (time.perf_counter() - t0)


def test_two_decoders_share_one_budget(monkeypatch, capsys):
    files = _big_set(32, 3000, 2000)
    dev = cp.cuda.Device().id
    peak = [0]
    real = _share.acquire

    def watch(d, want, least=None, wait_s=None):
        r = real(d, want, least, wait_s)
        if r[0]:
            peak[0] = max(peak[0], r[2] + r[0])
            assert r[2] + r[0] <= r[1], r                 # never more reserved than the budget
        return r
    monkeypatch.setattr(_share, "acquire", watch)
    h0 = _share.held(dev)
    a, b = egj.Decoder(), egj.Decoder()
    for d in (a, b):                                      # warm, and the same pixels as libjpeg-turbo
        got = d.decode_batch(files[:4])
        assert all(np.array_equal(g.get(), reference(f)) for g, f in zip(got, files[:4]))
    one = _rate([a], files)
    two = _rate([a, b], files)
    assert two >= 0.5 * one, (one, two)                   # (no collapse: two decoders keep half of one's rate)
    assert _share.held(dev) == h0                          # everything given back
    got = a.decode_batch(files[:4])
    assert all(np.array_equal(g.get(), reference(f)) for g, f in zip(got, files[:4]))


def test_single_decodes_wait_for_their_share(monkeypatch):
    """A decode that needs more than the others left waits for them and then decodes (it is not oversubscribed)."""
    dev = cp.cuda.Device().id
    files = _big_set(2, 3000, 2000, seed=9)
    h0 = _share.held(dev)
    cap = _share.available(dev)[1]
    g = _share.acquire(dev, cap - (1 << 20))[0]           # another holder takes nearly all of it for 0.5 s
    assert g

    def give_back():
        time.sleep(0.5)
        _share.release(dev, g)
    t = threading.Thread(target=give_back)
    t.start()
    t0 = time.perf_counter()
    img = egj.Decoder().decode(files[0])
    waited = time.perf_counter() - t0
    t.join()
    assert img is not None and np.array_equal(img.get(), reference(files[0]))
    assert waited >= 0.4 and _share.held(dev) == h0
    monkeypatch.setattr(_share, "WAIT_S", 0.2)            # and one that waits too long is declined, saying why
    avail, cap, _ = _share.available(dev)                  # (measured again now: nothing is reserved)
    g = _share.acquire(dev, avail - (1 << 20))[0]
    try:
        d = egj.Decoder()
        assert d.decode(files[1]) is None and "held by other decodes" in d.reason
    finally:
        _share.release(dev, g)


def test_a_queued_decode_gives_its_reservation_back():
    """decode_async keeps its reservation until the job is concluded, and gives it back even if it never is."""
    import gc
    dev = cp.cuda.Device().id
    files = _big_set(2, 1600, 1200, seed=3)
    h0 = _share.held(dev)
    d = egj.Decoder()
    job = d.decode_async(files[0])
    assert _share.held(dev) > h0                           # held while queued
    assert np.array_equal(job.result().get(), reference(files[0]))
    assert _share.held(dev) == h0
    job = d.decode_async(files[1])                         # a job never concluded, then dropped with its decoder
    d._job = None
    del job, d
    gc.collect()
    assert _share.held(dev) == h0


def test_queued_async_jobs_do_not_make_a_decode_wait():
    """Audit H3: decode_async on several Decoders in turn, from one thread: the queued jobs' reservations can only
    be given back by that thread, so a decode does not wait for them (it went 30 s an image)."""
    dev = cp.cuda.Device().id
    files = _big_set(1, 1600, 1200, seed=4)
    h0 = _share.held(dev)
    avail, cap, _ = _share.available(dev)
    g = _share.acquire(dev, avail - (1 << 20))[0]           # as if queued jobs held nearly all of it
    _share.park(dev, g)
    try:
        t0 = time.perf_counter()
        img = egj.Decoder().decode(files[0])
        assert time.perf_counter() - t0 < 5 and img is not None
        assert np.array_equal(img.get(), reference(files[0]))
    finally:
        _share.release(dev, g, parked=True)
    assert _share.held(dev) == h0

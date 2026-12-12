"""Big cards (the RTX 5090 and A100 rental, 2026-12-04): a batch whose Huffman chunks would pass the chunk table's
limit is split into sets that fit, instead of going one by one silently; every image that does go one by one says
why; a decode whose quick passes did not settle at the card's short chunks is redone at the measured sizes (so
flat files coded with optimised tables decode on the GPU on any card); the CPU count reads the cgroup quota.
EGJ_CARD_SMS sizes the GTX 1070 as a bigger card, so all of this runs here."""
import io

import numpy as np
import pytest
from PIL import Image

cp = pytest.importorskip("cupy")

import exact_gpu_jpeg as egj  # noqa: E402
from exact_gpu_jpeg import _batch, _cpus, _decoder  # noqa: E402
from conftest import reference  # noqa: E402


def _photo(w, h, seed=1, **kw):
    a = np.random.default_rng(seed).integers(0, 256, (h // 8 + 1, w // 8 + 1, 3), dtype=np.uint8)
    b = io.BytesIO()
    Image.fromarray(a).resize((w, h), Image.BICUBIC).save(b, "JPEG", quality=90, **kw)
    return b.getvalue()


def test_card_sms_override(monkeypatch):
    dev = cp.cuda.Device().id
    per_sm = cp.cuda.Device(dev).attributes["MaxThreadsPerMultiProcessor"]
    monkeypatch.setenv("EGJ_CARD_SMS", "128")
    assert _decoder.card_resident(dev) == 128 * per_sm
    import math
    assert _decoder.card_shift(dev) == max(0, round(math.log2(128 * per_sm / _decoder.REF_RESIDENT)))
    assert egj.device_report()["work_sizing"]["simulated_sms"] == "128"
    monkeypatch.delenv("EGJ_CARD_SMS")
    real = cp.cuda.Device(dev).attributes["MultiProcessorCount"] * per_sm
    assert _decoder.card_resident(dev) == real              # nothing kept from the simulated card


def test_a_batch_over_the_chunk_limit_is_split_not_sent_one_by_one(monkeypatch):
    """The A100's cliff: 64 2 MP photos at 1024-bit chunks made 182,000 chunks, over the 131,072 one set holds,
    and the whole call went one by one (980 images/s instead of 6,663). Here the limit is made small instead."""
    files = [_photo(640, 480, seed=k) for k in range(16)]
    monkeypatch.setenv("EGJ_CHUNK_BITS", "512")
    per_file = max(8 * len(f) // 512 for f in files)
    monkeypatch.setattr(_batch, "MAX_CHUNKS", 4 * per_file + 40)   # four files a set (16 = 4 sets)
    dec = egj.Decoder()
    got = dec.decode_batch(files)
    assert dec.stats["batched"] == 16 and dec.stats["one_by_one"] == {}, dec.stats
    assert dec.batch_notes == [None] * 16
    for f, g in zip(files, got):
        assert np.array_equal(g.get(), reference(f))
    # a file that is over the limit by itself goes one by one, and says why
    monkeypatch.setattr(_batch, "MAX_CHUNKS", per_file // 2)
    got = dec.decode_batch(files[:3])
    assert dec.stats["batched"] == 0 and dec.batch_notes == [_batch.ONE_ALONE] * 3, dec.batch_notes
    assert all(np.array_equal(g.get(), reference(f)) for f, g in zip(files[:3], got))


def test_sets_are_even_so_no_image_is_left_alone(monkeypatch):
    """16 6 MP photos on the A100 made a set of 15 and one alone (a quarter of the images went one by one). Here 16
    files where 15 fit a set: two sets of 8, all batched."""
    files = [_photo(640, 480, seed=k) for k in range(16)]
    monkeypatch.setenv("EGJ_CHUNK_BITS", "512")
    per_file = max(8 * len(f) // 512 for f in files)
    monkeypatch.setattr(_batch, "MAX_CHUNKS", 15 * per_file + 15 * 4)
    seen = []
    real = _batch._queue_part

    def spy(dec, T, part, *a, **k):
        seen.append(len(part))
        return real(dec, T, part, *a, **k)
    monkeypatch.setattr(_batch, "_queue_part", spy)
    dec = egj.Decoder()
    got = dec.decode_batch(files)
    assert dec.stats["batched"] == 16 and dec.stats["one_by_one"] == {} and sorted(seen) == [8, 8], (seen, dec.stats)
    assert all(np.array_equal(g.get(), reference(f)) for f, g in zip(files, got))


def test_same_size_and_tables_other_quality_in_one_batch():
    """One encoder's qualities share its Huffman tables (one batch group) but not its quantisation tables: images of
    the same size at quality 90 and 75 in one batch each get their own (the batch caches geometry per size)."""
    files = []
    for k in range(6):
        a = np.random.default_rng(k).integers(0, 256, (61, 81, 3), dtype=np.uint8)
        b = io.BytesIO()
        Image.fromarray(a).resize((640, 480), Image.BICUBIC).save(b, "JPEG", quality=75 if k % 2 else 90)
        files.append(b.getvalue())
    dec = egj.Decoder()
    got = dec.decode_batch(files)
    assert dec.stats["batched"] == 6, dec.stats
    for f, g in zip(files, got):
        assert np.array_equal(g.get(), reference(f))


def test_one_by_one_reasons_reach_info():
    a, b = _photo(320, 240, seed=1), _photo(320, 240, seed=2)
    c = _photo(320, 240, seed=3, subsampling=0)             # other sampling factors: a group of one
    info = []
    imgs = egj.decode_batch([a, b, c], info=info)
    assert [i["one_by_one"] for i in info] == [None, None, _batch.ONE_TABLES], info
    assert all(i["path"] == "gpu" for i in info)
    assert all(np.array_equal(g.get(), reference(f)) for f, g in zip((a, b, c), imgs))


@pytest.mark.parametrize("sms", ["128", "256"])
def test_flat_optimised_files_decode_on_the_gpu_on_big_cards(corpus, redo_files, redos, monkeypatch, sms):
    """On the 5090 (card_shift 3: 512-bit chunks) these three files did not settle in the redo either and fell
    back to the CPU. The redo now uses the measured sizes, where they settle as on the 1070."""
    monkeypatch.setenv("EGJ_CARD_SMS", sms)
    assert _decoder.card_shift(cp.cuda.Device().id) >= 3
    dec = egj.Decoder()
    for name, data in redo_files:
        del redos[:]
        img = dec.decode(data)
        assert img is not None, (name, dec.reason)
        assert np.array_equal(img.get(), reference(data)), name
        assert redos and dec.stats["chunk_bits"] >= 1024, (name, dec.stats)
    got = dec.decode_batch([d for _, d in redo_files] * 2)
    assert all(g is not None for g in got), dec.reasons
    for (name, data), g in zip(redo_files * 2, got):
        assert np.array_equal(g.get(), reference(data)), name


def test_a_batch_that_does_not_settle_is_redone_at_the_measured_sizes(redo_files, monkeypatch):
    """The smallest flat file settles in a batch at the 1070's sizes; at a big card's short chunks it does not,
    and the set is redone once at the measured sizes instead of going one by one."""
    monkeypatch.setenv("EGJ_CARD_SMS", "256")
    dec = egj.Decoder()
    data = redo_files[0][1]
    got = dec.decode_batch([data] * 3)
    assert dec.stats["batched"] == 3 and dec.stats["sync_retries"] == 1, (dec.stats, dec.batch_notes)
    assert all(np.array_equal(g.get(), reference(data)) for g in got)


def _fake_cgroup(monkeypatch, files, proc):
    def read(path):
        if path == "/proc/self/cgroup":
            return proc
        if path in files:
            return files[path]
        raise FileNotFoundError(path)
    monkeypatch.setattr(_cpus, "_read", read)
    monkeypatch.delenv("EGJ_CPUS", raising=False)
    _cpus._reset()


def test_cpus_reads_the_cgroup_quota(monkeypatch):
    big = 120
    monkeypatch.setattr(_cpus.os, "cpu_count", lambda: big)
    monkeypatch.setattr(_cpus, "_affinity", lambda: (big, "os.sched_getaffinity"))
    try:
        _fake_cgroup(monkeypatch, {"/sys/fs/cgroup/cpu.max": "1275000 100000\n"}, "0::/\n")   # RunPod, v2
        assert _cpus.cpus_info()[0] == 12 and "cpu.max" in _cpus.cpus_info()[1]
        _fake_cgroup(monkeypatch, {"/sys/fs/cgroup/cpu,cpuacct/cpu.cfs_quota_us": "2720000\n",       # RunPod, v1
                                   "/sys/fs/cgroup/cpu,cpuacct/cpu.cfs_period_us": "100000\n"},
                     "4:cpu,cpuacct:/\n")
        assert _cpus.cpus() == 27
        _fake_cgroup(monkeypatch, {"/sys/fs/cgroup/cpu.max": "max 100000\n"}, "0::/\n")              # no limit
        assert _cpus.cpus() == big
        monkeypatch.setenv("EGJ_CPUS", "5")
        _cpus._reset()
        assert _cpus.cpus_info() == (5, "EGJ_CPUS")
    finally:
        _cpus._reset()
    assert egj.cpus() >= 1 and egj.device_report()["cpus"]["count"] == egj.cpus()


def test_an_interrupted_pipelined_call_leaves_no_slot_busy(monkeypatch):
    """Audit H2: an exception that leaves decode_batch with a set in flight (Ctrl-C) left its staging slot busy, and
    the next call of two sets turned the GPU path off ("no free batch staging slot" taken for a CUDA error)."""
    from exact_gpu_jpeg import _selfcheck
    files = [_photo(640, 480, seed=k) for k in range(6)]
    dec = egj.Decoder()
    dec.set_images = 2                                     # three sets: one is always in flight
    real = _batch._finish_part
    calls = [0]

    def interrupt(*a, **k):
        calls[0] += 1
        if calls[0] == 1:
            raise KeyboardInterrupt()
        return real(*a, **k)
    monkeypatch.setattr(_batch, "_finish_part", interrupt)
    with pytest.raises(KeyboardInterrupt):
        dec.decode_batch(files)
    monkeypatch.setattr(_batch, "_finish_part", real)
    got = dec.decode_batch(files)
    assert _selfcheck.failed(dec.device.id) is None and dec.stats["batched"] == 6, dec.stats
    assert all(np.array_equal(g.get(), reference(f)) for g, f in zip(got, files))


def test_set_images_over_the_limit_is_clamped():
    """Audit M5: Decoder.set_images above MAX_IMAGES (1024) overflowed the result words and raised."""
    files = [_photo(160, 120, seed=k) for k in range(8)]
    dec = egj.Decoder()
    dec.set_images = 5000
    got = dec.decode_batch(files)
    assert dec.stats["batched"] == 8 and all(np.array_equal(g.get(), reference(f)) for g, f in zip(got, files))

"""The work sized to the card (big-gpu): the Huffman chunk size halved for cards with more resident threads than the
GTX 1070 the sizes were measured on, and a suggested number of decodes in flight. Both shown in device_report,
both pinnable; the pixels are the same at any chunk size."""
import io

import numpy as np
import pytest
from PIL import Image

cp = pytest.importorskip("cupy")

import exact_gpu_jpeg as egj  # noqa: E402
from exact_gpu_jpeg import _decoder  # noqa: E402
from conftest import reference  # noqa: E402


def _photo(w, h, seed=1, **kw):
    a = np.random.default_rng(seed).integers(0, 256, (h // 8 + 1, w // 8 + 1, 3), dtype=np.uint8)
    b = io.BytesIO()
    Image.fromarray(a).resize((w, h), Image.BICUBIC).save(b, "JPEG", quality=90, **kw)
    return b.getvalue()


def test_the_shift_follows_the_card(monkeypatch):
    dev = cp.cuda.Device().id
    a = cp.cuda.Device(dev).attributes
    import os
    sms = int(os.environ.get("EGJ_CARD_SMS") or a["MultiProcessorCount"])      # (the suite run as a bigger card)
    resident = sms * a["MaxThreadsPerMultiProcessor"]
    import math
    assert _decoder.card_shift(dev) == max(0, round(math.log2(resident / _decoder.REF_RESIDENT)))
    assert _decoder.card_resident(dev) == resident
    # the chunk sizes measured on the reference card stay as they were there
    monkeypatch.setenv("EGJ_CHUNK_SHIFT", "0")
    assert [_decoder.chunking(ne, dev)[0] for ne in (100_000, 3_000_000, 7_000_000)] == [1024, 2048, 8192]
    monkeypatch.setenv("EGJ_CHUNK_SHIFT", "2")
    assert [_decoder.chunking(ne, dev)[0] for ne in (100_000, 3_000_000, 7_000_000)] == [512, 512, 2048]
    monkeypatch.setenv("EGJ_CHUNK_BITS", "4096")           # pinned bits win over the card
    assert _decoder.chunking(3_000_000, dev)[0] == 4096


@pytest.mark.parametrize("shift", ["0", "1", "2", "3"])
def test_the_same_pixels_at_every_shift(monkeypatch, shift):
    monkeypatch.setenv("EGJ_CHUNK_SHIFT", shift)
    for w, h, kw in ((640, 480, {}), (1600, 1200, dict(subsampling=0)), (2000, 1500, dict(subsampling=2))):
        data = _photo(w, h, **kw)
        img = egj.decode(data, cpu_below=0)
        assert np.array_equal(img.get(), reference(data)), (shift, w)
    imgs = egj.decode_batch([_photo(320, 240, seed=k) for k in range(4)])
    assert all(i is not None for i in imgs)


def test_suggested_in_flight_and_device_report(monkeypatch):
    dev = cp.cuda.Device().id
    n = egj.suggested_in_flight()
    assert 2 <= n <= 8 and n == _decoder.suggested_in_flight(dev)
    r = egj.device_report()
    assert r["suggested_in_flight"] == n
    ws = r["work_sizing"]
    assert ws["chunk_shift"] == _decoder.card_shift(dev) and ws["resident_threads"] == _decoder.card_resident(dev)
    assert ws["chunk_bits"]["200 KB to 6 MB"] == max(512, 2048 >> ws["chunk_shift"])
    monkeypatch.setenv("EGJ_IN_FLIGHT", "5")
    assert egj.suggested_in_flight() == 5 and egj.device_report()["suggested_in_flight"] == 5

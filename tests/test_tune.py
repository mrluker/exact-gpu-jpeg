"""The auto-tuner (_tune): it measures the chunk sizes on this GPU, keeps them in the settings file, uses them, shows
them in device_report(), logs each slice, and changes no pixel. Run here on a reduced image set (a few seconds)."""
import io
import json
import os

import numpy as np
import pytest
from PIL import Image

cp = pytest.importorskip("cupy")

import exact_gpu_jpeg as egj  # noqa: E402
from exact_gpu_jpeg import _decoder, _route, _tune  # noqa: E402
from conftest import reference  # noqa: E402


@pytest.fixture
def small_tuner(monkeypatch, tmp_path):
    """A reduced built-in set, a settings file of its own, no table from before."""
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setattr(_tune, "SIZES_MP", (0.05, 0.25, 1))
    monkeypatch.setattr(_tune, "REPS", 1)
    monkeypatch.setattr(_tune, "FLOW_SETS", ((8, 0.25, 0),))
    monkeypatch.setattr(_tune, "SET_SIZES", (2, 4, 8))
    monkeypatch.setattr(_tune, "FLIGHTS", (1, 2))
    monkeypatch.setattr(_tune, "CELL_S", 0.1)
    monkeypatch.delenv("EGJ_CHUNK_BITS", raising=False)
    monkeypatch.delenv("EGJ_CHUNK_SHIFT", raising=False)
    _tune.clear()
    _tune._partial.clear()
    yield tmp_path
    _tune.clear()
    _tune._partial.clear()


def _photo(w, h, seed=1):
    a = np.random.default_rng(seed).integers(0, 256, (h // 8 + 1, w // 8 + 1, 3), dtype=np.uint8)
    b = io.BytesIO()
    Image.fromarray(a).resize((w, h), Image.BICUBIC).save(b, "JPEG", quality=90)
    return b.getvalue()


def test_tune_measures_saves_and_reports(small_tuner, monkeypatch, capsys):
    monkeypatch.setenv("EGJ_TUNE", "background")
    dev = cp.cuda.Device().id
    r = egj.tune(force=True)
    assert r["state"] == "measured in this process", r
    err = capsys.readouterr().err
    assert "exact_gpu_jpeg tuning:" in err and "measuring" in err and "done in" in err
    for S in list(r.get("single", {}).values()) + list(r.get("batch", {}).values()):
        assert S in _tune.CANDIDATES
    assert r["seconds"] < 60
    saved = json.load(open(_route.settings_path()))["tuning"]
    assert _tune.key(dev) in saved
    _tune.clear()                                          # a new process: the saved table is loaded, not measured
    t = _tune.table(dev, start=False)
    assert t is not None and t["source"] == "saved"
    assert egj.device_report()["tuning"]["state"] == "measured earlier (settings file)"


def test_tuned_sizes_change_no_pixel(small_tuner, monkeypatch):
    monkeypatch.setenv("EGJ_TUNE", "background")
    dev = cp.cuda.Device().id
    egj.tune(force=True)
    # whatever was chosen, force every band to the extremes too: the same pixels
    for S in (512, 16384):
        _tune._state[dev]["single"] = {b: S for b in range(len(_tune.SINGLE_BANDS) + 1)}
        _tune._state[dev]["batch"] = {b: S for b in range(len(_tune.BATCH_BANDS) + 1)}
        files = [_photo(640, 480, seed=k) for k in range(5)]
        dec = egj.Decoder()
        for f in files:
            g = dec.decode(f)
            assert np.array_equal(g.get(), reference(f)) and dec.stats["chunk_bits"] == S
        got = dec.decode_batch(files)
        assert dec.stats["batched"] == 5 and dec.stats["batch_chunk_bits"] == [S]
        assert all(np.array_equal(g.get(), reference(f)) for g, f in zip(got, files))


def test_off_and_pins_keep_the_rule(small_tuner, monkeypatch):
    dev = cp.cuda.Device().id
    monkeypatch.setenv("EGJ_TUNE", "background")
    egj.tune(force=True)
    _tune._state[dev]["single"] = {b: 16384 for b in range(len(_tune.SINGLE_BANDS) + 1)}
    assert _decoder.chunking(100_000, dev)[0] == 16384
    monkeypatch.setenv("EGJ_TUNE", "off")
    assert _decoder.chunking(100_000, dev)[0] == _decoder.chunking(100_000, dev, kind="rule")[0]
    monkeypatch.setenv("EGJ_TUNE", "background")
    monkeypatch.setenv("EGJ_CHUNK_SHIFT", "1")
    assert _decoder.chunking(100_000, dev)[0] == 512
    monkeypatch.setenv("EGJ_CHUNK_BITS", "4096")
    assert _decoder.chunking(100_000, dev)[0] == 4096
    assert egj.device_report()["tuning"]["pinned_by"] == ["EGJ_CHUNK_BITS", "EGJ_CHUNK_SHIFT"]


def test_background_tuning_after_the_first_decode(small_tuner, monkeypatch, capsys):
    monkeypatch.setenv("EGJ_TUNE", "background")
    dev = cp.cuda.Device().id
    img = egj.Decoder().decode(_photo(640, 480))
    assert img is not None
    t = _tune._threads.get(dev)
    assert t is not None
    t.join(120)
    assert not t.is_alive()
    assert _tune._state[dev]["source"] == "tuned", _tune._state[dev]
    assert "exact_gpu_jpeg tuning:" in capsys.readouterr().err
    monkeypatch.setenv("EGJ_TUNE_LOG", "0")
    _tune.clear()
    egj.tune(force=True)
    assert "exact_gpu_jpeg tuning:" not in capsys.readouterr().err


def test_tune_stops_a_background_measurement_first(small_tuner, monkeypatch, capsys):
    """Two measurements at once would time each other: egj.tune() stops the background one and measures alone."""
    monkeypatch.setenv("EGJ_TUNE", "background")
    dev = cp.cuda.Device().id
    egj.Decoder().decode(_photo(640, 480))                 # starts the background measurement
    r = egj.tune(force=True)
    t = _tune._threads.get(dev)
    t.join(60)
    assert not t.is_alive() and r["state"] == "measured in this process"
    err = capsys.readouterr().err
    assert err.count("making the test images") <= 2       # (the background one may have begun first)
    assert err.count("done in") == 1, err


def test_tuned_set_size_and_in_flight_are_used(small_tuner, monkeypatch):
    """decode_batch splits a call into sets of the size measured for its band, and suggested_in_flight() gives the
    measured count; the pixels are the same."""
    from exact_gpu_jpeg import _batch
    monkeypatch.setenv("EGJ_TUNE", "background")
    dev = cp.cuda.Device().id
    r = egj.tune(force=True)
    assert "flow" in " ".join(r["gains"]), r["gains"]
    files = [_photo(640, 480, seed=k) for k in range(16)]
    nes = sorted(len(f) for f in files)
    b = _tune.band(_tune.FLOW_BANDS, nes[8])
    _tune._state[dev]["sets"] = {b: 4}
    _tune._state[dev]["flight"] = {0: 3, 1: 3, 2: 3}
    seen = []
    real = _batch._queue_part

    def spy(dec, T, part, *a, **k):
        seen.append(len(part))
        return real(dec, T, part, *a, **k)
    monkeypatch.setattr(_batch, "_queue_part", spy)
    dec = egj.Decoder()
    got = dec.decode_batch(files)
    assert seen == [4, 4, 4, 4] and dec.stats["batched"] == 16, seen
    assert all(np.array_equal(g.get(), reference(f)) for g, f in zip(got, files))
    assert egj.suggested_in_flight() == 3
    assert egj.device_report()["tuning"]["sets_and_in_flight"]


def test_pins_win_and_every_value_says_where_it_came_from(small_tuner, monkeypatch):
    from exact_gpu_jpeg import _batch
    monkeypatch.setenv("EGJ_TUNE", "background")
    dev = cp.cuda.Device().id
    egj.tune(force=True)
    _tune._state[dev]["sets"] = {0: 4, 1: 4, 2: 4}
    _tune._state[dev]["flight"] = {0: 3, 1: 3, 2: 3}
    v = egj.device_report()["tuning"]["values"]
    assert v["batch set images, under 262.144 KB"] == dict(value=4, source="measured")
    assert v["in flight, 262.144 KB to 2.09715 MB"] == dict(value=3, source="measured")
    assert all(x["source"] for x in v.values())
    files = [_photo(320, 240, seed=k) for k in range(8)]
    seen = []
    real = _batch._queue_part

    def spy(dec, T, part, *a, **k):
        seen.append(len(part))
        return real(dec, T, part, *a, **k)
    monkeypatch.setattr(_batch, "_queue_part", spy)
    monkeypatch.setenv("EGJ_SET_IMAGES", "2")               # the environment's pin over the measured 4
    dec = egj.Decoder()
    dec.decode_batch(files)
    assert seen == [2] * 4, seen
    dec.set_images = 8                                      # the decoder's own pin over both
    del seen[:]
    dec.decode_batch(files)
    assert seen == [8], seen
    monkeypatch.setenv("EGJ_IN_FLIGHT", "5")
    assert egj.suggested_in_flight() == 5
    v = egj.device_report()["tuning"]["values"]
    assert v["in flight, under 262.144 KB"]["source"] == "pinned (EGJ_IN_FLIGHT)"
    assert v["batch set images, under 262.144 KB"]["source"].startswith("pinned (EGJ_SET_IMAGES")
    monkeypatch.setenv("EGJ_TUNE", "off")                   # off: the defaults, whatever was measured
    monkeypatch.delenv("EGJ_SET_IMAGES")
    monkeypatch.delenv("EGJ_IN_FLIGHT")
    v = egj.device_report()["tuning"]["values"]
    assert v["batch set images, under 262.144 KB"]["source"] == "default"


def test_declined_tuner_decodes_do_not_switch_the_gpu_path_off(small_tuner, monkeypatch):
    """Audit H1: a tuner decode that is declined (memory held by the caller, out of memory) was taken for "other
    pixels" and turned the GPU path off for the process. Now the slice is tried again and left out, and a table with
    bands left out is used but not saved."""
    from exact_gpu_jpeg import _selfcheck
    monkeypatch.setenv("EGJ_TUNE", "background")
    dev = cp.cuda.Device().id
    monkeypatch.setattr(_tune, "_time_single", lambda dec, data, S: (0.001, None))     # every candidate declined
    r = egj.tune(force=True)
    assert _selfcheck.failed(dev) is None
    assert any("declined" in x for x in r["skipped"]), r["skipped"]
    assert not r.get("single")
    import os
    p = _route.settings_path()
    assert not os.path.exists(p) or _tune.key(dev) not in json.load(open(p)).get("tuning", {})


def test_the_crossover_save_keeps_the_tuning_table(small_tuner, monkeypatch):
    """Audit M3: the CPU-crossover save reset a settings file that had no cpu_below section, deleting the table."""
    monkeypatch.setenv("EGJ_TUNE", "background")
    dev = cp.cuda.Device().id
    egj.tune(force=True)
    assert _tune.key(dev) in json.load(open(_route.settings_path()))["tuning"]
    _route._save(dev, 123456, {})
    d = json.load(open(_route.settings_path()))
    assert _tune.key(dev) in d["tuning"] and d["cpu_below"]


def test_the_batch_chunk_size_goes_by_the_median_image(small_tuner, monkeypatch):
    """A batch's tuned chunk size is looked up by its median image, not its total: 64 small photos (4 MB in all)
    were decoded with the size tuned for 1 MP images, 11% slower on the GTX 1070."""
    monkeypatch.setenv("EGJ_TUNE", "background")
    dev = cp.cuda.Device().id
    egj.tune(force=True)
    files = [_photo(640, 480, seed=k) for k in range(64)]
    assert sum(map(len, files)) > 262_144 and max(map(len, files)) < 262_144
    _tune._state[dev]["batch"] = {0: 512, 1: 16384, 2: 16384, 3: 16384}
    dec = egj.Decoder()
    got = dec.decode_batch(files)
    assert dec.stats["batch_chunk_bits"] == [512], dec.stats
    assert all(np.array_equal(g.get(), reference(f)) for g, f in zip(got, files))


def test_a_choice_must_beat_the_rule_by_more_than_the_noise():
    """A choice replaces the fixed rule only when an interleaved side-by-side run beats it by
    more than its noise (and GAIN). Images/s and seconds."""
    def seq(*v):
        it = iter(v)
        return lambda: next(it)
    c = _tune._confirm(seq(100, 101, 99), seq(110, 111, 109), rate=True)       # +10%, noise 2%: kept
    assert c["kept"] and abs(c["gain"] - 0.1) < 1e-9 and c["rule"] == [100, 101, 99]
    c = _tune._confirm(seq(100, 101, 99), seq(102, 103, 101), rate=True)       # +2%: under GAIN
    assert not c["kept"] and "the rule stays" in c["why"]
    c = _tune._confirm(seq(100, 101, 99), seq(110, 80, 140), rate=True)        # +10% but noise 55%
    assert not c["kept"]
    c = _tune._confirm(seq(0.010, 0.010, 0.010), seq(0.008, 0.008, 0.008), rate=False)   # 25% less time: kept
    assert c["kept"] and c["unit"] == "ms" and c["tuned"] == [8.0, 8.0, 8.0]


def _choose_everything(monkeypatch):
    """Every search finds a size twice the rule's, 50% faster: so every band has a choice to confirm."""
    def search(measure, start, valid):
        t0 = measure(start)
        if t0 is None:
            return start, None, None, {}
        best = start * 2 if start * 2 in _tune.CANDIDATES else start // 2
        return best, t0 * 0.5, t0, {start: t0}
    monkeypatch.setattr(_tune, "_search", search)


def test_a_choice_that_loses_side_by_side_leaves_the_rule(small_tuner, monkeypatch):
    monkeypatch.setenv("EGJ_TUNE", "background")
    _choose_everything(monkeypatch)
    calls = []

    def lose(rule, tuned, rate):
        calls.append(rate)
        rule(), tuned()                                   # (both sides still run: the pixels are checked)
        return dict(kept=False, gain=0.01, noise=0.02, unit="x", rule=[], tuned=[],
                    why="side by side, 3 interleaved rounds: +1.0% against the rule, noise 2.0%: the rule stays")
    monkeypatch.setattr(_tune, "_confirm", lose)
    dev = cp.cuda.Device().id
    r = egj.tune(force=True)
    assert True in calls and False in calls, calls         # batch bands (images/s) and single bands (seconds)
    assert not r["single"] and not r["batch"] and not r["sets_and_in_flight"], r
    assert any(k.startswith("batch ") for k in r["confirm"]) and any(k.startswith("single ") for k in r["confirm"])
    v = r["values"]
    assert any("the rule stays" in x["source"] for k, x in v.items() if k.startswith("batch chunk bits")), v
    assert any("the rule stays" in x["source"] for k, x in v.items() if k.startswith("single chunk bits")), v
    saved = json.load(open(_route.settings_path()))["tuning"][_tune.key(dev)]
    assert not saved["single"] and not saved["batch"] and not saved["sets"] and not saved["flight"]
    files = [_photo(640, 480, seed=k) for k in range(8)]
    dec = egj.Decoder()
    dec.decode_batch(files)
    rule = _decoder.chunking(sum(map(len, files)), dev, kind="rule")[0]
    assert dec.stats["batch_chunk_bits"] == [rule], (dec.stats, rule)


def test_nothing_chosen_needs_no_confirmation(small_tuner, monkeypatch):
    """A band where the rule stays has nothing to confirm: no side-by-side run, no confirm record."""
    monkeypatch.setenv("EGJ_TUNE", "background")
    monkeypatch.setattr(_tune, "_search", lambda measure, start, valid: (lambda t: (start, t, t, {}))(measure(start)))
    monkeypatch.setattr(_tune, "_measure_flow", lambda dev, decs, files, a0, rf: (len(files), rf, 0.0,
                                                                                    {"fastest": "the rule"}))

    def never(*a, **k):
        raise AssertionError("a side-by-side run with nothing chosen")
    monkeypatch.setattr(_tune, "_confirm", never)
    monkeypatch.setattr(_tune, "_confirm_flow", never)
    r = egj.tune(force=True)
    assert not r.get("confirm") and not r["single"] and not r["batch"] and not r["sets_and_in_flight"], r


def test_an_unconfirmed_band_keeps_the_rule_and_is_not_saved(small_tuner, monkeypatch):
    """A band whose side-by-side run never happened (declined every time) keeps the rule, says why, and the table
    is not saved (the next process measures again)."""
    monkeypatch.setenv("EGJ_TUNE", "background")
    monkeypatch.setattr(_tune, "_search", lambda measure, start, valid: (lambda t: (start, t, t, {}))(measure(start)))
    monkeypatch.setattr(_tune, "_measure_flow", lambda dev, decs, files, a0, rf: (2, 1, 0.5, {"fastest": "2 x 1"}))

    def declined(*a, **k):
        raise _tune._Unavailable("test")
    monkeypatch.setattr(_tune, "_confirm_flow", declined)
    dev = cp.cuda.Device().id
    r = egj.tune(force=True)
    assert not r["sets_and_in_flight"] and not r["batch"], r
    why = [c["why"] for k, c in r["confirm"].items() if k.startswith("batch ")]
    assert why and all("not confirmed side by side" in w and "the rule stays" in w for w in why), r["confirm"]
    assert any("confirm" in s for s in r["skipped"]), r["skipped"]
    v = r["values"]
    assert any("not confirmed side by side" in x["source"] for k, x in v.items() if k.startswith("in flight")), v
    p = _route.settings_path()
    assert not os.path.exists(p) or _tune.key(dev) not in json.load(open(p)).get("tuning", {})


def test_a_declined_decode_in_a_timed_run_says_nothing(monkeypatch):
    """_rate: a run with a declined decode is not a rate (no division by zero, no rate biased by the declines)."""
    monkeypatch.setattr(_tune, "CELL_S", 0.01)

    class Fake:
        S = set_images = None

        class stream:
            @staticmethod
            def synchronize():
                pass

        def decode_batch(self, files):
            return [None for _ in files]
    with pytest.raises(_tune._Unavailable):
        _tune._rate([Fake()], [b"x", b"y"], 1, _route.activity)


def test_a_choice_that_wins_side_by_side_is_kept(small_tuner, monkeypatch):
    monkeypatch.setenv("EGJ_TUNE", "background")
    _choose_everything(monkeypatch)
    monkeypatch.setattr(_tune, "_confirm", lambda rule, tuned, rate: dict(
        kept=True, gain=0.5, noise=0.01, unit="x", rule=[rule()], tuned=[tuned()], why="kept"))
    r = egj.tune(force=True)
    assert r["single"] and r["batch"], r
    assert all(c["kept"] for c in r["confirm"].values())

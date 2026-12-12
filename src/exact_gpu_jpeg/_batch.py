"""Batched GPU decode (Decoder.decode_batch): JPEGs that share their Huffman tables and sampling factors are decoded
as one stream by one set of kernel launches (_batch_kernels.cu), instead of about 45 small launches per image.
The arithmetic is the single-image path's, so the pixels are the same."""
from __future__ import annotations

import ctypes
import math
import os
from dataclasses import replace
import threading
from importlib import resources

import cupy as cp
import cupyx
import numpy as np

from . import _decoder as _d
from . import _share
from ._header import MAX_DIMENSION, MAX_HEADER, MAX_SEGMENTS, Unsupported, check_trailer, env_int, parse

MIN_GROUP = 2                              # fewer images sharing their tables: decode() one by one
MAX_IMAGES = 1024                          # per set of launches
MAX_RAW = 64 << 20                         # bytes of entropy-coded data per set of launches, at most (cards with
#                                            less than 8 GB get less: _selfcheck.settings)
MAX_SEGS = _d.SMALL_TABLE_SEGS - 8         # chunk_table_b is a single-block kernel
MAX_CHUNKS = _d.SMALL_TABLE_CHUNKS
SEG_GAP = 1 << 30
TILE = _d.TILE
KERNELS = ("unstuff_count_b", "scan2_small", "unstuff_scatter_b", "chunk_table_b", "sync_pass", "decode_write_b",
           "dc_apply_b", "idct_islow_b", "color_b")

_bmods = {}
_tabs = {}
_tab_lock = threading.Lock()
_i32, _u32, _u64 = np.int32, np.uint32, np.uint64


class _Single(Exception):
    """This set of images cannot be decoded as one batch (or did not synchronise): decode them one by one."""

    def __init__(self, why, sync=False):
        super().__init__(why)
        self.why, self.sync = why, sync


def _bk(name):
    dev = cp.cuda.Device().id
    with _d._mod_lock:
        m = _bmods.get(dev)
        if m is None:
            src = _d._kernel_source() + "\n" + resources.files(__package__).joinpath("_batch_kernels.cu").read_text()
            m = _bmods[dev] = cp.RawModule(code=src, options=("--std=c++14",))
            for n in KERNELS:
                m.get_function(n)             # compile now, under the lock
        return m.get_function(name)


def _group_key(h):
    return (tuple(tuple(t[0]) + (t[1],) for t in h.dc_tabs + h.ac_tabs), tuple(h.td), tuple(h.ta), tuple(h.samp),
            h.ncomp)


def _group_tables(h, key):
    """The Huffman tables and MCU layout of a group, on the device (shared by every decoder, like _device_layout)."""
    dk = (key, cp.cuda.Device().id)
    with _tab_lock:
        r = _tabs.get(dk)
    if r is not None:
        return r
    r = _d._tables(h)
    r["tab"], r["hdr"] = cp.asarray(r["tab"]), cp.asarray(r["hdr"])
    cp.cuda.get_current_stream().synchronize()   # uploaded on this stream; shared by every decoder from here on
    with _tab_lock:
        if len(_tabs) > 64:
            _tabs.clear()
        _tabs[dk] = r
    return r


_hdrs = {}                      # significant header bytes -> Header (see _parse)
_recent = []                    # (header bytes up to the scan, Header) of the last few files, most recent first
_quants = {}
_SKIP = frozenset({0xE1} | set(range(0xE3, 0xEE))) | {0xEF, 0xFE}   # APP1, APP3..APP13, APP15, COM: parse() ignores
                                                                     # their content
_KEEP = frozenset((0xDB, 0xC4, 0xDD, 0xE0, 0xEE))        # DQT, DHT, DRI, APP0 (JFIF), APP14 (Adobe)


def _parse(data):
    """parse(), remembering headers. What parse() returns depends only on the DQT, DHT, SOF, DRI, APP0, APP14 and
    SOS segments, in their order; and on the SOF's width and height only through Header.width / height (after the
    range check). So files whose segments are equal apart from the size (and apart from EXIF and other APPn / COM
    content, which parse() skips) share one parsed Header, with their own width, height and scan start: files from
    one camera or encoder are parsed once. Only plainly structured headers take this path (marker after marker, no
    fill bytes); anything else, and every header not seen before, goes through parse() itself."""
    if not isinstance(data, (bytes, bytearray)):
        return parse(data)
    for pre, h in _recent:                               # the same bytes up to the scan: the same Header
        if data.startswith(pre):
            return h
    h = _parse_keyed(data)
    with _tab_lock:
        _recent.insert(0, (bytes(data[:h.scan_start]), h))
        del _recent[4:]
    return h


def _parse_keyed(data):
    n = len(data)
    if n < 4 or data[0] != 0xFF or data[1] != 0xD8:
        return parse(data)
    i, parts, W, H, segments = 2, [], 0, 0, 0
    while True:
        segments += 1
        if i > MAX_HEADER or segments > MAX_SEGMENTS or i + 4 > n or data[i] != 0xFF:
            return parse(data)                           # (which applies the same bounds, and raises)
        m = data[i + 1]
        L = (data[i + 2] << 8) | data[i + 3]
        e = i + 2 + L
        if L < 2 or e > n:
            return parse(data)
        if m in _SKIP:
            pass
        elif m == 0xE2:                                  # APP2: parse() reads an ICC chunk's numbers (its rule), so the
            parts.append(data[i + 1:i + 2] + data[i + 4:min(e, i + 18)])     # identifier and the two numbers count
        elif m in _KEEP:
            parts.append(data[i + 1:e])
        elif m == 0xC0 or m == 0xC1:                     # SOF: everything but the height and width
            if L < 8:
                return parse(data)
            H, W = (data[i + 5] << 8) | data[i + 6], (data[i + 7] << 8) | data[i + 8]
            parts.append(data[i + 1:i + 5])
            parts.append(data[i + 9:e])
        elif m == 0xDA:                                  # SOS: the header ends here
            parts.append(data[i + 1:e])
            break
        else:
            return parse(data)
        i = e
    if not (0 < W <= MAX_DIMENSION and 0 < H <= MAX_DIMENSION):
        return parse(data)
    key = b"".join(parts)
    h0 = _hdrs.get(key)
    if h0 is None:
        h = parse(data)                                  # raises for what the GPU path does not decode
        if h.width == W and h.height == H and h.scan_start == e:
            if len(_hdrs) > 256:
                _hdrs.clear()
            _hdrs[key] = h
        return h
    return replace(h0, width=W, height=H, scan_start=e)


def _geom(h, T, fancy):
    """_decoder._geometry() for the batch tables, without NumPy arrays per image: pix and up as lists of ints (the
    same numbers), q kept per set of quantisers."""
    head = T.get("head")
    blocks = T["blocks"]
    bpm = len(blocks)
    if head is None:
        head = [0] * 38
        head[0] = bpm
        for k, (ci, dx, dy) in enumerate(blocks):
            head[1 + k], head[11 + k], head[21 + k] = ci, dx, dy
        for ci, (hs, vs) in enumerate(h.samp):
            head[31 + ci], head[34 + ci] = hs, vs
        T["head"] = head
    samp, nc, W, H = h.samp, h.ncomp, h.width, h.height
    hmax, vmax = max(x[0] for x in samp), max(x[1] for x in samp)
    mcux, mcuy = -(-W // (8 * hmax)), -(-H // (8 * vmax))
    pitch = [mcux * x[0] * 8 for x in samp] + [0] * (3 - nc)
    rows = [mcuy * x[1] * 8 for x in samp] + [0] * (3 - nc)
    o1 = pitch[0] * rows[0]
    o2 = o1 + pitch[1] * rows[1]
    off = []
    for o in (0, o1, o2):                                # int64 as two int32 words, low word first
        lo = o & 0xFFFFFFFF
        off += [lo - (1 << 32) if lo >> 31 else lo, o >> 32]
    up = [0] * 15                                        # fh[3], fv[3], dw[3], dh[3], fancy[3]
    for ci, (hs, vs) in enumerate(samp):
        fh, fv = hmax // hs, vmax // vs
        dw, dh = -(-(W * hs) // hmax), -(-(H * vs) // vmax)
        fy = {(2, 1): int(dw > 2), (1, 2): 1, (2, 2): int(dw > 2)}.get((fh, fv), 0) if fancy else 0
        up[ci], up[3 + ci], up[6 + ci], up[9 + ci], up[12 + ci] = fh, fv, dw, dh, fy
    qk = tuple(x.tobytes() for x in h.quant)
    q = _quants.get(qk)
    if q is None:
        q = np.zeros((3, 64), np.int32)
        for ci in range(nc):
            q[ci, _d.NAT] = h.quant[ci]
        if len(_quants) > 256:
            _quants.clear()
        q = _quants[qk] = q.reshape(-1)
    nmcu = mcux * mcuy
    return dict(pix=head + off + pitch + [mcux], up=up, q=q, nmcu=nmcu, nblk=nmcu * bpm,
                plane_bytes=o2 + pitch[2] * rows[2])


def _read(src):
    """The file's bytes; Unsupported for a file (or bytes input) over the size limit, before it is read."""
    if isinstance(src, (str, os.PathLike)):
        _d._file_size(src)
        with open(src, "rb", buffering=0) as f:
            return f.read()
    n = memoryview(src).nbytes
    if n > _d.MAX_FILE:
        raise Unsupported(_d._too_large(n))
    return src


def decode_batch(dec, srcs, colorspace, dtype, layout, scale, bias):
    if colorspace not in _d.COLORSPACES:
        raise ValueError(f"colorspace must be one of {_d.COLORSPACES}")
    epi = _d._epilogue(dtype, layout, scale, bias, 1 if colorspace == "GRAY" else 3)
    dec._conclude_job()
    dec._finish_pending()
    dec._ahead = dec._raw_ahead = None          # a file staged by upload_ahead() is dropped (its buffer is reused)
    srcs = list(srcs)
    out, reasons = [None] * len(srcs), [None] * len(srcs)
    dec.warnings = [None] * len(srcs)
    dec.reason = None
    dec.stats = {}
    dec._cmemo = {}
    groups, single = {}, []
    for i, src in enumerate(srcs):
        try:
            data = _read(src)
            h = _parse(data)
        except Unsupported as e:
            reasons[i] = str(e)
            continue
        except OSError as e:                   # a file that cannot be read: that file is declined, not the list
            reasons[i] = f"could not read the file ({type(e).__name__}: {e})"
            continue
        if dec.fast_dct:                       # the fast IDCT has no batch kernel
            single.append((i, data, ONE_FAST_DCT))
            continue
        groups.setdefault(_group_key(h), []).append((i, data, h))
    fancy = not dec.fast_upsample
    nbatched = 0
    kept = {"sync_retries": 0, "bits": set()}      # (decode() below resets dec.stats: these are put back after)
    dev = dec.device.id
    with dec.device, dec.stream:
        budget = dec.max_gpu_bytes
        if budget is None:
            try:
                budget = _d._selfcheck.budget(dev)         # 90% of the free GPU memory
            except (cp.cuda.memory.OutOfMemoryError, RuntimeError):
                budget = 0                                 # (no part fits: every image goes one by one)
        max_raw = min(MAX_RAW, _d._selfcheck.settings(dec.device.id)["batch_data_bytes"])   # by the card's memory

        guard = 24 * 2 * dec.GUARD if dec.canary else 0     # the test mode's guard bands
        # Sets are pipelined: set k+1 is prepared and queued before set k's results are waited for, so the host's
        # work on one set overlaps the GPU's on the other (two sets in flight: each is planned within half the
        # memory budget when a group needs more than one). Not in the test mode (guard bands) or with profile on.
        pipeline = not (dec.canary or dec.profile)
        if dec._bslots is None:
            dec._bslots = [_Slot(), _Slot()]
        if any(sl.busy for sl in dec._bslots):     # a call interrupted with a set in flight (Ctrl-C, an error
            dec.stream.synchronize()               # raised past it): its GPU work is over now, its slot free
            for sl in dec._bslots:
                sl.busy = False
        pending = []                                        # the queued set not yet concluded: (T, part, job)
        cur_cap = [MAX_IMAGES]                              # the set size of the group being flushed

        def guarded(part, fn):
            """fn(), with a failure sending the part's images one by one (as decode() would decline them)."""
            try:
                return fn()
            except _Single as e:
                single.extend((p[0], p[1], e.why) for p in part)
            except cp.cuda.memory.OutOfMemoryError:
                dec.stream.synchronize()
                dec._guards = []
                for p in part:
                    out[p[0]] = None
                single.extend((p[0], p[1], ONE_MEMORY) for p in part)
            except _d.GuardBandError:
                raise
            except (RuntimeError, ImportError, cp.cuda.compiler.CompileException) as e:
                # a CUDA error or a kernel that does not compile: the GPU path goes off; decode() declines the rest
                dec._guards = []
                _d._selfcheck.gpu_error(dec.device.id, e)
                for p in part:
                    out[p[0]] = None
                single.extend((p[0], p[1], ONE_GPU_OFF) for p in part)
            return None

        def conclude(T, part, job):
            nonlocal nbatched

            def run():
                try:
                    _finish_part(dec, job, out, reasons)
                except _Single as e:
                    if not e.sync or not _shifted(dec, sum(p[4] for p in part)):
                        raise
                    # not settled in the eager passes at the card's short chunks: once more at the measured sizes
                    # (as a single decode's redo does), before the images go one by one
                    kept["sync_retries"] += 1
                    _decode_part(dec, T, part, colorspace, epi, out, reasons, base=True, kept=kept)
                return True
            if guarded(part, run):
                nbatched += len(part)

        def drain():
            while pending:
                conclude(*pending.pop(0))

        def queue(T, part):
            try:
                return _queue_part(dec, T, part, colorspace, epi, kept=kept)
            except cp.cuda.memory.OutOfMemoryError:
                if not pending:
                    raise
                dec.stream.synchronize()           # the set in flight holds the memory: conclude it, then again
                dec._guards = []
                drain()
                return _queue_part(dec, T, part, colorspace, epi, kept=kept)

        def flush(T, part):
            if _d._selfcheck.failed(dev):                  # (a CUDA error in an earlier part: none of the rest
                single.extend((p[0], p[1], ONE_GPU_OFF) for p in part)      # runs on the GPU)
                return
            if len(part) < MIN_GROUP:
                single.extend((p[0], p[1], ONE_SET_SIZE if cur_cap[0] == 1 else ONE_ALONE) for p in part)
                return
            job = guarded(part, lambda: queue(T, part))
            drain()                                        # the set before: its results (it ran meanwhile)
            if job is not None:
                if pipeline:
                    pending.append((T, part, job))
                else:
                    conclude(T, part, job)

        for key, items in groups.items():
            if len(items) < MIN_GROUP:
                single.extend((i, data, ONE_TABLES) for i, data, _ in items)
                continue
            try:
                T = _group_tables(items[0][2], key)
            except (cp.cuda.memory.OutOfMemoryError, RuntimeError):
                dec.stream.synchronize()
                single.extend((i, data, ONE_MEMORY) for i, data, _ in items)   # decode() says why, one by one
                continue
            C = 1 if colorspace == "GRAY" else 3
            osize = np.dtype(epi["dtype"]).itemsize if epi else 1
            cands = []
            for i, data, h in items:
                ne = memoryview(data).nbytes - h.scan_start
                if ne > _d.MAX_INPUT or (dec.max_pixels and h.width * h.height > dec.max_pixels):
                    single.append((i, data, ONE_LIMITS))     # decode() gives the reason
                    continue
                # (one camera's files share their geometry; the quantisation tables are part of it, and files of
                # one group may differ there: one encoder's qualities share its Huffman tables)
                gk = (h.width, h.height, fancy, tuple(x.tobytes() for x in h.quant))
                geoms = T.setdefault("geoms", {})
                g = geoms.get(gk)
                if g is None:
                    g = _geom(h, T, fancy)
                    if len(geoms) > 256:
                        geoms.clear()
                    geoms[gk] = g
                if 2 * g["nblk"] > 8 * ne:            # every block takes at least 2 bits (DC code + EOB)
                    reasons[i] = "entropy-coded data too short for the image size"
                    continue
                nseg = _d._ceil(g["nmcu"], h.dri) if h.dri else 1
                nt = ne // TILE + 1
                mine = (2 * ne + nt * TILE + _d.PAD + (g["nblk"] + 96) * 133 + g["plane_bytes"]
                        + h.width * h.height * C * osize + nseg * 40 + nt * 16 + 4096)
                cands.append(((i, data, h, g, ne, nseg, nt), mine))
            if cands:                                      # the tuned batch chunk size goes by the group's median
                nes = sorted(e[4] for e, _ in cands)       # image (_part_chunking)
                dec._med_ne = nes[len(nes) // 2]
            cap = cur_cap[0] = _set_cap(dec, cands)

            def plan_within(b):
                p = _balanced(dec, cands, max_raw, guard, b, cap)
                if pipeline and len(p) > 1:                # two sets in flight: each within half the budget
                    p = _balanced(dec, cands, max_raw, guard, b // 2, cap)
                return p
            # GPU memory: Decoder(max_gpu_bytes=) is this decoder's own budget; else the process's one budget for
            # the device (_share): the group plans within what the other decodes leave, and reserves its peak
            own = dec.max_gpu_bytes is not None or not _share.enabled()
            if own:
                avail, alone, others = budget, budget, 0
            else:
                try:
                    avail, alone, others = _share.available(dev)
                except (cp.cuda.memory.OutOfMemoryError, RuntimeError):
                    avail = alone = others = 0
            parts = plan_within(avail)
            grant = 0
            if not own and any(len(p) >= MIN_GROUP for p in parts):   # (sets of one go through decode(), which
                mine = {e[0]: m for e, m in cands}                     # reserves for itself)
                needs = sorted((_part_need(dec, p, mine, guard) for p in parts if len(p) >= MIN_GROUP), reverse=True)
                peak = needs[0] + (needs[1] if pipeline and len(needs) > 1 else 0)
                try:
                    grant = _share.acquire(dev, peak)[0]
                except (cp.cuda.memory.OutOfMemoryError, RuntimeError):
                    grant = None
                if grant is None:                          # the others did not give back in time: one by one
                    single.extend((p[0], p[1], ONE_MEMORY) for part in parts for p in part)
                    continue
                if others and avail < alone and len(plan_within(alone)) < len(parts):
                    _share.note_shared(dec, avail, alone)
            try:
                for part in parts:
                    flush(T, part)
                drain()
            except BaseException:
                if pending:                                # (an error raised past guarded(), Ctrl-C): the set in
                    try:                                   # flight is waited for, its slot given back
                        dec.stream.synchronize()
                    finally:
                        for _, _, job in pending:
                            job["slot"].busy = False
                        del pending[:]
                raise
            finally:
                _share.release(dev, grant)
        drain()
    busy, dec._cache_busy = dec._cache_busy, True    # a batch does not use or fill a RepeatCache (as documented)
    notes = [None] * len(srcs)
    count = {}
    try:
        for i, data, why in single:
            notes[i] = why
            count[why] = count.get(why, 0) + 1
            out[i] = dec.decode(data, colorspace, dtype=dtype, layout=layout, scale=scale, bias=bias)
            reasons[i] = dec.reason
            dec.warnings[i] = dec.warning
        dec.warning = None
    finally:
        dec._cache_busy = busy
    dec.reason = None
    dec.reasons = reasons
    dec.batch_notes = notes
    dec.stats["batched"] = nbatched
    dec.stats["one_by_one"] = count
    dec.stats["sync_retries"] = kept["sync_retries"]
    dec.stats["batch_chunk_bits"] = sorted(kept["bits"])
    return out


# Why an image of decode_batch() went through decode() one by one (Decoder.batch_notes, stats["one_by_one"]).
ONE_TABLES = "no other image in the call has its Huffman tables and sampling factors"
ONE_FAST_DCT = "fast_dct has no batch kernel"
ONE_LIMITS = "over the batch's size limits (decode() checks it)"
ONE_ALONE = "too large to share a set of launches with another image of its tables"
ONE_SET_SIZE = "one by one: the tuner measured that faster for images of this size (or a set size of 1 was pinned)"
ONE_MEMORY = "GPU memory was short for its set of launches"
ONE_GPU_OFF = "a CUDA error: the GPU path is off"
ONE_PINNED = "page-locked host memory was short for its set of launches"
ONE_SYNC = "its set's Huffman chunks did not synchronise in the eager passes"
ONE_TOO_BIG = "its set's chunk table was over the batch kernels' limits"


def _plan(dec, cands, max_raw, guard, budget, max_images=MAX_IMAGES, raw_target=None):
    """Sets of launches for one group, in order: a set is closed when the next image would pass a limit. The
    chunk count is counted as _decode_part will make it, from above: the chunk size is chosen by the set's whole
    entropy-coded data (it never falls as the set grows), and the sum over the images of floor(8 ne / S) is at most
    floor(8 (sum ne) / S). A set over MAX_CHUNKS would not decode as a batch (_decode_part refuses it), so it is
    closed before it gets there. max_images / raw_target: smaller, soft limits (see _balanced)."""
    parts, part = [], []
    raw = segs = need = bits = fixed = 0
    lim_raw = max_raw if raw_target is None else min(max_raw, raw_target)
    for e, mine in cands:
        i, data, h, g, ne, nseg, nt = e
        if part:
            nchunks, cmem = _chunks(dec, bits + 8 * ne, fixed + nseg + 3)
            if (len(part) >= max_images or raw + nt * TILE > lim_raw or segs + nseg + 1 > MAX_SEGS
                    or nchunks > MAX_CHUNKS or need + mine + cmem + guard > budget):
                parts.append(part)
                part, raw, segs, need, bits, fixed = [], 0, 0, 0, 0, 0
        part.append(e)
        raw, segs, need = raw + nt * TILE, segs + nseg + 1, need + mine
        bits, fixed = bits + 8 * ne, fixed + nseg + 3
    if part:
        parts.append(part)
    return parts


def _part_need(dec, part, mine, guard):
    """The planned peak GPU memory of one set (as _plan counts it)."""
    bits = sum(8 * e[4] for e in part)
    return sum(mine[e[0]] for e in part) + _chunks(dec, bits, sum(e[5] + 3 for e in part))[1] + guard


def _set_cap(dec, cands):
    """Images a set at most: Decoder.set_images (the caller's pin; the tuner sets it on its own decoders), else
    EGJ_SET_IMAGES, else the size the tuner measured for the band of the group's median image, else MAX_IMAGES."""
    if dec.set_images:
        return max(1, min(MAX_IMAGES, int(dec.set_images)))
    pinned = env_int("EGJ_SET_IMAGES", 0, 1, MAX_IMAGES)
    if pinned:
        return pinned
    if cands:
        from . import _tune
        t = _tune.table(dec.device.id, start=False)
        if t and t.get("sets"):
            nes = sorted(e[4] for e, _ in cands)
            k = t["sets"].get(_tune.band(_tune.FLOW_BANDS, nes[len(nes) // 2]))
            if k:
                return int(k)
    return MAX_IMAGES


def _balanced(dec, cands, max_raw, guard, budget, cap=MAX_IMAGES):
    """_plan's sets, evened out: when a group needs k > 1 sets, filling each one to its limit leaves a small last set,
    and a last set of one image is decoded alone (16 6 MP photos on the A100: a set of 15 and one alone, a quarter of
    the images one by one). So the group is planned again with soft limits of 1/k of its images and of its data
    (with a little room), and that plan is taken when it needs no more sets, or when it leaves no image alone and
    the first one did."""
    parts = _plan(dec, cands, max_raw, guard, budget, max_images=cap)
    k = len(parts)
    if k < 2:
        return parts
    total_raw = sum(e[6] * TILE for e, _ in cands)
    lone = any(len(p) < MIN_GROUP for p in parts)
    for kk in (k, k + 1):
        even = _plan(dec, cands, max_raw, guard, budget, max_images=min(cap, -(-len(cands) // kk)),
                     raw_target=total_raw // kk + total_raw // (8 * kk) + TILE)
        lone_even = any(len(p) < MIN_GROUP for p in even)
        if (len(even) <= k and (lone or not lone_even)) or (lone and not lone_even):
            return even
    return parts


_pool = None
_pool_lock = threading.Lock()
STAGE_SPLIT = 4 << 20                          # a set with more data than this is copied by several threads


def _stage(base, items, total):
    """Copy each image's entropy-coded data into the page-locked buffer at `base`: items (offset, data, start, n).
    ctypes.memmove runs without the GIL, so other threads' Python goes on meanwhile; a large set is split over up
    to 4 threads (one copy thread moves about 10 GB/s; the memory bus several times that)."""
    jobs = []
    for off, data, start, n in items:
        src = np.frombuffer(memoryview(data).cast("B"), np.uint8)
        jobs.append((base + off, src.ctypes.data + start, n, src))     # (src keeps the buffer alive)

    def run(js):
        for d, s, n, _ in js:
            ctypes.memmove(d, s, n)
    if total < STAGE_SPLIT or len(jobs) < 2:
        run(jobs)
        return
    global _pool
    with _pool_lock:
        if _pool is None:
            from concurrent.futures import ThreadPoolExecutor
            from . import _cpus
            _pool = ThreadPoolExecutor(max(1, min(4, _cpus.cpus())), thread_name_prefix="egj-stage")
    k = _pool._max_workers
    parts = [jobs[j::k] for j in range(k)]
    futs = [_pool.submit(run, p) for p in parts[1:] if p]
    run(parts[0])
    for f in futs:
        f.result()


def _part_chunking(dec, total_ne, base=False):
    """(S, NCP) of a part with total_ne bytes of entropy-coded data: the rule's sizes for that total, or the tuned
    batch size of the band of the group's median image (dec._med_ne), where the tuner has one. base: for the redo of a set whose eager passes did not settle: the sizes measured on the GTX 1070 (without the
    card's halving), or the size the set was decoded with when that is longer (a tuned size can be: longer chunks
    settle more easily, and a redo with shorter ones could pass the chunk limit the set was planned within)."""
    memo = dec._cmemo                        # (per decode_batch call: the environment is read once a band)
    from . import _tune
    key = (sum(total_ne >= b for b in _d.CHUNK_BANDS), _tune.band(_tune.BATCH_BANDS, dec._med_ne), base)
    r = memo.get(key)
    if r is None:
        if dec.S:
            S = int(dec.S)
            r = S, env_int("EGJ_NCP", 0, 1, 255) or max(S // 512, 8) - 1
        else:
            r = _d.chunking(total_ne, None if base else dec.device.id, kind="batch", band_ne=dec._med_ne)
            if base:
                now = _part_chunking(dec, total_ne)
                if now[0] > r[0]:
                    r = now
        memo[key] = r
    return r


def _shifted(dec, total_ne):
    """Would a redo at the base sizes use other (longer) chunks than the set was decoded with?"""
    return _part_chunking(dec, total_ne)[0] != _part_chunking(dec, total_ne, base=True)[0]


def _chunks(dec, bits, fixed):
    """(chunk count from above, GPU bytes of the chunk arrays) of a part with `bits` bits of data and `fixed` =
    sum of (segments + 3) over its images."""
    S, NCP = _part_chunking(dec, bits // 8)
    n = bits // S + fixed
    return n, n * (60 + 12 * NCP)


def _decode_part(dec, T, part, colorspace, epi, out, reasons, base=False, kept=None):
    """One set of launches for `part`, queued and concluded."""
    _finish_part(dec, _queue_part(dec, T, part, colorspace, epi, base, kept), out, reasons)


class _Slot:
    """A page-locked staging buffer for one set's data and small arrays, and the small page-locked array its
    result words come back into. A decoder has two: one set can be queued while the one before is on the GPU."""
    __slots__ = ("buf", "res", "busy", "ev")

    def __init__(self):
        self.buf, self.res, self.busy, self.ev = None, None, False, None


def _slot(dec, n):
    """A free slot with at least n bytes of staging (Unsupported if page-locked memory is short)."""
    slots = dec._bslots
    sl = next((x for x in slots if not x.busy), None)
    if sl is None:                             # (cannot happen: at most one set is pending when another is queued)
        raise _Single(ONE_PINNED)
    if sl.ev is not None:
        sl.ev.synchronize()                    # its last uploads have left the buffer
    if sl.buf is None or sl.buf.size < n:
        sl.buf = None
        size = int(n * 1.25) + 4096
        try:
            sl.buf = cupyx.empty_pinned(size, np.uint8)
        except (cp.cuda.memory.OutOfMemoryError, RuntimeError) as e:
            raise Unsupported(f"could not page-lock {size >> 20} MB of host memory for the batch ({e})") from e
    if sl.res is None:
        sl.res = cupyx.empty_pinned(2 * MAX_IMAGES + 16, np.int32)
    sl.busy = True
    return sl


def _queue_part(dec, T, part, colorspace, epi, base=False, kept=None):
    """Queue one set of launches for `part`: [(index, data, header, geometry, ne, nseg, tiles)], all with the tables
    T, and the copy of its result words back to host memory; returns the job for _finish_part, which waits."""
    s = dec.stream
    N = len(part)
    bpm = T["bpm"]
    AL = 32 * bpm // math.gcd(32, bpm)        # block ranges start at multiples of 32 (idct) and of bpm (dc)
    mode = {"RGB": 0, "BGR": 1, "GRAY": 2}[colorspace]
    if part[0][2].ncomp == 1 and mode != 2:
        mode = 3
    C = 1 if mode == 2 else 3
    esize = np.dtype(epi["dtype"]).itemsize if epi else 1
    rows, pbs, obs, simg, sblk, slim, views = [], [], [], [], [], [], []
    rb = seg = blk = unit = pb = ob = total_ne = 0
    for k, (i, data, h, g, ne, nseg, nt) in enumerate(part):
        W, H, nblk = h.width, h.height, g["nblk"]
        xb = _d._ceil(W, 1024)
        rows.append((rb, ne, h.dri, rb // TILE, seg, nseg, W, H, blk, nblk, unit, xb))
        pbs.append(pb)
        obs.append(ob)
        last = blk + nblk
        if h.dri:
            step = h.dri * bpm
            for a in range(blk, blk + nseg * step, step):
                sblk.append(a)
                slim.append(min(a + step, last))
            simg.extend([k] * nseg)
        else:
            sblk.append(blk)
            slim.append(last)
            simg.append(k)
        sblk.append(last)                                      # the gap segment: no blocks
        slim.append(last)
        simg.append(k | SEG_GAP)
        nel = H * W * C
        views.append((ob, nel, (C, H, W) if epi and epi["chw"] else (H, W, C)))
        rb += nt * TILE
        seg += nseg + 1
        blk += _d._ceil(nblk, AL) * AL
        unit += xb * H
        pb += g["plane_bytes"]
        ob += nel if epi else _d._ceil(nel, 16) * 16
        total_ne += ne
    NS, ntile, Btot = seg, rb // TILE, blk
    S, NCP = _part_chunking(dec, total_ne, base)
    nmax = sum((8 * p[4]) // S + p[5] + 3 for p in part)
    if nmax > MAX_CHUNKS or NS > _d.SMALL_TABLE_SEGS or Btot >= 1 << 31 or rb > _d.MAX_INPUT or unit >= 1 << 31:
        raise _Single(ONE_TOO_BIG)
    if kept is not None:
        kept["bits"].add(S)
    D = np.zeros((N, 16), np.int32)
    D[:, :12] = np.array(rows, np.int64)
    D64 = D.view(np.int64)
    D64[:, 6], D64[:, 7] = pbs, obs
    nts = [p[6] for p in part]
    # The set's small arrays, packed after the images' data in the page-locked buffer and uploaded in one copy (they
    # were ten small uploads): the image table, tile -> image, segments, the pixel tables, and the state words read
    # back at the end (errors, ends, the eager passes' flags: zeros, and each image's data length as its end).
    meta = [("D", D), ("timg", np.repeat(np.arange(N, dtype=np.int32), nts)), ("simg", np.array(simg, np.int32)),
            ("sblk", np.array(sblk, np.int64)), ("slim", np.array(slim, np.int64))]
    meta += [(name, np.array([p[3][name] for p in part], np.int32)) for name in ("pix", "q", "up")]
    state = np.zeros(2 * N + _d.SYNC_GROUP, np.int32)
    state[N:2 * N] = [p[4] for p in part]
    meta.append(("state", state))
    offs, M = {}, 0
    for name, a in meta:
        offs[name] = M
        M += _d._ceil(a.nbytes, 256) * 256
    marks = [] if dec.profile else None

    def mark(name):
        if marks is not None:
            e = cp.cuda.Event()
            e.record(s)
            marks.append((name, e))
    mark("start")
    dec._guards = []
    A = dec._alloc
    try:
        slot = _slot(dec, rb + M)
    except Unsupported:                        # page-locked memory is short: these images go one by one
        raise _Single(ONE_PINNED)
    try:
        return _queue_launches(dec, T, part, colorspace, epi, slot, s, N, bpm, mode, C, rows, rb, M, meta, offs,
                               state, views, ob, pb, ntile, NS, Btot, unit, total_ne, S, NCP, nmax, marks, mark, A)
    except BaseException:
        slot.busy = False
        raise


def _queue_launches(dec, T, part, colorspace, epi, slot, s, N, bpm, mode, C, rows, rb, M, meta, offs, state, views,
                    ob, pb, ntile, NS, Btot, unit, total_ne, S, NCP, nmax, marks, mark, A):
    pin = slot.buf[:rb + M]
    _stage(pin.ctypes.data, [(rows[k][0], p[1], p[2].scan_start, p[4]) for k, p in enumerate(part)], rb)
    for name, a in meta:
        pin[rb + offs[name]:rb + offs[name] + a.nbytes].view(a.dtype)[:] = a.reshape(-1)
    raw = A(rb, cp.uint8)
    raw.set(pin[:rb], stream=s)
    md = A(M, cp.uint8)
    md.set(pin[rb:rb + M], stream=s)
    slot.ev = cp.cuda.Event(disable_timing=True)
    slot.ev.record(s)                          # the staging buffer may be written again once this has passed

    def dv(name, dtype, n):
        v = md[offs[name]:offs[name] + n * np.dtype(dtype).itemsize].view(dtype)
        if dec.canary:                         # the test mode: each array in its own guarded buffer, as before
            c = A(n, dtype)
            c[...] = v
            return c
        return v
    Dd, timg = dv("D", np.int32, N * 16), dv("timg", np.int32, ntile)
    simg_d, sblk_d, slim_d = dv("simg", np.int32, NS), dv("sblk", np.int64, NS), dv("slim", np.int64, NS)
    pix_d, q_d, up_d = (dv(name, np.int32, a.size) for name, a in meta[5:8])
    st = dv("state", np.int32, state.size)
    if dec.canary:
        err, end, changed = A(N, cp.int32), A(N, cp.int32), A(_d.SYNC_GROUP, cp.int32)
        err[...], end[...], changed[...] = st[:N], st[N:2 * N], st[2 * N:]
    else:
        err, end, changed = st[:N], st[N:2 * N], st[2 * N:]
    mark("upload")
    k_ = _bk
    # the arrays that start as zeros, in one allocation (one memset instead of seven)
    Z = A(2 * (ntile + 1) + 2 * N + NS + 1 + nmax, cp.int32, zero=True)
    zo = [0]

    def zv(n, dtype=cp.int32):
        if dec.canary:
            return A(n, dtype, zero=True)
        a = Z[zo[0]:zo[0] + n]
        zo[0] += n
        return a.view(dtype)
    tc, tr, nbits, segd, found, cnt = (zv(ntile + 1), zv(ntile + 1), zv(N, cp.uint32), zv(NS + 1, cp.uint32), zv(N),
                                       zv(nmax))
    k_("unstuff_count_b")((ntile,), (256,), (raw, Dd, timg, tc[1:], tr[1:], end))
    k_("scan2_small")((1,), (1024,), (tc, tr, _i32(ntile + 1)))
    words = A(_d._ceil(total_ne + _d.PAD, 4) * 4, cp.uint8)
    k_("unstuff_scatter_b")((ntile,), (256,), (raw, Dd, timg, tc, tr, end, words, nbits, segd, found, err,
                                               _i32(words.size)))
    del raw
    mark("unstuff")
    cstart, cend = A(nmax, cp.uint32), A(nmax, cp.uint32)
    cfirst, cseg = A(NS + 1, cp.int32), A(nmax, cp.int32)
    k_("chunk_table_b")((1,), (1024,), (segd, simg_d, _i32(NS), Dd, found, nbits, err, tc[ntile:], _i32(S), cfirst,
                                        cstart, cend, cseg, _i32(nmax)))
    del tr
    nch_p = cfirst[NS:]
    st_in, st_out = A(nmax, cp.uint64), A(nmax, cp.uint64)
    cps, cpc = A(nmax * NCP, cp.uint64), A(nmax * NCP, cp.int32)
    tabs, hdr, ntab = T["tab"], T["hdr"], T["ntab"]
    tsh = ntab * _d.TABW * 4
    nw = _u32(words.size // 4)
    mark("chunk table")
    # the eager passes of the single-image path; if they did not converge, the images are decoded one by one
    sync = k_("sync_pass")
    for j in range(_d.SYNC_GROUP):
        prev = changed[j - 1:] if j else _u64(0)
        sync((_d._ceil(nmax, 128),), (128,), (words, nw, tabs, hdr, nch_p, cstart, cend, cseg, segd, _i32(S), st_in,
                                              st_out, cnt, cps, cpc, prev, changed[j:], _i32(nmax), _i32(ntab),
                                              _i32(NCP), _i32(_d.sync_budget(total_ne)[0])), shared_mem=tsh)
        mark(f"sync pass {j}")
    del st_out
    excl = A(nmax + 1, cp.int64, zero=True)
    cp.cumsum(cnt, dtype=cp.int64, out=excl[1:])
    first = sblk_d[cseg] + excl[:nmax] - excl[cfirst[cseg]]
    del excl, cnt
    mark("prefix sums")
    coef, dcd, nq = A(Btot * 64, cp.int16), A(Btot, cp.int32), A(Btot, cp.uint8)
    k_("decode_write_b")((_d._ceil(nmax * (NCP + 1), 256),), (256,),
                         (words, nw, tabs, hdr, nch_p, cstart, cend, cseg, segd, cfirst, st_in, cps, cpc, _i32(S), first,
                          sblk_d, slim_d, simg_d, coef, dcd, nq, err, _i32(nmax), _i32(ntab), _i32(NCP)), shared_mem=tsh)
    del words, st_in, first, cstart, cend, cseg, cfirst, cps, cpc
    mark("write pass")
    d2 = dcd.reshape(Btot // bpm, bpm)
    comp_of = [b[0] for b in T["blocks"]]
    for ci in sorted(set(comp_of)):
        cols = [c for c in range(bpm) if comp_of[c] == ci]
        a, w = cols[0], len(cols)
        cs = cp.cumsum(d2[:, a:a + w].reshape(-1), dtype=cp.int32)
        k_("dc_apply_b")((_d._ceil(cs.size, 256),), (256,), (cs, _i32(w), _i32(a), _i32(bpm), Dd, _i32(N), dcd,
                                                             _u32(cs.size)))
        del cs
    mark("dc prediction")
    planes = A(pb, cp.uint8)
    k_("idct_islow_b")((Btot // 32,), (256,), (coef, nq, dcd, q_d, pix_d, Dd, _i32(N), planes, err))
    del coef, dcd, nq
    mark("idct")
    if epi:
        e = np.zeros(8, np.float32)
        e[0:3], e[3:6] = epi["scale"], epi["bias"]
        ei = e.view(np.int32)
        ei[6], ei[7] = int(epi["dtype"] == "float16"), int(epi["chw"])
        ed = cp.asarray(e)
        res_all = A(ob, cp.dtype(epi["dtype"]))
    else:
        ed = _u64(0)
        res_all = A(ob, cp.uint8)
    k_("color_b")((unit,), (128,), (planes, pix_d, up_d, Dd, _i32(N), _i32(mode), res_all, ed))
    mark("colour")
    del planes
    # errors, ends, the eager passes' flags: one copy back, waited for in _finish_part
    nres = 2 * N + _d.SYNC_GROUP
    if dec.canary:
        cp.concatenate([err, end, changed]).get(stream=s, out=slot.res[:nres], blocking=False)
    else:
        st.get(stream=s, out=slot.res[:nres], blocking=False)
    done = cp.cuda.Event(disable_timing=True)
    done.record(s)
    return dict(part=part, slot=slot, done=done, nres=nres, N=N, res_all=res_all, views=views, marks=marks,
                guards=dec._guards)


def _finish_part(dec, job, out, reasons):
    """Wait for a queued set, check it, and put its images in `out` (or raise _Single)."""
    slot, N, part, views, res_all, marks = job["slot"], job["N"], job["part"], job["views"], job["res_all"], job["marks"]
    try:
        job["done"].synchronize()
        res = slot.res[:job["nres"]].copy()
    finally:
        slot.busy = False
    if int(res[-1]):                           # not converged within the eager passes
        dec._guards = []
        raise _Single(ONE_SYNC, sync=True)
    if dec.canary:
        dec._guards = job["guards"]
        dec._check_guards()
    if marks:
        dec.stats["profile_ms"] = {marks[j][0]: round(cp.cuda.get_elapsed_time(marks[j - 1][1], marks[j][1]), 3)
                                   for j in range(1, len(marks))}
    for k, (i, data, h, g, ne, nseg, nt) in enumerate(part):
        e, warned = _d.warnings_of(int(res[k]), data, h.scan_start + int(res[N + k]))
        if e:
            reasons[i] = "; ".join(v for b, v in _d.ERRORS.items() if e & b)
            continue
        why = check_trailer(data, h.scan_start + int(res[N + k]))
        if why:
            reasons[i] = why
            continue
        if warned:
            why = _d.warned_reason(warned, dec.strict)
            if why is not None:
                reasons[i] = why
                continue
            dec.warnings[i] = "; ".join(warned)
        o, nel, shape = views[k]
        out[i] = res_all[o:o + nel].reshape(shape)

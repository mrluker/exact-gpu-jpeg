"""Fast exactness check on the public image set (no timing): every JPEG bench/public_set.py makes (17 images x 6
settings: quality 95 at 4:2:0, 4:2:2, 4:4:4 and gray, quality 90 at 4:2:0, quality 95 4:2:0 with optimised tables),
decoded by the GPU path one at a time (decode(cpu_below=0, fallback=False)) and all together (decode_batch), must equal
libjpeg-turbo's pixels (simplejpeg, accurate IDCT, fancy upsampling) byte for byte. Minutes, not the timed run's hour.
decode_batch takes each image's settings as one call: only the files that share Huffman tables and sampling go
through the batch kernels (the count is reported); the others go through decode(), as decode_batch routes them.

usage: python tools/public_exact.py <out.json> [--cache DIR] [--no-download]
Exit status 1 if any image differs or is declined.
"""
import io
import json
import os
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("EGJ_SRC") or os.path.join(HERE, "..", "src"))
sys.path.insert(0, os.path.join(HERE, "..", "bench"))
import numpy as np  # noqa: E402
import simplejpeg  # noqa: E402
from PIL import Image  # noqa: E402

import exact_gpu_jpeg as egj  # noqa: E402
import public_set  # noqa: E402

Image.MAX_IMAGE_PIXELS = None


def main():
    out, args = sys.argv[1], sys.argv[2:]
    cache = args[args.index("--cache") + 1] if "--cache" in args else os.path.join(tempfile.gettempdir(), "public-images")
    files = public_set.fetch(cache, "--no-download" not in args)
    egj.self_check()
    t0 = time.time()
    res = dict(device=egj.device_report().get("gpu"), images=len(files), settings=[s[0] for s in public_set.SETTINGS],
               single=dict(identical=0, differ=[], declined=[]), batch=dict(identical=0, differ=[], declined=[]),
               passes={}, chunk_bits={}, through_batch_kernels=0)
    dec = egj.Decoder()
    for k, p in enumerate(files):
        im = Image.open(p)
        im = im.convert("RGB")
        datas = []
        for name, q, sub, opt, gray in public_set.SETTINGS:
            b = io.BytesIO()
            (im.convert("L") if gray else im).save(b, "JPEG", quality=q, subsampling=sub if sub is not None else 0,
                                                   optimize=opt)
            datas.append((name, b.getvalue(), gray))
        for name, data, gray in datas:
            cs = "GRAY" if gray else "RGB"
            ref = simplejpeg.decode_jpeg(data, colorspace=cs, fastdct=False, fastupsample=False)
            g = dec.decode(data, cs)
            tag = f"{k}:{name}"
            if g is None:
                res["single"]["declined"].append((tag, dec.reason))
            elif np.array_equal(g.get(), ref):
                res["single"]["identical"] += 1
            else:
                res["single"]["differ"].append(tag)
            res["passes"][str(dec.stats.get("passes"))] = res["passes"].get(str(dec.stats.get("passes")), 0) + 1
            res["chunk_bits"][str(dec.stats.get("chunk_bits"))] = res["chunk_bits"].get(str(dec.stats.get("chunk_bits")), 0) + 1
        for gray in (False, True):                           # (a batch has one colourspace)
            sel = [(n, d) for n, d, g in datas if g == gray]
            cs = "GRAY" if gray else "RGB"
            got = dec.decode_batch([d for _, d in sel], cs)
            res["through_batch_kernels"] += dec.stats.get("batched", 0)
            for (name, data), g in zip(sel, got):
                tag = f"{k}:{name}"
                ref = simplejpeg.decode_jpeg(data, colorspace=cs, fastdct=False, fastupsample=False)
                if g is None:
                    res["batch"]["declined"].append((tag, dec.reasons))
                elif np.array_equal(g.get(), ref):
                    res["batch"]["identical"] += 1
                else:
                    res["batch"]["differ"].append(tag)
        print(f"{k + 1}/{len(files)} {im.width}x{im.height}: single {res['single']['identical']}, batch "
              f"{res['batch']['identical']} identical so far", flush=True)
    res["seconds"] = round(time.time() - t0, 1)
    n = len(files) * len(public_set.SETTINGS)
    ok = res["single"]["identical"] == n and res["batch"]["identical"] == n
    res["verdict"] = (f"{'PASS' if ok else 'FAIL'}: single {res['single']['identical']}/{n}, batch call "
                      f"{res['batch']['identical']}/{n} identical ({res['through_batch_kernels']} of them through the "
                      f"batch kernels, the rest through decode() as decode_batch routes them)")
    print(res["verdict"], flush=True)
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

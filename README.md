# exact-gpu-jpeg

**A JPEG codec for NVIDIA GPUs whose output is identical to the CPU libraries': decoded pixels equal
libjpeg-turbo's and encoded files equal Pillow's (libjpeg-turbo), byte for byte.** Every number and every test
result here is from one PC, a GTX 1070 on Windows 10, unless it says otherwise.

**0.2.0 is for big and cloud GPUs.** Development builds of it ran on two rented cards under Linux, an A100 and an RTX
5090, on 2026-12-04, every output identical to libjpeg-turbo's. Decoding batches on the A100 it was ahead of nvJPEG's
hardware JPEG engine from 1 MP up (2 MP: 8,508 images/s against 3,161; 24 MP: 834 against 267) and behind it below
that (0.25 MP: 15,437 against 18,262). These are single runs of builds from before the final 0.2.0, which has not
itself run on those cards: [every row, with the ones it loses](#an-a100-and-an-rtx-5090-single-runs-of-development-builds).
<!-- numbers: bench/results/20261204/max_throughput_a100_8315bae6.json, bench/results/20261204/max_throughput_rtx5090_8b2062ec.json -->

![exact-gpu-jpeg on a GTX 1070: a 30 MP camera photo decodes in 11.3 ms against 164 ms for nvJPEG and 185 ms for libjpeg-turbo on one CPU core; its pixels are identical to libjpeg-turbo on 102 of 102 public test JPEGs, nvJPEG's on 0 of 102.](docs/images/headline.svg)

**Also for Apple GPUs:** [exact-jpeg-metal](https://github.com/mrluker/exact-jpeg-metal) is the sister library for Macs and
iPhones (Metal), with the same byte-identical claim, tested on the same 102 public JPEGs.

**Tested hard.** 120,000 fuzzed inputs without a crash or hang. 2,250 test files, 1,259 of them real camera and phone
photos (Sony ILCE-7M4, 7M3 and 6300, iPhone X and 7 among them): every one it decoded on the GPU was byte-identical
to libjpeg-turbo, and the rest were declined to the CPU decoder. On a public set, imagecompression.info's 8-bit test
images (14 photos) and libjpeg-turbo's three benchmark frames, 17 images at 6 settings each: 102 of 102 decodes
identical to libjpeg-turbo, all on the GPU, and 68 of 68 comparable encodes byte-identical to Pillow's. The images
are downloaded by `bench/public_set.py`, which checks the two archives' SHA-256 and makes every JPEG in memory; no
image is in the repository.
<!-- numbers: bench/results/fuzz/summary_20261118.json; bench/results/exactness.json; public set: bench/results/20261118/public_set_run3.json (summary) -->

**What "identical" covers.** Decoding: 8-bit baseline and extended-sequential Huffman JPEGs with one scan,
grayscale or YCbCr, 4:4:4, 4:2:2, 4:2:0, 4:4:0, 4:1:1 and other integral sampling factors, with or without restart
markers, any valid Huffman tables. Encoding: RGB uint8 images, quality 1–100, 4:4:4 / 4:2:2 / 4:2:0, with or
without an ICC profile and EXIF. A file the GPU path declines (progressive and the rest in [the claim](#the-claim))
is decoded by the CPU decoder, the reference library itself, so the pixels are still identical. A file
libjpeg-turbo decodes only with a warning is declined by default, by both routes; `strict=False` gives
libjpeg-turbo's image and names the warning. A file libjpeg-turbo rejects is rejected by both routes. CMYK and YCCK
files are outside the claim (the CPU decoder converts them to RGB itself). The bytes are libjpeg-turbo's as built
for x86-64; not checked: other libjpeg-turbo versions, ARM64 (NEON) builds, other Pillow versions.

**Other decoders, measured.** On the 102 public-set JPEGs, against libjpeg-turbo with the accurate IDCT and fancy
upsampling: nvJPEG (through torchvision at its defaults, on the same GPU) was identical on 0 of 102 and differed by
up to 110 levels at 4:2:0, within 4 at 4:4:4 and within 1 for gray. Pillow, OpenCV, torchvision on the CPU and
libvips gave libjpeg-turbo's pixels on 102 of 102.
<!-- numbers: bench/results/20261118/public_set_run3.json (summary) -->

![Largest pixel difference from libjpeg-turbo on the 102 public-set JPEGs, by setting: exact-gpu-jpeg 0 levels at every setting (identical on 102 of 102); nvJPEG 110, 77, 4, 1, 108 and 110 levels (identical on none).](docs/images/nvjpeg-differences.svg)

**1. The same bytes.** Identical bytes mean:

- JPEG work moves to the GPU without changing any result, so existing tests, caches and file hashes keep working;
- a model sees the same pixels in training and in production, whichever machine decoded them;
- a file the GPU declines (progressive, for example) is decoded on the CPU instead, and nobody can tell which path
  ran.

**2. Fast on ordinary GPUs.** For baseline JPEGs, one image at a time from about 0.5 MP up and in batches at every
size measured, it is the fastest JPEG decoder we have measured on this GPU, which has no hardware JPEG engine. The
whole decode runs on the GPU, including the Huffman stage that most decoders leave on the CPU. On a GTX 1070:

- **16× faster decoding** than libjpeg-turbo on one CPU core: a 30 MP camera photo in 11.3 ms instead of 185 ms
  (nvJPEG on the same card: 164 ms). Against all eight CPU threads: 93 of these photos a second with two GPU
  threads, against 24.
- **Batches of small images:** pass a list and they are decoded together: 7,310 images a second at 0.25 MP and 1,881
  at 2 MP, 2.4 to 4.7× all eight CPU threads running libjpeg-turbo and 4.7 to 7.2× nvJPEG at its fastest.
- **Straight into your model:** decode to a normalised float16 CHW tensor in one pass, 1.9× faster than decoding and
  then converting (14.2 ms against 26.9 ms on 30 MP photos), with the same bits.
- **5.5× faster encoding** than Pillow, with the same bytes: a photo's three web exports (3840×2560, 1500×1000 and
  1200×800) from a NumPy array in 19.4 ms instead of 107 ms. When the pixels are already on the GPU (decode, edit,
  encode), 7.0 ms.
- **On the public set**, one image at a time, it was faster than both libjpeg-turbo on one thread and nvJPEG on all
  102 JPEGs: a median of 12.5× and 10.7×. The closest case is a rendered frame at 4:2:0, at 1.22× libjpeg-turbo.
<!-- numbers: bench/results/20261118/nvjpeg_direct.json (camera photo one at a time, batches); bench/results/20261118/bench.json (eight CPU threads, two GPU threads); bench/results/20261118/epilogue.json; bench/results/20261118/encode.json (the three sizes' pillow_ms, gpu_from_host_ms and gpu_ms, summed); bench/results/20261118/public_set_run3.json -->

![Decode throughput, images per second, one panel per size: exact-gpu-jpeg on 1 and 2 GPU threads against libjpeg-turbo on all 8 CPU threads and on 1 core: 444 and 462 against 388 and 89 at 2 MP, 131 and 144 against 37 and 9 at 24 MP, 88 and 93 against 24 and 5 for 30 MP camera photos.](docs/images/decode-throughput.png)

**3. Decoding the same photo again: UnHuff.** *UnHuff: a Huffman-free coefficient format for exact repeat JPEG decodes.* A viewer, a preview or a culling pass often decodes
the same file several times. `RepeatCache` keeps an UnHuff copy of a file in GPU memory, its decoded coefficients
packed with no Huffman coding, so a later
decode of that file skips the entropy decode, the slowest step. The pixels are the same as a fresh decode's.

```python
import exact_gpu_jpeg as egj

cache = egj.RepeatCache()
img = egj.decode("photo.jpg", cache=cache, check="light")    # a viewer, a preview, a culling pass
```

How much it saves depends on how the copy is checked against the file:

- **`check="light"`** compares the file's size, modification time and first 64 KiB with the last full read. On the
  12 camera photos (30 MP) a decode from the copy took 4.1 ms against 13.1 ms for a normal decode, about 3× faster.
  On the 14 public-set photos it took 1.4 ms against 4.2 ms. It misses a file rewritten past its first 64 KiB with
  its size and modification time kept, so it suits viewers, previews and culling, not files rewritten in place.
- **`check="full"`**, the default, reads the whole file and compares its full identity. On this PC that costs more
  than it saves: 18.3 ms against 13.1 ms for a normal decode of a 30 MP photo, and 5.5 ms against 4.2 ms on the public
  set. With the full check, the cache paid only below about 2 MP.

The copy costs GPU memory: 2.7 to 2.8 times the JPEG's size, from 0.1 to 24 MP. A cache holds up to 1 GB of copies
by default (`memory_bytes`) and drops the least recently used. Without a `RepeatCache` nothing about a file is kept.
When and why it pays, and what it guarantees: [Decode the same file again](docs/repeat.md).
<!-- numbers: bench/results/20261118/repeat_paths.json (medians of 7 rounds of 5 calls, from a path, the result on the GPU); bench/results/20261118/repeat_sizes.json (the 2 MP crossing); bench/results/20261118/copy_forms.json (bytes: packed / jpeg) -->

![Decoding the same file again: for 12 camera photos (30 MP), a normal decode 13.1 ms, from the UnHuff copy with check="light" 4.1 ms (3.2x faster), with check="full" (the default) 18.3 ms; for 14 public-set photos 4.2, 1.4 and 5.5 ms.](docs/images/repeat-cache.png)

**4. Routing: GPU, CPU, or both.** exact-gpu-jpeg picks a route for every call by itself: one small image (below
a size it measures once on each machine, `cpu_below`) is decoded by libjpeg-turbo on the CPU, which is faster for
it; a file the GPU path cannot reproduce exactly goes to libjpeg-turbo too; everything else runs on the GPU, and a
list is decoded as one GPU batch. Every route gives the same bytes. A program can also split a stream of files
between GPU threads and libjpeg-turbo threads. On this PC that paid for small and mid-size images (1.46x two GPU
threads alone at 2 MP, 1.09x at 6 MP, 1.06x on 30 MP camera photos) and not at 12 and 24 MP (0.97x and 0.95x).
The library does not make this split by itself; how to: [Decode many files in one call](docs/batches.md). For encodes, an
exact split (Pillow on the CPU threads) did not pay.

![Routing in exact-gpu-jpeg: on every call the library sends one small image, or a file the GPU cannot reproduce exactly, to libjpeg-turbo on the CPU, and everything else to the GPU; a program can also split a stream between 2 GPU threads and libjpeg-turbo threads, which on this PC paid at 2 and 6 MP and on 30 MP photos and not at 12 and 24 MP.](docs/images/routing.svg)

![Decoding a stream on the GPU and the CPU together, images per second, all bars from one run: at 2 MP 2 GPU threads 578, 8 CPU threads 571, 2 GPU threads plus 6 CPU threads 842 (1.46x); at 24 MP 194, 44.9 and 185 at best (slower than the GPU alone).](docs/images/decode-hybrid.png)
<!-- numbers: bench/results/20261119 (hybrid_throughput, hybrid_encode); routes: docs/exactness.md, docs/small-images.md -->

**Where it loses, or is unproven.**

- **One small image at a time.** At 0.25 MP one call per image does 887 images a second, against 1,122 for
  libjpeg-turbo on one thread and 947 for nvJPEG. Pass a list: in batches the same images are 7,310 a second.
- **The CPU route for one small image.** Below a size measured once on each machine (`cpu_below`), `decode`
  decodes on the CPU and uploads, which is faster for the smallest images: 0.37 ms against 1.01 ms on the GPU at
  0.02 MP. The measurement varies from run to run and does not yet take the subsampling into account. Two fresh
  measurements on this PC gave 166,294 and 259,010 pixels. With the higher one, a 0.25 MP 4:2:0 image took 1.36 ms
  on the CPU route against 1.11 ms on the GPU. At 4:4:4 the CPU route was slower from 0.1 MP: 1.38 ms against
  0.85 ms at 0.2 MP. `cpu_below=0` always uses the GPU ([Small images](docs/small-images.md)).
- **Small encodes against all eight CPU threads.** At 1200x800, simplejpeg on eight threads encodes 1,305 images a
  second, against 1,049 for this library from GPU memory and 567 from host memory. From host memory it is also
  slower at 1500x1000 (378 against 482). One image at a time it is faster than both CPU encoders at every size.
- **After a pause.** The figures here are for a busy GPU. After five to ten seconds of idleness the card may drop to
  a lower clock: a 24 MP decode then took 16 to 18 ms instead of about 6, in 1 of 8 tries after 5 s and 1 of 6
  after 10 s. After a quarter of a second, a small decode took 1.34 ms against 0.96 ms in a loop
  ([An idle GPU](docs/first-call.md)).
- **Progressive files** go to the CPU decoder, so they cost libjpeg-turbo's decode plus the upload: slower than
  libjpeg-turbo alone (338 to 400 ms against 288 to 358 ms for 8K files). nvJPEG decodes them on the GPU, faster,
  with different pixels.
- **Batches of very small images.** At 0.05 MP libjpeg-turbo on all eight threads decodes 19,158 images a second,
  against 14,115 for a batch here.
- **Small images on big cards** (single runs of development builds). On the A100, nvJPEG's hardware JPEG engine and
  libjpeg-turbo on 27 CPU threads both decoded more images a second up to 0.25 MP (there 18,262 and 24,882 against
  15,437). On the RTX 5090 nvJPEG did at 0.01 and 0.05 MP, and libjpeg-turbo on 12 threads at 0.01 MP.
- **Very large images on the A100 with the settings that build chose by itself:** at 100 MP, 43 and 45 images a
  second in two runs, against 66 for nvJPEG's hardware engine. With `EGJ_TUNE=off` it was 134.
<!-- numbers: bench/results/20261206/max_throughput_1070.json (0.05 MP batches); bench/results/20261204 (A100, RTX 5090); bench/results/20261118/nvjpeg_direct.json (one at a time, batches); bench/results/20261118/encode.json; bench/results/20261118/idle_gpu.json; bench/results/20261118/public_files.json (progressive); bench/results/20261118/small_image.json (CPU route: medians of 8, limit_at_start 259,010) and bench/results/20261118/reproduce.conditions.json (cpu_below_before_run 166,294) -->

Measured on one PC, except where an A100 or an RTX 5090 is named: an NVIDIA GTX 1070 (2016, 8 GB) and an Intel
i7-6700, on Windows 10.

### Against nvJPEG and libjpeg-turbo, on a GTX 1070

**One image at a time** (images per second; each call decodes one image and waits for it):

| | exact-gpu-jpeg | nvJPEG, own API | libjpeg-turbo, one thread | vs nvJPEG | vs libjpeg-turbo |
|---|---|---|---|---|---|
| one 30 MP camera photo (4:2:2) | **88.5** (11.3 ms) | 6.1 | 5.4 | **14.5× faster** | 16.4× faster |
| 2 MP (1736×1160, 4:2:0) | **548** | 178 | 130 | **3.1× faster** | 4.2× faster |
| 0.25 MP (616×408, 4:2:0) | 887 | 947 | **1,122** | 0.94× (slower) | 0.79× (slower) |

![One image at a time, images per second by size: exact-gpu-jpeg 887 at 0.25 MP (slower than nvJPEG's 947 and libjpeg-turbo's 1,122 on one core), then 763, 665, 548 and 410 from 0.5 to 6 MP and 88.5 for 30 MP camera photos, ahead of both from 0.5 MP up.](docs/images/one-at-a-time.png)

**Many images at once** (images per second; batches of 64 different JPEGs):

| | exact-gpu-jpeg, `decode_batch` | nvJPEG at its fastest (batched, GPU_HYBRID) | libjpeg-turbo, 8 threads | vs nvJPEG | vs libjpeg-turbo |
|---|---|---|---|---|---|
| 0.25 MP (616×408, 4:2:0) | **7,310** | 1,562 | 3,046 | **4.7× faster** | 2.4× faster |
| 2 MP (1736×1160, 4:2:0) | **1,881** | 288 | 440 | **6.5× faster** | 4.3× faster |
| 6 MP (3000×2000, 4:2:0) | **730** | 101 | 154 | **7.2× faster** | 4.7× faster |

| output | |
|---|---|
| exact-gpu-jpeg | byte-identical to libjpeg-turbo, on every image of both tables |
| nvJPEG | not identical on any image, whichever API and back end: up to 15 levels off on the camera photos (4:2:2), up to 38 to 50 in the size sets (4:2:0); mean differences 0.47 on the camera photos and 0.52 to 0.64 in the size sets; up to 110 on the 102 public-set JPEGs (4:2:0, through torchvision) |
<!-- numbers: bench/results/20261118/nvjpeg_direct.json (both tables and the output row); public set: bench/results/20261118/public_set_run3.json -->

![Decoding batches of 64 JPEGs, images per second: exact-gpu-jpeg 7,310 at 0.25 MP, 4,942 at 0.5 MP, 3,194 at 1 MP, 1,881 at 2 MP and 730 at 6 MP, 4.7 to 7.2x nvJPEG at its fastest and 2.4 to 4.7x libjpeg-turbo on 8 CPU threads.](docs/images/batch-throughput.png)

One run on 2026-11-18 (`bench/nvjpeg_direct.py`), from the JPEG bytes in host memory to the decoded RGB image, file
reads not included. This GPU has no hardware JPEG engine, so nvJPEG runs its CUDA path here. Across the two
tables, one call per small image is slower than the others' batched routes up to 1 MP: that is what a list is
for. What was compared, and how: [Reproduce the benchmark](docs/benchmarks.md#against-nvjpeg-and-libjpeg-turbo).
nvJPEG's differences grow with chroma subsampling: on the public set it is within 4 levels at 4:4:4 and up to 110
at 4:2:0.

**nvJPEG's encoder, measured.** nvJPEG's encoder through `torchvision.io.encode_jpeg` on a CUDA tensor writes 4:4:4
at its defaults, so it was compared at quality 95, 4:4:4, on the 17 public-set images, against libjpeg-turbo's
file at the same setting (which this library's encoder reproduces byte for byte). Its files were identical on 0 of
17. They were 95.8% to 99.9% of libjpeg-turbo's size and 0.02 to 3.47 dB lower in PSNR against the source image,
lower on every image (both files decoded with libjpeg-turbo). This is a measured statement about one setting: the
two encoders need not mean the same thing by "quality 95".
<!-- numbers: bench/results/20261118/public_set_run3.json (summary: nvjpeg_encode_q95_444) -->

![Encoding a photo's three web exports, one at a time, ms per image: at 3840x2560 exact-gpu-jpeg 15.0 ms from host memory and 5.18 ms with the pixels already on the GPU, against 60.4 ms for simplejpeg and 90.6 ms for Pillow; its files are byte-identical to Pillow's.](docs/images/encode.png)

![Encoding many images at once, images per second: at 3840x2560 exact-gpu-jpeg with the pixels on the GPU does 218 on 2 GPU threads, 3.3x simplejpeg on 8 CPU threads (66.2), and 69.7 from host memory; at 1200x800 simplejpeg on 8 CPU threads is fastest at 1,305, against 1,049 for exact-gpu-jpeg from GPU memory and 567 from host memory. Pillow, the byte-identical reference, does 13 to 204.](docs/images/encode-throughput.png)

**The public set.** `python bench/public_set.py out.json` repeats these checks and times on your own GPU: it downloads
imagecompression.info's 8-bit test images and libjpeg-turbo's three benchmark frames, checks the archives' SHA-256
and makes the 102 JPEGs in memory ([Reproduce the benchmark](docs/benchmarks.md#the-public-image-set)).

### Version 0.2.0 on the GTX 1070, measured three times

**Many images at once** (images per second: each cell is the median of three rounds, with the lowest and highest in
brackets; exact-gpu-jpeg: one `Decoder` on one thread, the whole set in one `decode_batch` call, the tuner on as
by default; nvJPEG at the fastest of its back ends, batched, on one or two threads; libjpeg-turbo on 8 threads):

| set | exact-gpu-jpeg | nvJPEG at its fastest | libjpeg-turbo, 8 threads | vs nvJPEG | vs libjpeg-turbo |
|---|---|---|---|---|---|
| 0.05 MP, 64 images | 14,115 (14,076–14,398) | 3,896 (3,890–3,905) | **19,158** (19,122–19,363) | 3.6× faster | 0.74× (slower) |
| 0.25 MP, 64 images | **7,536** (7,495–7,573) | 1,543 (1,453–1,545) | 4,893 (4,811–4,929) | 4.9× faster | 1.5× faster |
| 2 MP, 64 images | **1,768** (1,761–1,773) | 231 (230–232) | 536 (535–545) | 7.6× faster | 3.3× faster |
| 6 MP, 64 images | **669** (667–671) | 74 (70–74) | 189 (186–190) | 9.0× faster | 3.5× faster |
| 24 MP, 12 images | **173** (173–174) | 20 (17–21) | 50 (50–51) | 8.6× faster | 3.4× faster |
| the 17 public-set photos (1.2 to 39 MP, quality 95) | **320** (317–321) | 36 (36–37) | 93 (92–94) | 8.9× faster | 3.4× faster |
<!-- numbers: bench/results/20261206/max_throughput_1070.json (best ours, cpu and nvjpeg rows of each set); 0.1.0 against 0.2.0: bench/results/20261205/version_ab_1070.json -->

One run on 2026-12-06 of `python bench/max_throughput.py out.json --sweep --rounds 3 --sizes 0.05,0.25,2,6,24
--sets 0.05mp_q90_420,0.25mp_q90_420,2mp_q90_420,6mp_q90_420,24mp_q90_420,public_q95_420 --batches 64 --streams 1
--seconds 2 --no-host`, from the JPEG bytes in host memory to the decoded RGB image on the GPU. The size sets are made by the benchmark itself (quality 90, 4:2:0), not
the photo crops of the tables above, and the harness is another, so rows do not compare across the two. The rounds
are interleaved: exact-gpu-jpeg's cells among themselves, then nvJPEG's and libjpeg-turbo's among themselves. Every
output was checked: exact-gpu-jpeg's identical to libjpeg-turbo's on every image, nvJPEG's on none (its largest
difference 69 to 110 levels, by set). On this card the tuner keeps the fixed rule: none of its choices beat the rule side by side (three interleaved
rounds, whole calls) by more than 3% and the noise, so `auto` and `EGJ_TUNE=off` ran the same settings; what it is
for is large cards ([Big and cloud GPUs](docs/big-gpus.md)).

### An A100 and an RTX 5090: single runs of development builds

**Read these as the shape of the curve, not as figures for 0.2.0.** Each table is one run, on 2026-12-04, on a
rented Linux machine, of a development build from before the final 0.2.0: commit `8315bae6` on the A100,
`8b2062ec` on the RTX 5090 (that history is not public). The final 0.2.0 has not run on either card; its tuner and
its memory budget changed after those builds. No build ran twice on the same card, so there are no medians or ranges to give.

Images per second; in brackets, the number of images in the set. Bold: the fastest of the three.

**A100** (SXM4, 80 GB), 27 CPUs of an AMD EPYC 7763 machine:

| images | exact-gpu-jpeg | nvJPEG at its fastest (the card's hardware JPEG engine, every row) | libjpeg-turbo, 27 threads | vs nvJPEG | vs libjpeg-turbo |
|---|---|---|---|---|---|
| 0.01 MP (64) | 22,724 | **82,654** | 51,478 | 0.27× (slower) | 0.44× (slower) |
| 0.05 MP (64) | 19,400 | 52,110 | **54,610** | 0.37× (slower) | 0.36× (slower) |
| 0.25 MP (64) | 15,437 | 18,262 | **24,882** | 0.85× (slower) | 0.62× (slower) |
| 1 MP (64) | **13,030** | 5,865 | 7,041 | 2.2× faster | 1.9× faster |
| 2 MP (64) | **8,508** | 3,161 | 3,720 | 2.7× faster | 2.3× faster |
| 2 MP, quality 75 (64) | **12,078** | 3,804 | 4,719 | 3.2× faster | 2.6× faster |
| 2 MP, quality 95, 4:4:4 (64) | **6,152** | 1,689 | 1,897 | 3.6× faster | 3.2× faster |
| 6 MP (64) | **3,931** | 1,182 | 1,245 | 3.3× faster | 3.2× faster |
| 12 MP (16) | **2,213** | 504 | 252 | 4.4× faster | 8.8× faster |
| 24 MP (12) | **834** | 267 | 116 | 3.1× faster | 7.2× faster |
| 48 MP (6) | **349** | 102 | 55 | 3.4× faster | 6.3× faster |
| 100 MP (4) | **77** | 66 | 22 | 1.2× faster | 3.5× faster |
| the public set, quality 95 (17) | **2,474** | 336 | 439 | 7.4× faster | 5.6× faster |

**RTX 5090** (32 GB, no JPEG engine nvJPEG could use), 12 CPUs of an AMD EPYC 7543 machine:

| images | exact-gpu-jpeg | nvJPEG at its fastest | libjpeg-turbo, 12 threads | vs nvJPEG | vs libjpeg-turbo |
|---|---|---|---|---|---|
| 0.01 MP (64) | 17,235 | **56,676** | 26,702 | 0.30× (slower) | 0.65× (slower) |
| 0.05 MP (64) | 23,372 | **24,107** | 19,630 | 0.97× (slower) | 1.2× faster |
| 0.25 MP (64) | **15,687** | 6,413 | 9,174 | 2.4× faster | 1.7× faster |
| 1 MP (64) | **11,297** | 1,950 | 2,155 | 5.8× faster | 5.2× faster |
| 2 MP (64) | **7,218** | 1,092 | 1,251 | 6.6× faster | 5.8× faster |
| 2 MP, quality 75 (64) | **11,739** | 1,625 | 1,630 | 7.2× faster | 7.2× faster |
| 2 MP, quality 95, 4:4:4 (64) | **6,196** | 537 | 687 | 11.5× faster | 9.0× faster |
| 6 MP (64) | **4,089** | 420 | 471 | 9.7× faster | 8.7× faster |
| 12 MP (16) | **2,377** | 81 | 214 | 29.4× faster | 11.1× faster |
| 24 MP (12) | **702** | 41 | 119 | 17.1× faster | 5.9× faster |
| 48 MP (6) | **220** | 20 | 57 | 11.1× faster | 3.9× faster |
| 100 MP (4) | **120** | 10 | 29 | 12.7× faster | 4.2× faster |
| the public set, quality 95 (17) | **1,663** | 60 | 198 | 27.6× faster | 8.4× faster |
<!-- numbers: bench/results/20261204/max_throughput_a100_8315bae6.json, bench/results/20261204/max_throughput_rtx5090_8b2062ec.json -->

- **What a cell is.** `bench/max_throughput.py --sweep`, about 3 seconds a setting, from the JPEG bytes in host memory
  to the RGB image on the GPU. Each decoder gets the fastest of the settings tried: for exact-gpu-jpeg up to nine
  (calls of 1, 16 or 64 images on 1, 2 or 4 decoders), for nvJPEG each back end on 1 or 2 threads (12.3.5, batches of
  the whole set). The best of several single runs flatters whoever had more settings to try.
- **What the library chose by itself** on the A100 was often slower than the table: 34 to 44% from 12 MP up, 28 to
  31% on the public set ([the tuner's own rows](docs/big-gpus.md#what-the-library-sets-by-itself-the-tuner)). With its
  tuner off it was faster than the table at 24 MP (936) and 100 MP (134). The RTX 5090 run did not measure either.
- **How far a single run can be trusted.** The build that ran on the RTX 5090 also ran on the A100: it was 10 to 23%
  faster there than the table from 0.01 to 2 MP at quality 90 (2 MP: 10,498) and slower from 12 MP up (24 MP: 312
  against 834).
  <!-- numbers: bench/results/20261204/max_throughput_a100_8b2062ec.json -->
- **Outputs.** exact-gpu-jpeg's were identical to libjpeg-turbo's on every image of every set, and on 102 of 102
  public-set JPEGs, one at a time and in batches, on both cards. nvJPEG's were identical on none.
- The sets are the benchmark's own (quality 90, 4:2:0 unless named), and the 17 public-set images. libjpeg-turbo's
  rate a megapixel on the A100's machine falls by more than half between 6 and 12 MP; the cause was not looked into.

More on both cards: [Big and cloud GPUs](docs/big-gpus.md).

### The claim

| | decoding | encoding |
|---|---|---|
| equal to | **libjpeg-turbo 3.1.2** (as bundled in simplejpeg 1.9.0) with the accurate integer IDCT and fancy upsampling, in its AVX2, SSE2 and plain C code paths; Pillow 13.0.0 (libjpeg-turbo 3.2.0) gave the same images | **Pillow 13.0.0** (libjpeg-turbo 3.2.0) with its default settings |
| what is equal | every byte of the decoded pixels (RGB, BGR or GRAY) | every byte of the file: header, tables and compressed data |
| for | 8-bit baseline and extended-sequential Huffman JPEGs with one scan: grayscale or YCbCr; 4:4:4, 4:2:2, 4:2:0, 4:4:0, 4:1:1 and other integral sampling factors; with or without restart markers; any valid Huffman tables | RGB uint8 images, quality 1–100, 4:4:4 / 4:2:2 / 4:2:0, with or without an ICC profile and EXIF |
| declined, never approximated | progressive, arithmetic-coded, lossless, hierarchical, 12-bit, RGB-coded and multi-scan files, fractional sampling factors, and coefficients on which libjpeg-turbo's own code paths disagree. `decode()` then uses the CPU decoder (the reference library itself), so the caller still gets the reference pixels | everything Pillow's defaults do not write (optimised tables, progressive, restart markers, grayscale or CMYK input): not offered |
| files libjpeg-turbo warns about | no end marker or data that ends early, extraneous bytes before a marker, a JFIF version other than 1.x (before or after the scan), an unknown Adobe transform, a malformed ICC profile, any other libjpeg-turbo warning: declined by the GPU path, and the CPU decoder raises for them too, by default; `strict=False` gives libjpeg-turbo's image and names the warning | |
| rejected | a file libjpeg-turbo rejects is rejected by both routes | |
| outside the claim | CMYK and YCCK (four-component) files: decoded by the CPU decoder with its own colour conversion, because libjpeg-turbo has none to RGB; the reason says so | |
| not checked | other libjpeg-turbo versions; ARM64 (NEON) builds were not analysed: the bytes are libjpeg-turbo's as built for x86-64 (its C and SSE2/AVX2 code) | other Pillow versions |

![What decode() does with a file: small images go to the CPU decoder; files the GPU path can reproduce exactly are decoded on the GPU; declined files go to the CPU decoder, libjpeg-turbo itself; a file libjpeg-turbo warns about raises by default and is returned with the warning named when strict=False; a file libjpeg-turbo rejects raises on both routes.](docs/images/decode-routes.svg)

`strict` is a keyword of `decode()`, `decode_batch()`, `decode_cpu()` and `Decoder`. Where the warning is reported, which warned files the GPU path itself decodes, and unused bytes at the end of the scan:
[The claim in one table](docs/exactness.md#the-claim-in-one-table). The evidence for each row, and how to check your
own files: [Check what "identical" means](docs/exactness.md).

## Install

```bash
git clone https://github.com/mrluker/exact-gpu-jpeg
cd exact-gpu-jpeg
pip install "cupy-cuda12x[ctk]"   # CuPy with the CUDA 12 runtime and NVRTC from pip
pip install -e .                  # from the checkout (with simplejpeg, the CPU decoder for the fallback)
```

Install from GitHub; not on PyPI yet. On a GPU older than Turing (a GTX 10-series card, for example) use the CUDA 12
packages as above: CUDA 13 dropped those GPUs. Requirements: [Install, decode, encode](docs/getting-started.md).

## Use

```python
import exact_gpu_jpeg as egj

img = egj.decode("photo.jpg")                    # CuPy uint8 (H, W, 3), RGB, on the GPU
imgs = egj.decode(["a.jpg", "b.jpg", data])      # a list: decoded together, a list of images
data = egj.encode(img, quality=90, subsampling="444", icc_profile=icc, exif=exif)   # bytes, as Pillow writes
```

## Documentation

- [Install, decode, encode](docs/getting-started.md): requirements, the pip lines, first decode and encode, `self_check()`.
- [Decode a JPEG to a GPU array](docs/decode.md): files and bytes, colour spaces, model inputs, torch tensors, declined files.
- [Encode a GPU image to a JPEG](docs/encode.md): bytes or a file, quality, subsampling, ICC and EXIF, the Pillow call it equals.
- [Decode many files in one call](docs/batches.md): lists, `decode_batch`, which files share a batch, memory.
- [Decode into your own GPU work](docs/pipelines.md): `decode_async`, `upload_ahead`, `encode_async` and `ready=`.
- [Check what "identical" means](docs/exactness.md): the claim, what is declined, the fast modes, checking your own files.
- [Small images and the CPU route](docs/small-images.md): `cpu_below`, the measured value, the settings file.
- [The first call, warm-up and an idle GPU](docs/first-call.md): what the first calls cost and where to pay it.
- [Run on a GPU it has never seen](docs/new-gpu.md): the device check, the self-check, `device_report()`.
- [Reproduce the benchmark](docs/benchmarks.md): `python bench/reproduce.py` and every benchmark table.
- [When something is wrong](docs/troubleshooting.md): symptom, cause and fix.
- [Who it is for](docs/use-cases.md): photo editors, culling, re-exports, image servers, training loops; and who not.
- [How it works, limits, what is not done](docs/how-it-works.md): the design, safety, limitations, prior work.
- [Big and cloud GPUs](docs/big-gpus.md): the tuner, one memory budget for several decoders, small images and the host, CPU counts and NUMA on rented machines, how to measure honestly.
- [Every name, option and variable](docs/reference.md): the full reference.
- [White paper](docs/white-paper.md): the method, the evidence, every measurement and the limits, in one document.

## Tested configuration

The only one for this release: Windows 10 (64-bit), an NVIDIA GTX 1070 (8 GB, compute capability 6.1)
with driver 560.94, Python 3.12, CuPy 14.2.0 with the CUDA 12.9 runtime packages from pip. A clean install was
checked on that PC: a new virtual environment, every package from downloaded wheels only, no CUDA Toolkit and no
CUDA environment variables, then the examples above, the test suite and `bench/reproduce.py`. That cannot show
how a different driver, GPU or operating system behaves. Development builds before 0.2.0 ran under Linux on an A100 and
an RTX 5090 (driver 595.112.07, Python 3.12, CuPy 14.2.0), [with identical pixels](#an-a100-and-an-rtx-5090-single-runs-of-development-builds);
0.2.0 itself has not been run there, and CUDA 11 has not been run at all; see [Not done yet](docs/how-it-works.md#not-done-yet).

Status: version 0.2.0. Changes: [CHANGELOG.md](CHANGELOG.md).

### Running on cloud machines

Two things a rented container machine does differently, seen on RunPod with an RTX 5090 and an A100:

- **CPU count.** `os.cpu_count()` there is the host's (120 and 256), not the container's share (a cgroup quota of
  12.75 and 27.2 CPUs). `egj.cpus()` reads the quota; the library uses it wherever it sizes a thread pool, and a
  program splitting work between the GPU and CPU threads should too. `EGJ_CPUS` pins it.
- **Host memory.** The library allocates no large host arrays per decode (images stay on the GPU; the input buffer
  is page-locked once and reused). A program that copies images back should do the same: one page-locked buffer,
  reused (`img.get(out=host)`, see [Back to host memory](docs/decode.md#back-to-host-memory)). On one A100 host,
  new NumPy memory with NumPy's huge-page advice stalled: 120 MB took 7.6 s, against 0.065 s with
  `NUMPY_MADVISE_HUGEPAGE=0`. On the 5090's host the advice made it faster. Time a large `np.empty` + fill once on a
  new machine, and set `NUMPY_MADVISE_HUGEPAGE=0` only where it stalls (`tools/pod/pod_setup.sh` does this check).
- **CPU threads beside the GPU.** The thread that feeds the GPU needs its own core. With 27 CPUs (the A100's
  quota), in single runs of a development build, libjpeg-turbo threads beside the GPU added 17% (2 MP: 9,449 to 11,086 images/s); with 12 (the 5090's) they
  took 8% away (9,466 to 8,750), the GPU being fast enough that its feeder was the limit. Measure before splitting
  a stream between the two (`bench/max_throughput.py`, `bench/hybrid_throughput.py`).
<!-- numbers: bench/results/20261204/max_throughput_a100_badf2aa1.json, bench/results/20261204/max_throughput_rtx5090_badf2aa1.json -->

## Credit

The Huffman stage is self-synchronising parallel decoding, the method of André Weißenberger and Bertil Schmidt
(ICPP 2018), going back to Shmuel T. Klein and Yair Wiseman (2003); this implementation was written from the papers.
The arithmetic is ported from libjpeg-turbo / the Independent JPEG Group's library. Full citations and what this
library adds: [Prior work and credit](docs/how-it-works.md#prior-work-and-credit).

![Parallel Huffman decoding by self-synchronisation, in four steps: the stream is cut into chunks; each chunk decodes from a guessed state and falls into step with the true code boundaries; passes repeat until every chunk's entry matches the previous chunk's exit; then a write pass decodes every checkpoint piece in its own thread.](docs/images/huffman-sync.svg)

## License

Copyright (c) 2026 Luke Riley. MIT for this project's code. Parts are ported from libjpeg-turbo and remain under the IJG License:
**this software is based in part on the work of the Independent JPEG Group.** See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for what was ported and changed, and `licenses/` for the
libjpeg-turbo and IJG texts.

## In memory

This library is dedicated to the memory of Rudy Sepp, Enoch Carlson and Timothy Carlson.

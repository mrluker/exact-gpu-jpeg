# Big and cloud GPUs

How to get the most from the library on a large card (an A100, an RTX 5090) and on a rented container machine, from
two rentals on 2026-12-04 (RunPod: an A100-SXM4-80GB on 2x AMD EPYC 7763, and an RTX 5090 on a 12-CPU share of 2x
AMD EPYC 7543). Every figure of those two cards is from one run of `bench/max_throughput.py` on a development build
from before the final 0.2.0, commit 8315bae6 unless it says otherwise (that history is not public), every output
checked against libjpeg-turbo. The final 0.2.0 has not run on them. They are single runs, not the three-round medians
[How to measure](#how-to-measure-it-honestly) asks for, so read them as the shape of the curve, not as numbers to
quote.

## What the library sets by itself: the tuner

The work sizes that suit a GTX 1070 do not suit an A100. `egj.tune()` measures them on the card in hand:

- **The Huffman chunk size**, for one image at a time (7 bands of entropy-coded size, timed as the whole decode) and
  for a batch's sets (4 bands of the median image's entropy-coded bytes, the same bands as below).
- **The set size and the decodes in flight** of `decode_batch`, per band of image size (under 256 KB, 256 KB to 2
  MB, 2 to 8 MB, 8 MB and more of entropy-coded data a file): sets of 1 (one by one), 8, 16, 32 or 64 images, x 1,
  2 or 4 decoders in flight, each cell a timed run, the top three measured twice more (the median); the fewest in
  flight, then the smallest set, within 3% of the fastest.
- **Then each choice is confirmed** side by side with the fixed rule: three rounds, interleaved, the order
  alternating; one image at a time on the band's images, and for batches whole `decode_batch` calls of the band's
  set with everything chosen for the band at once (chunk size, set size, decodes in flight). A choice replaces the
  rule only when its median beats the rule's by more than 3% and more than the spread of those rounds; otherwise the
  rule stays, and `device_report()["tuning"]["values"]` says so with the numbers (`["confirm"]` has every round).
  On the GTX 1070 the chunk size and the sets, each measured alone, gained 23 to 27%, and together, in whole calls,
  nothing (2.4% fewer to 0.4% more images a second than the rule); with the check, every choice there lost or tied
  the rule side by side (8.5% fewer to 12.3% more images a second, against noise of up to 32%), so the rule stays on
  that card.
- **The CPU / GPU crossover** for one small image (`cpu_below`), measured as before.

It uses built-in generated images (0.05 to 100 MP, photo-like content, made by the library's own encoder) and
compares every output of every candidate with the fixed rule's output; nothing it picks changes a pixel. An
earlier form of it, before the side-by-side checks, ran in 20.4 s on the A100, and in 2.5 s on the RTX 5090 without
the set-size grid (commit 8b2062ec). With them it takes
72 s on the GTX 1070 (its time budget is 90 s of measuring; a run over it is used but not saved).

By default it runs in the background after the first decode, one band at a time, only while your program is not
decoding (`EGJ_TUNE=background`); until a band is done, the fixed rule applies to it, so a first call never waits.
`EGJ_TUNE=now` tunes at the first decode instead, `EGJ_TUNE=off` keeps the fixed rule, and `egj.tune(force=True)`
measures again. Each band prints one line on stderr when it starts and ends (`EGJ_TUNE_LOG=0`: none), naming the
fastest cell and, when a smaller one within 3% was chosen, which. The result is cached in the settings file per GPU,
driver and library version. In the background it never measures under your program's load: a band waits until the
program is idle (it gives up after 10 minutes without an idle moment, and tries again in the next process), and a
band whose decodes were overlapped or declined three times is left out; a table with bands left out is used by that
process and not saved, so the next process measures them.

Your settings win over it: `Decoder.set_images` or `EGJ_SET_IMAGES` (images a set), `EGJ_IN_FLIGHT`,
`EGJ_CHUNK_BITS`, `EGJ_CHUNK_SHIFT`. `egj.device_report()["tuning"]["values"]` lists every value in use with its source:
`pinned`, `measured`, `cached` or `default`.

What an earlier form of the tuner did on the A100 (commit 8315bae6: no side-by-side checks, and one in-flight count for
everything over 2 MB of data a file). One call of the whole set on `suggested_in_flight()` decoders, the path a program
gets without choosing anything, against `EGJ_TUNE=off`, images/s:

| images | tuned (two runs) | fixed rule (one run) |
|---|---|---|
| 0.01 MP | **20,143 and 20,715** | 8,906 |
| 0.05 MP | **14,976 and 22,650** | 8,848 |
| 0.25 MP | **11,489 and 17,862** | 8,785 |
| 1 MP | **10,011 and 13,755** | 8,729 |
| 2 MP | **8,055 and 8,086** | 4,759 |
| 2 MP, quality 75 | **12,270 and 12,273** | 8,292 |
| 2 MP, quality 95, 4:4:4 | **6,518 and 6,574** | 3,192 |
| 6 MP | **3,916 and 3,924** | 3,156 |
| 12 MP | 1,334 and 1,345 | **2,137** |
| 24 MP | 547 and 550 | **936** |
| 48 MP | 210 and 211 | **315** |
| 100 MP | 43 and 45 | **134** |
| the public set, quality 95 | **1,718 and 1,776** | 1,092 |
<!-- numbers: bench/results/20261204/max_throughput_a100_8315bae6.json (the "auto" rows) -->

Up to 6 MP and on the public set it did 1.1 to 2.6 times the fixed rule's images. From 12 MP up it was wrong, and did
a third to two thirds of them: its one in-flight count was chosen on 6 MP test images. Both were changed for 0.2.0:
that band is split at 8 MB and measured on large images, and a choice that does not beat the rule side by side is
dropped. What 0.2.0's tuner chooses on an A100 or an RTX 5090 has not been measured.

## Against libjpeg-turbo and nvJPEG

Every row, for both cards: [the README's tables](../README.md#an-a100-and-an-rtx-5090-single-runs-of-development-builds).

- **A100, against its hardware JPEG engines** (nvJPEG's fastest back end there on every row): ahead from 1 MP up (13,030
  images/s against 5,865) to 100 MP (77 against 66), behind below (0.25 MP: 15,437 against 18,262; 0.01 MP: 22,724
  against 82,654). Below 1 MP the host's work per image is the limit (next section).
- **RTX 5090, which has no JPEG engine nvJPEG could use:** ahead of nvJPEG's fastest back end from 0.25 MP (15,687
  against 6,413) to 100 MP (120 against 10), behind at 0.05 MP (23,372 against 24,107) and 0.01 MP (17,235 against
  56,676); commit 8b2062ec.
- nvJPEG's images are not libjpeg-turbo's: none identical in any set, up to 110 levels apart at 4:2:0 and 4 at 4:4:4.
<!-- numbers: bench/results/20261204/max_throughput_a100_8315bae6.json, bench/results/20261204/max_throughput_rtx5090_8b2062ec.json -->

## Small images: the host is the limit

A batch decode costs the thread that feeds the GPU about 60 microseconds of Python an image (parsing, planning,
queueing, checking; GTX 1070 host, measured by phase), plus copying the file into page-locked memory at the machine's
memory bandwidth. Under about 0.25 MP that is more than the GPU's own time an image, and more decoder threads do not
always help, the work being Python's: on the RTX 5090 one decoder thread did 9,466 images/s at 2 MP, two 8,387, four 7,963
(commit badf2aa1). For thumbnails, libjpeg-turbo on all CPUs and nvJPEG's hardware engines are faster today, and `egj.decode()`
of one small image takes the CPU decoder by itself.

**CPU decode threads beside the GPU can lower the total.** The feeding thread needs its own core. With the A100's 27
CPUs, libjpeg-turbo threads beside the GPU added 17% at 2 MP (9,449 to 11,086 images/s); with the RTX 5090's 12 they
took 8% away (9,466 to 8,750; both commit badf2aa1). The library never adds CPU threads to a batch; if your program splits a stream between
the two, measure it on the machine (`bench/max_throughput.py`, `bench/hybrid_throughput.py`).
<!-- numbers: bench/results/20261204/max_throughput_a100_badf2aa1.json, bench/results/20261204/max_throughput_rtx5090_badf2aa1.json -->

## Several decoders: one memory budget

Every `Decoder` of a process reserves its GPU memory from one budget per card (90% of the free memory, measured when
nothing is reserved) before it allocates, and gives it back when its work concludes. Before, each decoder planned with
all of the free memory, so two of them could together plan more than the card has; Windows then pages GPU memory to
system RAM instead of failing. That was seen inside the tuner, whose test images held part of a GTX 1070's 8 GB: two
decoders of large images ran 13 times slower than one (16 against 209 images/s). A plain program with the card to
itself did not show it: 32 6 MP quality 95 4:4:4 images, one decoder 261 images/s, two decoders 326 with the shared
budget off and 328 with it on (medians of three interleaved rounds;
`bench/results/20261205/two_decoders_1070.json`). The budget is a safeguard for programs whose own
data (models, images kept on the GPU) shares the card. Now a decode that needs more than the others
left waits for them (30 s at most, then it is declined, saying why, and `decode()` falls back to the CPU decoder);
a batch plans its sets within what is left, and one line on stderr says so the first time (`EGJ_SHARE_LOG=0`: none).
`Decoder(max_gpu_bytes=)` is still a decoder's own budget, outside the shared one. Reservations held by queued
`decode_async` jobs do not make a decode wait (only their caller can conclude them).

Known limits: the budget is measured again only when nothing is reserved, so under steady load from several threads
it keeps its first value (memory taken later by the program is not counted out until a quiet moment); and the
background tuner and the CPU-crossover measurement can each run while the other does (both wait for the program,
not for each other).

## Rented container machines

- **CPU count.** In a container `os.cpu_count()` is the host's: 120 on the RTX 5090's pod, 256 on the A100's, against
  cgroup quotas of 12.75 (`cpu.max`) and 27.2 (`cpu.cfs_quota_us`). `egj.cpus()` reads the quota; the library sizes
  its thread pools by it, and so should your program. `EGJ_CPUS` pins it; `device_report()["cpus"]` says what decided it.
- **NUMA.** On a two-socket host, run on the CPUs of the GPU's own node: the A100's was on node 1 (CPUs 64-127), and
  its runs used `taskset -c 64-90`, 27 cores of that node, no hyper-thread siblings. Read the node from
  `/sys/bus/pci/devices/<bus id>/numa_node` and its CPUs from `/sys/devices/system/node/node<N>/cpulist`
  (`tools/pod/pod_setup.sh` does this).
- **Host memory.** One A100 host stalled on NumPy's huge-page advice (120 MB of new memory: 7.6 s, against 0.065 s
  with `NUMPY_MADVISE_HUGEPAGE=0`); on the RTX 5090's host the advice made it faster. Probe once and set it only where
  it stalls (`pod_setup.sh` does). Copy images back into one page-locked buffer reused, not new arrays
  ([Back to host memory](decode.md#back-to-host-memory)).

## How to measure it honestly

- **The card alone.** Check that the GPU is idle (no other process, `nvidia-smi` shows no compute apps) before a
  timed run, and run nothing else meanwhile.
- **Repeat and interleave.** On the host-bound path the same cell varied by up to 35% between two runs in one process
  (0.25 MP on the A100: 17,862 then 11,489 images/s), and runs minutes apart in other processes by 10-16% with the
  same settings. Measure every cell at least three times, the cells taking turns (`bench/max_throughput.py --rounds
  3`), and report the median with the minimum and maximum. Compare A against B in the same process, interleaved (the
  benchmark's "auto" rows: tuned, fixed rule, tuned again).
- **Check every output.** The benchmark decodes each set once in the timed pattern and compares every image with
  libjpeg-turbo before it times anything; a declined image stops the run.
- **Say what was measured.** Report images/s and megapixels/s by image size and bytes per pixel, on generated sizes
  and on the public set; the GPU's busy share (NVML, every 0.1 s), power and the CPU cores used, so a reader can see
  whether the GPU or its host was the limit.
- **Latency is a mean.** One file of four at 24 MP decoded 2.5 times slower than the others every time (the public
  set's computer-generated `artificial.ppm`): the median hid it.
- **On a rented machine,** `tools/pod/pod_setup.sh` and `tools/pod/pod_loop.sh` do the setup and one iteration
  (`tunesweep`: tune, the size sweep 0.01 to 100 MP, the fixed rule beside it, a short exactness check) and pack one
  archive.

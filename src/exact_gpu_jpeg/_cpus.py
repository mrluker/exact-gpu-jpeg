"""How many CPUs this process may use: the threads of the repeat-decode check pool, the routing key, and the
CPU share of a program's GPU + CPU split (bench/hybrid_throughput.py, bench/max_throughput.py). Ported from
exact-gpu-jpeg2000.

os.cpu_count() counts the machine's CPUs, not the process's share. In a container it is the host's count: a RunPod
pod showed 120 (two EPYC 7543) where its cgroup allowed 12.75 CPUs (cpu.max "1275000 100000"), so 120 threads would
fight over about 13 CPUs. cpus() is the smallest of:
- EGJ_CPUS, when set (then nothing else is read);
- the cgroup CPU quota, rounded down: v2 cpu.max ("quota period"; "max" is no limit) or v1 cpu.cfs_quota_us /
  cpu.cfs_period_us (-1 is no limit), of this process's cgroup, its ancestors and the mount root;
- the CPUs this process may run on: len(os.sched_getaffinity(0)) (Linux), else os.process_cpu_count() (Python 3.13+,
  which reads the affinity mask on Windows too);
- os.cpu_count();
and at least 1. It is computed once per process; cpus_info() also says which limit decided it.
"""
import math
import os

from ._header import env_int

_cache = None


def _read(path):
    with open(path) as f:
        return f.read()


def _proc_cgroup():
    try:
        return _read("/proc/self/cgroup")
    except OSError:
        return ""


def _cgroup_dirs():
    """(v2 directories, v1 cpu-controller directories) to look in: this process's cgroup, each ancestor, the root."""
    v2, v1 = [], []
    for ln in _proc_cgroup().splitlines():
        parts = ln.split(":", 2)
        if len(parts) != 3:
            continue
        if parts[1] == "":
            base, out = "/sys/fs/cgroup", v2
        elif "cpu" in parts[1].split(","):
            base, out = "/sys/fs/cgroup/" + parts[1], v1
        else:
            continue
        p = parts[2].strip("/")
        while p:
            out.append(f"{base}/{p}")
            p = os.path.dirname(p)
        out.append(base)
    for root, out in (("/sys/fs/cgroup", v2), ("/sys/fs/cgroup/cpu,cpuacct", v1), ("/sys/fs/cgroup/cpu", v1)):
        if root not in out:
            out.append(root)
    return v2, v1


def _quota():
    """(CPUs, file) of the tightest cgroup CPU quota, or (None, None)."""
    best = (None, None)
    v2, v1 = _cgroup_dirs()
    found = []
    for d in v2:
        try:
            q, period = _read(f"{d}/cpu.max").split()[:2]
            if q != "max":
                found.append((int(q) / int(period), f"{d}/cpu.max"))
        except (OSError, ValueError, ZeroDivisionError):
            continue
    for d in v1:
        try:
            q = int(_read(f"{d}/cpu.cfs_quota_us").strip())
            period = int(_read(f"{d}/cpu.cfs_period_us").strip())
            if q > 0:
                found.append((q / period, f"{d}/cpu.cfs_quota_us"))
        except (OSError, ValueError, ZeroDivisionError):
            continue
    for c, path in found:
        if c > 0 and (best[0] is None or c < best[0]):
            best = (c, path)
    return best


def _affinity():
    f = getattr(os, "sched_getaffinity", None)
    if f is not None:
        try:
            return len(f(0)), "os.sched_getaffinity"
        except OSError:
            pass
    f = getattr(os, "process_cpu_count", None)
    if f is not None:
        n = f()
        if n:
            return n, "os.process_cpu_count"
    return None, None


def _compute():
    v = env_int("EGJ_CPUS", 0, 1, 1 << 16)
    if v:
        return v, "EGJ_CPUS"
    n, why = os.cpu_count() or 1, "os.cpu_count"
    a, src = _affinity()
    if a and a < n:
        n, why = a, src
    q, path = _quota()
    if q is not None and max(1, math.floor(q)) < n:
        n, why = max(1, math.floor(q)), f"cgroup CPU quota {q:g} ({path})"
    return max(1, n), why


def cpus_info():
    """(CPUs, what decided it)."""
    global _cache
    if _cache is None:
        _cache = _compute()
    return _cache


def cpus() -> int:
    return cpus_info()[0]


def _reset():
    """Forget the cached answer (tests)."""
    global _cache
    _cache = None

# SPDX-License-Identifier: GPL-3.0-only
"""Read a checkpoint into the page cache while vLLM starts (docker/entrypoint.sh).

    python3 -m strix_vllm.prefetch <model dir> [<draft dir>...]

vLLM spends 15-30 s importing, resolving its config and starting the engine
before its loader opens the first weight file. This reads the weight files in
the loader's order (the index's files, natural sort) with one sequential
reader during that time and stops when the engine process starts, 1.5-2 s
before the loader opens the first file, so it never reads beside the loader.
Files already in the page cache are skipped, and nothing is read when they
are mostly cached or when they exceed half of MemAvailable. Prints one line
when it stops.
"""

import ctypes
import glob
import json
import mmap
import os
import re
import sys
import time

CHUNK = 16 << 20
POLL_S = 0.5


def weight_files(d: str) -> list[str]:
    files: list[str] = []
    for idx_name in ("model.safetensors.index.json", "consolidated.safetensors.index.json"):
        idx_path = os.path.join(d, idx_name)
        if os.path.isfile(idx_path):
            try:
                with open(idx_path) as f:
                    files = [os.path.join(d, n) for n in set(json.load(f)["weight_map"].values())]
                break
            except (OSError, ValueError, KeyError):
                pass
    if not files:
        files = glob.glob(os.path.join(d, "*.safetensors"))
    baked_ov = os.path.join(d, "strix_overlay.safetensors")
    if os.path.isfile(baked_ov) and baked_ov not in files:
        files.append(baked_ov)
    key = lambda p: [int(s) if s.isdigit() else s for s in re.split(r"(\d+)", os.path.basename(p))]
    return sorted((f for f in files if os.path.isfile(f)), key=key)


_libc = ctypes.CDLL(None, use_errno=True)
_libc.mmap.restype = ctypes.c_void_p
_libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
                       ctypes.c_int, ctypes.c_long]
_libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
_libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]


def cached_bytes(path: str) -> int:
    """Bytes of the file in the page cache (mincore over a mapping that is
    never touched, so it reads nothing)."""
    size = os.path.getsize(path)
    if size == 0:
        return 0
    page = mmap.PAGESIZE
    fd = os.open(path, os.O_RDONLY)
    try:
        addr = _libc.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
        if addr in (None, ctypes.c_void_p(-1).value):
            return 0
        try:
            vec = (ctypes.c_ubyte * ((size + page - 1) // page))()
            if _libc.mincore(addr, size, vec) != 0:
                return 0
            b = bytes(vec)
            # Only bit 0 is defined by POSIX/Linux as resident.
            return sum(v & 1 for v in b) * page
        finally:
            _libc.munmap(addr, size)
    finally:
        os.close(fd)


def engine_started() -> bool:
    """Whether vLLM's engine core process (spawned by multiprocessing) runs.
    It opens the weights 1.5-2 s after it starts. Watching its maps for the
    weight files never matched in the served container, so the process
    start is the signal."""
    me = os.getpid()
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or int(pid) == me:
            continue
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as c:
                if b"--multiprocessing-fork" in c.read():
                    return True
        except OSError:
            continue
    return False


def _mem_available_bytes() -> int:
    with open("/proc/meminfo") as m:
        return next(int(line.split()[1]) << 10 for line in m if line.startswith("MemAvailable:"))


def _pid_alive(pid: int | None) -> bool:
    if pid is None:
        return True
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def main(argv: list[str]) -> None:
    vllm_pid: int | None = None
    dirs: list[str] = []
    i = 0
    while i < len(argv):
        if argv[i] == "--vllm-pid" and i + 1 < len(argv):
            try:
                vllm_pid = int(argv[i + 1])
            except ValueError:
                pass
            i += 2
            continue
        dirs.append(argv[i])
        i += 1
    files = [f for d in dirs if os.path.isdir(d) for f in weight_files(d)]
    if not files:
        return
    sizes = {f: os.path.getsize(f) for f in files}
    total = sum(sizes.values())
    min_avail = int(os.environ.get("STRIX_MIN_AVAIL_GB", "9") or "9") << 30
    avail = _mem_available_bytes()
    if total * 2 > avail or avail <= min_avail:
        print(f"strix-vllm: prefetch skipped, {total >> 30} GiB of weights vs "
              f"MemAvailable ({avail >> 30} GiB)", file=sys.stderr)
        return
    cached = {f: cached_bytes(f) for f in files}
    if sum(cached.values()) > 0.9 * total:
        print(f"strix-vllm: prefetch skipped, weights already in the page cache "
              f"({sum(cached.values()) >> 20} of {total >> 20} MiB)", file=sys.stderr)
        return
    t0 = time.time()
    last_poll = 0.0
    done = 0
    stop_reason: str | None = None
    for f in files:
        if cached[f] > 0.9 * sizes[f]:
            continue
        with open(f, "rb", buffering=0) as fh:
            while True:
                now = time.time()
                if now - last_poll >= POLL_S:
                    last_poll = now
                    if not _pid_alive(vllm_pid):
                        stop_reason = "stopped (vLLM exited)"
                        break
                    if _mem_available_bytes() <= min_avail:
                        stop_reason = "stopped (low MemAvailable)"
                        break
                    if engine_started():
                        stop_reason = "stopped when the engine started"
                        break
                buf = fh.read(CHUNK)
                if not buf:
                    break
                done += len(buf)
        if stop_reason is not None:
            break
    dt = time.time() - t0
    how = stop_reason or "done"
    print(f"strix-vllm: prefetch {how}: {done >> 20} MiB in {dt:.1f} s "
          f"({done / 1e6 / max(dt, 1e-3):.0f} MB/s)", file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv[1:])

# SPDX-License-Identifier: GPL-3.0-only
"""Triton launch census hook, loaded by Python at start-up in every process of
a container started by bench/container/triton_census.py (that tool mounts this
directory at /census_hook and appends it to PYTHONPATH).

Inert unless STRIX_CENSUS names a directory. Standard library only at import
time; torch is looked up lazily, when the first kernel launches.

What it does, in each process that launches Triton kernels:

- When `triton.runtime.jit` is imported, adds an enter and an exit function to
  `triton.knobs.runtime.launch_enter_hook` / `launch_exit_hook` and wraps
  `JITFunction.run`, so each launch knows the Python module that defines the
  kernel (several kernels share a name across modules).
- Counts launches per (phase, module, kernel name). The phase is the second
  word of `$STRIX_CENSUS/marker` ("<seq> <phase>"), written by the client
  between requests; before the first marker it is "startup".
- Times each launch with a pair of torch.cuda events (enter hook before the
  launch, exit hook after it) and reads them back only at a flush, from a
  daemon thread (census mode synchronizes; a normal run never loads this).
  The time of a launch that finds the GPU idle includes the enqueue latency,
  so small kernels read high; `floor_ms` is the cost of an empty event pair.
- Writes `$STRIX_CENSUS/out-<pid>.json` (atomically) whenever the marker
  changes and once a second, so the client can wait for the dump of a phase
  (`seen_seq` >= its marker's seq) and never needs the process to exit.
"""

import os
import sys

_DIR = os.environ.get("STRIX_CENSUS")


def _chain_system_sitecustomize():
    """Run the next sitecustomize on the path (Ubuntu's apport hook), which
    this one shadows."""
    import importlib.util

    here = os.path.dirname(os.path.abspath(__file__))
    for p in sys.path:
        if not p or os.path.abspath(p) == here:
            continue
        cand = os.path.join(p, "sitecustomize.py")
        if os.path.isfile(cand):
            spec = importlib.util.spec_from_file_location("_chained_sitecustomize", cand)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return


try:
    _chain_system_sitecustomize()
except Exception:  # noqa: BLE001
    pass

STARTUP = "startup"
POLL_S = 0.002          # marker poll interval on the launch path
THREAD_S = 0.05         # marker poll interval of the daemon thread
HEARTBEAT_S = 1.0
FLUSH_AT = 4000         # pending launches that force a flush on the launch path


class _State:
    def __init__(self):
        import threading

        self.pid = os.getpid()
        self.lock = threading.Lock()
        self.tls = threading.local()
        self.phase = STARTUP
        self.seq = 0
        self.seen_seq = 0
        self.sig = None
        self.last_poll = 0.0
        self.counts = {}        # (phase, module, name) -> [n, ms, min_ms, max_ms]
        self.pending = []       # (key, start_event, end_event)
        self.timing = None      # None: undecided
        self.floor_ms = None
        self.errors = 0
        self.first_error = ""
        self.thread = None
        self.dirty = True
        self.last_write = 0.0


_S = None
_ORIG_RUN = None
_MARKER = os.path.join(_DIR, "marker") if _DIR else ""


def _state():
    global _S
    if _S is None or _S.pid != os.getpid():   # first use, or a forked child
        _S = _State()
        _start_thread()
    return _S


def _poll(force=False):
    import time

    s = _S
    now = time.monotonic()
    if not force and now - s.last_poll < POLL_S:
        return
    s.last_poll = now
    try:
        st = os.stat(_MARKER)
    except OSError:
        return
    sig = (st.st_ino, st.st_mtime_ns, st.st_size)
    if sig == s.sig:
        return
    try:
        with open(_MARKER) as f:
            seq, _, phase = f.read().strip().partition(" ")
        s.sig = sig
        s.phase = phase.strip() or STARTUP
        s.seq = int(seq)
    except (OSError, ValueError):
        pass   # half-written: the next poll sees the final one


def _decide_timing(s):
    """Event timing needs torch with an initialized CUDA/HIP device; until both
    exist the answer stays undecided (None) and is asked again at the next launch."""
    torch = sys.modules.get("torch")
    try:
        if torch is None or not torch.cuda.is_initialized():
            return
        s.timing = bool(torch.cuda.is_available())
    except Exception as e:  # noqa: BLE001
        _note_error(e)


def _event():
    return sys.modules["torch"].cuda.Event(enable_timing=True)


def _enter(md):
    try:
        s = _state()
        _poll()
        fn = getattr(s.tls, "fn", None)
        module = getattr(fn, "module", "") or ""
        try:
            name = md.data["name"]
        except Exception:  # noqa: BLE001
            name = md.get()["name"]
        key = (s.phase, module, name)
        with s.lock:
            c = s.counts.get(key)
            if c is None:
                c = s.counts[key] = [0, 0.0, float("inf"), 0.0]
            c[0] += 1
            s.dirty = True
        if s.timing is None:
            _decide_timing(s)
        if s.timing:
            torch = sys.modules["torch"]
            if torch.cuda.is_current_stream_capturing():
                return
            ev = _event()
            ev.record()
            stack = getattr(s.tls, "stack", None)
            if stack is None:
                stack = s.tls.stack = []
            stack.append((md, key, ev))
    except Exception as e:  # noqa: BLE001
        _note_error(e)


def _exit(md):
    try:
        s = _S
        stack = getattr(s.tls, "stack", None) if s is not None else None
        if not stack:
            return
        while stack:
            m, key, start = stack.pop()
            if m is md:
                end = _event()
                end.record()
                with s.lock:
                    s.pending.append((key, start, end))
                    n = len(s.pending)
                if n >= FLUSH_AT:
                    _flush(s)
                return
    except Exception as e:  # noqa: BLE001
        _note_error(e)


def _note_error(e):
    s = _S
    if s is not None:
        s.errors += 1
        if not s.first_error:
            s.first_error = repr(e)[:300]


def _floor(s):
    """Median ms of an empty back-to-back event pair."""
    try:
        xs = []
        for _ in range(64):
            a, b = _event(), _event()
            a.record()
            b.record()
            b.synchronize()
            xs.append(a.elapsed_time(b))
        xs.sort()
        s.floor_ms = xs[len(xs) // 2]
    except Exception:  # noqa: BLE001
        s.floor_ms = None


def _flush(s):
    with s.lock:
        pend, s.pending = s.pending, []
    if not pend:
        return
    try:
        pend[-1][2].synchronize()
        if s.floor_ms is None:
            _floor(s)
        with s.lock:
            for key, a, b in pend:
                ms = a.elapsed_time(b)
                c = s.counts.get(key)
                if c is None:
                    c = s.counts[key] = [0, 0.0, float("inf"), 0.0]
                c[1] += ms
                c[2] = min(c[2], ms)
                c[3] = max(c[3], ms)
            s.dirty = True
    except Exception as e:  # noqa: BLE001
        _note_error(e)


def _write(s):
    import json
    import time

    with s.lock:
        rows = [[p, m, n, c[0], c[1], (c[2] if c[2] != float("inf") else 0.0), c[3]]
                for (p, m, n), c in s.counts.items()]
        s.dirty = False
    data = {"pid": s.pid, "argv0": os.path.basename(sys.argv[0]) if sys.argv else "",
            "ts": time.time(), "seen_seq": s.seen_seq, "seq": s.seq, "phase": s.phase,
            "timing": bool(s.timing), "floor_ms": s.floor_ms, "errors": s.errors,
            "first_error": s.first_error, "counts": rows}
    path = os.path.join(_DIR, f"out-{s.pid}.json")
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f)
    os.replace(tmp, path)
    s.last_write = time.monotonic()


def _tick(s):
    """One round of the daemon thread: follow the marker, flush, dump."""
    import time

    _poll(force=True)
    seq = s.seq
    changed = seq != s.seen_seq
    if changed or (s.pending and time.monotonic() - s.last_write > HEARTBEAT_S):
        _flush(s)
    if changed:
        s.seen_seq = seq
        s.dirty = True
    if s.dirty or time.monotonic() - s.last_write > HEARTBEAT_S:
        _write(s)


def _loop(s):
    import time

    while s.pid == os.getpid() and _S is s:
        try:
            _tick(s)
        except Exception as e:  # noqa: BLE001
            _note_error(e)
        time.sleep(THREAD_S)


def _start_thread():
    import atexit
    import threading

    s = _S
    s.thread = threading.Thread(target=_loop, args=(s,), name="strix-census", daemon=True)
    s.thread.start()
    atexit.register(lambda: (_flush(s), _write(s)) if _S is s else None)


def _install(jit_module):
    from triton import knobs

    s = _state()
    knobs.runtime.launch_enter_hook.add(_enter)
    knobs.runtime.launch_exit_hook.add(_exit)
    global _ORIG_RUN
    cls = jit_module.JITFunction
    _ORIG_RUN = cls.run

    def run(self, *args, **kwargs):
        tls = _state().tls
        prev = getattr(tls, "fn", None)
        tls.fn = self
        try:
            return _ORIG_RUN(self, *args, **kwargs)
        finally:
            tls.fn = prev

    cls.run = run
    s.dirty = True


if _DIR:
    import importlib.abc
    import importlib.machinery

    class _Wrap(importlib.abc.Loader):
        def __init__(self, inner):
            self.inner = inner

        def create_module(self, spec):
            return self.inner.create_module(spec)

        def exec_module(self, module):
            self.inner.exec_module(module)
            try:
                _install(module)
            except Exception as e:  # noqa: BLE001
                print(f"strix census: hook install failed: {e!r}", file=sys.stderr)

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname != "triton.runtime.jit":
                return None
            sys.meta_path.remove(self)
            try:
                spec = importlib.machinery.PathFinder.find_spec(fullname, path)
            finally:
                pass
            if spec is not None and spec.loader is not None:
                spec.loader = _Wrap(spec.loader)
            return spec

    sys.meta_path.insert(0, _Finder())

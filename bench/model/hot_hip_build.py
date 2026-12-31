# SPDX-License-Identifier: GPL-3.0-only
"""Build one strix op's HIP source into its own small library for hot_ab.

    source .../rocm-10.0.sh   # the venv _C.so is built against (same torch / ROCm)
    python bench/model/hot_hip_build.py --op inkling_rel_attn_decode \\
        [--src my_copy.hip] [-D NAME=VAL ...] [--out profiles/hot-ab/hip]

compiles the `.hip` file that defines `strix::<op>` (or --src, an edited
copy, anywhere) in one translation unit with a generated registration as
`torch.ops.strix_hot_<tag>.<op>`, under the schema of csrc/torch_ops.cpp
(--schema for an op whose signature changed). `<tag>` hashes the source, every
header it includes, the defines and the compile flags, so an edit gives a new
op name and an unchanged rebuild reuses the library (loaded libraries cannot be
unloaded, and two of one namespace cannot both load). Kernels and helpers stay
private to the library (hidden visibility, -Bsymbolic): none binds to the copy
in _C.so.

Prints the library path; next to it `<lib>.json` names the namespace and op
for bench/model/hot_candidates/hip_op.py, which loads it in the live engine:

    --arm new=bench/model/hot_candidates/hip_op.py:lib=/work/profiles/hot-ab/hip/<lib>.so

hot_ab.py takes the `.hip` file itself as an arm (`--arm new=my_copy.hip`):
`--submit` builds it with build() on the host, a run in the container finds a
library built before through plan() (no compiler needed: the tag is computed
from the files) and existing().

Precompiled headers: most of a compile is parsing and instantiating torch's
headers, twice (host and device). build() keeps a host and a device PCH of
PCH_HEADERS (built with -fpch-instantiate-templates) under --pch-dir, keyed by
the clang binary and version, the torch directory and version, the flags and
the arch, and checked against the size and mtime of every header the PCH read
(clang itself does not check system headers). The driver cannot give the two
sides different PCHs, so build() runs the driver's own job list (`-###`) with
`-include-pch` added to each cc1 job. A translation unit gets the PCH only when
nothing but `#include <...>` and `#pragma once` comes before its first include
of a PCH header, and no -D names a macro those headers mention; otherwise, or
when anything about the PCH fails, it compiles as without (--no-pch). The
kernels' code is the same either way (only the __hip_cuid_* symbol differs).
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import importlib.util
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hip_notes  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CSRC = ROOT / "csrc"
DEFAULT_OUT = ROOT / "profiles/hot-ab/hip"
# CMakeLists.txt / build.ninja's HIP flags for _C (torch's and the target's).
HIP_FLAGS = [
    "-O3", "-DNDEBUG", "-std=gnu++20", "-fPIC", "-ffp-contract=fast", "-munsafe-fp-atomics",
    "-D__HIP_PLATFORM_AMD__=1", "-DUSE_ROCM", "-DCUDA_HAS_FP16=1",
    "-D__HIP_NO_HALF_OPERATORS__=1", "-D__HIP_NO_HALF_CONVERSIONS__=1",
    "-DTORCH_HIP_VERSION=716", "-Wno-shift-count-negative", "-Wno-shift-count-overflow",
    "-DHIP_ENABLE_WARP_SYNC_BUILTINS",
    # Private to this library: its kernels, inline helpers and the op body.
    "-fvisibility=hidden", "-fvisibility-inlines-hidden",
]
TORCH_LIBS = ["c10", "torch", "torch_cpu", "torch_hip", "c10_hip"]
# The precompiled headers: what (nearly) every strix .hip includes first, and
# the registration of the generated unit.
PCH_HEADERS = ("torch/all.h", "ATen/hip/HIPContext.h", "torch/library.h")
PCH_FLAGS = ["-Xclang", "-fpch-instantiate-templates"]
PCH_SIDES = ("host", "device")
PCH_KEEP = 2  # PCH directories (toolchains) kept in a cache, ~300 MB each
TOOLCHAIN_HINT = (
    "the side library is built on the host, in the environment _C.so is built in "
    "(same torch, ROCm and clang): set ROCM_PATH and run with the python that has "
    "that torch, e.g. after `source .../scripts/env/rocm-10.0.sh`"
)


class ToolchainError(RuntimeError):
    """No usable host toolchain (ROCM_PATH, clang, torch)."""


class BuildError(RuntimeError):
    """The compile failed; `returncode` is the compiler's."""

    def __init__(self, msg: str, returncode: int = 1):
        super().__init__(msg)
        self.returncode = returncode


def _string_literals(text: str) -> str:
    return "".join(re.findall(r'"((?:[^"\\]|\\.)*)"', text))


def op_schema(torch_ops: str, op: str) -> str:
    """The m.def() schema string of `op` in torch_ops.cpp."""
    for m in re.finditer(r"m\.def\((.*?)\);", torch_ops, re.DOTALL):
        s = _string_literals(m.group(1))
        if s.startswith(op + "("):
            return s
    raise ValueError(f"no m.def schema for {op}")


def op_names(torch_ops: str) -> list[str]:
    """Every op with an m.def() schema in torch_ops.cpp, in file order."""
    out = []
    for m in re.finditer(r"m\.def\((.*?)\);", torch_ops, re.DOTALL):
        name = re.match(r"\w+", _string_literals(m.group(1)))
        if name:
            out.append(name.group(0))
    return out


def defines_op(text: str, op: str) -> bool:
    """Whether `text` defines (not only declares) a function `op`: the
    parameter list closes on a body."""
    head = re.compile(r"^[\w:<>,*&]+(?:\s+[\w:<>,*&]+)*\s+" + re.escape(op) + r"\s*\(", re.MULTILINE)
    for m in head.finditer(text):
        depth, i = 1, m.end()
        while depth and i < len(text):
            depth += {"(": 1, ")": -1}.get(text[i], 0)
            i += 1
        if text[i:].lstrip()[:1] == "{":
            return True
    return False


def find_source(op: str, csrc: Path = CSRC) -> Path:
    """The .hip file under csrc that defines strix::`op`."""
    hits = [p for p in sorted(csrc.rglob("*.hip")) if defines_op(p.read_text(), op)]
    if len(hits) != 1:
        raise ValueError(f"{op}: defined in {len(hits)} .hip files ({hits}); pass --src")
    return hits[0]


def infer_op(src: Path, csrc: Path = CSRC) -> str:
    """The op of a .hip file: its stem when that is an op of torch_ops.cpp,
    else the one such op the file defines; ValueError otherwise."""
    names = op_names((Path(csrc) / "torch_ops.cpp").read_text())
    src = Path(src)
    if src.stem in names:
        return src.stem
    text = src.read_text()
    hits = [n for n in names if defines_op(text, n)]
    if len(hits) == 1:
        return hits[0]
    raise ValueError(f"{src.name}: cannot tell its op ({src.stem} is not an op of "
                     f"torch_ops.cpp and the file defines {len(hits)} of them"
                     + (f": {', '.join(hits)}" if hits else "") + "); give op=<name>")


def local_includes(src: Path, include_dirs: list[Path]) -> list[Path]:
    """Every `#include "..."` reachable from src (resolved next to the
    including file, then in include_dirs), in a stable order."""
    seen: dict[Path, None] = {}
    todo = [src]
    while todo:
        f = todo.pop()
        for name in re.findall(r'^\s*#\s*include\s+"([^"]+)"', f.read_text(), re.MULTILINE):
            for d in (f.parent, *include_dirs):
                p = (d / name).resolve()
                if p.is_file():
                    if p not in seen:
                        seen[p] = None
                        todo.append(p)
                    break
            else:
                raise FileNotFoundError(f"{f}: #include \"{name}\" not found")
    return sorted(seen)


def build_tag(op: str, src: Path, headers: list[Path], defines: list[str], flags: list[str],
              schema: str) -> str:
    h = hashlib.sha256()
    for part in (op, schema, *defines, *flags):
        h.update(part.encode() + b"\0")
    for f in (src, *headers):
        h.update(f.read_bytes() + b"\0")
    return h.hexdigest()[:12]


def wrapper(namespace: str, op: str, schema: str, src: Path) -> str:
    """One translation unit: the kernel source, then its registration (torch
    headers parsed once)."""
    return (
        "// Generated by bench/model/hot_hip_build.py.\n"
        f"#include {json.dumps(str(src))}\n#include <torch/library.h>\n\n"
        f"TORCH_LIBRARY({namespace}, m) {{ m.def({json.dumps(schema)}); }}\n"
        f"TORCH_LIBRARY_IMPL({namespace}, CUDA, m) {{ m.impl({json.dumps(op)}, &strix::{op}); }}\n"
    )


def default_arch() -> str:
    return os.environ.get("STRIX_GPU_ARCH", "gfx1151")


@dataclasses.dataclass(frozen=True)
class Spec:
    """What one side library is built from, and its tag (plan())."""

    op: str
    src: Path
    extra: tuple
    defines: tuple
    schema: str
    arch: str
    include_dirs: tuple
    headers: tuple
    tag: str

    @property
    def namespace(self) -> str:
        return f"strix_hot_{self.tag}"

    def library(self, out=DEFAULT_OUT) -> Path:
        return (Path(out) / f"{self.op}_{self.tag}.so").resolve()

    def command(self, root=ROOT) -> str:
        """The host command that builds this library (paths inside `root`
        relative to it)."""
        def rel(p: Path) -> str:
            try:
                return str(Path(p).resolve().relative_to(Path(root).resolve()))
            except ValueError:
                return str(p)
        parts = ["python", "bench/model/hot_hip_build.py", "--op", self.op, "--src", rel(self.src)]
        for e in self.extra:
            parts += ["--extra-src", rel(e)]
        for d in self.defines:
            parts += ["-D", d]
        if self.arch != "gfx1151":
            parts += ["--arch", self.arch]
        return shlex.join(parts)


def plan(op: str, src=None, extra_src=(), defines=(), csrc: Path = CSRC,
         schema: str | None = None, arch: str | None = None) -> Spec:
    """Sources, headers, schema and tag of a build; no compiler involved
    (ValueError / FileNotFoundError on a bad op or include)."""
    csrc = Path(csrc)
    torch_ops = (csrc / "torch_ops.cpp").read_text()
    schema = schema or op_schema(torch_ops, op)
    try:
        shipped = find_source(op, csrc)
    except ValueError:
        if src is None:
            raise
        shipped = None  # a new op
    src = Path(src or shipped).resolve()
    # Quoted includes resolve next to the source, then next to the shipped
    # one and in csrc: an edited copy may live anywhere.
    include_dirs = [d.resolve() for d in ([shipped.parent] if shipped else []) + [csrc]]
    extra = [Path(e).resolve() for e in extra_src]
    headers = extra + [h for e in (src, *extra) for h in local_includes(e, include_dirs)]
    arch = arch or default_arch()
    defines = list(defines)
    tag = build_tag(op, src, headers, defines, HIP_FLAGS + [arch], schema)
    return Spec(op=op, src=src, extra=tuple(extra), defines=tuple(defines), schema=schema,
                arch=arch, include_dirs=tuple(include_dirs), headers=tuple(headers), tag=tag)


def existing(spec: Spec, out=DEFAULT_OUT) -> Path | None:
    """The library of `spec` when it was built before (library and .json)."""
    lib = spec.library(out)
    return lib if lib.is_file() and lib.with_suffix(".so.json").is_file() else None


_SO_NOTES_CACHE: dict[tuple[str, int, int, str], list[dict]] = {}


def extract_kernels(lib: Path, arch: str, llvm_bin=None) -> list[dict] | None:
    """Raw AMDHSA kernel notes from `lib`, or None when LLVM tools or a
    `.hip_fatbin` section are unavailable (e.g. unit tests with a fake clang)."""
    try:
        return hip_notes.inspect_so(
            Path(lib), hip_notes.target_for_arch(arch), llvm_bin=llvm_bin, demangle=True
        )
    except (FileNotFoundError, RuntimeError, OSError):
        return None


def _cached_so_kernels(so_path: Path, arch: str, llvm_bin=None) -> list[dict] | None:
    so_path = Path(so_path)
    try:
        st = so_path.stat()
    except OSError:
        return None
    key = (str(so_path.resolve()), st.st_mtime_ns, st.st_size, arch)
    if key not in _SO_NOTES_CACHE:
        res = extract_kernels(so_path, arch, llvm_bin=llvm_bin)
        if res is None:
            return None
        _SO_NOTES_CACHE[key] = res
    return _SO_NOTES_CACHE[key]


def ensure_kernels(lib: Path, arch: str, llvm_bin=None) -> list[dict] | None:
    """Return `kernels` from `<lib>.so.json`, backfilling older side-library
    metadata on the host when LLVM tools are present."""
    lib = Path(lib)
    meta_path = lib.with_suffix(".so.json")
    try:
        meta = json.loads(meta_path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None
    if isinstance(meta.get("kernels"), list):
        return meta["kernels"]
    kernels = extract_kernels(lib, arch, llvm_bin=llvm_bin)
    if kernels is None:
        return None
    meta["kernels"] = kernels
    with contextlib.suppress(OSError):
        meta_path.write_text(json.dumps(meta, indent=1) + "\n")
    return kernels


def is_unedited_spec(spec: Spec, csrc: Path = CSRC) -> bool:
    """Whether `spec` builds the shipped unedited source for `spec.op` with no
    extra sources or `-D` overrides."""
    if spec.defines or spec.extra:
        return False
    try:
        shipped = find_source(spec.op, csrc)
    except ValueError:
        return False
    return spec.src.resolve() == shipped.resolve()


def reference_kernels(
    spec: Spec,
    out=DEFAULT_OUT,
    root: Path = ROOT,
    llvm_bin=None,
    arm_refs: dict[str, tuple[str, list[dict]]] | None = None,
    allow_c_so: bool = True,
) -> tuple[list[dict] | None, str, bool]:
    """Resolve the baseline kernel notes to diff `spec` against.

    Returns `(kernels, reference_label, scope_to_arm)`:
    1. An unedited `.hip` arm of the same op in the same job (`arm_refs`,
       when `spec` itself is not that exact arm).
    2. An already-built unedited side library for `spec.op` under `out`
       (when different from `spec.library(out)`).
    3. `root/python/strix/_C.so` (cached per process by path/mtime/size,
       scoped to kernels present in the side library).
    4. `(None, "none", True)` when no reference is available.
    """
    lib = spec.library(out)
    if arm_refs and spec.op in arm_refs:
        ref_arm, ref_k = arm_refs[spec.op]
        if ref_k is not None:
            return ref_k, f"arm:{ref_arm} (unedited side lib)", False
    csrc = Path(root) / "csrc"
    try:
        base_spec = plan(spec.op, csrc=csrc, arch=spec.arch)
    except (ValueError, FileNotFoundError):
        base_spec = None
    if base_spec is not None:
        ref_lib = existing(base_spec, out)
        if ref_lib is not None and ref_lib.resolve() != lib.resolve():
            ref_k = ensure_kernels(ref_lib, spec.arch, llvm_bin=llvm_bin)
            if ref_k is not None:
                return ref_k, f"{ref_lib.name} (unedited side lib)", False
    if allow_c_so:
        c_so = Path(root) / "python" / "strix" / "_C.so"
        if c_so.is_file():
            ref_k = _cached_so_kernels(c_so, spec.arch, llvm_bin=llvm_bin)
            if ref_k is not None:
                return ref_k, "python/strix/_C.so", True
    return None, "none", True


def _torch_dir() -> Path:
    spec = importlib.util.find_spec("torch")
    if spec is None or not spec.submodule_search_locations:
        raise ToolchainError(f"torch not found by {sys.executable}: {TOOLCHAIN_HINT}")
    return Path(next(iter(spec.submodule_search_locations)))


def toolchain() -> tuple[str, Path]:
    """(clang++, torch package directory) of the host build; ToolchainError
    naming what is missing."""
    rocm = os.environ.get("ROCM_PATH")
    if rocm:
        clang = Path(rocm) / "lib/llvm/bin/clang++"
        if not os.access(clang, os.X_OK):
            raise ToolchainError(f"no clang++ at {clang} (ROCM_PATH={rocm}): {TOOLCHAIN_HINT}")
        return str(clang), _torch_dir()
    try:
        torch_dir = _torch_dir()
    except ToolchainError:
        torch_dir = None
    if torch_dir is not None:
        clang = torch_dir.parent / "_rocm_sdk_devel" / "lib/llvm/bin/clang++"
        if os.access(clang, os.X_OK):
            return str(clang), torch_dir
    raise ToolchainError(f"ROCM_PATH unset: {TOOLCHAIN_HINT}")


def compile_cmd(clang: str, torch_dir: Path, srcs: list[Path], out: Path,
                defines: list[str], arch: str, include_dirs: list[Path]) -> list[str]:
    inc = torch_dir / "include"
    return [
        clang, "-x", "hip", f"--offload-arch={arch}", *HIP_FLAGS,
        *(f"-D{d}" for d in defines),
        *(f"-I{d}" for d in include_dirs),
        "-isystem", str(inc), "-isystem", str(inc / "torch/csrc/api/include"),
        *map(str, srcs),
        "-shared", "--hip-link", "--rtlib=compiler-rt", "-unwindlib=libgcc",
        "-Wl,-Bsymbolic", "-Wl,--no-undefined", f"-L{torch_dir / 'lib'}", *(f"-l{n}" for n in TORCH_LIBS),
        "-o", str(out),
    ]


# -- precompiled headers -------------------------------------------------------


def pch_prefix() -> str:
    return "".join(f"#include <{h}>\n" for h in PCH_HEADERS)


def _strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), text, flags=re.DOTALL)
    return re.sub(r"//[^\n]*", "", text)


def pch_eligible(src: Path) -> tuple[bool, str]:
    """(whether a unit starting with `src` may take the PCH, why not): only
    `#include <...>` and `#pragma once` before its first include of a PCH
    header, so those headers are parsed in the same state either way."""
    for line in _strip_comments(Path(src).read_text()).splitlines():
        s = line.strip()
        if not s:
            continue
        m = re.match(r"#\s*include\s*<([^>]+)>", s)
        if m:
            if m.group(1).strip() in PCH_HEADERS:
                return True, ""
            continue
        if re.match(r"#\s*pragma\s+once\b", s):
            continue
        return False, f"{Path(src).name}: {s[:60]!r} before its first PCH header include"
    return False, f"{Path(src).name} includes none of {', '.join(PCH_HEADERS)}"


def pch_key(clang: str, torch_dir: Path, arch: str, version: str | None = None) -> str:
    """Cache key of the PCH: clang (path, size, mtime, --version), torch
    (directory and version.py), flags, arch and the prefix."""
    if version is None:
        version = subprocess.run([clang, "--version"], capture_output=True, text=True).stdout
    h = hashlib.sha256()
    real = Path(clang).resolve()
    st = real.stat()
    tv = Path(torch_dir) / "version.py"
    for part in (str(real), str(st.st_size), str(st.st_mtime_ns), version,
                 str(Path(torch_dir).resolve()), tv.read_text() if tv.is_file() else "",
                 *HIP_FLAGS, *PCH_FLAGS, arch, pch_prefix()):
        h.update(part.encode() + b"\0")
    return h.hexdigest()[:16]


def parse_deps(text: str) -> list[str]:
    """The prerequisites of a make-style dependency file."""
    text = text.replace("\\\n", " ")
    _, _, rest = text.partition(": ")
    return [p.replace("\\ ", " ") for p in re.split(r"(?<!\\)\s+", rest) if p]


def _stats(paths) -> dict:
    out = {}
    for p in paths:
        try:
            st = os.stat(p)
        except OSError:
            out[p] = None
            continue
        out[p] = [st.st_size, st.st_mtime_ns]
    return out


@contextlib.contextmanager
def _locked(path: Path):
    import fcntl

    with open(path, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def pch_base_cmd(clang: str, torch_dir: Path, arch: str, prefix: Path) -> list[str]:
    cmd = compile_cmd(clang, torch_dir, [prefix], Path("unused"), [], arch, [])
    return cmd[:cmd.index("-shared")]


def ensure_pch(clang: str, torch_dir: Path, arch: str, cache: Path, log=None) -> dict:
    """The host and device PCH under cache/<key>, built when missing or when
    a header it read changed. {"dir", "state": warm|built|rebuilt, "build_s",
    "idents": set of identifiers in those headers}; RuntimeError when the
    PCH does not build."""
    log = log or (lambda s: print(s, file=sys.stderr, flush=True))
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    d = cache / pch_key(clang, torch_dir, arch)
    ok = d / "ok.json"

    def fresh() -> dict | None:
        try:
            rec = json.loads(ok.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return None
        if _stats(rec["deps"]) != rec["deps"] or not all((d / f"{s}.pch").is_file()
                                                         for s in PCH_SIDES):
            return {}
        return rec

    def result(rec, state, build_s=None) -> dict:
        idents = set((d / "idents.txt").read_text().split())
        return {"dir": d, "state": state, "build_s": build_s, "idents": idents,
                **{s: d / f"{s}.pch" for s in PCH_SIDES}}

    def warm(rec) -> dict:
        with contextlib.suppress(OSError):
            os.utime(ok)  # last use, for prune_pch
        return result(rec, "warm")

    rec = fresh()
    if rec:
        return warm(rec)
    with _locked(cache / f"{d.name}.lock"):
        rec = fresh()  # another process may have built it meanwhile
        if rec:
            return warm(rec)
        state = "built" if rec is None else "rebuilt"
        d.mkdir(exist_ok=True)
        prefix = d / "prefix.hip"
        # clang checks the prefix's mtime: never rewrite an unchanged one.
        if not prefix.is_file() or prefix.read_text() != pch_prefix():
            prefix.write_text(pch_prefix())
        base = pch_base_cmd(clang, torch_dir, arch, prefix)
        t0 = time.perf_counter()
        procs = {}
        for side in PCH_SIDES:
            extra = ["-MD", "-MF", str(d / "host.d")] if side == "host" else []
            cmd = base + [f"--offload-{side}-only", "-fsyntax-only", *PCH_FLAGS, *extra,
                          "-Xclang", "-emit-pch", "-Xclang", "-o", "-Xclang",
                          str(d / f"{side}.pch.tmp")]
            procs[side] = subprocess.Popen(cmd, stderr=subprocess.PIPE, text=True)
        errs = {s: p.communicate()[1] for s, p in procs.items()}
        bad = [s for s, p in procs.items() if p.returncode != 0]
        if bad:
            raise RuntimeError(f"{'/'.join(bad)} PCH failed: "
                               + " | ".join(errs[s].strip()[-300:] for s in bad))
        for side in PCH_SIDES:
            os.replace(d / f"{side}.pch.tmp", d / f"{side}.pch")
        deps = parse_deps((d / "host.d").read_text())
        idents: set[str] = set()
        for p in deps:
            with contextlib.suppress(OSError):
                idents.update(re.findall(r"[A-Za-z_]\w*", Path(p).read_text(errors="replace")))
        (d / "idents.txt").write_text("\n".join(sorted(idents)) + "\n")
        build_s = time.perf_counter() - t0
        ok.write_text(json.dumps({"deps": _stats(deps), "build_s": round(build_s, 2),
                                  "clang": clang, "torch": str(torch_dir), "arch": arch}))
        log(f"hot_hip_build: precompiled headers {state} in {build_s:.1f} s ({d})")
    for gone in prune_pch(cache, d.name):
        log(f"hot_hip_build: removed the unused precompiled headers {gone}")
    return result(None, state, build_s)


def prune_pch(cache: Path, current: str, keep: int = PCH_KEEP) -> list[Path]:
    """Remove all but the `keep` most recently used PCH directories of
    `cache` (`current` always stays): ~300 MB each, one per toolchain."""
    dirs = [p for p in Path(cache).iterdir() if p.is_dir() and p.name != current]

    def used(p: Path) -> float:
        try:
            return (p / "ok.json").stat().st_mtime
        except OSError:
            return 0.0

    gone = sorted(dirs, key=used, reverse=True)[max(keep - 1, 0):]
    for p in gone:
        shutil.rmtree(p, ignore_errors=True)
        (Path(cache) / f"{p.name}.lock").unlink(missing_ok=True)
    return gone


_PCH_TROUBLE = re.compile(r"precompiled header|PCH file|AST file|\.pch\b", re.IGNORECASE)


def driver_jobs(cmd: list[str], env: dict) -> list[list[str]]:
    """The commands the clang driver would run for `cmd` (`-###`)."""
    r = subprocess.run(cmd + ["-###"], capture_output=True, text=True, env=env)
    if r.returncode != 0:
        raise RuntimeError(f"clang -### failed: {r.stderr.strip()[-300:]}")
    return [shlex.split(line) for line in r.stderr.splitlines() if line.startswith(' "')]


def with_pch(jobs: list[list[str]], pch: dict, units: dict) -> tuple[list[list[str]], int]:
    """`jobs` with -include-pch added to the cc1 jobs of the eligible units
    (`units`: source path -> eligible), the host or device PCH by the job's
    side; (jobs, number of cc1 jobs given a PCH)."""
    out, n = [], 0
    for job in jobs:
        if len(job) > 1 and job[1] == "-cc1":
            src = next((s for s in units if s in job), None)
            if src is not None and units[src]:
                side = "device" if "-fcuda-is-device" in job else "host"
                job = job + ["-include-pch", str(pch[side])]
                n += 1
        out.append(job)
    return out, n


def _compile_pch(cmd, pch, units, env) -> tuple[int, str, int]:
    """Run the driver's jobs with the PCH; (return code, stderr, cc1 jobs
    with a PCH)."""
    jobs, n = with_pch(driver_jobs(cmd, env), pch, units)
    if not jobs or n == 0:
        return -1, "no cc1 job took the PCH", 0
    err = []
    for job in jobs:
        r = subprocess.run(job, env=env, stderr=subprocess.PIPE, text=True)
        err.append(r.stderr)
        if r.returncode != 0:
            return r.returncode, "".join(err), n
    return 0, "".join(err), n


def build(spec: Spec, out=DEFAULT_OUT, force: bool = False, pch: bool = True,
          pch_dir=None, log=None) -> dict:
    """Build `spec` (or reuse the library built before). {"lib", "built",
    "compile_s", "pch"}; ToolchainError without a host toolchain, BuildError
    when the compile fails (its output went to stderr)."""
    log = log or (lambda s: print(s, file=sys.stderr, flush=True))
    out = Path(out)
    lib = spec.library(out)
    meta = lib.with_suffix(".so.json")
    if existing(spec, out) and not force:
        llvm_bin = None
        with contextlib.suppress(ToolchainError):
            llvm_bin = Path(toolchain()[0]).parent
        kernels = ensure_kernels(lib, spec.arch, llvm_bin=llvm_bin)
        return {"lib": lib, "built": False, "compile_s": None, "pch": None, "kernels": kernels}
    clang, torch_dir = toolchain()
    out.mkdir(parents=True, exist_ok=True)
    unit = lib.with_suffix(".hip")
    unit.write_text(wrapper(spec.namespace, spec.op, spec.schema, spec.src))
    tmp = lib.with_suffix(f".so.tmp{os.getpid()}")
    cmd = compile_cmd(clang, torch_dir, [unit, *spec.extra], tmp, list(spec.defines),
                      spec.arch, list(spec.include_dirs))
    t0 = time.perf_counter()
    state, rc, pch_s = "off", None, None
    if pch:
        units = {str(unit): pch_eligible(spec.src)[0],
                 **{str(e): pch_eligible(e)[0] for e in spec.extra}}
        why = [pch_eligible(s)[1] for s in (spec.src, *spec.extra) if not pch_eligible(s)[0]]
        try:
            p = ensure_pch(clang, torch_dir, spec.arch,
                           Path(pch_dir) if pch_dir else out / ".pch", log)
            pch_s = p["build_s"]
            used = sorted(n for n in (d.partition("=")[0] for d in spec.defines)
                          if n in p["idents"])
            if used:
                state = f"off: -D {', '.join(used)} named in the precompiled headers"
            elif not any(units.values()):
                state = "off: " + "; ".join(why)
            else:
                tmpdir = tempfile.mkdtemp(prefix="hot_hip_build-")
                try:
                    rc, err, _ = _compile_pch(cmd, p, units, {**os.environ, "TMPDIR": tmpdir})
                finally:
                    shutil.rmtree(tmpdir, ignore_errors=True)
                if rc == 0 or (rc > 0 and not _PCH_TROUBLE.search(err)):
                    sys.stderr.write(err)
                    state = p["state"] + ("" if all(units.values()) else
                                          " (not for: " + "; ".join(why) + ")")
                else:
                    state = f"fallback: {err.strip()[-200:]}"
                    rc = None
        except (RuntimeError, OSError) as e:
            state = f"fallback: {e}"
            rc = None
        if state.startswith(("fallback", "off")):
            log(f"hot_hip_build: precompiled headers {state}")
    if rc is None:
        rc = subprocess.run(cmd, check=False).returncode
    if rc != 0:
        tmp.unlink(missing_ok=True)
        print(shlex.join(cmd), file=sys.stderr)
        raise BuildError(f"{spec.op}: the compile failed (exit {rc})", rc)
    os.replace(tmp, lib)
    compile_s = time.perf_counter() - t0
    kernels = extract_kernels(lib, spec.arch, llvm_bin=Path(clang).parent)
    meta_rec = {
        "namespace": spec.namespace, "op": spec.op, "schema": spec.schema, "src": str(spec.src),
        "extra_src": [str(e) for e in spec.extra], "headers": [str(h) for h in spec.headers],
        "defines": list(spec.defines), "arch": spec.arch,
        "compile_s": round(compile_s, 2), "pch": state,
    }
    if kernels is not None:
        meta_rec["kernels"] = kernels
    meta.write_text(json.dumps(meta_rec, indent=1) + "\n")
    log(f"hot_hip_build: {lib.name} built in {compile_s:.1f} s (precompiled headers: {state}"
        + (f", built in {pch_s:.1f} s" if pch_s else "") + ")")
    return {"lib": lib, "built": True, "compile_s": compile_s, "pch": state, "kernels": kernels}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--op", required=True, help="strix op name, e.g. inkling_rel_attn_decode")
    ap.add_argument("--src", type=Path, help="the .hip source (default: the one in csrc)")
    ap.add_argument("--extra-src", type=Path, action="append", default=[],
                    help="another .hip compiled and linked in: a function the op's source "
                    "declares and calls from another file (the link names it if missing)")
    ap.add_argument("-D", dest="defines", action="append", default=[], metavar="NAME[=VAL]")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--csrc", type=Path, default=CSRC,
                    help="include root and torch_ops.cpp (default: this checkout's csrc)")
    ap.add_argument("--schema", help="op schema (default: torch_ops.cpp's)")
    ap.add_argument("--arch", default=default_arch())
    ap.add_argument("--force", action="store_true", help="rebuild an existing library")
    ap.add_argument("--no-pch", action="store_true", help="compile without precompiled headers")
    ap.add_argument("--pch-dir", type=Path,
                    help="precompiled header cache (default: <out>/.pch)")
    ap.add_argument("--resources", action="store_true",
                    help="print per-kernel raw AMDHSA notes / diff against reference to stderr")
    a = ap.parse_args(argv)

    spec = plan(a.op, a.src, a.extra_src, a.defines, a.csrc, a.schema, a.arch)
    try:
        res = build(spec, a.out, force=a.force, pch=not a.no_pch, pch_dir=a.pch_dir)
    except ToolchainError as e:
        raise SystemExit(str(e)) from None
    except BuildError as e:
        return e.returncode
    if a.resources and res.get("kernels") is not None:
        llvm_bin = None
        with contextlib.suppress(ToolchainError):
            llvm_bin = Path(toolchain()[0]).parent
        base_k, ref_label, scoped = reference_kernels(
            spec, a.out, root=a.csrc.parent, llvm_bin=llvm_bin
        )
        diff = hip_notes.diff_kernels(base_k, res["kernels"], scope_to_arm=scoped)
        for line in hip_notes.format_diff_lines(diff, reference=ref_label):
            print(f"hot_hip_build: {line}", file=sys.stderr, flush=True)
    print(res["lib"])
    return 0


if __name__ == "__main__":
    sys.exit(main())

# SPDX-License-Identifier: GPL-3.0-only
"""Data-free W8A8 conversion of a bf16 safetensors checkpoint (CPU only).

    python bench/model/quant_w8a8.py --src /models/Qwen4-35B-A3B \
        --dst /models/Qwen4-35B-A3B-W8A8 [--rules qwen4] [--threads 8]

Writes a compressed-tensors `int-quantized` checkpoint in the layout of the
llm-compressor W8A8 exports (e.g. Avesed/Qwen3.6-35B-A3B-INT8-W8A8):

- linears picked by the rule table: `X.weight` int8 [N, K] symmetric, one
  scale per output channel `X.weight_scale` bf16 [N, 1]; activations are
  dynamic per token (int8, symmetric) at run time. The scale per channel is
  chosen data-free: absmax / 127 times the clip ratio (of `CLIP_RATIOS`) with
  the least squared error over the row, rounded up to bf16, and the weights
  are rounded against that stored scale.
- fused 3-D experts (`experts.gate_up_proj` [E, 2I, H], gate rows first, and
  `experts.down_proj` [E, H, I]) are split into per-expert
  `experts.{e}.{gate,up,down}_proj.weight` + `.weight_scale`, as vLLM's
  FusedMoE compressed-tensors loader reads them.
- n-gram (PLE) table shards `...ngram_embedding.shard_K.weight`: int8 rows
  with one fp16 scale per row (`shard_K.weight_scale` [rows, 1]), marked in
  config.json as `text_config.ple_embedding_dtype = "int8"`. `--table-from
  DIR` takes the table from another checkpoint that already holds int8
  shards instead (symlinking the files that hold nothing but table shards,
  copying the rest of the table into `model-ngram-extra.safetensors`), the
  same way as quant_w4a16.py.
- `--calib DIR` (capture_moe_inputs.py output) replaces the data-free expert
  clip search with the calibrated W8A8 of smooth_w8a8_experts.layer: the
  SwiGLU up / down pair is SmoothQuant-folded and both halves are quantized
  per channel against the captured prefill inputs (--device, --shrink-k,
  --no-smooth, --no-h-scale), writing per-layer stats to
  `quant_diagnostics.json`.
- everything else is copied bit for bit and named in the `ignore` list.

Memory: tensors are read with pread (one tensor, or one expert, at a time),
written with a streaming safetensors writer, and both sides are fsynced and
dropped from the page cache (POSIX_FADV_DONTNEED) as they go; before each
tensor the script waits while MemAvailable < --min-avail GiB. Finished output
files are kept, so a rerun resumes at the first missing file.
"""

import argparse
import json
import math
import os
import re
import shutil
import struct
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

GiB = 1 << 30
CLIP_RATIOS = (1.0, 0.975, 0.95, 0.925, 0.9, 0.875, 0.85, 0.8)
SHARD_BYTES = 4 * 10**9
NGRAM_CHUNK_ROWS = 1 << 18

ST_DTYPES = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
    "I8": torch.int8,
    "I64": torch.int64,
    "I32": torch.int32,
    "U8": torch.uint8,
    "F8_E4M3": torch.float8_e4m3fn,
}
ST_NAMES = {v: k for k, v in ST_DTYPES.items()}

# Rule tables: (regex on the tensor name, action), first match wins.
#   linear  - per-channel int8 weight + bf16 scale
#   experts - fused 3-D experts, split per expert, per-channel int8
#   ngram   - per-row int8 + fp16 scale (PLE n-gram table)
#   keep    - copied as is (default for anything unmatched)
_QWEN4_KEEP = [
    (r"^mtp\.", "keep"),  # MTP head: bf16 (DFlash drafts are what recipes use)
]
_QWEN4_EXPERTS = [
    (r"\.mlp\.experts\.(gate_up_proj|down_proj)$", "experts"),
]
_QWEN4_DENSE = [
    (r"\.self_attn\.(q_proj|k_proj|v_proj|o_proj)\.weight$", "linear"),
    (r"\.linear_attn\.(in_proj_qkv|in_proj_z|out_proj)\.weight$", "linear"),
    (r"\.mlp\.shared_expert\.(gate_proj|up_proj|down_proj)\.weight$", "linear"),
]
_QWEN4_NGRAM = [
    (r"\.ple\.ple_embedding\.ngram_embedding\.shard_\d+\.weight$", "ngram"),
]
RULES = {
    # Routed + shared experts, attention q/k/v(+gate)/o, GDN qkv/z/out in
    # W8A8. bf16: GDN in_proj_a/b, routers, shared-expert gate, QSA indexer,
    # hyper-connections, PLE projections, embeddings, LM head, vision, MTP.
    "qwen4": _QWEN4_KEEP + _QWEN4_NGRAM + _QWEN4_EXPERTS + _QWEN4_DENSE,
    # Routed experts only (the reference W8A8 checkpoint's choice).
    "qwen4-experts": _QWEN4_KEEP + _QWEN4_NGRAM + _QWEN4_EXPERTS,
}


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def mem_available() -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024 / GiB
    return float("inf")


def wait_for_memory(low: float, high: float) -> float:
    avail = mem_available()
    if avail >= low:
        return avail
    log(f"MemAvailable {avail:.1f} GiB < {low} GiB: waiting for {high} GiB")
    while avail < high:
        time.sleep(10)
        avail = mem_available()
    log(f"MemAvailable {avail:.1f} GiB: resuming")
    return avail


# --------------------------------------------------------------------------
# Reading


@dataclass
class SrcTensor:
    name: str
    path: str
    dtype: torch.dtype
    shape: tuple[int, ...]
    offset: int  # absolute file offset of the data
    nbytes: int


def read_header(path: str) -> tuple[int, dict]:
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    return 8 + n, header


def list_tensors(src: Path) -> list[SrcTensor]:
    index = src / "model.safetensors.index.json"
    if index.exists():
        files = sorted(set(json.loads(index.read_text())["weight_map"].values()))
    else:
        files = sorted(p.name for p in src.glob("*.safetensors"))
    out = []
    for file in files:
        path = str(src / file)
        start, header = read_header(path)
        for name, info in header.items():
            b, e = info["data_offsets"]
            out.append(
                SrcTensor(
                    name,
                    path,
                    ST_DTYPES[info["dtype"]],
                    tuple(info["shape"]),
                    start + b,
                    e - b,
                )
            )
    out.sort(key=lambda t: (t.path, t.offset))
    return out


class Reader:
    """pread-based tensor reads that drop what they read from the page cache."""

    def __init__(self) -> None:
        self._fds: dict[str, int] = {}

    def _fd(self, path: str) -> int:
        if path not in self._fds:
            self._fds[path] = os.open(path, os.O_RDONLY)
        return self._fds[path]

    def read(
        self, t: SrcTensor, start: int = 0, nbytes: int | None = None
    ) -> torch.Tensor:
        """Raw bytes [start, start + nbytes) of tensor `t` as a uint8 tensor."""
        nbytes = t.nbytes - start if nbytes is None else nbytes
        fd = self._fd(t.path)
        buf = bytearray(nbytes)
        view = memoryview(buf)
        got = 0
        while got < nbytes:
            n = os.preadv(fd, [view[got:]], t.offset + start + got)
            if n <= 0:
                raise OSError(f"short read of {t.name} in {t.path}")
            got += n
        os.posix_fadvise(fd, t.offset + start, nbytes, os.POSIX_FADV_DONTNEED)
        return torch.frombuffer(buf, dtype=torch.uint8)

    def tensor(self, t: SrcTensor) -> torch.Tensor:
        return self.read(t).view(t.dtype).view(t.shape)

    def close(self) -> None:
        for fd in self._fds.values():
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(fd)
        self._fds.clear()


# --------------------------------------------------------------------------
# Quantization


def _round_up_bf16(s: torch.Tensor) -> torch.Tensor:
    """Smallest bf16 >= s (s > 0), so no weight clips past the chosen ratio."""
    b = s.to(torch.bfloat16)
    low = b.float() < s
    bits = b.view(torch.int16)
    bits = torch.where(low, bits + 1, bits)
    return bits.view(torch.bfloat16)


def _round_up_f16(s: torch.Tensor) -> torch.Tensor:
    b = s.to(torch.float16)
    low = b.float() < s
    bits = b.view(torch.int16)
    return torch.where(low, bits + 1, bits).view(torch.float16)


def quant_channel(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-output-channel symmetric int8 with a squared-error clip search.

    Returns (int8 [N, K], bf16 scale [N, 1]).
    """
    w = w.float()
    if not torch.isfinite(w).all():
        raise ValueError("non-finite weight")
    amax = w.abs().amax(dim=1, keepdim=True)
    zero = amax == 0
    amax = torch.where(zero, torch.ones_like(amax), amax)
    best_err = None
    best_s = None
    for r in CLIP_RATIOS:
        s = _round_up_bf16(amax * (r / 127.0))
        sf = s.float()
        err = ((w / sf).round_().clamp_(-127, 127).mul_(sf).sub_(w)).square_()
        err = err.sum(dim=1, keepdim=True)
        if best_err is None:
            best_err, best_s = err, s
        else:
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_s = torch.where(better, s, best_s)
    sf = best_s.float()
    q = (w / sf).round_().clamp_(-127, 127).to(torch.int8)
    q[zero.expand_as(q)] = 0
    return q, best_s


def quant_rows_f16(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row symmetric int8, absmax scale rounded up to fp16 [rows, 1]."""
    w = w.float()
    if not torch.isfinite(w).all():
        raise ValueError("non-finite table row")
    amax = w.abs().amax(dim=1, keepdim=True)
    s = _round_up_f16(amax / 127.0)
    sf = s.float()
    q = (w / torch.where(sf == 0, torch.ones_like(sf), sf)).round_()
    q = q.clamp_(-127, 127).to(torch.int8)
    return q, s


# --------------------------------------------------------------------------
# Planning


@dataclass
class OutTensor:
    name: str
    dtype: torch.dtype
    shape: tuple[int, ...]
    src: SrcTensor
    kind: str  # copy | linear_w | linear_s | expert_w | expert_s | ngram_w | ngram_s
    expert: int = -1
    part: str = ""  # gate | up | down

    @property
    def nbytes(self) -> int:
        return math.prod(self.shape) * self.dtype.itemsize


@dataclass
class OutFile:
    tensors: list[OutTensor] = field(default_factory=list)

    @property
    def nbytes(self) -> int:
        return sum(t.nbytes for t in self.tensors)


def classify(name: str, rules: list[tuple[str, str]]) -> str:
    for pattern, action in rules:
        if re.search(pattern, name):
            return action
    return "keep"


def plan(
    tensors: list[SrcTensor], rules
) -> tuple[list[OutTensor], list[OutTensor], list[OutTensor]]:
    """Output tensors in three streams: main, n-gram rows, n-gram scales."""
    main: list[OutTensor] = []
    ngram_w: list[OutTensor] = []
    ngram_s: list[OutTensor] = []
    for t in tensors:
        action = classify(t.name, rules)
        if action == "linear":
            if len(t.shape) != 2 or t.dtype != torch.bfloat16:
                raise ValueError(f"{t.name}: linear rule on {t.dtype} {t.shape}")
            n, k = t.shape
            main.append(OutTensor(t.name, torch.int8, (n, k), t, "linear_w"))
            main.append(
                OutTensor(t.name + "_scale", torch.bfloat16, (n, 1), t, "linear_s")
            )
        elif action == "experts":
            if len(t.shape) != 3 or t.dtype != torch.bfloat16:
                raise ValueError(f"{t.name}: experts rule on {t.dtype} {t.shape}")
            e, n, k = t.shape
            base = t.name.rsplit(".", 1)[0]  # ...mlp.experts
            parts = (
                (("gate", n // 2), ("up", n // 2))
                if t.name.endswith("gate_up_proj")
                else (("down", n),)
            )
            for i in range(e):
                for part, rows in parts:
                    w = f"{base}.{i}.{part}_proj.weight"
                    main.append(
                        OutTensor(w, torch.int8, (rows, k), t, "expert_w", i, part)
                    )
                    main.append(
                        OutTensor(
                            w + "_scale",
                            torch.bfloat16,
                            (rows, 1),
                            t,
                            "expert_s",
                            i,
                            part,
                        )
                    )
        elif action == "ngram":
            rows, dim = t.shape
            ngram_w.append(OutTensor(t.name, torch.int8, (rows, dim), t, "ngram_w"))
            ngram_s.append(
                OutTensor(t.name + "_scale", torch.float16, (rows, 1), t, "ngram_s")
            )
        else:
            main.append(OutTensor(t.name, t.dtype, t.shape, t, "copy"))

    def shard_index(o: OutTensor) -> int:
        return int(re.search(r"shard_(\d+)\.", o.name).group(1))

    # One layer's table at a time, its shards in order (contiguous runs).
    ngram_w.sort(key=lambda o: (o.name.split(".shard_")[0], shard_index(o)))
    ngram_s.sort(key=lambda o: (o.name.split(".shard_")[0], shard_index(o)))
    return main, ngram_w, ngram_s


def pack(stream: list[OutTensor], limit: int) -> list[OutFile]:
    files: list[OutFile] = []
    cur = OutFile()
    size = 0
    for t in stream:
        # Keep an expert's weight and scale together.
        if cur.tensors and size + t.nbytes > limit and not t.kind.endswith("_s"):
            files.append(cur)
            cur, size = OutFile(), 0
        cur.tensors.append(t)
        size += t.nbytes
    if cur.tensors:
        files.append(cur)
    return files


# --------------------------------------------------------------------------
# Writing


class StreamWriter:
    """Writes one safetensors file tensor by tensor, in header order."""

    SYNC_BYTES = 512 << 20

    def __init__(self, path: Path, tensors: list[OutTensor]) -> None:
        header: dict = {"__metadata__": {"format": "pt"}}
        off = 0
        for t in tensors:
            header[t.name] = {
                "dtype": ST_NAMES[t.dtype],
                "shape": list(t.shape),
                "data_offsets": [off, off + t.nbytes],
            }
            off += t.nbytes
        blob = json.dumps(header, separators=(",", ":")).encode()
        blob += b" " * (-len(blob) % 8)
        self.tmp = path.with_name(path.name + ".tmp")
        self.path = path
        self.f = open(self.tmp, "wb")  # noqa: SIM115 (closed in close())
        self.f.write(struct.pack("<Q", len(blob)))
        self.f.write(blob)
        self.expected = [t.name for t in tensors]
        self.sizes = {t.name: t.nbytes for t in tensors}
        self.total = 8 + len(blob) + off
        self.pos = 0
        self.unsynced = 0
        self.synced_to = 0

    def write(self, name: str, data: torch.Tensor) -> None:
        if name != self.expected[self.pos]:
            raise RuntimeError(
                f"write order: got {name}, want {self.expected[self.pos]}"
            )
        raw = data.contiguous().view(torch.uint8).reshape(-1).numpy()
        if raw.nbytes != self.sizes[name]:
            raise RuntimeError(f"{name}: {raw.nbytes} bytes, want {self.sizes[name]}")
        self.f.write(memoryview(raw))
        self.pos += 1
        self.unsynced += raw.nbytes
        if self.unsynced >= self.SYNC_BYTES:
            self._sync()

    def _sync(self) -> None:
        self.f.flush()
        os.fsync(self.f.fileno())
        end = self.f.tell()
        os.posix_fadvise(self.f.fileno(), 0, end, os.POSIX_FADV_DONTNEED)
        self.synced_to = end
        self.unsynced = 0

    def close(self) -> None:
        if self.pos != len(self.expected):
            raise RuntimeError(
                f"{self.path.name}: {self.pos} of {len(self.expected)} written"
            )
        self._sync()
        size = self.f.tell()
        self.f.close()
        if size != self.total:
            raise RuntimeError(f"{self.path.name}: {size} bytes, want {self.total}")
        os.replace(self.tmp, self.path)


# --------------------------------------------------------------------------
# Producing tensors


class Producer:
    """Makes output tensors from their sources, caching per-source results."""

    def __init__(self, reader: Reader, low: float, high: float,
                 calib: Path | None = None, src: dict | None = None,
                 device: str = "cuda", shrink_k: float = 128.0,
                 smooth: bool = True, h_scale: bool = True,
                 hadamard: int = 0) -> None:
        self.reader = reader
        self.low, self.high = low, high
        self._key = None
        self._val: dict = {}
        self.ngram_scales: dict[str, torch.Tensor] = {}
        self.ngram_amax_min = float("inf")
        self.stats = {"linear": 0, "expert": 0, "ngram_rows": 0, "copy_bytes": 0}
        self.calib, self.src, self.device = calib, src or {}, device
        self.shrink_k, self.smooth, self.h_scale = shrink_k, smooth, h_scale
        self.hadamard = hadamard
        self.layer_stats: dict[int, dict] = {}
        self._layer = None  # (layer, {(tensor name, expert): val})
        if calib is not None:
            self.meta = json.loads((calib / "meta.json").read_text())

    def _calibrated(self, o: OutTensor) -> dict:
        """Calibrated W8A8 of the whole layer of o (gate / up and down
        together), once."""
        import numpy as np

        import smooth_w8a8_experts

        layer = int(re.search(r"\.layers\.(\d+)\.", o.src.name).group(1))
        if self._layer is None or self._layer[0] != layer:
            self._layer = None
            wait_for_memory(self.low, self.high)
            base = o.src.name.rsplit(".", 1)[0]
            t13, t2 = self.src[base + ".gate_up_proj"], self.src[base + ".down_proj"]
            w13 = self.reader.read(t13).view(torch.bfloat16).view(*t13.shape)
            w2 = self.reader.read(t2).view(torch.bfloat16).view(*t2.shape)
            m = self.meta["layers"][str(layer)]
            if m["w1"][0] != t13.shape[0]:
                raise ValueError(f"layer {layer}: calibration w1 {m['w1']} vs {t13.shape}")
            hdim, top_k = t13.shape[2], m["top_k"]
            x = torch.from_numpy(np.fromfile(self.calib / f"x_{layer}.bin", dtype=np.int16))
            x = x.view(torch.bfloat16).view(-1, hdim)
            ids = torch.from_numpy(np.fromfile(self.calib / f"ids_{layer}.bin", dtype=np.int16))
            ids = ids.view(-1, top_k)
            t0 = time.time()
            q13, s13, q2, s2, counts, stats = smooth_w8a8_experts.layer(
                w13, w2, x, ids, self.device, shrink_k=self.shrink_k,
                smooth=self.smooth, h_scale=self.h_scale, hadamard=self.hadamard)
            self.layer_stats[layer] = stats
            n13 = t13.shape[1]
            vals = {}
            for e in range(t13.shape[0]):
                vals[(t13.name, e)] = {
                    "gate": (q13[e, : n13 // 2], s13[e, : n13 // 2]),
                    "up": (q13[e, n13 // 2 :], s13[e, n13 // 2 :]),
                }
                vals[(t2.name, e)] = {"down": (q2[e], s2[e])}
            log(f"layer {layer}: W8A8 calibration in {time.time() - t0:.1f} s, "
                f"{x.shape[0]} tokens, experts with no tokens {stats['zero_experts']}, "
                f"min / median tokens {stats['min_tokens']} / {stats['median_tokens']}, "
                f"gate_up / down rel err {stats['gate_up_rel_mse']:.4f} / "
                f"{stats['down_rel_mse']:.4f}, smooth alpha {stats['smooth_alpha_mean']:.3f}")
            self._layer = (layer, vals)
            self.stats["expert"] += 2 * t13.shape[0]
        return self._layer[1][(o.src.name, o.expert)]

    def _expert(self, o: OutTensor) -> dict:
        if self.calib is not None:
            return self._calibrated(o)
        key = (o.src.name, o.expert)
        if self._key != key:
            wait_for_memory(self.low, self.high)
            _, n, k = o.src.shape
            per = n * k * 2
            w = self.reader.read(o.src, o.expert * per, per).view(torch.bfloat16)
            w = w.view(n, k)
            val = {}
            if o.src.name.endswith("gate_up_proj"):
                val["gate"] = quant_channel(w[: n // 2])
                val["up"] = quant_channel(w[n // 2 :])
            else:
                val["down"] = quant_channel(w)
            self._key, self._val = key, val
            self.stats["expert"] += 1
        return self._val

    def _linear(self, o: OutTensor) -> tuple:
        key = (o.src.name, "linear")
        if self._key != key:
            wait_for_memory(self.low, self.high)
            self._key = key
            self._val = quant_channel(self.reader.tensor(o.src))
            self.stats["linear"] += 1
        return self._val

    def ngram_rows(self, o: OutTensor, writer: StreamWriter) -> None:
        """Quantize one table shard in row chunks, streaming into `writer`."""
        wait_for_memory(self.low, self.high)
        rows, dim = o.src.shape
        qs, ss = [], []
        for r0 in range(0, rows, NGRAM_CHUNK_ROWS):
            r1 = min(rows, r0 + NGRAM_CHUNK_ROWS)
            raw = self.reader.read(o.src, r0 * dim * 2, (r1 - r0) * dim * 2)
            w = raw.view(torch.bfloat16).view(r1 - r0, dim)
            self.ngram_amax_min = min(
                self.ngram_amax_min, w.float().abs().amax(1).min().item()
            )
            q, s = quant_rows_f16(w)
            qs.append(q)
            ss.append(s)
        writer.write(o.name, torch.cat(qs))
        self.ngram_scales[o.name + "_scale"] = torch.cat(ss)
        self.stats["ngram_rows"] += rows

    def get(self, o: OutTensor) -> torch.Tensor:
        if o.kind == "copy":
            wait_for_memory(self.low, self.high)
            self.stats["copy_bytes"] += o.src.nbytes
            return self.reader.read(o.src)
        if o.kind in ("linear_w", "linear_s"):
            q, s = self._linear(o)
            return q if o.kind == "linear_w" else s
        if o.kind in ("expert_w", "expert_s"):
            q, s = self._expert(o)[o.part]
            return q if o.kind == "expert_w" else s
        if o.kind == "ngram_s":
            return self.ngram_scales.pop(o.name)
        raise RuntimeError(o.kind)


# --------------------------------------------------------------------------
# Config


def quantization_config(ignore: list[str]) -> dict:
    act = {
        "actorder": None,
        "block_structure": None,
        "dynamic": True,
        "group_size": None,
        "num_bits": 8,
        "observer": None,
        "observer_kwargs": {},
        "scale_dtype": None,
        "strategy": "token",
        "symmetric": True,
        "type": "int",
        "zp_dtype": None,
    }
    weights = dict(act, dynamic=False, observer="mse", strategy="channel")
    return {
        "config_groups": {
            "group_0": {
                "format": "int-quantized",
                "input_activations": act,
                "output_activations": None,
                "targets": ["Linear"],
                "weights": weights,
            }
        },
        "format": "int-quantized",
        "global_compression_ratio": None,
        "ignore": ignore,
        "kv_cache_scheme": None,
        "quant_method": "compressed-tensors",
        "quantization_status": "compressed",
        "sparsity_config": {},
        "transform_config": {},
        "version": "0.16.0",
    }


def ignore_list(tensors: list[SrcTensor], rules) -> list[str]:
    """Modules whose 2-D+ weights stay unquantized (MTP as one regex)."""
    names = []
    for t in tensors:
        if t.name.startswith("mtp."):
            continue
        if classify(t.name, rules) != "keep" or not t.name.endswith(".weight"):
            continue
        if len(t.shape) < 2 or "ngram_embedding" in t.name:
            continue
        names.append(t.name[: -len(".weight")])
    names = sorted(set(names), key=_natural)
    return names + ["re:.*mtp.*"]


def _natural(s: str):
    return [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", s)]


# --------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--dst", required=True, type=Path)
    ap.add_argument("--rules", default="qwen4", choices=sorted(RULES))
    ap.add_argument("--calib", type=Path,
                    help="capture_moe_inputs.py output: calibrated W8A8 with these inputs instead of data-free")
    ap.add_argument("--device", default="cuda", help="device of the calibration math (--calib)")
    ap.add_argument("--shrink-k", type=float, default=128.0,
                    help="cold-expert Hessian diagonal shrinkage constant (0 disables)")
    ap.add_argument("--no-smooth", action="store_true",
                    help="disable SwiGLU up/down SmoothQuant channel folding")
    ap.add_argument("--no-h-scale", action="store_true",
                    help="disable activation-weighted per-channel scale search")
    ap.add_argument("--hadamard", type=int, default=0, choices=(0, 128),
                    help="apply orthogonal 128-pt Hadamard rotation to routed experts (implies --no-smooth)")
    ap.add_argument("--table-from", type=Path,
                    help="checkpoint to take the n-gram table from (default: --src)")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--shard-gb", type=float, default=SHARD_BYTES / 1e9)
    ap.add_argument("--min-avail", type=float, default=25.0, help="GiB; pause below")
    ap.add_argument(
        "--resume-avail", type=float, default=30.0, help="GiB; resume above"
    )
    ap.add_argument("--dry-run", action="store_true", help="print the plan only")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    rules = RULES[args.rules]
    t_start = time.time()
    src_tensors = list_tensors(args.src)
    # --table-from: the n-gram table comes from another checkpoint that
    # already holds int8 shards. Files holding nothing but table shards are
    # symlinked, the table tensors in mixed files are copied as they are into
    # one extra file, and the source's own table shards are not re-quantized.
    table_tensors: list[SrcTensor] | None = None
    link_files: list[str] = []
    extra_stream: list[OutTensor] = []
    if args.table_from is not None:
        table_tensors = list_tensors(args.table_from)
        table_ngram = [t for t in table_tensors if "ngram_embedding" in t.name]
        if table_ngram:
            by_file: dict[str, list[SrcTensor]] = {}
            for t in table_tensors:
                by_file.setdefault(t.path, []).append(t)
            link_files = sorted(
                p for p, ts in by_file.items()
                if all("ngram_embedding" in t.name for t in ts)
            )
            link_set = set(link_files)
            extra_stream = [
                OutTensor(t.name, t.dtype, t.shape, t, "copy")
                for t in table_ngram
                if t.path not in link_set
            ]
            src_tensors = [t for t in src_tensors if "ngram_embedding" not in t.name]
        else:
            log("--table-from: no n-gram table in the table checkpoint; using --src")
            table_tensors = None
    main_s, ngram_w, ngram_s = plan(src_tensors, rules)
    limit = int(args.shard_gb * 1e9)
    groups: list[tuple[str, OutFile]] = []
    if extra_stream:
        groups.append(("ngram-extra", OutFile(extra_stream)))
    groups += [("ngram", f) for f in pack(ngram_w, limit)]
    groups += [("scales", f) for f in pack(ngram_s, limit)]
    main_files = pack(main_s, limit)
    groups += [("main", f) for f in main_files]
    n = len(groups)
    if table_tensors is not None:
        # The main files get their own numbering so they never collide with
        # the symlinked table files (model-00001-of-00017.safetensors ...).
        names, m = [], 0
        for kind, _ in groups:
            if kind == "ngram-extra":
                names.append("model-ngram-extra.safetensors")
            else:
                m += 1
                names.append(
                    f"model-w8a8-{m:05d}-of-{len(main_files):05d}.safetensors"
                )
    else:
        names = [f"model-{i + 1:05d}-of-{n:05d}.safetensors" for i in range(n)]
    total = sum(f.nbytes for _, f in groups)
    linked = (
        sum(t.nbytes for t in table_tensors if t.path in set(link_files))
        if table_tensors is not None
        else 0
    )
    counts: dict[str, int] = {}
    for t in src_tensors:
        a = classify(t.name, rules)
        counts[a] = counts.get(a, 0) + 1
    log(
        f"{len(src_tensors)} source tensors {counts}; {n} output files, "
        f"{total / 1e9:.2f} GB written"
        + (f", {len(link_files)} files ({linked / 1e9:.2f} GB) linked"
           if table_tensors is not None else "")
        + f"; rules {args.rules}; MemAvailable {mem_available():.1f} GiB"
    )
    if args.dry_run:
        for (kind, f), name in zip(groups, names):
            print(
                name,
                kind,
                len(f.tensors),
                f"{f.nbytes / 1e9:.2f} GB",
                f.tensors[0].name,
                "...",
                f.tensors[-1].name,
            )
        for p in link_files:
            print("link", p)
        return

    args.dst.mkdir(parents=True, exist_ok=True)
    reader = Reader()
    smooth = (not args.no_smooth) and (args.hadamard == 0)
    prod = Producer(reader, args.min_avail, args.resume_avail,
                    calib=args.calib, src={t.name: t for t in src_tensors},
                    device=args.device, shrink_k=args.shrink_k,
                    smooth=smooth, h_scale=not args.no_h_scale,
                    hadamard=args.hadamard)
    weight_map: dict[str, str] = {}
    for p in link_files:
        name = Path(p).name
        link = args.dst / name
        target = os.path.relpath(Path(p).resolve(), args.dst.resolve())
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(target)
        for t in table_tensors:
            if t.path == p:
                weight_map[t.name] = name
    for i, ((kind, f), name) in enumerate(zip(groups, names)):
        path = args.dst / name
        for t in f.tensors:
            weight_map[t.name] = name
        if path.exists() and path.stat().st_size == _file_size(f):
            if kind == "ngram":
                # The scales are produced with the rows; redo them if needed.
                scale_file = args.dst / names[[k for k, _ in groups].index("scales")]
                if not scale_file.exists():
                    path.unlink()
                else:
                    log(f"{name}: exists, skipped")
                    continue
            else:
                log(f"{name}: exists, skipped")
                continue
        t0 = time.time()
        w = StreamWriter(path, f.tensors)
        for j, t in enumerate(f.tensors):
            if t.kind == "ngram_w":
                prod.ngram_rows(t, w)
            else:
                w.write(t.name, prod.get(t))
            if j % 512 == 0 or t.kind == "ngram_w":
                log(
                    f"{name} [{kind}] {j + 1}/{len(f.tensors)} {t.name} "
                    f"avail {mem_available():.1f} GiB"
                )
        w.close()
        log(
            f"{name}: done, {f.nbytes / 1e9:.2f} GB in {time.time() - t0:.0f} s "
            f"({i + 1}/{n}); elapsed {time.time() - t_start:.0f} s"
        )
    reader.close()

    # Index, config, other files.
    index = {
        "metadata": {"total_size": total + linked},
        "weight_map": dict(sorted(weight_map.items())),
    }
    (args.dst / "model.safetensors.index.json").write_text(
        json.dumps(index, indent=2) + "\n"
    )
    cfg = json.loads((args.src / "config.json").read_text())
    cfg["quantization_config"] = quantization_config(ignore_list(src_tensors, rules))
    if args.hadamard == 128:
        cfg["strix_expert_hadamard"] = 128
        cfg.setdefault("text_config", cfg)["strix_expert_hadamard"] = 128
    if ngram_w:
        (cfg.get("text_config") or cfg)["ple_embedding_dtype"] = "int8"
    elif table_tensors is not None:
        # The table is symlinked / copied as-is from the table checkpoint;
        # its dtype is whatever that checkpoint marks (int8 shards expected).
        dtype = "int8"
        tcfg_path = args.table_from / "config.json"
        if tcfg_path.exists():
            tcfg = json.loads(tcfg_path.read_text())
            dtype = (tcfg.get("text_config") or tcfg).get(
                "ple_embedding_dtype", "int8"
            )
        (cfg.get("text_config") or cfg)["ple_embedding_dtype"] = dtype
    (args.dst / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    for p in args.src.iterdir():
        # .cache holds the source's download metadata (hf_hub), not model files.
        if (
            p.name == ".cache"
            or p.name.endswith(".safetensors")
            or p.name
            in (
                "model.safetensors.index.json",
                "config.json",
            )
        ):
            continue
        dst = args.dst / p.name
        if p.is_dir():
            shutil.copytree(p, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(p, dst)
    if args.calib is not None and prod.layer_stats:
        (args.dst / "quant_diagnostics.json").write_text(json.dumps({
            "shrink_k": args.shrink_k,
            "smooth": smooth,
            "h_scale": not args.no_h_scale,
            "hadamard": args.hadamard,
            "layers": {str(k): prod.layer_stats[k] for k in sorted(prod.layer_stats)},
        }, indent=2) + "\n")
    log(
        f"done in {time.time() - t_start:.0f} s: {total / 1e9:.2f} GB written, "
        f"stats {prod.stats}, n-gram row absmax min {prod.ngram_amax_min:.4g}"
    )


def _file_size(f: OutFile) -> int:
    header: dict = {"__metadata__": {"format": "pt"}}
    off = 0
    for t in f.tensors:
        header[t.name] = {
            "dtype": ST_NAMES[t.dtype],
            "shape": list(t.shape),
            "data_offsets": [off, off + t.nbytes],
        }
        off += t.nbytes
    blob = json.dumps(header, separators=(",", ":")).encode()
    return 8 + len(blob) + (-len(blob) % 8) + off


if __name__ == "__main__":
    sys.exit(main())

# SPDX-License-Identifier: GPL-3.0-only
"""Data-free W4A16 conversion of the routed experts of a bf16 checkpoint (CPU only).

    python bench/model/quant_w4a16.py --src /models/Qwen4-35B-A3B \
        --dst /models/Qwen4-35B-A3B-W4A16-G128 [--group 128] [--threads 16]

Writes a compressed-tensors `pack-quantized` checkpoint in the layout of the
llm-compressor W4A16 exports (e.g. wtdcode/Qwen3.8-Flash-Next-AWQ-W4A16):

- fused 3-D routed experts (`experts.gate_up_proj` [E, 2I, H], gate rows
  first, and `experts.down_proj` [E, H, I]) become per-expert
  `experts.{e}.{gate,up,down}_proj.weight_packed` (int32 [N, K / 8], eight
  int4 values per word, value j of a word in bits 4j..4j+3, stored as q + 8),
  `.weight_scale` (bf16 [N, K / group]) and `.weight_shape` (int64 [N, K]).
  Symmetric, q = clamp(round(w / s), -8, 7); the scale per group is chosen
  data-free: absmax / 7 times the clip ratio (of `CLIP_RATIOS`) with the
  least squared error over the group, measured against the stored bf16
  scale.
- n-gram (PLE) table shards stay bf16: source files that hold only table
  shards are symlinked (relative links, so the folder works under a docker
  mount of the parent), the other table shards are copied into
  `model-ngram-extra.safetensors`. `--table-from DIR` takes the table (shards
  and their scale) from another checkpoint of the same model instead, e.g.
  the official FP8 one, the same way, and marks it in the config
  (`text_config.ple_embedding_dtype`).
- everything else (attention, GDN, shared experts, routers,
  hyper-connections, embeddings, LM head, vision, MTP) is copied bit for bit;
  the config's `ignore` list is the Flash-Next AWQ checkpoint's.

Memory: one expert at a time is read with pread, quantized and written with
the streaming writer of quant_w8a8.py; both sides are dropped from the page
cache as they go. Finished output files are kept, so a rerun resumes.
"""

import argparse
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quant_w8a8 import (  # noqa: E402
    OutFile,
    OutTensor,
    Reader,
    SrcTensor,
    StreamWriter,
    _file_size,
    list_tensors,
    log,
    mem_available,
    wait_for_memory,
)

CLIP_RATIOS = tuple(1.0 - 0.025 * i for i in range(13))  # 1.0 .. 0.70
SHARD_BYTES = 5 * 10**9
EXPERTS = re.compile(r"^model\.language_model\.layers\.\d+\.mlp\.experts\.(gate_up_proj|down_proj)$")
NGRAM = re.compile(r"\.ple\.ple_embedding\.ngram_embedding\.(shard_\d+\.weight|weight_scale)$")
# The Flash-Next AWQ checkpoint's ignore list (routed experts only in int4).
IGNORE = [
    "lm_head",
    "re:.*embed_tokens.*",
    "re:.*mtp\\..*",
    "re:^mtp.*",
    "re:.*\\.ple\\..*",
    "re:.*visual\\..*",
    "re:.*\\.gate$",
    "re:.*hyper_connection.*",
    "re:.*indexer.*",
    "re:.*\\.linear_attn\\..*",
    "re:.*self_attn\\..*",
    "re:.*shared_expert.*",
]


def _bf16_scale(s: torch.Tensor) -> torch.Tensor:
    """bf16 scale, never 0 (an all-zero group keeps scale 1)."""
    return torch.where(s > 0, s, torch.ones_like(s)).to(torch.bfloat16)


def quant_group(w: torch.Tensor, group: int,
                lut16: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric int4 (or LUT16 Gaussian) per (row, group) with clip search.

    w: bf16 [N, K]. Returns (packed int32 [N, K / 8], bf16 scale [N, K / group]).
    """
    import gptq_experts

    n, k = w.shape
    if k % group or k % 8:
        raise ValueError(f"K = {k} not a multiple of group {group} and 8")
    x = w.float().view(n, k // group, group)
    if not torch.isfinite(x).all():
        raise ValueError("non-finite weight")
    amax = x.abs().amax(dim=2, keepdim=True)
    lut = mids = None
    if lut16:
        lut, mids = gptq_experts._lut16_tables(x.device)
    best_err = best_s = None
    for r in CLIP_RATIOS:
        if lut is None:
            s = _bf16_scale(amax * (r / 7.0))
            err = (x / s.float()).round_().clamp_(-8, 7).mul_(s.float()).sub_(x).square_().sum(2, keepdim=True)
        else:
            s = _bf16_scale(amax * r)
            idx = torch.bucketize(x / s.float(), mids)
            err = (lut[idx] * s.float() - x).square_().sum(2, keepdim=True)
        if best_err is None:
            best_err, best_s = err, s
        else:
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_s = torch.where(better, s, best_s)
    if lut is None:
        q = (x / best_s.float()).round_().clamp_(-8, 7)
    else:
        q = (torch.bucketize(x / best_s.float(), mids) - 8).to(torch.float32)
    return pack(q.view(n, k)), best_s.view(n, k // group)


def pack(q: torch.Tensor) -> torch.Tensor:
    """int4 values (-8..7, any dtype) [N, K] -> int32 [N, K / 8], value j of a
    word in bits 4j..4j+3, stored as q + 8."""
    n, k = q.shape
    q = (q.to(torch.int64) + 8).view(n, k // 8, 8)
    shifts = torch.arange(8, dtype=torch.int64) * 4
    packed = (q << shifts).sum(dim=2, dtype=torch.int64)
    # Wrap the 32-bit pattern into int32 (values with bit 31 set are negative).
    return torch.where(packed >= 2**31, packed - 2**32, packed).to(torch.int32)


def unpack(packed: torch.Tensor, scale: torch.Tensor, group: int,
           lut16: bool = False) -> torch.Tensor:
    """Dequantize quant_group's output (float32 [N, K]); the self-check."""
    n = packed.shape[0]
    p = packed.to(torch.int64) & 0xFFFFFFFF
    idx = torch.stack([(p >> (4 * j)) & 0xF for j in range(8)], dim=2).view(n, -1)
    if lut16:
        import gptq_experts

        lut, _ = gptq_experts._lut16_tables(idx.device)
        q = lut[idx]
    else:
        q = (idx - 8).float()
    return q * scale.float().repeat_interleave(group, dim=1)


def plan(tensors: list[SrcTensor], group: int, table: list[SrcTensor] | None = None):
    """Main-stream output tensors (one expert's together), the n-gram shards
    to copy and the source files to symlink. `table`: the tensors of the
    checkpoint the n-gram table comes from (None: `tensors`)."""
    if table is None:
        table = tensors
    by_file: dict[str, list[SrcTensor]] = {}
    for t in table:
        by_file.setdefault(t.path, []).append(t)
    link_files = sorted(
        p for p, ts in by_file.items() if all(NGRAM.search(t.name) for t in ts)
    )
    main: list[list[OutTensor]] = []  # units that stay in one file
    extra: list[OutTensor] = []
    for t in table:
        if NGRAM.search(t.name) and t.path not in link_files:
            extra.append(OutTensor(t.name, t.dtype, t.shape, t, "copy"))
    for t in tensors:
        if NGRAM.search(t.name):
            continue
        if EXPERTS.search(t.name):
            if len(t.shape) != 3 or t.dtype != torch.bfloat16:
                raise ValueError(f"{t.name}: experts rule on {t.dtype} {t.shape}")
            e, n, k = t.shape
            base = t.name.rsplit(".", 1)[0]
            parts = (
                (("gate", n // 2), ("up", n // 2))
                if t.name.endswith("gate_up_proj")
                else (("down", n),)
            )
            for i in range(e):
                unit = []
                for part, rows in parts:
                    w = f"{base}.{i}.{part}_proj"
                    unit += [
                        OutTensor(w + ".weight_packed", torch.int32, (rows, k // 8), t, "w", i, part),
                        OutTensor(w + ".weight_scale", torch.bfloat16, (rows, k // group), t, "s", i, part),
                        OutTensor(w + ".weight_shape", torch.int64, (2,), t, "shape", i, part),
                    ]
                main.append(unit)
        else:
            main.append([OutTensor(t.name, t.dtype, t.shape, t, "copy")])
    return main, extra, link_files


def pack_units(units: list[list[OutTensor]], limit: int) -> list[OutFile]:
    files, cur, size = [], OutFile(), 0
    for unit in units:
        nb = sum(t.nbytes for t in unit)
        if cur.tensors and size + nb > limit:
            files.append(cur)
            cur, size = OutFile(), 0
        cur.tensors += unit
        size += nb
    if cur.tensors:
        files.append(cur)
    return files


class Producer:
    def __init__(self, reader: Reader, group: int, low: float, high: float,
                 calib: Path | None = None, src: dict | None = None,
                 device: str = "cuda", damp: float = 0.01, shrink_k: float = 128.0,
                 smooth: bool = True, h_scale: bool = True,
                 hadamard: int = 0, lut16: bool = False) -> None:
        self.reader, self.group, self.low, self.high = reader, group, low, high
        self._key = None
        self._val: dict = {}
        self.experts = 0
        self.max_rel_err = 0.0
        self.calib, self.src, self.device = calib, src or {}, device
        self.damp, self.shrink_k, self.smooth, self.h_scale = damp, shrink_k, smooth, h_scale
        self.hadamard, self.lut16 = hadamard, lut16
        self.layer_stats: dict[int, dict] = {}
        self._layer = None  # (layer, {(tensor name, expert): val})
        if calib is not None:
            self.meta = json.loads((calib / "meta.json").read_text())

    def _calibrated(self, o: OutTensor) -> dict:
        """GPTQ of the whole layer of o (gate / up and down together), once."""
        import numpy as np

        import gptq_experts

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
            q13, s13, q2, s2, counts, stats = gptq_experts.layer(
                w13, w2, x, ids, self.group, self.device,
                damp=self.damp, shrink_k=self.shrink_k, smooth=self.smooth,
                h_scale=self.h_scale, hadamard=self.hadamard, lut16=self.lut16)
            self.layer_stats[layer] = stats
            n13, inter = t13.shape[1], t2.shape[2]
            h128 = (gptq_experts.make_hadamard(128, dtype=torch.float32)
                    if self.hadamard == 128 else None)
            deq2_all = gptq_experts.dequantize(q2, s2, self.group, lut16=self.lut16)
            vals = {}
            for e in range(t13.shape[0]):
                sh13 = torch.tensor([n13 // 2, hdim], dtype=torch.int64)
                vals[(t13.name, e)] = {
                    "gate": (pack(q13[e, : n13 // 2]), s13[e, : n13 // 2].to(torch.bfloat16), sh13),
                    "up": (pack(q13[e, n13 // 2 :]), s13[e, n13 // 2 :].to(torch.bfloat16), sh13),
                }
                vals[(t2.name, e)] = {
                    "down": (pack(q2[e]), s2[e].to(torch.bfloat16),
                             torch.tensor([hdim, inter], dtype=torch.int64)),
                }
                if e % 61 == 0:
                    gate_w = w13[e, : n13 // 2].float()
                    if h128 is not None:
                        gate_w = gptq_experts.apply_h128(gate_w, h128)
                    packed, scale, _ = vals[(t13.name, e)]["gate"]
                    d = unpack(packed, scale, self.group, lut16=self.lut16) - gate_w
                    self.max_rel_err = max(self.max_rel_err, (d.norm() / gate_w.norm()).item())
                    packed, scale, _ = vals[(t2.name, e)]["down"]
                    deq = deq2_all[e]
                    d = unpack(packed, scale, self.group, lut16=self.lut16) - deq
                    self.max_rel_err = max(self.max_rel_err, (d.norm() / deq.norm()).item())
            log(f"layer {layer}: GPTQ in {time.time() - t0:.1f} s, {x.shape[0]} tokens, "
                f"experts with no tokens {stats['zero_experts']}, min / median tokens "
                f"{stats['min_tokens']} / {stats['median_tokens']}, "
                f"gate_up / down rel err {stats['gate_up_rel_mse']:.4f} / "
                f"{stats['down_rel_mse']:.4f}, smooth alpha {stats['smooth_alpha_mean']:.3f}")
            self._layer = (layer, vals)
            self.experts += 2 * t13.shape[0]
        return self._layer[1][(o.src.name, o.expert)]

    def _expert(self, o: OutTensor) -> dict:
        if self.calib is not None:
            return self._calibrated(o)
        key = (o.src.name, o.expert)
        if self._key != key:
            wait_for_memory(self.low, self.high)
            _, n, k = o.src.shape
            per = n * k * 2
            w = self.reader.read(o.src, o.expert * per, per).view(torch.bfloat16).view(n, k)
            halves = (
                {"gate": w[: n // 2], "up": w[n // 2 :]}
                if o.src.name.endswith("gate_up_proj")
                else {"down": w}
            )
            import gptq_experts

            h128 = (gptq_experts.make_hadamard(128, dtype=torch.float32)
                    if self.hadamard == 128 else None)
            val = {}
            for part, x in halves.items():
                xw = gptq_experts.apply_h128(x.float(), h128) if h128 is not None else x
                packed, scale = quant_group(xw, self.group, lut16=self.lut16)
                if self.experts % 997 == 0:  # spot check of the packing
                    d = unpack(packed, scale, self.group, lut16=self.lut16) - xw.float()
                    rel = (d.norm() / xw.float().norm()).item()
                    self.max_rel_err = max(self.max_rel_err, rel)
                val[part] = (packed, scale, torch.tensor(list(x.shape), dtype=torch.int64))
            self._key, self._val = key, val
            self.experts += 1
        return self._val

    def get(self, o: OutTensor) -> torch.Tensor:
        if o.kind == "copy":
            wait_for_memory(self.low, self.high)
            return self.reader.read(o.src)
        packed, scale, shape = self._expert(o)[o.part]
        return {"w": packed, "s": scale, "shape": shape}[o.kind]


def quantization_config(group: int) -> dict:
    return {
        "config_groups": {
            "group_0": {
                "format": "pack-quantized",
                "input_activations": None,
                "output_activations": None,
                "targets": ["Linear"],
                "weights": {
                    "actorder": None,
                    "block_structure": None,
                    "dynamic": False,
                    "group_size": group,
                    "num_bits": 4,
                    "observer": "mse",
                    "observer_kwargs": {},
                    "scale_dtype": None,
                    "strategy": "group",
                    "symmetric": True,
                    "type": "int",
                    "zp_dtype": None,
                },
            }
        },
        "format": "pack-quantized",
        "global_compression_ratio": None,
        "ignore": IGNORE,
        "kv_cache_scheme": None,
        "quant_method": "compressed-tensors",
        "quantization_status": "compressed",
        "sparsity_config": {},
        "transform_config": {},
        "version": "0.16.0",
    }


def write_file(path: Path, f: OutFile, prod: Producer, label: str) -> None:
    if path.exists() and path.stat().st_size == _file_size(f):
        log(f"{path.name}: exists, skipped")
        return
    t0 = time.time()
    w = StreamWriter(path, f.tensors)
    for j, t in enumerate(f.tensors):
        w.write(t.name, prod.get(t))
        if j % 1536 == 0:
            log(f"{path.name} [{label}] {j + 1}/{len(f.tensors)} {t.name} avail {mem_available():.1f} GiB")
    w.close()
    log(f"{path.name}: done, {f.nbytes / 1e9:.2f} GB in {time.time() - t0:.0f} s")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--dst", required=True, type=Path)
    ap.add_argument("--group", type=int, default=128, choices=(16, 32, 64, 128))
    ap.add_argument("--calib", type=Path,
                    help="capture_moe_inputs.py output: GPTQ with these inputs instead of RTN")
    ap.add_argument("--device", default="cuda", help="device of the GPTQ math (--calib)")
    ap.add_argument("--damp", type=float, default=0.01)
    ap.add_argument("--shrink-k", type=float, default=128.0,
                    help="cold-expert Hessian shrinkage constant (0 disables)")
    ap.add_argument("--no-smooth", action="store_true",
                    help="disable SwiGLU up/down AWQ channel folding")
    ap.add_argument("--no-h-scale", action="store_true",
                    help="disable Hessian-weighted group scale search")
    ap.add_argument("--hadamard", type=int, default=0, choices=(0, 128),
                    help="apply orthogonal 128-pt Hadamard rotation to routed experts (implies --no-smooth)")
    ap.add_argument("--lut16", action="store_true",
                    help="quantize onto 16-level symmetric Gaussian LUT instead of uniform int4")
    ap.add_argument("--table-from", type=Path,
                    help="checkpoint to take the n-gram table from (default: --src)")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--shard-gb", type=float, default=SHARD_BYTES / 1e9)
    ap.add_argument("--min-avail", type=float, default=25.0, help="GiB; pause below")
    ap.add_argument("--resume-avail", type=float, default=30.0, help="GiB; resume above")
    ap.add_argument("--dry-run", action="store_true", help="print the plan only")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    t_start = time.time()
    src = list_tensors(args.src)
    table = list_tensors(args.table_from) if args.table_from else src
    units, extra, link_files = plan(src, args.group, table)
    files = pack_units(units, int(args.shard_gb * 1e9))
    names = [f"model-w4a16-{i + 1:05d}-of-{len(files):05d}.safetensors" for i in range(len(files))]
    extra_file = OutFile(extra)
    total = sum(f.nbytes for f in files) + extra_file.nbytes
    linked = sum(t.nbytes for t in table if t.path in link_files)
    log(
        f"{len(src)} source tensors; {len(files)} main files + 1 n-gram file, "
        f"{total / 1e9:.2f} GB written, {len(link_files)} files ({linked / 1e9:.2f} GB) "
        f"linked; group {args.group}; MemAvailable {mem_available():.1f} GiB"
    )
    if args.dry_run:
        for f, name in zip(files, names):
            print(name, len(f.tensors), f"{f.nbytes / 1e9:.2f} GB", f.tensors[0].name, "...", f.tensors[-1].name)
        print("model-ngram-extra.safetensors", len(extra), f"{extra_file.nbytes / 1e9:.2f} GB")
        for p in link_files:
            print("link", p)
        return

    args.dst.mkdir(parents=True, exist_ok=True)
    reader = Reader()
    smooth = (not args.no_smooth) and (args.hadamard == 0) and (not args.lut16)
    prod = Producer(reader, args.group, args.min_avail, args.resume_avail,
                    calib=args.calib, src={t.name: t for t in src}, device=args.device,
                    damp=args.damp, shrink_k=args.shrink_k, smooth=smooth,
                    h_scale=not args.no_h_scale, hadamard=args.hadamard, lut16=args.lut16)
    weight_map: dict[str, str] = {}
    for p in link_files:
        name = Path(p).name
        link = args.dst / name
        target = os.path.relpath(Path(p).resolve(), args.dst.resolve())
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(target)
        for t in table:
            if t.path == p:
                weight_map[t.name] = name
    for t in extra:
        weight_map[t.name] = "model-ngram-extra.safetensors"
    write_file(args.dst / "model-ngram-extra.safetensors", extra_file, prod, "ngram")
    for f, name in zip(files, names):
        for t in f.tensors:
            weight_map[t.name] = name
        write_file(args.dst / name, f, prod, "main")
    reader.close()

    index = {
        "metadata": {"total_size": total + linked},
        "weight_map": dict(sorted(weight_map.items())),
    }
    (args.dst / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")
    cfg = json.loads((args.src / "config.json").read_text())
    cfg["quantization_config"] = quantization_config(args.group)
    if args.hadamard == 128:
        cfg["strix_expert_hadamard"] = 128
        cfg.setdefault("text_config", cfg)["strix_expert_hadamard"] = 128
    if args.lut16:
        cfg["strix_w4_lut"] = "lut16"
        cfg.setdefault("text_config", cfg)["strix_w4_lut"] = "lut16"
    shard_dtypes = {t.dtype for t in table if NGRAM.search(t.name) and "shard_" in t.name}
    if shard_dtypes != {torch.bfloat16}:
        (dt,) = shard_dtypes
        cfg.setdefault("text_config", cfg)["ple_embedding_dtype"] = str(dt).removeprefix("torch.")
    (args.dst / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    for p in args.src.iterdir():
        if p.name == ".cache" or p.name.endswith(".safetensors") or p.name in (
            "model.safetensors.index.json",
            "config.json",
        ):
            continue
        dst = args.dst / p.name
        if p.is_dir():
            shutil.copytree(p, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(p, dst)
    if args.calib is not None and prod.layer_stats:
        (args.dst / "quant_diagnostics.json").write_text(json.dumps({
            "damp": args.damp,
            "shrink_k": args.shrink_k,
            "smooth": smooth,
            "h_scale": not args.no_h_scale,
            "hadamard": args.hadamard,
            "lut16": args.lut16,
            "layers": {str(k): prod.layer_stats[k] for k in sorted(prod.layer_stats)},
        }, indent=2) + "\n")
    log(
        f"done in {time.time() - t_start:.0f} s: {total / 1e9:.2f} GB written, "
        f"{prod.experts} expert tensors, spot-check max relative error {prod.max_rel_err:.4f}"
    )


if __name__ == "__main__":
    sys.exit(main())

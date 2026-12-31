# SPDX-License-Identifier: GPL-3.0-only
"""Zero-Colab local dense-backbone upgrade for stock-vLLM compressed-tensors GSQ-W4A16 checkpoints.

Swaps W4 (or mixed W4/W8) dense linear projections directly on disk to W8A16-g128 (uint8b128) or BF16
using the local BF16/base checkpoint, while keeping all routed MoE experts untouched and respecting
vLLM's fused-module invariants (qkv_proj, gate_up_proj, in_proj_qkvz, Gemma-4 attention_k_eq_v).

Examples:
  # Upgrade Bolt-E4B entirely to W8A16-g128 (+1.40 GiB, near-BF16 quality)
  python3 bench/model/upgrade_dense_local.py \\
    --quant-dir /models/NVIDIA-Nemotron-3.5-Bolt-E4B-GSQ-W4A16 \\
    --bf16-dir /models/NVIDIA-Nemotron-3.5-Bolt-E4B \\
    --out-dir /models/NVIDIA-Nemotron-3.5-Bolt-E4B-GSQ-W8A16 \\
    --precision w8 --restore-norms on

  # Upgrade Qwen3.6-35B-A3B dense backbone to W8A16-g128 (+0.50 GiB, keeping W4 experts)
  python3 bench/model/upgrade_dense_local.py \\
    --quant-dir /models/Qwen3.6-35B-A3B-GSQ-W4A16 \\
    --bf16-dir /models/Qwen3.6-35B-A3B \\
    --out-dir /models/Qwen3.6-35B-A3B-GSQ-W4A16-v2w8 \\
    --precision w8
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


FUSED_SIBLING_GROUPS: tuple[tuple[str, ...], ...] = (
    ("q_proj", "k_proj", "v_proj"),
    ("gate_proj", "up_proj"),
    ("in_proj_qkv", "in_proj_z"),
    ("w1", "w3"),
)


def _log(msg: str) -> None:
    print(f"[upgrade-dense {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _pack_sym_int8_to_int32(q_signed: torch.Tensor) -> torch.Tensor:
    """Pack signed int8 [-128, 127] [N, K] -> [N, K // 4] int32 (uint8b128, LSB-first)."""
    N, K = q_signed.shape
    assert K % 4 == 0, f"K={K} must be divisible by 4"
    u = (q_signed.to(torch.int32) + 128).clamp(0, 255).view(N, K // 4, 4)
    packed = torch.zeros((N, K // 4), dtype=torch.int32, device=q_signed.device)
    for i in range(4):
        packed |= u[..., i] << (8 * i)
    return packed.contiguous()


def _quantize_w8_sym(w: torch.Tensor, group_size: int = 128) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Symmetric W8A16-g{group_size} (uint8b128, [-128, 127]) -> (packed, scale_bf16, shape_i64)."""
    N, K = w.shape
    assert K % group_size == 0, f"K={K} not divisible by group_size={group_size}"
    wg = w.float().view(N, K // group_size, group_size)
    s_bf16 = (wg.abs().amax(dim=-1) / 127.0).clamp_min(1e-8).to(torch.bfloat16).contiguous()
    q = torch.round(wg / s_bf16.float().unsqueeze(-1)).clamp(-128, 127).to(torch.int8).view(N, K)
    wp = _pack_sym_int8_to_int32(q)
    wsh = torch.tensor([N, K], dtype=torch.int64)
    return wp, s_bf16, wsh


def _dequant_mxfp8(w: torch.Tensor, scale_inv: torch.Tensor | None) -> torch.Tensor:
    if w.dtype != torch.float8_e4m3fn or scale_inv is None:
        return w.to(torch.bfloat16)
    rows, cols = w.shape
    sb = scale_inv if scale_inv.dtype == torch.uint8 else scale_inv.view(torch.uint8)
    blocks = w.float().view(rows, cols // 32, 32)
    factor = torch.exp2(sb.float() - 127.0).unsqueeze(-1)
    return (blocks * factor).view(rows, cols).to(torch.bfloat16)


def _index_safetensors(model_dir: Path) -> dict[str, Path]:
    idx_file = model_dir / "model.safetensors.index.json"
    if idx_file.exists():
        wmap = json.loads(idx_file.read_text())["weight_map"]
        return {k: model_dir / v for k, v in wmap.items()}
    single = model_dir / "model.safetensors"
    if single.exists():
        with safe_open(str(single), framework="pt", device="cpu") as f:
            return {k: single for k in f.keys()}
    mapping: dict[str, Path] = {}
    for sf in sorted(model_dir.glob("*.safetensors")):
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for k in f.keys():
                mapping[k] = sf
    return mapping


def _is_routed_expert_prefix(prefix: str) -> bool:
    return ".experts." in prefix


def _fused_group_key(prefix: str) -> tuple[str, tuple[str, ...] | None]:
    parent, _, leaf = prefix.rpartition(".")
    for grp in FUSED_SIBLING_GROUPS:
        if leaf in grp:
            return parent, grp
    return parent, None


class _ShardReaderCache:
    def __init__(self, key_to_path: dict[str, Path], max_open: int = 2) -> None:
        self.key_to_path = key_to_path
        self.max_open = max_open
        self._handles: dict[Path, object] = {}
        self._order: list[Path] = []

    def get(self, key: str) -> torch.Tensor:
        p = self.key_to_path[key]
        if p not in self._handles:
            if len(self._order) >= self.max_open:
                old = self._order.pop(0)
                self._handles.pop(old, None)
            self._handles[p] = safe_open(str(p), framework="pt", device="cpu")
            self._order.append(p)
        return self._handles[p].get_tensor(key)

    def has(self, key: str) -> bool:
        return key in self.key_to_path

    def close(self) -> None:
        self._handles.clear()
        self._order.clear()


def upgrade_checkpoint(
    quant_dir: Path,
    bf16_dir: Path,
    out_dir: Path,
    precision: str = "w8",
    w8_group_size: int = 128,
    restore_norms: str = "auto",
    max_shard_bytes: int = 4_500_000_000,
    dry_run: bool = False,
) -> None:
    t0 = time.time()
    q_cfg = json.loads((quant_dir / "config.json").read_text())
    qc = q_cfg.get("quantization_config")
    if not qc or qc.get("quant_method") != "compressed-tensors":
        raise ValueError(f"{quant_dir} is not a compressed-tensors checkpoint")

    q_index = _index_safetensors(quant_dir)
    bf_index = _index_safetensors(bf16_dir)
    bf_reader = _ShardReaderCache(bf_index, max_open=2)

    all_packed_prefixes = sorted(k[: -len(".weight_packed")] for k in q_index if k.endswith(".weight_packed"))
    expert_prefixes = [p for p in all_packed_prefixes if _is_routed_expert_prefix(p)]
    dense_prefixes = [p for p in all_packed_prefixes if not _is_routed_expert_prefix(p)]
    has_moe_experts = len(expert_prefixes) > 0

    do_restore_norms = (
        restore_norms == "on"
        or (restore_norms == "auto" and not has_moe_experts)
    )

    # Check K-alignment per fused unit so vLLM fused modules are never split across precisions
    q_reader_meta = _ShardReaderCache(q_index, max_open=2)
    dense_shapes: dict[str, tuple[int, int]] = {}
    for p in dense_prefixes:
        sh = q_reader_meta.get(f"{p}.weight_shape").tolist()
        dense_shapes[p] = (int(sh[0]), int(sh[1]))
    q_reader_meta.close()

    # Group dense prefixes into fused units
    unit_to_prefixes: dict[tuple[str, str], list[str]] = {}
    for p in dense_prefixes:
        parent, grp = _fused_group_key(p)
        ukey = (parent, "+".join(grp)) if grp is not None else (parent, p.rpartition(".")[2])
        unit_to_prefixes.setdefault(ukey, []).append(p)

    w8_dense_prefixes: set[str] = set()
    bf16_dense_prefixes: set[str] = set()
    for (_parent, _uname), plist in sorted(unit_to_prefixes.items()):
        can_w8 = (
            precision == "w8"
            and all(dense_shapes[p][1] % w8_group_size == 0 for p in plist)
            and all(bf_reader.has(f"{p}.weight") for p in plist)
        )
        can_bf16 = all(bf_reader.has(f"{p}.weight") for p in plist)
        if can_w8:
            w8_dense_prefixes.update(plist)
        elif can_bf16:
            bf16_dense_prefixes.update(plist)
        else:
            raise KeyError(f"Missing BF16 source weight(s) in {bf16_dir} for unit {plist}")

    # Gemma-4 attention_k_eq_v=True: if q_proj & k_proj exist without v_proj, include v_proj in targets/ignore
    text_cfg = q_cfg.get("text_config", q_cfg)
    gemma4_keqv = bool(text_cfg.get("attention_k_eq_v", False))
    extra_w8_targets: list[str] = []
    extra_bf16_ignore: list[str] = []
    if gemma4_keqv:
        for p in sorted(w8_dense_prefixes):
            if p.endswith(".k_proj"):
                vp = p[: -len(".k_proj")] + ".v_proj"
                if vp not in w8_dense_prefixes and vp not in bf16_dense_prefixes:
                    extra_w8_targets.append(vp)
        for p in sorted(bf16_dense_prefixes):
            if p.endswith(".k_proj"):
                vp = p[: -len(".k_proj")] + ".v_proj"
                if vp not in w8_dense_prefixes and vp not in bf16_dense_prefixes:
                    extra_bf16_ignore.append(vp)

    _log(
        f"Plan for {quant_dir.name}: {len(dense_prefixes)} dense linears -> "
        f"{len(w8_dense_prefixes)} W8A16-g{w8_group_size} + {len(bf16_dense_prefixes)} BF16 | "
        f"{len(expert_prefixes)} routed expert linears kept as-is | restore_norms={do_restore_norms}"
    )
    if dry_run:
        bf_reader.close()
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    # Remove stale safetensors in out_dir if overwriting an existing output directory
    for stale in out_dir.glob("*.safetensors"):
        stale.unlink()

    cur_shard: dict[str, torch.Tensor] = {}
    cur_bytes = 0
    shard_idx = 0
    total_bytes = 0
    weight_map: dict[str, str] = {}
    tmp_shards: list[Path] = []

    def _flush() -> None:
        nonlocal cur_shard, cur_bytes, shard_idx
        if not cur_shard:
            return
        shard_idx += 1
        tp = out_dir / f".tmp-shard-{shard_idx:05d}.safetensors"
        save_file(cur_shard, str(tp), metadata={"format": "pt"})
        tmp_shards.append(tp)
        for k in cur_shard:
            weight_map[k] = tp.name
        cur_shard = {}
        cur_bytes = 0

    def _add(k: str, t: torch.Tensor) -> None:
        nonlocal cur_bytes, total_bytes
        tb = t.numel() * t.element_size()
        if cur_shard and cur_bytes + tb > max_shard_bytes:
            _flush()
        cur_shard[k] = t
        cur_bytes += tb
        total_bytes += tb

    promoted_prefixes = w8_dense_prefixes | bf16_dense_prefixes
    emitted_promoted: set[str] = set()
    n_norms_restored = 0

    q_shards = sorted(set(q_index.values()))
    for sf in q_shards:
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for k in f.keys():
                # Check if key belongs to a promoted dense projection
                matched_p = None
                for suf in (".weight_packed", ".weight_scale", ".weight_shape"):
                    if k.endswith(suf):
                        cand = k[: -len(suf)]
                        if cand in promoted_prefixes:
                            matched_p = cand
                            break
                if matched_p is not None:
                    if matched_p in emitted_promoted:
                        continue
                    emitted_promoted.add(matched_p)
                    w_src = bf_reader.get(f"{matched_p}.weight")
                    scale_inv = bf_reader.get(f"{matched_p}.weight_scale_inv") if bf_reader.has(f"{matched_p}.weight_scale_inv") else None
                    w_bf16 = _dequant_mxfp8(w_src, scale_inv).to(torch.bfloat16).contiguous()
                    if matched_p in w8_dense_prefixes:
                        wp, ws, wsh = _quantize_w8_sym(w_bf16, group_size=w8_group_size)
                        _add(f"{matched_p}.weight_packed", wp)
                        _add(f"{matched_p}.weight_scale", ws)
                        _add(f"{matched_p}.weight_shape", wsh)
                    else:
                        _add(f"{matched_p}.weight", w_bf16)
                elif do_restore_norms and "norm" in k.lower() and k.endswith(".weight") and bf_reader.has(k):
                    _add(k, bf_reader.get(k).clone().contiguous())
                    n_norms_restored += 1
                else:
                    _add(k, f.get_tensor(k).clone())
    _flush()
    bf_reader.close()

    n_shards = len(tmp_shards)
    rename_map: dict[str, str] = {}
    for i, tp in enumerate(tmp_shards, start=1):
        final_name = f"model-{i:05d}-of-{n_shards:05d}.safetensors" if n_shards > 1 else "model.safetensors"
        tp.rename(out_dir / final_name)
        rename_map[tp.name] = final_name
    weight_map = {k: rename_map[v] for k, v in weight_map.items()}
    if n_shards > 1:
        (out_dir / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {"total_size": total_bytes}, "weight_map": weight_map}, indent=2) + "\n"
        )
    elif (out_dir / "model.safetensors.index.json").exists():
        (out_dir / "model.safetensors.index.json").unlink()

    # Rebuild quantization_config cleanly
    new_qc = json.loads(json.dumps(qc))
    cgroups = new_qc["config_groups"]
    ignore_set = list(new_qc.get("ignore", []))
    for p in sorted(bf16_dense_prefixes) + sorted(extra_bf16_ignore):
        if p not in ignore_set:
            ignore_set.append(p)
    new_qc["ignore"] = ignore_set

    if not has_moe_experts and precision == "w8" and len(w8_dense_prefixes) > 0:
        # Pure dense model promoted 100% to W8A16-g{w8_group_size} (e.g., Bolt-E4B)
        cgroups.clear()
        cgroups["group_0"] = {
            "format": "pack-quantized",
            "input_activations": None,
            "output_activations": None,
            "targets": ["Linear"],
            "weights": {
                "actorder": None,
                "block_structure": None,
                "dynamic": False,
                "group_size": w8_group_size,
                "num_bits": 8,
                "observer": "memoryless_minmax",
                "observer_kwargs": {},
                "scale_dtype": None,
                "strategy": "group",
                "symmetric": True,
                "type": "int",
                "zp_dtype": None,
            },
        }
    else:
        # Keep existing W4 expert group_0 (and group_experts / group_2 if present); update group_1 W8 targets
        existing_g1 = cgroups.get("group_1", {}).get("targets", [])
        # Keep any non-dense targets (e.g. MoE W8 regexes) and replace dense targets with promoted W8 set
        preserved_g1 = [t for t in existing_g1 if t.startswith("re:") or _is_routed_expert_prefix(t)]
        new_w8_targets = sorted(w8_dense_prefixes) + sorted(extra_w8_targets) + preserved_g1
        if new_w8_targets:
            cgroups["group_1"] = {
                "format": "pack-quantized",
                "input_activations": None,
                "output_activations": None,
                "targets": new_w8_targets,
                "weights": {
                    "actorder": None,
                    "block_structure": None,
                    "dynamic": False,
                    "group_size": w8_group_size,
                    "num_bits": 8,
                    "observer": "memoryless_minmax",
                    "observer_kwargs": {},
                    "scale_dtype": None,
                    "strategy": "group",
                    "symmetric": True,
                    "type": "int",
                    "zp_dtype": None,
                },
            }
        elif "group_1" in cgroups:
            del cgroups["group_1"]

    q_cfg["quantization_config"] = new_qc
    (out_dir / "config.json").write_text(json.dumps(q_cfg, indent=2) + "\n")

    for item in quant_dir.iterdir():
        if item.is_file() and not item.name.endswith(".safetensors") and item.name not in (
            "config.json",
            "model.safetensors.index.json",
        ) and item.name.lower() != "readme.md":
            shutil.copy2(item, out_dir / item.name)

    _log(
        f"DONE -> {out_dir}: {total_bytes / 1024**3:.2f} GiB across {n_shards} shard(s) "
        f"({len(w8_dense_prefixes)} W8-g{w8_group_size}, {len(bf16_dense_prefixes)} BF16 dense, "
        f"{len(expert_prefixes)} experts unchanged, {n_norms_restored} norms restored) in {time.time() - t0:.1f}s"
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Upgrade dense layers of a compressed-tensors checkpoint locally on disk")
    p.add_argument("--quant-dir", required=True, help="Existing GSQ-W4A16 checkpoint directory")
    p.add_argument("--bf16-dir", required=True, help="Local BF16 (or base) reference checkpoint directory")
    p.add_argument("--out-dir", required=True, help="Output directory for upgraded checkpoint")
    p.add_argument("--precision", default="w8", choices=["w8", "bf16"], help="Target dense precision (default: w8)")
    p.add_argument("--w8-group-size", type=int, default=128)
    p.add_argument(
        "--restore-norms",
        default="auto",
        choices=["auto", "on", "off"],
        help="Restore BF16 norms (auto = on for pure dense models, off for MoE models with W4 experts)",
    )
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    upgrade_checkpoint(
        quant_dir=Path(args.quant_dir),
        bf16_dir=Path(args.bf16_dir),
        out_dir=Path(args.out_dir),
        precision=args.precision,
        w8_group_size=args.w8_group_size,
        restore_norms=args.restore_norms,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()

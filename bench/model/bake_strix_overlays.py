# SPDX-License-Identifier: GPL-3.0-only
"""Bake libstrix GSQ-RCO W5 dense and Depth-5 MTP overlays into standalone checkpoints.

Streams source safetensors via `os.pread` + `POSIX_FADV_DONTNEED` so RAM stays
under ~4 GiB even on 128 GB UMA hosts.

Subcommands:
  qwen4-mtp     Replace the 26 `mtp.*` tensors in a Qwen4-Strix checkpoint with
                `qwen4-mtp-d5.safetensors` (rewrites only the shards holding MTP).
  nemochonk-w5  Build a standalone `NemoChonk-Nano-95B-Strix-W5` checkpoint from
                stock `NemoChonk-Nano-95B-A7B-Preview` + W5 dense overlay +
                Depth-5 MTP overlay (~59 GB, stripping 6.78 GB of superseded BF16
                dense weights and baking all 18 MTP tensors + fresh qscale_weight).
  muse-w5       Build a standalone `Muse-Glimmer-1.5-30B-Strix-W5` checkpoint
                from stock `Muse-Glimmer-1.5-30B` + W5 dense overlay (~28 GB,
                stripping 50.33 GB of superseded BF16 dense weights).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

BAKED_OVERLAY_NAME = "strix_overlay.safetensors"
CHUNK_BYTES = 16 << 20  # 16 MiB streaming copy chunk


def log(msg: str) -> None:
    print(f"[bake {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _fadvise_dontneed(fd: int, offset: int = 0, length: int = 0) -> None:
    try:
        os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
    except (AttributeError, OSError):
        pass


def read_st_header(path: Path) -> tuple[int, dict]:
    with open(path, "rb") as f:
        (hlen,) = struct.unpack("<Q", f.read(8))
        hdr = json.loads(f.read(hlen))
    return 8 + hlen, hdr


def load_raw_safetensors(path: Path) -> tuple[dict[str, tuple[str, list[int], bytes]], dict]:
    """Load all tensors from a small overlay safetensors file as raw `(dtype, shape, bytes)`."""
    base_off, hdr = read_st_header(path)
    meta = hdr.pop("__metadata__", {}) or {}
    out: dict[str, tuple[str, list[int], bytes]] = {}
    with open(path, "rb") as f:
        for k, info in hdr.items():
            s0, s1 = info["data_offsets"]
            f.seek(base_off + s0)
            out[k] = (info["dtype"], list(info["shape"]), f.read(s1 - s0))
    return out, meta


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_mxfp8_qscale_f32(
    bf16_bytes: bytes, weight_shape: list[int], scale_shape: list[int]
) -> bytes:
    """Bit-exact numpy equivalent of `mistral5.overlay._compute_mxfp8_qscale`."""
    m, n = int(scale_shape[0]), int(scale_shape[1])
    bm, bn = int(weight_shape[0]) // m, int(weight_shape[1]) // n
    assert bm * m == weight_shape[0] and bn * n == weight_shape[1]
    u16 = np.frombuffer(bf16_bytes, dtype=np.uint16)
    f32 = (u16.astype(np.uint32) << 16).view(np.float32).reshape(m, bm, n, bn)
    amax = np.maximum(np.abs(f32).max(axis=(1, 3)), 1e-12)
    exp = np.clip(np.ceil(np.log2(amax / 448.0)), -126.0, 127.0)
    scale = np.exp2(exp).astype("<f4")
    return scale.tobytes()


class StreamingShardWriter:
    """Streams raw safetensors entries (from source files or in-memory bytes) into shards."""

    def __init__(
        self,
        out_dir: Path,
        prefix: str,
        *,
        max_shard_bytes: int = 19 * (1 << 30),
    ) -> None:
        self.out_dir = out_dir
        self.prefix = prefix
        self.max_shard_bytes = max_shard_bytes
        self._items: list[tuple[str, str, list[int], int, tuple]] = []
        self._cur_bytes = 0
        self._shards: list[tuple[Path, list[str]]] = []
        self.total_bytes = 0

    def add_bytes(self, name: str, dtype: str, shape: list[int], raw: bytes) -> None:
        nbytes = len(raw)
        if self._items and self._cur_bytes + nbytes > self.max_shard_bytes:
            self._flush()
        self._items.append((name, dtype, shape, nbytes, ("bytes", raw)))
        self._cur_bytes += nbytes
        self.total_bytes += nbytes

    def add_file_slice(
        self, name: str, dtype: str, shape: list[int], src_path: Path, abs_off: int, nbytes: int
    ) -> None:
        if self._items and self._cur_bytes + nbytes > self.max_shard_bytes:
            self._flush()
        self._items.append((name, dtype, shape, nbytes, ("file", src_path, abs_off)))
        self._cur_bytes += nbytes
        self.total_bytes += nbytes

    def _flush(self) -> None:
        if not self._items:
            return
        idx = len(self._shards) + 1
        tmp_path = self.out_dir / f".tmp-{self.prefix}-{idx:05d}.safetensors"
        header: dict[str, dict] = {}
        off = 0
        for name, dtype, shape, nbytes, _ in self._items:
            header[name] = {
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [off, off + nbytes],
            }
            off += nbytes
        hbytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        # 8-byte align header padding like standard safetensors writers
        pad = (-len(hbytes)) % 8
        if pad:
            hbytes += b" " * pad

        fds: dict[Path, int] = {}
        try:
            with open(tmp_path, "wb") as out_f:
                out_f.write(struct.pack("<Q", len(hbytes)))
                out_f.write(hbytes)
                for _, _, _, nbytes, src in self._items:
                    if src[0] == "bytes":
                        out_f.write(src[1])
                    else:
                        _, src_path, abs_off = src
                        fd = fds.get(src_path)
                        if fd is None:
                            fd = os.open(src_path, os.O_RDONLY)
                            fds[src_path] = fd
                        rem = nbytes
                        pos = abs_off
                        while rem > 0:
                            chunk = os.pread(fd, min(rem, CHUNK_BYTES), pos)
                            if not chunk:
                                raise IOError(f"unexpected EOF reading {src_path}@{pos}")
                            out_f.write(chunk)
                            pos += len(chunk)
                            rem -= len(chunk)
                        if nbytes >= (4 << 20):
                            _fadvise_dontneed(fd, abs_off, nbytes)
                out_f.flush()
                os.fsync(out_f.fileno())
                _fadvise_dontneed(out_f.fileno(), 0, 0)
        finally:
            for fd in fds.values():
                _fadvise_dontneed(fd, 0, 0)
                os.close(fd)

        keys = [it[0] for it in self._items]
        log(f"wrote shard {idx} ({len(keys)} tensors, {off / 1e9:.2f} GB)")
        self._shards.append((tmp_path, keys))
        self._items.clear()
        self._cur_bytes = 0

    def finalize(self, index_filename: str) -> tuple[Path, dict[str, str]]:
        self._flush()
        n_total = len(self._shards)
        weight_map: dict[str, str] = {}
        for i, (tmp_path, keys) in enumerate(self._shards, 1):
            final_name = f"{self.prefix}-{i:05d}-of-{n_total:05d}.safetensors"
            final_path = self.out_dir / final_name
            tmp_path.replace(final_path)
            for k in keys:
                weight_map[k] = final_name
        idx_path = self.out_dir / index_filename
        idx_obj = {
            "metadata": {"total_size": self.total_bytes},
            "weight_map": weight_map,
        }
        idx_path.write_text(json.dumps(idx_obj, indent=2) + "\n", encoding="utf-8")
        return idx_path, weight_map


# ---------------------------------------------------------------------------
# Subcommand 1: qwen4-mtp (in-place atomic shard rewrite of MTP tensors)


def bake_qwen4_mtp(checkpoint_dir: Path, overlay_path: Path) -> None:
    checkpoint_dir = checkpoint_dir.resolve()
    idx_path = checkpoint_dir / "model.safetensors.index.json"
    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    wm: dict[str, str] = idx["weight_map"]

    ov_tensors, _ = load_raw_safetensors(overlay_path)
    # Normalize optional `model.` prefix to match checkpoint naming
    replacements: dict[str, tuple[str, list[int], bytes]] = {}
    for k, val in ov_tensors.items():
        ck = k[len("model.") :] if k.startswith("model.mtp.") else k
        if ck not in wm:
            raise KeyError(f"{checkpoint_dir}: overlay key {ck!r} not in weight_map")
        replacements[ck] = val

    shards_to_patch = sorted({wm[k] for k in replacements})
    log(
        f"Qwen4 MTP bake into {checkpoint_dir.name}: replacing {len(replacements)} tensors "
        f"across {len(shards_to_patch)} shard(s): {shards_to_patch}"
    )

    for shard_name in shards_to_patch:
        shard_path = checkpoint_dir / shard_name
        base_off, hdr = read_st_header(shard_path)
        meta = hdr.pop("__metadata__", None)

        new_hdr: dict[str, dict] = {}
        if meta:
            new_hdr["__metadata__"] = meta
        plan: list[tuple[str, int, tuple]] = []
        off = 0
        for k, info in hdr.items():
            if k in replacements:
                dt, sh, raw = replacements[k]
                if sh != info["shape"]:
                    raise ValueError(
                        f"shape mismatch on {k}: overlay {sh} vs checkpoint {info['shape']}"
                    )
                if dt != info["dtype"]:
                    raise ValueError(
                        f"dtype mismatch on {k}: overlay {dt} vs checkpoint {info['dtype']}"
                    )
                nbytes = len(raw)
                new_hdr[k] = {"dtype": dt, "shape": sh, "data_offsets": [off, off + nbytes]}
                plan.append((k, nbytes, ("bytes", raw)))
                off += nbytes
            else:
                s0, s1 = info["data_offsets"]
                nbytes = s1 - s0
                new_hdr[k] = {
                    "dtype": info["dtype"],
                    "shape": info["shape"],
                    "data_offsets": [off, off + nbytes],
                }
                plan.append((k, nbytes, ("file", base_off + s0)))
                off += nbytes

        hbytes = json.dumps(new_hdr, separators=(",", ":")).encode("utf-8")
        pad = (-len(hbytes)) % 8
        if pad:
            hbytes += b" " * pad

        tmp_path = checkpoint_dir / f".tmp-{shard_name}"
        src_fd = os.open(shard_path, os.O_RDONLY)
        try:
            with open(tmp_path, "wb") as out_f:
                out_f.write(struct.pack("<Q", len(hbytes)))
                out_f.write(hbytes)
                for _, nbytes, src in plan:
                    if src[0] == "bytes":
                        out_f.write(src[1])
                    else:
                        rem = nbytes
                        pos = src[1]
                        while rem > 0:
                            chunk = os.pread(src_fd, min(rem, CHUNK_BYTES), pos)
                            out_f.write(chunk)
                            pos += len(chunk)
                            rem -= len(chunk)
                out_f.flush()
                os.fsync(out_f.fileno())
                _fadvise_dontneed(out_f.fileno(), 0, 0)
        finally:
            _fadvise_dontneed(src_fd, 0, 0)
            os.close(src_fd)

        tmp_path.replace(shard_path)
        log(f"  patched {shard_name} ({off / 1e9:.2f} GB)")

    # Record provenance marker in index metadata so EXPECTED_WEIGHTS_SHA changes cleanly
    idx.setdefault("metadata", {})["strix_mtp_d5_baked"] = overlay_path.name
    idx_path.write_text(json.dumps(idx, indent=2) + "\n", encoding="utf-8")
    sha = sha256_file(idx_path)
    log(f"DONE {checkpoint_dir.name}: model.safetensors.index.json sha256={sha}")


# ---------------------------------------------------------------------------
# Subcommand 2: nemochonk-w5 (standalone baked W5 dense + Depth-5 MTP)


def _nemochonk_drop_keys(params: dict, wm: dict[str, str], manifest: dict) -> set[str]:
    pat = params["hybrid_layer_pattern"]
    blocks = []
    i = 0
    while i < len(pat):
        ch = pat[i]
        assert ch in ("M", "*"), f"unexpected pattern char {ch!r} at {i}"
        attn_i = i
        ffn_kind = None
        ffn_i = None
        if i + 1 < len(pat) and pat[i + 1] in ("-", "E"):
            ffn_kind = pat[i + 1]
            ffn_i = i + 1
            i += 2
        else:
            i += 1
        blocks.append((ch, attn_i, ffn_kind, ffn_i))

    drop: set[str] = set()
    for prefix, spec in manifest.items():
        if spec.get("format") == "norm":
            continue
        parts = prefix.split(".")
        assert parts[0] == "model" and parts[1] == "layers", f"unexpected manifest key {prefix}"
        b = int(parts[2])
        rest = ".".join(parts[3:])
        attn_kind, attn_i, ffn_kind, ffn_i = blocks[b]
        if rest == "self_attn.wqkv_gate":
            assert attn_kind == "M"
            stems = [f"layers.{attn_i}.attention.{x}" for x in ("wq", "wk", "wv", "wo_gate")]
        elif rest == "self_attn.qkv_proj":
            assert attn_kind == "*"
            stems = [f"layers.{attn_i}.attention.{x}" for x in ("wq", "wk", "wv")]
        elif rest == "self_attn.o_proj":
            stems = [f"layers.{attn_i}.attention.wo"]
        elif rest == "mlp.w1":
            assert ffn_kind == "-"
            stems = [f"layers.{ffn_i}.ffn.ffn.w1"]
        elif rest == "mlp.w2":
            assert ffn_kind == "-"
            stems = [f"layers.{ffn_i}.ffn.ffn.w2"]
        elif rest == "mlp.shared_experts.w1":
            assert ffn_kind == "E"
            stems = [f"layers.{attn_i}.shared_experts.w1"]
        elif rest == "mlp.shared_experts.w2":
            assert ffn_kind == "E"
            stems = [f"layers.{attn_i}.shared_experts.w2"]
        elif rest == "mlp.routed_expert_down_proj":
            assert ffn_kind == "E"
            stems = [f"layers.{attn_i}.routed_expert_down_proj"]
        elif rest == "mlp.routed_expert_up_proj":
            assert ffn_kind == "E"
            stems = [f"layers.{attn_i}.routed_expert_up_proj"]
        else:
            raise ValueError(f"unmapped manifest module: {prefix}")

        for stem in stems:
            wk = f"{stem}.weight"
            if wk not in wm:
                raise KeyError(f"expected raw key {wk!r} missing from NemoChonk index")
            drop.add(wk)
            qk = f"{stem}.qscale_weight"
            if qk in wm:
                drop.add(qk)
    return drop


def bake_nemochonk_w5(
    src_dir: Path, dst_dir: Path, dense_overlay: Path, mtp_overlay: Path
) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    params = json.loads((src_dir / "params.json").read_text(encoding="utf-8"))
    idx = json.loads((src_dir / "consolidated.safetensors.index.json").read_text(encoding="utf-8"))
    wm: dict[str, str] = idx["weight_map"]

    # Read dense overlay manifest
    _, dense_hdr = read_st_header(dense_overlay)
    manifest = json.loads(dense_hdr["__metadata__"]["manifest"])
    drop_keys = _nemochonk_drop_keys(params, wm, manifest)

    # Load Depth-5 MTP tensors
    mtp_tensors, _ = load_raw_safetensors(mtp_overlay)
    replaced_mtp_stems = {
        k[: -len(".weight")] for k in mtp_tensors if k.endswith(".weight")
    }

    log(
        f"NemoChonk-Strix-W5 bake -> {dst_dir}: stripping {len(drop_keys)} BF16 dense keys, "
        f"baking {len(mtp_tensors)} Depth-5 MTP tensors + {dense_overlay.name}"
    )

    by_shard: dict[str, list[str]] = defaultdict(list)
    for k, sh in wm.items():
        by_shard[sh].append(k)

    writer = StreamingShardWriter(dst_dir, "consolidated", max_shard_bytes=19 * (1 << 30))
    emitted_mtp: set[str] = set()
    n_qscale_recomputed = 0

    for sh in sorted(by_shard):
        sh_path = src_dir / sh
        base_off, hdr = read_st_header(sh_path)
        for k in by_shard[sh]:
            if k in drop_keys:
                continue
            info = hdr[k]
            if k in mtp_tensors:
                dt, sh_shape, raw = mtp_tensors[k]
                if sh_shape != info["shape"]:
                    raise ValueError(f"MTP shape mismatch on {k}: {sh_shape} vs {info['shape']}")
                writer.add_bytes(k, dt, sh_shape, raw)
                emitted_mtp.add(k)
                continue
            if (
                k.endswith(".qscale_weight")
                and k[: -len(".qscale_weight")] in replaced_mtp_stems
            ):
                stem = k[: -len(".qscale_weight")]
                w_dt, w_shape, w_raw = mtp_tensors[f"{stem}.weight"]
                assert w_dt == "BF16", f"expected BF16 MTP weight for {stem}, got {w_dt}"
                qscale_raw = compute_mxfp8_qscale_f32(w_raw, w_shape, info["shape"])
                writer.add_bytes(k, "F32", info["shape"], qscale_raw)
                n_qscale_recomputed += 1
                continue
            s0, s1 = info["data_offsets"]
            writer.add_file_slice(k, info["dtype"], info["shape"], sh_path, base_off + s0, s1 - s0)

    for k, (dt, sh_shape, raw) in mtp_tensors.items():
        if k not in emitted_mtp:
            writer.add_bytes(k, dt, sh_shape, raw)
            emitted_mtp.add(k)

    idx_path, _ = writer.finalize("consolidated.safetensors.index.json")

    # Copy baked dense overlay + auxiliary config/tokenizer files
    ov_dst = dst_dir / BAKED_OVERLAY_NAME
    log(f"copying {dense_overlay.name} -> {ov_dst.name}")
    shutil.copy2(dense_overlay, ov_dst)
    for aux in ("tekken.json", "LICENSE.md"):
        src_aux = src_dir / aux
        if src_aux.is_file():
            shutil.copy2(src_aux, dst_dir / aux)

    # Write params.json declaring the baked overlay
    out_params = dict(params)
    out_params["strix_overlay"] = BAKED_OVERLAY_NAME
    out_params["strix_baked"] = {
        "dense_overlay": dense_overlay.name,
        "mtp_overlay": mtp_overlay.name,
        "stripped_dense_keys": len(drop_keys),
    }
    (dst_dir / "params.json").write_text(
        json.dumps(out_params, indent=2) + "\n", encoding="utf-8"
    )

    sha = sha256_file(idx_path)
    tot_gb = (writer.total_bytes + ov_dst.stat().st_size) / 1e9
    log(
        f"DONE {dst_dir.name}: {tot_gb:.2f} GB total "
        f"(shards={writer.total_bytes / 1e9:.2f} GB + overlay={ov_dst.stat().st_size / 1e9:.2f} GB, "
        f"recomputed {n_qscale_recomputed} MTP qscales) "
        f"consolidated.safetensors.index.json sha256={sha}"
    )


# ---------------------------------------------------------------------------
# Subcommand 3: muse-w5 (standalone baked W5 dense + polished norms)


def bake_muse_w5(src_dir: Path, dst_dir: Path, dense_overlay: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    idx = json.loads((src_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wm: dict[str, str] = idx["weight_map"]

    ov_base_off, ov_hdr = read_st_header(dense_overlay)
    ov_meta = ov_hdr.pop("__metadata__", {}) or {}
    manifest = json.loads(ov_meta["manifest"])

    # Determine exact raw BF16 linear keys replaced by manifest entries, and read
    # only the tiny (~2.7 MB) polished norm tensors from the 18.7 GB overlay.
    drop_keys: set[str] = set()
    norm_replacements: dict[str, tuple[str, list[int], bytes]] = {}
    with open(dense_overlay, "rb") as ov_f:
        for prefix, spec in manifest.items():
            fmt = spec["format"]
            if fmt == "norm":
                raw_k = prefix.replace("model.", "model.language_model.", 1) + ".weight"
                if raw_k in wm:
                    ov_k = f"{prefix}.weight"
                    info = ov_hdr[ov_k]
                    s0, s1 = info["data_offsets"]
                    ov_f.seek(ov_base_off + s0)
                    norm_replacements[raw_k] = (
                        info["dtype"],
                        list(info["shape"]),
                        ov_f.read(s1 - s0),
                    )
                continue
            assert prefix.startswith("model.layers."), f"unexpected Muse manifest key: {prefix}"
            parts = prefix.split(".")
            li = parts[2]
            rest = ".".join(parts[3:])
            base_l = f"model.language_model.layers.{li}"
            if rest == "self_attn.qkv_proj":
                cands = [f"{base_l}.self_attn.{p}.weight" for p in ("q_proj", "k_proj", "v_proj")]
            elif rest == "self_attn.output_gate_proj":
                cands = [f"{base_l}.self_attn.gate_proj.weight"]
            elif rest == "self_attn.o_proj":
                cands = [f"{base_l}.self_attn.o_proj.weight"]
            elif rest == "mlp.gate_up_proj":
                cands = [f"{base_l}.mlp.gate_proj.weight", f"{base_l}.mlp.up_proj.weight"]
            elif rest == "mlp.down_proj":
                cands = [f"{base_l}.mlp.down_proj.weight"]
            else:
                raise ValueError(f"unmapped Muse manifest module: {prefix}")
            for ck in cands:
                if ck not in wm:
                    raise KeyError(f"expected raw Muse key {ck!r} missing from index")
                drop_keys.add(ck)

    log(
        f"Muse-Glimmer-Strix-W5 bake -> {dst_dir}: stripping {len(drop_keys)} BF16 dense keys, "
        f"baking {len(norm_replacements)} polished norms + {dense_overlay.name}"
    )

    by_shard: dict[str, list[str]] = defaultdict(list)
    for k, sh in wm.items():
        by_shard[sh].append(k)

    writer = StreamingShardWriter(dst_dir, "model", max_shard_bytes=5 * (1 << 30))
    for sh in sorted(by_shard):
        sh_path = src_dir / sh
        base_off, hdr = read_st_header(sh_path)
        for k in by_shard[sh]:
            if k in drop_keys:
                continue
            info = hdr[k]
            if k in norm_replacements:
                dt, sh_shape, raw = norm_replacements[k]
                if sh_shape != info["shape"]:
                    raise ValueError(f"norm shape mismatch on {k}: {sh_shape} vs {info['shape']}")
                writer.add_bytes(k, dt, sh_shape, raw)
                continue
            s0, s1 = info["data_offsets"]
            writer.add_file_slice(k, info["dtype"], info["shape"], sh_path, base_off + s0, s1 - s0)

    idx_path, _ = writer.finalize("model.safetensors.index.json")

    ov_dst = dst_dir / BAKED_OVERLAY_NAME
    log(f"copying {dense_overlay.name} -> {ov_dst.name}")
    shutil.copy2(dense_overlay, ov_dst)

    # Copy non-weight files (tokenizer, processor, chat template, license, etc.)
    for p in src_dir.iterdir():
        if not p.is_file():
            continue
        if p.name.endswith(".safetensors") or p.name in (
            "model.safetensors.index.json",
            "config.json",
            "README.md",
        ):
            continue
        shutil.copy2(p, dst_dir / p.name)

    cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    cfg["strix_overlay"] = BAKED_OVERLAY_NAME
    cfg["strix_baked"] = {
        "dense_overlay": dense_overlay.name,
        "stripped_dense_keys": len(drop_keys),
    }
    (dst_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    sha = sha256_file(idx_path)
    tot_gb = (writer.total_bytes + ov_dst.stat().st_size) / 1e9
    log(
        f"DONE {dst_dir.name}: {tot_gb:.2f} GB total "
        f"(shards={writer.total_bytes / 1e9:.2f} GB + overlay={ov_dst.stat().st_size / 1e9:.2f} GB) "
        f"model.safetensors.index.json sha256={sha}"
    )


# ---------------------------------------------------------------------------
# Subcommand 4: bake-dense (generic standalone strix_overlay_v1 baker for
# Gemma-4, Qwen3.5/3.8, Muse-Glimmer, Cascade-3, etc.)


def _detect_hf_layer_prefix(wm: dict[str, str]) -> tuple[str, str]:
    """Return `(src_model_prefix, manifest_model_prefix)` matching `wm`."""
    for k in wm:
        if k.startswith("model.language_model.layers."):
            return "model.language_model.", "model."
        if k.startswith("backbone.layers."):
            return "backbone.", "backbone."
    return "model.", "model."


def _expand_manifest_to_raw_stems(prefix: str, src_prefix: str, man_prefix: str) -> list[str]:
    """Map one vLLM overlay module prefix to its raw HF checkpoint tensor stems."""
    if not prefix.startswith(man_prefix):
        raise ValueError(f"manifest key {prefix!r} does not start with {man_prefix!r}")
    rel = prefix[len(man_prefix) :]
    parts = rel.split(".")
    if len(parts) < 3 or parts[0] != "layers":
        raise ValueError(f"unmapped manifest module: {prefix}")
    base_l = f"{src_prefix}layers.{parts[1]}"
    rest = ".".join(parts[2:])

    fused_map: dict[str, tuple[str, ...]] = {
        "self_attn.qkv_proj": ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
        "self_attn.q_proj": ("self_attn.q_proj",),
        "self_attn.output_gate_proj": ("self_attn.gate_proj",),
        "self_attn.o_proj": ("self_attn.o_proj",),
        "linear_attn.in_proj_qkvz": ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z"),
        "linear_attn.out_proj": ("linear_attn.out_proj",),
        "mlp.gate_up_proj": ("mlp.gate_proj", "mlp.up_proj"),
        "mlp.down_proj": ("mlp.down_proj",),
        "mlp.shared_expert.gate_up_proj": (
            "mlp.shared_expert.gate_proj",
            "mlp.shared_expert.up_proj",
        ),
        "mlp.shared_expert.down_proj": ("mlp.shared_expert.down_proj",),
        "mixer.in_proj": ("mixer.in_proj",),
        "mixer.out_proj": ("mixer.out_proj",),
        "mixer.qkv_proj": ("mixer.q_proj", "mixer.k_proj", "mixer.v_proj"),
        "mixer.o_proj": ("mixer.o_proj",),
        "mixer.shared_experts.up_proj": ("mixer.shared_experts.up_proj",),
        "mixer.shared_experts.down_proj": ("mixer.shared_experts.down_proj",),
    }
    if rest not in fused_map:
        raise ValueError(f"unmapped dense overlay module: {prefix}")
    return [f"{base_l}.{sub}" for sub in fused_map[rest]]


def bake_dense_checkpoint(src_dir: Path, dst_dir: Path, dense_overlay: Path) -> None:
    """Build a standalone baked `strix_overlay.safetensors` checkpoint for any HF model."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    idx_path_src = src_dir / "model.safetensors.index.json"
    idx = json.loads(idx_path_src.read_text(encoding="utf-8"))
    wm: dict[str, str] = idx["weight_map"]
    src_prefix, man_prefix = _detect_hf_layer_prefix(wm)

    ov_base_off, ov_hdr = read_st_header(dense_overlay)
    ov_meta = ov_hdr.pop("__metadata__", {}) or {}
    manifest = json.loads(ov_meta["manifest"])

    drop_keys: set[str] = set()
    norm_replacements: dict[str, tuple[str, list[int], bytes]] = {}
    with open(dense_overlay, "rb") as ov_f:
        for prefix, spec in manifest.items():
            fmt = spec["format"]
            if fmt == "norm":
                raw_k = prefix.replace(man_prefix, src_prefix, 1) + ".weight"
                if raw_k not in wm and prefix == "model.norm":
                    alt = f"{src_prefix}norm_f.weight"
                    if alt in wm:
                        raw_k = alt
                if raw_k in wm:
                    ov_k = f"{prefix}.weight"
                    info = ov_hdr[ov_k]
                    s0, s1 = info["data_offsets"]
                    ov_f.seek(ov_base_off + s0)
                    norm_replacements[raw_k] = (
                        info["dtype"],
                        list(info["shape"]),
                        ov_f.read(s1 - s0),
                    )
                continue

            stems = _expand_manifest_to_raw_stems(prefix, src_prefix, man_prefix)
            matched = 0
            for stem in stems:
                for suffix in (".weight", ".weight_packed", ".weight_scale", ".weight_shape"):
                    ck = stem + suffix
                    if ck in wm:
                        drop_keys.add(ck)
                        matched += 1
            if matched == 0:
                raise KeyError(
                    f"no raw checkpoint keys found for overlay module {prefix!r} (tried {stems})"
                )

    log(
        f"bake-dense {src_dir.name} -> {dst_dir}: stripping {len(drop_keys)} raw keys, "
        f"baking {len(norm_replacements)} polished norms + {dense_overlay.name}"
    )

    by_shard: dict[str, list[str]] = defaultdict(list)
    for k, sh in wm.items():
        by_shard[sh].append(k)

    writer = StreamingShardWriter(dst_dir, "model", max_shard_bytes=5 * (1 << 30))
    for sh in sorted(by_shard):
        sh_path = src_dir / sh
        base_off, hdr = read_st_header(sh_path)
        for k in by_shard[sh]:
            if k in drop_keys:
                continue
            info = hdr[k]
            if k in norm_replacements:
                dt, sh_shape, raw = norm_replacements[k]
                if sh_shape != info["shape"]:
                    raise ValueError(f"norm shape mismatch on {k}: {sh_shape} vs {info['shape']}")
                writer.add_bytes(k, dt, sh_shape, raw)
                continue
            s0, s1 = info["data_offsets"]
            writer.add_file_slice(k, info["dtype"], info["shape"], sh_path, base_off + s0, s1 - s0)

    idx_path, _ = writer.finalize("model.safetensors.index.json")

    ov_dst = dst_dir / BAKED_OVERLAY_NAME
    log(f"copying {dense_overlay.name} -> {ov_dst.name}")
    shutil.copy2(dense_overlay, ov_dst)

    for p in src_dir.iterdir():
        if not p.is_file():
            continue
        if p.name.endswith(".safetensors") or p.name in (
            "model.safetensors.index.json",
            "config.json",
            "README.md",
        ):
            continue
        shutil.copy2(p, dst_dir / p.name)

    cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    cfg["strix_overlay"] = BAKED_OVERLAY_NAME
    cfg["strix_baked"] = {
        "dense_overlay": dense_overlay.name,
        "stripped_dense_keys": len(drop_keys),
        "hadamard128": any(bool(s.get("hadamard128", False)) for s in manifest.values()),
    }
    (dst_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    sha = sha256_file(idx_path)
    tot_gb = (writer.total_bytes + ov_dst.stat().st_size) / 1e9
    log(
        f"DONE {dst_dir.name}: {tot_gb:.2f} GB total "
        f"(shards={writer.total_bytes / 1e9:.2f} GB + overlay={ov_dst.stat().st_size / 1e9:.2f} GB) "
        f"model.safetensors.index.json sha256={sha}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_q4 = sub.add_parser("qwen4-mtp", help="Bake qwen4-mtp-d5 into a Qwen4-Strix checkpoint")
    p_q4.add_argument("--checkpoint", type=Path, required=True)
    p_q4.add_argument("--overlay", type=Path, required=True)

    p_m5 = sub.add_parser("nemochonk-w5", help="Build standalone NemoChonk-Nano-95B-Strix-W5")
    p_m5.add_argument("--src", type=Path, required=True)
    p_m5.add_argument("--dst", type=Path, required=True)
    p_m5.add_argument("--dense-overlay", type=Path, required=True)
    p_m5.add_argument("--mtp-overlay", type=Path, required=True)

    p_mg = sub.add_parser("muse-w5", help="Build standalone Muse-Glimmer-1.5-30B-Strix-W5")
    p_mg.add_argument("--src", type=Path, required=True)
    p_mg.add_argument("--dst", type=Path, required=True)
    p_mg.add_argument("--dense-overlay", type=Path, required=True)

    p_dn = sub.add_parser(
        "bake-dense",
        help="Build a standalone baked strix_overlay_v1 checkpoint for Gemma-4 / Qwen3.5 / Muse / Cascade",
    )
    p_dn.add_argument("--src", type=Path, required=True)
    p_dn.add_argument("--dst", type=Path, required=True)
    p_dn.add_argument("--dense-overlay", type=Path, required=True)

    args = ap.parse_args()
    if args.cmd == "qwen4-mtp":
        bake_qwen4_mtp(args.checkpoint, args.overlay)
    elif args.cmd == "nemochonk-w5":
        bake_nemochonk_w5(args.src, args.dst, args.dense_overlay, args.mtp_overlay)
    elif args.cmd == "muse-w5":
        bake_muse_w5(args.src, args.dst, args.dense_overlay)
    elif args.cmd == "bake-dense":
        bake_dense_checkpoint(args.src, args.dst, args.dense_overlay)


if __name__ == "__main__":
    main()

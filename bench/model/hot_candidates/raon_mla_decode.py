# SPDX-License-Identifier: GPL-3.0-only
"""Raon-1-mini MLA decode attention on strix::mla_decode_bf16 (a new op, not
in strix-vllm:raon5's _C.so): `lib` is its side library from
bench/model/hot_hip_build.py; this checkout's strix_vllm/raon1_decode.py
routes `TritonMLAImpl.forward_mqa` to it (geometry-gated: Raon's 7 MLA
layers are the only Triton MLA layers of the raon-1-mini recipes; the
DFlash 2 draft's sliding-window layers keep the fork's kernel). Counted only
when the strix path runs, so a swap whose decode never reaches it is refused.

    python bench/model/hot_hip_build.py --op mla_decode_bf16
    --arm mla=bench/model/hot_candidates/raon_mla_decode.py:lib=/work/profiles/hot-ab/hip/<lib>.so
    --sweep 'bench/model/hot_candidates/raon_mla_decode.py:lib=<so>,min_chunk=64|128|256'

Parameters: min_chunk (keys per segment at least, a multiple of 16),
blocks_per_cu (workgroups aimed at per CU), max_splits; verify_block_rows
and verify_blocks_per_cu for verify rows (qlen >= 2): 32 and 3 for a library
built from round 7's source (RAON_MLA_VERIFY_TILES 2, the default), 48 and 2
for one built with -D RAON_MLA_VERIFY_TILES=3 or from round 6's source.

    # round 7 (verify in 32-row workgroups, exact rescale skip), against the
    # round-6 library the image was built from:
    python bench/model/hot_hip_build.py --op mla_decode_bf16
    --arm r6=bench/model/hot_candidates/raon_mla_decode.py:lib=<r6 so>,verify_block_rows=48,verify_blocks_per_cu=2
    --arm r7=bench/model/hot_candidates/raon_mla_decode.py:lib=<r7 so>
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _checkout import load_module
from _hip import load

PARAMS = {"lib": None, "min_chunk": 128, "blocks_per_cu": 2, "max_splits": 128,
          "verify_block_rows": 32, "verify_blocks_per_cu": 3}


def patch(lib=None, min_chunk=128, blocks_per_cu=2, max_splits=128, verify_block_rows=32,
          verify_blocks_per_cu=3):
    if not lib:
        raise ValueError("raon_mla_decode: pass lib=<side library of mla_decode_bf16>")
    from hot_swap_ext import counted
    from vllm.v1.attention.backends.mla import triton_mla

    meta, packet, _ = load(lib)
    if meta["op"] != "mla_decode_bf16":
        raise ValueError(f"raon_mla_decode: {lib} builds {meta['op']}, not mla_decode_bf16")
    mod = load_module("python/strix_vllm/raon1_decode.py", "strix_hot_raon1_decode")
    saved = (mod.MIN_CHUNK, mod.BLOCKS_PER_CU, mod.MAX_SPLITS, mod.VERIFY_BLOCK_ROWS,
             mod.VERIFY_BLOCKS_PER_CU, list(mod._OP))
    (mod.MIN_CHUNK, mod.BLOCKS_PER_CU, mod.MAX_SPLITS, mod.VERIFY_BLOCK_ROWS,
     mod.VERIFY_BLOCKS_PER_CU) = (
        int(min_chunk), int(blocks_per_cu), int(max_splits), int(verify_block_rows),
        int(verify_blocks_per_cu),
    )

    def side_op(*args):
        return packet(*args)

    mod.set_op(counted(side_op, name=f"{meta['namespace']}::mla_decode_bf16"))
    cls = triton_mla.TritonMLAImpl
    orig = cls.__dict__["forward_mqa"]
    cls.forward_mqa = mod.make_forward_mqa(orig, raon_only=False)

    def undo() -> None:
        cls.forward_mqa = orig
        (mod.MIN_CHUNK, mod.BLOCKS_PER_CU, mod.MAX_SPLITS, mod.VERIFY_BLOCK_ROWS,
         mod.VERIFY_BLOCKS_PER_CU) = saved[:5]
        mod._OP[:] = saved[5]

    return undo

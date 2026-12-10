# SPDX-License-Identifier: GPL-3.0-only
"""GPU half of test_npu_runtime_cpp.py (needs a gfx1151, no NPU): the live
strix_vllm.npu on the C++ fake backend with its arenas on the GPU and the real
HIP pack and epilogue (strix::npu_chain_pack_ptr / npu_chain_apply_epilogue_ptr
at the CUDA key), against the frozen copy on fakelib.FakeLib with its CPU
kernels. The same library calls in the same order, and bitwise equal C16,
a_scale, b_scale and destinations: the C++ runtime hands the HIP kernels the
right addresses, pitches, shifts, scales, column offsets and row counts.

Run: bench/container/run.sh python -m pytest tests/test_npu_runtime_cpp_gpu.py -q
"""

from __future__ import annotations

import pytest
import torch

import legacy_npu
import strix
from npu_fake_cpp import CppFake, installed
from strix_vllm import npu as live

pytestmark = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")

K = 2560
OPS = ("pack_a", "epilogue")  # logged by fakelib.chain_ops, not by the HIP kernels


def scenario(npu):
    """Two banks, a QSA layer read into two destinations (one accumulating),
    a GDN layer at row variants and a padded kick. Tensors are made on
    "cuda" (the CPU under legacy_npu.fake_device)."""
    g = torch.Generator().manual_seed(11)
    wq = (torch.randn(700, K, generator=g) * 0.03).to(torch.bfloat16)
    wg = (torch.randn(1300, K, generator=g) * 0.02).to(torch.bfloat16)
    rt = npu.NpuRuntime.open(64, [(2, npu.QSA_IN, wq.to("cuda")), (0, npu.GDN_IN, wg)], "p", banks=2)
    out = {f"b_scale_{k}": v.cpu() for k, v in rt.b_scale.items()}
    xs = (torch.randn(64, K, generator=g) * 3).to(torch.bfloat16).to("cuda")
    for bank, (m, rows) in enumerate(((40, None), (17, 48))):
        x = xs[:m]
        seq = rt.kick(2, npu.QSA_IN, x, bank, rows=rows)
        a = torch.zeros(m, 60, dtype=torch.bfloat16, device="cuda")
        b = torch.ones(m, 640, dtype=torch.bfloat16, device="cuda")
        rt.result_into(seq, [(a, 0, 60), (b, 60, 640)], bank)
        rt.result_into(seq, [(b, 60, 640)], bank, accumulate=True, wait=False)
        out[f"c16_{bank}"] = rt.c16(seq, bank).cpu()
        out[f"a_scale_{bank}"] = rt.a_scale[bank][:m].cpu()
        out[f"a_{bank}"], out[f"b_{bank}"] = a.cpu(), b.cpu()
        rt.retire(seq, bank)
    for i, m in enumerate((5, 33, 64, 1)):
        y = torch.zeros(m, 1300, dtype=torch.bfloat16, device="cuda")
        seq = rt.kick(0, npu.GDN_IN, xs[:m], i % 2)
        rt.result_into(seq, [(y[:, :1000], 0, 1000), (y[:, 1000:], 1000, 300)], i % 2)
        rt.retire(seq, i % 2)
        out[f"y{i}"] = y.cpu()
    torch.cuda.synchronize()
    out["shift"] = dict(rt.shift)
    out["counters"] = rt.counters()
    rt.close()
    return out


def test_hip_kernels_through_the_cpp_runtime():
    old_fake = legacy_npu.FakeLib()
    old_npu = legacy_npu.load("npu")
    with legacy_npu.fake_device(old_fake, old_npu):
        old = scenario(old_npu)
    new_fake = CppFake(device="cuda")
    with installed(new_fake):
        new = scenario(live)
    assert [e for e in old_fake.log if e[0] not in OPS] == new_fake.log
    assert old.keys() == new.keys()
    for k, v in old.items():
        if isinstance(v, torch.Tensor):
            assert v.dtype == new[k].dtype and v.shape == new[k].shape, k
            assert torch.equal(v, new[k]), (k, (v.float() - new[k].float()).abs().max())
        else:
            assert v == new[k], k


def test_pattern_fill_epilogue_matches_the_formula():
    """Pattern C16 (no matmul) through the HIP epilogue at every column
    offset: bf16(((C16 * 2^shift) * a_scale) * b_scale)."""
    fake = CppFake(device="cuda", fill="pattern")
    g = torch.Generator().manual_seed(4)
    w = (torch.randn(1300, K, generator=g) * 0.02).to(torch.bfloat16)
    x = (torch.randn(32, K, generator=g)).to(torch.bfloat16).to("cuda")
    with installed(fake):
        rt = live.NpuRuntime.open(32, [(3, live.GDN_IN, w)], "p")
        seq = rt.kick(3, live.GDN_IN, x, 0)
        y = torch.zeros(32, 1300, dtype=torch.bfloat16, device="cuda")
        rt.result_into(seq, [(y[:, :7], 0, 7), (y[:, 7:], 7, 1293)], 0)
        c16 = rt.c16(seq, 0)[:, :1300].float()
        s = float(1 << rt.shift[live.GDN_IN])
        want = ((c16 * s) * rt.a_scale[0][:32, None]) * rt.b_scale[(3, live.GDN_IN)][None, :1300]
        torch.cuda.synchronize()
        rt.retire(seq, 0)
        rt.close()
    assert torch.equal(y, want.to(torch.bfloat16))
    assert (c16 != 0).any()

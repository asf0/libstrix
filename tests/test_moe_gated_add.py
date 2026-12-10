# SPDX-License-Identifier: GPL-3.0-only
"""moe_gated_add_bf16: out = routed + sigmoid(gate_logit) * shared in bf16,
including in-place out == routed, bf16/fp32 gate_logit, and vec8/scalar paths."""

import pytest
import strix
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")


@pytest.mark.parametrize("rows", [0, 1, 17, 1024, 4096])
@pytest.mark.parametrize("hidden", [2048, 2560, 2052])
@pytest.mark.parametrize("gate_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("inplace", [False, True])
def test_moe_gated_add_matches_torch(rows, hidden, gate_dtype, inplace):
    torch.manual_seed(42 + rows + hidden)
    routed = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16)
    shared = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16)
    gate = torch.randn(rows, 1, device="cuda", dtype=gate_dtype)

    if gate_dtype == torch.bfloat16:
        ref = routed + F.sigmoid(gate) * shared
    else:
        sig = F.sigmoid(gate)
        ref = (routed.float() + (sig * shared.float()).to(torch.bfloat16).float()).to(
            torch.bfloat16
        )

    out = routed.clone() if inplace else torch.empty_like(routed)
    torch.ops.strix.moe_gated_add_bf16(out, out if inplace else routed, shared, gate)
    if gate_dtype == torch.bfloat16:
        assert torch.equal(out.view(torch.int16), ref.view(torch.int16))
    else:
        torch.testing.assert_close(out.float(), ref.float(), atol=1e-2, rtol=1e-2)

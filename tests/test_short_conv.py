# SPDX-License-Identifier: GPL-3.0-only
"""LFM2 ShortConv stage (strix::short_conv_bf16): bf16(B * x), causal conv
over the cached window, times C, conv-state update; against a torch reference
with vLLM's roundings and against vLLM's own path (B * x, causal_conv1d_fn /
causal_conv1d_update, C * y, vstack as ShortConv.forward_cuda runs them)."""

from types import SimpleNamespace

import pytest
import strix
import torch

pytestmark = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")

DIM = 2048  # LFM2.5-24B-A2B hidden size (conv_L_cache 3)


def rb(t: torch.Tensor) -> torch.Tensor:
    return t.bfloat16().float()


def tb(t: torch.Tensor) -> torch.Tensor:
    """fp32 -> bf16 toward zero: the rounding of v_dot2_bf16_bf16, which
    Triton emits for vLLM's bf16 tap products on gfx11."""
    return (t.contiguous().view(torch.int32) & -65536).view(torch.float32)


# --------------------------------------------------------------- cases


def make_states(
    lines: int, dim: int, npos: int, layout: str, seed: int
) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(seed)
    if (
        layout == "SD"
    ):  # vLLM's default: stored [lines, S, dim], used as [lines, dim, S]
        return (
            torch.randn(lines, npos, dim, device="cuda", generator=g)
            .bfloat16()
            .transpose(1, 2)
        )
    return torch.randn(lines, dim, npos, device="cuda", generator=g).bfloat16()


def make_inputs(
    ntok: int, dim: int, width: int, bias: bool, seed: int, pad_cols: int = 0
):
    g = torch.Generator(device="cuda").manual_seed(seed)
    wide = torch.randn(ntok, 3 * dim + pad_cols, device="cuda", generator=g).bfloat16()
    bcx = wide[
        :, : 3 * dim
    ]  # in_proj output (B | C | x); pad_cols tests the row stride
    w = (torch.randn(dim, width, device="cuda", generator=g) * 0.5).bfloat16()
    b = (
        (torch.randn(dim, device="cuda", generator=g) * 0.1).bfloat16()
        if bias
        else None
    )
    return bcx, w, b


def metadata(
    *,
    nd_tok: int = 0,
    idx_d=None,
    qsl_d=None,
    nacc=None,
    lens_p=(),
    idx_p=None,
    init_p=None,
):
    """A ShortConvAttentionMetadata stand-in with the fields the stage reads."""
    i32 = {"dtype": torch.int32, "device": "cuda"}
    md = SimpleNamespace(
        num_decode_tokens=nd_tok,
        num_prefill_tokens=int(sum(lens_p)),
        num_prefills=len(lens_p),
        state_indices_tensor_d=None if idx_d is None else torch.tensor(idx_d, **i32),
        query_start_loc_d=None if qsl_d is None else torch.tensor(qsl_d, **i32),
        num_accepted_tokens=None if nacc is None else torch.tensor(nacc, **i32),
        state_indices_tensor_p=None,
        query_start_loc_p=None,
        has_initial_states_p=None,
        checkpoint=None,
    )
    if md.state_indices_tensor_d is not None and md.state_indices_tensor_d.dim() == 1:
        md.state_indices_tensor_d = md.state_indices_tensor_d[:, None]
    if lens_p:
        cu = [0]
        for n in lens_p:
            cu.append(cu[-1] + n)
        md.query_start_loc_p = torch.tensor(cu, **i32)
        # vLLM passes column 0 of the block table: a strided 1-D view.
        table = torch.zeros(len(lens_p), 2, **i32)
        table[:, 0] = torch.tensor(idx_p, **i32)
        md.state_indices_tensor_p = table[:, 0]
        md.has_initial_states_p = torch.tensor(init_p, dtype=torch.bool, device="cuda")
    return md


def run_strix(bcx, w, b, states, md, tok_per_block=0):
    nd = md.num_decode_tokens
    spec = md.num_accepted_tokens is not None
    return strix.short_conv(
        bcx[: nd + md.num_prefill_tokens],
        w,
        b,
        states,
        nd,
        idx_d=md.state_indices_tensor_d if nd else None,
        qsl_d=md.query_start_loc_d if spec else None,
        num_accepted=md.num_accepted_tokens if spec else None,
        qsl_p=md.query_start_loc_p if md.num_prefills else None,
        idx_p=md.state_indices_tensor_p if md.num_prefills else None,
        has_init_p=md.has_initial_states_p if md.num_prefills else None,
        tok_per_block=tok_per_block,
    )


# ----------------------------------------------------------- reference


def reference(bcx, w, b, states, md):
    """y (fp32 holding bf16 values) and the new states; rows without a state
    line (index -1 / 0) are NaN in y (vLLM leaves them unspecified)."""
    dim, width = w.shape
    npos = states.size(2)
    nd = md.num_decode_tokens
    nat = nd + md.num_prefill_tokens
    f = bcx[:nat].float()
    B, C, x = f[:, :dim], f[:, dim : 2 * dim], f[:, 2 * dim :]
    bx = rb(B * x)
    wf = w.float()
    bias = b.float() if b is not None else torch.zeros(dim, device="cuda")
    y = torch.full((nat, dim), float("nan"), device="cuda")
    new = states.clone()

    def conv(window, xs):
        full = torch.cat([window, xs])
        n = xs.size(0)
        acc = bias.expand(n, dim).clone()
        for k in range(width):
            acc = acc + tb(wf[:, k] * full[k : k + n])
        return rb(acc), full

    if nd:
        idx = md.state_indices_tensor_d[:, 0].tolist()
        spec = md.num_accepted_tokens is not None
        units = len(idx) if spec else nd
        if spec:
            units = min(units, md.query_start_loc_d.numel() - 1)
            qsl = md.query_start_loc_d.tolist()
            nacc = md.num_accepted_tokens.tolist()
        for s in range(units):
            q0, q1 = (qsl[s], min(qsl[s + 1], nd)) if spec else (s, s + 1)
            if q1 <= q0 or idx[s] in (-1, 0):
                continue
            ci = idx[s]
            off = max(0, min(nacc[s] - 1, npos - (width - 1))) if spec else 0
            window = states[ci, :, off : off + width - 1].t().float()
            out, full = conv(window, bx[q0:q1])
            y[q0:q1] = rb(C[q0:q1] * out)
            keep = full[1:][:npos]  # last W - 2 + qlen entries
            new[ci, :, : keep.size(0)] = keep.t().bfloat16()
    if md.num_prefills:
        cu = md.query_start_loc_p.tolist()
        idx = md.state_indices_tensor_p.tolist()
        init = md.has_initial_states_p.tolist()
        for n in range(len(cu) - 1):
            s, e, ci = nd + cu[n], nd + cu[n + 1], idx[n]
            if e <= s or ci in (-1, 0):
                continue
            if init[n]:
                window = states[ci, :, : width - 1].t().float()
            else:
                window = torch.zeros(width - 1, dim, device="cuda")
            out, full = conv(window, bx[s:e])
            y[s:e] = rb(C[s:e] * out)
            new[ci, :, : width - 1] = full[-(width - 1) :].t().bfloat16()
    return y, new


def vllm_stage(bcx, w, b, states, md):
    """ShortConv.forward_cuda between in_proj and out_proj (vllm short_conv.py)."""
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
        causal_conv1d_fn,
        causal_conv1d_update,
    )

    nd, npt = md.num_decode_tokens, md.num_prefill_tokens
    nat = nd + npt
    B, C, x = bcx.chunk(3, dim=-1)
    B_d, B_p = torch.split(B[:nat], [nd, npt], dim=0)
    C_d, C_p = torch.split(C[:nat], [nd, npt], dim=0)
    x_d, x_p = torch.split(x[:nat], [nd, npt], dim=0)
    outs = []
    if md.num_prefills > 0:
        Bx_p = (B_p * x_p).transpose(0, 1)
        Bx = causal_conv1d_fn(
            Bx_p,
            w,
            b,
            activation=None,
            conv_states=states,
            has_initial_state=md.has_initial_states_p,
            cache_indices=md.state_indices_tensor_p,
            metadata=None,
            query_start_loc=md.query_start_loc_p,
        ).transpose(0, 1)[:npt]
        outs.append(C_p * Bx)
    if nd > 0:
        Bx_d = (B_d * x_d).contiguous()
        if md.num_accepted_tokens is not None:
            Bx = causal_conv1d_update(
                Bx_d,
                states,
                w,
                b,
                activation=None,
                conv_state_indices=md.state_indices_tensor_d,
                num_accepted_tokens=md.num_accepted_tokens,
                query_start_loc=md.query_start_loc_d,
                max_query_len=md.state_indices_tensor_d.size(-1),
            )
        else:
            Bx = causal_conv1d_update(
                Bx_d, states, w, b, activation=None,
                conv_state_indices=md.state_indices_tensor_d,
            )  # fmt: skip
        outs.insert(0, C_d * Bx)
    return torch.vstack(outs)


def check(y, new_states, ref_y, ref_states, exact=True):
    rows = ~torch.isnan(ref_y[:, 0])
    got, want = y.float()[rows], ref_y[rows]
    if exact:
        mism = (got != want).sum().item()
        assert mism == 0, (
            f"{mism} of {want.numel()} outputs differ, max |d| {(got - want).abs().max().item():.3g}"
        )
    else:
        torch.testing.assert_close(got, want, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(new_states, ref_states, atol=0, rtol=0)


# --------------------------------------------------------------- tests


@pytest.mark.parametrize(
    "lens",
    [[1], [2], [3], [37], [64, 1, 2, 300], [5, 0, 9], [1000, 17, 3, 4, 2048], [8192]],
)
@pytest.mark.parametrize("layout", ["SD", "DS"])
@pytest.mark.parametrize("init", ["none", "all", "mixed"])
def test_prefill_matches_reference(lens, layout, init):
    n = len(lens)
    bcx, w, b = make_inputs(sum(lens), DIM, 3, False, seed=len(lens))
    states = make_states(n + 4, DIM, 2, layout, seed=1)
    idx = (torch.randperm(n + 3)[:n] + 1).tolist()
    if n > 2:
        idx[1] = 0  # null block: no state read or write
    flags = {
        "none": [False] * n,
        "all": [True] * n,
        "mixed": [i % 2 == 1 for i in range(n)],
    }
    md = metadata(lens_p=lens, idx_p=idx, init_p=flags[init])
    ref_y, ref_states = reference(bcx, w, b, states, md)
    y = run_strix(bcx, w, b, states, md)
    check(y, states, ref_y, ref_states)


@pytest.mark.parametrize("width", [2, 3, 4])
@pytest.mark.parametrize("bias", [False, True])
def test_widths_and_bias(width, bias):
    lens = [1, 2, 3, 40, 129]
    bcx, w, b = make_inputs(sum(lens), 1024, width, bias, seed=width, pad_cols=64)
    states = make_states(
        8, 1024, width - 1 + 2, "SD", seed=2
    )  # 2 spare (speculative) positions
    md = metadata(
        lens_p=lens, idx_p=[1, 2, 3, 4, 5], init_p=[True, False, True, True, False]
    )
    ref_y, ref_states = reference(bcx, w, b, states, md)
    y = run_strix(bcx, w, b, states, md)
    check(y, states, ref_y, ref_states)


@pytest.mark.parametrize("tpb", [8, 16, 32])
def test_block_boundaries(tpb):
    # Sequence starts one or two tokens before / after every block boundary,
    # sequences shorter than the window, with and without initial state.
    lens = [7, 1, 2, 9, 15, 1, 17, 30, 2, 33, 1, 31, 64, 3]
    n = len(lens)
    bcx, w, b = make_inputs(sum(lens), DIM, 3, False, seed=tpb)
    states = make_states(n + 1, DIM, 2, "SD", seed=3)
    md = metadata(
        lens_p=lens, idx_p=list(range(1, n + 1)), init_p=[i % 3 != 0 for i in range(n)]
    )
    ref_y, ref_states = reference(bcx, w, b, states, md)
    y = run_strix(bcx, w, b, states, md, tok_per_block=tpb)
    check(y, states, ref_y, ref_states)


def test_chunked_prefill_then_decode_equals_one_pass():
    total, cut1, cut2 = 300, 181, 297  # two prefill chunks, then three decode steps
    bcx, w, b = make_inputs(total, DIM, 3, False, seed=7)
    one = make_states(2, DIM, 2, "SD", seed=4)
    y_one = run_strix(
        bcx, w, b, one, metadata(lens_p=[total], idx_p=[1], init_p=[False])
    )

    st = make_states(2, DIM, 2, "SD", seed=5)
    ys = [
        run_strix(
            bcx[:cut1], w, b, st, metadata(lens_p=[cut1], idx_p=[1], init_p=[False])
        )
    ]
    ys.append(
        run_strix(
            bcx[cut1:cut2],
            w,
            b,
            st,
            metadata(lens_p=[cut2 - cut1], idx_p=[1], init_p=[True]),
        )
    )
    for t in range(cut2, total):
        ys.append(run_strix(bcx[t : t + 1], w, b, st, metadata(nd_tok=1, idx_d=[1])))
    assert torch.equal(torch.cat(ys), y_one)
    assert torch.equal(st[1], one[1])


@pytest.mark.parametrize("layout", ["SD", "DS"])
@pytest.mark.parametrize("batch", [1, 4, 16])
def test_decode_matches_reference(layout, batch):
    bcx, w, b = make_inputs(batch, DIM, 3, False, seed=batch)
    states = make_states(batch + 3, DIM, 2, layout, seed=6)
    idx = (torch.randperm(batch + 2)[:batch] + 1).tolist()
    if batch > 2:
        idx[-1] = 0  # CUDA-graph padding row
    md = metadata(nd_tok=batch, idx_d=idx)
    ref_y, ref_states = reference(bcx, w, b, states, md)
    y = run_strix(bcx, w, b, states, md)
    check(y, states, ref_y, ref_states)


@pytest.mark.parametrize("num_spec", [1, 3, 5])
def test_spec_decode_matches_reference(num_spec):
    maxq = num_spec + 1
    qlens = [maxq, 1, maxq, 2, maxq, 0]
    qlens = [min(q, maxq) for q in qlens]
    n = len(qlens)
    qsl = [0]
    for q in qlens:
        qsl.append(qsl[-1] + q)
    nacc = [1 + (i % maxq) for i in range(n)]
    idx = [[i + 1] * maxq for i in range(n)]
    idx[2] = [0] * maxq  # padding row
    bcx, w, b = make_inputs(qsl[-1], DIM, 3, False, seed=num_spec)
    states = make_states(n + 1, DIM, 2 + num_spec, "SD", seed=7)
    md = metadata(nd_tok=qsl[-1], idx_d=idx, qsl_d=qsl, nacc=nacc)
    ref_y, ref_states = reference(bcx, w, b, states, md)
    y = run_strix(bcx, w, b, states, md)
    check(y, states, ref_y, ref_states)


def test_mixed_batch_matches_reference():
    nd, lens = 3, [50, 1, 7]
    bcx, w, b = make_inputs(nd + sum(lens), DIM, 3, False, seed=11)
    states = make_states(8, DIM, 2, "SD", seed=8)
    md = metadata(
        nd_tok=nd,
        idx_d=[5, 6, 7],
        lens_p=lens,
        idx_p=[1, 2, 3],
        init_p=[False, True, True],
    )
    ref_y, ref_states = reference(bcx, w, b, states, md)
    y = run_strix(bcx, w, b, states, md)
    check(y, states, ref_y, ref_states)


def _vllm_cases():
    yield "prefill", metadata(lens_p=[500, 3, 1, 1200, 2], idx_p=[1, 2, 3, 4, 5],
                              init_p=[False, True, True, False, True])  # fmt: skip
    yield "prefill_8k", metadata(lens_p=[8192], idx_p=[1], init_p=[True])
    yield "decode", metadata(nd_tok=16, idx_d=list(range(1, 17)))
    yield "spec", metadata(nd_tok=12, idx_d=[[i + 1] * 4 for i in range(4)],
                           qsl_d=[0, 4, 5, 8, 12], nacc=[1, 4, 2, 3])  # fmt: skip
    yield "mixed", metadata(nd_tok=2, idx_d=[6, 7], lens_p=[40, 300], idx_p=[1, 2],
                            init_p=[True, False])  # fmt: skip


@pytest.mark.parametrize("name,md", list(_vllm_cases()))
def test_matches_vllm(name, md):
    pytest.importorskip("vllm")
    nat = md.num_decode_tokens + md.num_prefill_tokens
    npos = 2 + (3 if name == "spec" else 0)
    bcx, w, b = make_inputs(nat, DIM, 3, False, seed=13)
    states = make_states(20, DIM, npos, "SD", seed=9)
    ref_states = states.clone()
    ref = vllm_stage(bcx, w, b, ref_states, md)
    y = run_strix(bcx, w, b, states, md)
    torch.testing.assert_close(states, ref_states, atol=0, rtol=0)
    torch.testing.assert_close(y.float(), ref.float(), atol=2e-2, rtol=2e-2)
    # Same roundings as the Triton kernels: expected bitwise.
    mism = (y != ref).sum().item()
    assert mism == 0, f"{name}: {mism} of {y.numel()} outputs differ from vLLM"


def test_plugin_conv_stage_matches_vllm():
    pytest.importorskip("vllm")
    from strix_vllm.models.lfm2.short_conv import conv_stage, metadata_supported

    md = metadata(nd_tok=2, idx_d=[6, 7], lens_p=[40, 300, 3], idx_p=[1, 2, 3],
                  init_p=[True, False, True])  # fmt: skip
    assert metadata_supported(md) is None
    bcx, w, b = make_inputs(2 + 343, DIM, 3, False, seed=17)
    states = make_states(8, DIM, 2, "SD", seed=10)
    ref_states = states.clone()
    ref = vllm_stage(bcx, w, b, ref_states, md)
    y = conv_stage(bcx, w, b, states, md)
    assert torch.equal(states, ref_states)
    torch.testing.assert_close(y.float(), ref.float(), atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("spec", [False, True])
def test_decode_cuda_graph(spec):
    batch, maxq = 8, 3
    qlen = maxq if spec else 1
    ntok = batch * qlen
    md = metadata(
        nd_tok=ntok,
        idx_d=[[i + 1] * maxq for i in range(batch)]
        if spec
        else list(range(1, batch + 1)),
        qsl_d=[i * qlen for i in range(batch + 1)] if spec else None,
        nacc=[1] * batch if spec else None,
    )
    npos = 2 + (maxq - 1 if spec else 0)
    bcx, w, b = make_inputs(ntok, DIM, 3, False, seed=19)
    states = make_states(batch + 1, DIM, npos, "SD", seed=11)
    y = torch.empty(ntok, DIM, dtype=torch.bfloat16, device="cuda")

    def launch():
        strix.short_conv(
            bcx, w, b, states, ntok,
            idx_d=md.state_indices_tensor_d,
            qsl_d=md.query_start_loc_d, num_accepted=md.num_accepted_tokens,
            out=y,
        )  # fmt: skip

    snapshot = states.clone()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        launch()  # warm-up outside the graph
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch()
    for step in range(3):
        # new inputs, restored or advanced state, other acceptance counts
        bcx.copy_(make_inputs(ntok, DIM, 3, False, seed=100 + step)[0])
        if step == 0:
            states.copy_(snapshot)
        if spec:
            md.num_accepted_tokens.copy_(
                torch.tensor(
                    [1 + (i + step) % maxq for i in range(batch)], device="cuda"
                )
            )
        ref_y, ref_states = reference(bcx, w, b, states, md)
        graph.replay()
        torch.cuda.synchronize()
        check(y, states, ref_y, ref_states)

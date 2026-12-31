# SPDX-License-Identifier: GPL-3.0-only
"""Cascade Mamba2 causal-convolution hooks for the native HIP kernels."""

import torch

from strix_vllm import disabled
from strix_vllm.gdn import _wrap_conv


def _log_once(msg: str) -> None:
    from vllm.logger import init_logger

    init_logger("vllm.strix_vllm.models.cascade.mamba").info_once(msg)


def _wrap_conv_update(orig):
    def causal_conv1d_update(
        x,
        conv_state,
        weight,
        bias=None,
        activation=None,
        conv_state_indices=None,
        num_accepted_tokens=None,
        query_start_loc=None,
        max_query_len=-1,
        null_block_id=0,
        validate_data=False,
        out=None,
        enable_pdl=False,
    ):
        compiling = torch.compiler.is_compiling()
        if isinstance(activation, bool):
            silu = activation
            act_ok = True
        elif activation is None:
            silu = False
            act_ok = True
        else:
            silu = activation in ("silu", "swish")
            act_ok = silu
        width = weight.shape[1] if weight.dim() == 2 else -1
        dim = weight.shape[0] if weight.dim() == 2 else -1
        x_ok = (
            x.is_cuda
            and x.dtype == torch.bfloat16
            and conv_state is not None
            and conv_state.dtype == x.dtype
            and x.dim() in (2, 3)
            and (x.dim() == 2 or query_start_loc is None)
            and x.size(1) == dim
            and x.stride(1) == 1
            and x.stride(0) % 8 == 0
            and (x.dim() == 2 or x.size(2) == 1 or x.stride(2) % 8 == 0)
        )
        out_ok = out is None or (
            out.is_cuda
            and out.dtype == x.dtype
            and out.shape == x.shape
            and out.stride(1) == 1
            and out.stride(0) % 8 == 0
            and (out.dim() == 2 or out.size(2) == 1 or out.stride(2) % 8 == 0)
        )
        csi_ok = conv_state_indices is None or (
            conv_state_indices.is_cuda
            and conv_state_indices.dtype in (torch.int32, torch.int64)
            and (
                conv_state_indices.dim() == 1
                or (conv_state_indices.dim() == 2 and conv_state_indices.size(1) >= 1)
            )
        )
        nat_ok = num_accepted_tokens is None or (
            num_accepted_tokens.is_cuda
            and num_accepted_tokens.dtype in (torch.int32, torch.int64)
            and num_accepted_tokens.dim() == 1
        )
        qsl_ok = query_start_loc is None or (
            query_start_loc.is_cuda
            and query_start_loc.dtype in (torch.int32, torch.int64)
            and query_start_loc.dim() == 1
            and query_start_loc.is_contiguous()
            and conv_state_indices is not None
        )
        supported = (
            act_ok
            and x_ok
            and out_ok
            and 2 <= width <= 4
            and dim % 8 == 0
            and weight.is_cuda
            and weight.dtype == torch.bfloat16
            and weight.is_contiguous()
            and (compiling or weight.data_ptr() % 16 == 0)
            and (
                bias is None
                or (
                    bias.is_cuda
                    and bias.dtype == torch.bfloat16
                    and bias.is_contiguous()
                    and bias.numel() == dim
                )
            )
            and conv_state is not None
            and conv_state.is_cuda
            and conv_state.dtype == torch.bfloat16
            and conv_state.dim() == 3
            and conv_state.size(1) == dim
            and conv_state.size(2) >= width - 1
            and csi_ok
            and nat_ok
            and qsl_ok
        )
        if not supported:
            _log_once(
                "libstrix: Cascade Mamba2 causal_conv1d_update -> Triton (layout): "
                f"x={x.dtype}/{tuple(x.shape)}/{x.stride()} state={conv_state.dtype}/"
                f"{tuple(conv_state.shape)}/{conv_state.stride()} weight={weight.dtype}/"
                f"{tuple(weight.shape)} contig={weight.is_contiguous()} "
                f"weight_ptr={weight.data_ptr() % 16} "
                f"bias={getattr(bias, 'dtype', None)}/"
                f"{getattr(bias, 'is_contiguous', lambda: None)()}/"
                f"{getattr(bias, 'numel', lambda: None)()} x_ptr={x.data_ptr() % 16} "
                f"csi={getattr(conv_state_indices, 'dtype', None)} "
                f"qsl={getattr(query_start_loc, 'dtype', None)}"
            )
            return orig(
                x,
                conv_state,
                weight,
                bias=bias,
                activation=activation,
                conv_state_indices=conv_state_indices,
                num_accepted_tokens=num_accepted_tokens,
                query_start_loc=query_start_loc,
                max_query_len=max_query_len,
                null_block_id=null_block_id,
                validate_data=validate_data,
                out=out,
                enable_pdl=enable_pdl,
            )
        csi = conv_state_indices
        if csi is not None and csi.dtype != torch.int32:
            csi = csi.to(torch.int32)
        nat = num_accepted_tokens
        if nat is not None and nat.dtype != torch.int32:
            nat = nat.to(torch.int32)
        qsl = query_start_loc
        if qsl is not None:
            if qsl.dtype != torch.int32:
                qsl = qsl.to(torch.int32)
            if not qsl.is_contiguous():
                qsl = qsl.contiguous()
        dst = x if out is None else out
        has_null = null_block_id is not None
        nbid = 0 if null_block_id is None else int(null_block_id)
        _log_once("libstrix: Cascade Mamba2 causal_conv1d_update -> HIP")
        torch.ops.strix.causal_conv1d_update_bf16(
            dst, x, weight, bias, conv_state, csi, nat, qsl, nbid, has_null, silu
        )
        return dst

    causal_conv1d_update.strix_wrapped = True
    return causal_conv1d_update


def _wrap_chunk_cumsum(orig):
    def chunk_cumsum(
        dt,
        A,
        chunk_size,
        cu_chunk_seqlens,
        dt_bias=None,
        dt_softplus=False,
        dt_limit=(0.0, float("inf")),
    ):
        nchunks = cu_chunk_seqlens.numel() - 1 if cu_chunk_seqlens.dim() == 1 else -1
        supported = (
            dt.is_cuda
            and A.is_cuda
            and cu_chunk_seqlens.is_cuda
            and dt.dtype in (torch.bfloat16, torch.float32)
            and dt.dim() == 2
            and dt.stride(1) == 1
            and A.dtype in (torch.bfloat16, torch.float32)
            and A.dim() == 1
            and A.is_contiguous()
            and A.shape[0] == dt.shape[1]
            and cu_chunk_seqlens.dtype == torch.int32
            and cu_chunk_seqlens.dim() == 1
            and cu_chunk_seqlens.is_contiguous()
            and nchunks >= 0
            and (dt.shape[1] + 31) // 32 <= 65535
            and chunk_size > 0
            and (
                dt_bias is None
                or (
                    dt_bias.is_cuda
                    and dt_bias.dtype in (torch.bfloat16, torch.float32)
                    and dt_bias.is_contiguous()
                    and dt_bias.numel() == dt.shape[1]
                )
            )
            and len(dt_limit) == 2
        )
        if not supported:
            _log_once(
                "libstrix: Cascade Mamba2 chunk_cumsum -> Triton (layout): "
                f"dt={dt.dtype}/{tuple(dt.shape)}/{dt.stride()} A={A.dtype}/"
                f"{tuple(A.shape)} cu={cu_chunk_seqlens.dtype} "
                f"bias={getattr(dt_bias, 'dtype', None)} limit={dt_limit}"
            )
            return orig(
                dt,
                A,
                chunk_size,
                cu_chunk_seqlens,
                dt_bias=dt_bias,
                dt_softplus=dt_softplus,
                dt_limit=dt_limit,
            )
        dt_min, dt_max = dt_limit
        _log_once("libstrix: Cascade Mamba2 chunk_cumsum -> HIP")
        return torch.ops.strix.mamba_chunk_cumsum(
            dt, A, dt_bias, cu_chunk_seqlens, chunk_size, bool(dt_softplus), dt_min, dt_max
        )

    chunk_cumsum.strix_wrapped = True
    return chunk_cumsum


def _wrap_state_passing(orig):
    def state_passing(
        states,
        dA_cumsum,
        last_chunk_indices,
        initial_states=None,
        out_dtype=None,
        final_states=None,
        final_state_indices=None,
    ):
        batch = last_chunk_indices.numel() if last_chunk_indices.dim() == 1 else -1
        fsi = None if final_states is None else final_state_indices
        supported = (
            states.is_cuda
            and dA_cumsum.is_cuda
            and last_chunk_indices.is_cuda
            and states.dtype == torch.float32
            and dA_cumsum.dtype == torch.float32
            and states.dim() == 3
            and dA_cumsum.dim() == 3
            and last_chunk_indices.dtype in (torch.int32, torch.int64)
            and last_chunk_indices.dim() == 1
            and states.shape[0] == dA_cumsum.shape[1]
            and states.shape[1] == dA_cumsum.shape[0]
            and dA_cumsum.shape[2] > 0
            and 0 <= batch <= 65535
            and states.shape[1] <= 65535
            and (out_dtype is None or out_dtype == torch.float32)
            and (
                initial_states is None
                or (
                    initial_states.is_cuda
                    and initial_states.dtype == torch.float32
                    and initial_states.dim() == 3
                    and initial_states.shape == (batch, states.shape[1], states.shape[2])
                )
            )
            and (final_states is None) == (fsi is None)
            and (
                final_states is None
                or (
                    final_states.is_cuda
                    and fsi.is_cuda
                    and final_states.dtype == torch.float32
                    and final_states.dim() == 3
                    and final_states.shape[1:] == states.shape[1:]
                    and fsi.dtype in (torch.int32, torch.int64)
                    and fsi.dim() == 1
                    and fsi.numel() == batch
                )
            )
        )
        if not supported:
            _log_once(
                "libstrix: Cascade Mamba2 state_passing -> Triton (layout): "
                f"states={states.dtype}/{tuple(states.shape)}/{states.stride()} "
                f"dA={dA_cumsum.dtype}/{tuple(dA_cumsum.shape)} last={last_chunk_indices.dtype} "
                f"initial={getattr(initial_states, 'dtype', None)}/{getattr(initial_states, 'shape', None)} "
                f"final={getattr(final_states, 'dtype', None)}/{getattr(final_states, 'shape', None)}/"
                f"{getattr(final_states, 'stride', lambda: None)()} "
                f"final_idx={getattr(final_state_indices, 'dtype', None)}/"
                f"{getattr(final_state_indices, 'numel', lambda: None)()} out_dtype={out_dtype}"
            )
            return orig(
                states,
                dA_cumsum,
                last_chunk_indices,
                initial_states=initial_states,
                out_dtype=out_dtype,
                final_states=final_states,
                final_state_indices=final_state_indices,
            )
        lci = last_chunk_indices
        if lci.dtype != torch.int32 or not lci.is_contiguous():
            lci = lci.to(torch.int32).contiguous()
        if fsi is not None and fsi.dtype != torch.int32:
            fsi = fsi.to(torch.int32)
        _log_once("libstrix: Cascade Mamba2 state_passing -> HIP")
        return torch.ops.strix.mamba_state_passing(
            states, dA_cumsum, lci, initial_states, final_states, fsi
        )

    state_passing.strix_wrapped = True
    return state_passing


def _wrap_bmm_chunk_fwd(orig):
    def bmm_chunk_fwd(a, b, chunk_size, cu_chunk_seqlens, causal=False, output_dtype=None):
        nchunks = cu_chunk_seqlens.numel() - 1 if cu_chunk_seqlens.dim() == 1 else -1
        supported = (
            not causal
            and a.is_cuda
            and b.is_cuda
            and cu_chunk_seqlens.is_cuda
            and a.dtype == torch.bfloat16
            and b.dtype == torch.bfloat16
            and a.dim() == 3
            and b.dim() == 3
            and a.shape == b.shape
            and a.shape[0] > 0
            and 0 < a.shape[1] <= 65535
            and a.shape[2] > 0
            and a.stride(2) == 1
            and b.stride(2) == 1
            and cu_chunk_seqlens.dtype == torch.int32
            and cu_chunk_seqlens.dim() == 1
            and cu_chunk_seqlens.is_contiguous()
            and cu_chunk_seqlens.numel() >= 2
            and nchunks <= 65535
            and chunk_size > 0
            and output_dtype == torch.float32
        )
        if not supported:
            _log_once(
                "libstrix: Cascade Mamba2 bmm_chunk_fwd -> Triton (layout): "
                f"a={a.dtype}/{tuple(a.shape)}/{a.stride()} contig={a.is_contiguous()} "
                f"b={b.dtype}/{tuple(b.shape)}/{b.stride()} contig={b.is_contiguous()} "
                f"causal={causal} output_dtype={output_dtype}"
            )
            return orig(a, b, chunk_size, cu_chunk_seqlens, causal=causal,
                        output_dtype=output_dtype)
        _log_once("libstrix: Cascade Mamba2 bmm_chunk_fwd -> HIP")
        return torch.ops.strix.mamba_bmm(a, b, cu_chunk_seqlens, chunk_size)

    bmm_chunk_fwd.strix_wrapped = True
    return bmm_chunk_fwd


def _wrap_chunk_state_fwd(orig):
    def chunk_state_fwd(
        B,
        x,
        dt,
        dA_cumsum,
        cu_chunk_seqlens,
        states=None,
        states_in_fp32=True,
    ):
        nchunks = cu_chunk_seqlens.numel() - 1 if cu_chunk_seqlens.dim() == 1 else -1
        expected_states = None
        if B.dim() == 3 and x.dim() == 3 and dt.dim() == 3 and nchunks >= 0:
            expected_states = (nchunks, x.shape[1], x.shape[2], B.shape[2])
        supported = (
            B.is_cuda
            and x.is_cuda
            and dt.is_cuda
            and dA_cumsum.is_cuda
            and cu_chunk_seqlens.is_cuda
            and B.dtype == torch.bfloat16
            and x.dtype == torch.bfloat16
            and B.dim() == 3
            and x.dim() == 3
            and B.shape[0] == x.shape[0]
            and B.shape[1] > 0
            and x.shape[1] % B.shape[1] == 0
            and x.stride(2) == 1
            and B.stride(2) == 1
            and dt.dtype == torch.float32
            and dA_cumsum.dtype == torch.float32
            and dt.dim() == 3
            and dA_cumsum.dim() == 3
            and dt.shape == dA_cumsum.shape
            and dt.shape[0] == x.shape[1]
            and dt.shape[1] == nchunks
            and dt.shape[2] > 0
            and cu_chunk_seqlens.dtype == torch.int32
            and cu_chunk_seqlens.dim() == 1
            and cu_chunk_seqlens.is_contiguous()
            and cu_chunk_seqlens.numel() >= 2
            and nchunks <= 65535
            and x.shape[1] <= 65535
            and (
                (states is None and states_in_fp32)
                or (
                    states is not None
                    and states.is_cuda
                    and states.dtype == torch.float32
                    and states.dim() == 4
                    and states.shape == expected_states
                )
            )
        )
        if not supported:
            _log_once(
                "libstrix: Cascade Mamba2 chunk_state -> Triton (layout): "
                f"x={x.dtype}/{tuple(x.shape)}/{x.stride()} B={B.dtype}/"
                f"{tuple(B.shape)}/{B.stride()} dt={dt.dtype}/{tuple(dt.shape)} "
                f"states={getattr(states, 'dtype', None)}/"
                f"{getattr(states, 'shape', None)} fp32={states_in_fp32}"
            )
            return orig(
                B,
                x,
                dt,
                dA_cumsum,
                cu_chunk_seqlens,
                states=states,
                states_in_fp32=states_in_fp32,
            )
        if states is None:
            states = torch.empty(
                expected_states, device=x.device, dtype=torch.float32
            )
        _log_once("libstrix: Cascade Mamba2 chunk_state -> HIP")
        torch.ops.strix.mamba_chunk_state(
            x, B, dt, dA_cumsum, cu_chunk_seqlens, states
        )
        return states

    chunk_state_fwd.strix_wrapped = True
    return chunk_state_fwd


def _wrap_chunk_scan_fwd(orig):
    def chunk_scan_fwd(
        cb,
        x,
        dt,
        dA_cumsum,
        C,
        states,
        cu_chunk_seqlens,
        out,
        seq_idx,
        D=None,
        z=None,
        initial_states=None,
    ):
        nchunks = cu_chunk_seqlens.numel() - 1 if cu_chunk_seqlens.dim() == 1 else -1
        supported = (
            z is None
            and cb.is_cuda
            and x.is_cuda
            and dt.is_cuda
            and dA_cumsum.is_cuda
            and C.is_cuda
            and states.is_cuda
            and out.is_cuda
            and seq_idx.is_cuda
            and cu_chunk_seqlens.is_cuda
            and cb.dtype == torch.float32
            and x.dtype == torch.bfloat16
            and dt.dtype == torch.float32
            and dA_cumsum.dtype == torch.float32
            and C.dtype == torch.bfloat16
            and states.dtype == torch.float32
            and out.dtype == torch.bfloat16
            and seq_idx.dtype == torch.int32
            and cu_chunk_seqlens.dtype == torch.int32
            and cb.dim() == 4
            and x.dim() == 3
            and dt.dim() == 3
            and dA_cumsum.dim() == 3
            and C.dim() == 3
            and states.dim() == 4
            and out.dim() == 3
            and seq_idx.dim() == 1
            and cu_chunk_seqlens.dim() == 1
            and cb.shape[0] == nchunks
            and cb.shape[1] == C.shape[1]
            and cb.shape[2] == dt.shape[2]
            and cb.shape[3] == dt.shape[2]
            and x.shape[0] == C.shape[0]
            and out.shape == x.shape
            and out is not x
            and (
                torch.compiler.is_compiling()
                or out.untyped_storage().data_ptr() != x.untyped_storage().data_ptr()
            )
            and C.shape[1] > 0
            and x.shape[1] % C.shape[1] == 0
            and dt.shape == dA_cumsum.shape
            and dt.shape[0] == x.shape[1]
            and dt.shape[1] == nchunks
            and 0 < dt.shape[2] <= 128
            and 0 < C.shape[2] <= 128
            and states.shape == (nchunks, x.shape[1], x.shape[2], C.shape[2])
            and seq_idx.is_contiguous()
            and seq_idx.numel() == nchunks
            and cu_chunk_seqlens.is_contiguous()
            and cu_chunk_seqlens.numel() >= 2
            and cb.stride(3) == 1
            and x.stride(2) == 1
            and C.stride(2) == 1
            and states.stride(3) == 1
            and nchunks <= 65535
            and x.shape[1] <= 65535
            and (
                D is None
                or (
                    D.is_cuda
                    and D.dtype in (torch.bfloat16, torch.float32)
                    and D.dim() in (1, 2)
                    and (
                        (D.dim() == 1 and D.shape[0] == x.shape[1])
                        or (
                            D.dim() == 2
                            and D.shape[0] == x.shape[1]
                            and D.shape[1] == x.shape[2]
                        )
                    )
                )
            )
            and (
                initial_states is None
                or (
                    initial_states.is_cuda
                    and initial_states.dtype == torch.float32
                    and initial_states.dim() == 4
                    and initial_states.shape[1:]
                    == (x.shape[1], x.shape[2], C.shape[2])
                    and initial_states.stride(3) == 1
                )
            )
        )
        if not supported:
            _log_once(
                "libstrix: Cascade Mamba2 chunk_scan -> Triton (layout): "
                f"cb={cb.dtype}/{tuple(cb.shape)}/{cb.stride()} x={x.dtype}/"
                f"{tuple(x.shape)}/{x.stride()} C={C.dtype}/{tuple(C.shape)}/"
                f"{C.stride()} states={states.dtype}/{tuple(states.shape)} "
                f"D={getattr(D, 'dtype', None)} z={z is not None} "
                f"init={getattr(initial_states, 'dtype', None)}"
            )
            return orig(
                cb,
                x,
                dt,
                dA_cumsum,
                C,
                states,
                cu_chunk_seqlens,
                out,
                seq_idx,
                D=D,
                z=z,
                initial_states=initial_states,
            )
        _log_once("libstrix: Cascade Mamba2 chunk_scan -> HIP")
        torch.ops.strix.mamba_chunk_scan(
            cb,
            x,
            dt,
            dA_cumsum,
            C,
            states,
            seq_idx,
            cu_chunk_seqlens,
            out,
            D,
            initial_states,
        )
        return None

    chunk_scan_fwd.strix_wrapped = True
    return chunk_scan_fwd


def _wrap_selective_state_update(orig):
    def selective_state_update(
        state,
        x,
        dt,
        A,
        B,
        C,
        D,
        dt_bias,
        z=None,
        dt_softplus=False,
        state_batch_indices=None,
        dst_state_batch_indices=None,
        null_block_id=0,
        out=None,
        num_accepted_tokens=None,
        cu_seqlens=None,
        is_blackwell=False,
        enable_stochastic_rounding=False,
        cache_philox_rounds=0,
    ):
        supported = (
            z is None
            and num_accepted_tokens is None
            and cu_seqlens is None
            and not is_blackwell
            and not enable_stochastic_rounding
            and cache_philox_rounds == 0
            and out is not None
            and state_batch_indices is not None
            and dst_state_batch_indices is not None
            and null_block_id is not None
            and state.is_cuda
            and x.is_cuda
            and dt.is_cuda
            and A.is_cuda
            and B.is_cuda
            and C.is_cuda
            and D.is_cuda
            and out.is_cuda
            and state_batch_indices.is_cuda
            and dst_state_batch_indices.is_cuda
            and (dt_bias is None or dt_bias.is_cuda)
            and state.dtype == torch.float32
            and state.dim() == 4
            and x.dim() == 3
            and dt.shape == x.shape
            and out.shape == x.shape
            and x.dtype in (torch.bfloat16, torch.float32)
            and all(t.dtype == x.dtype for t in (dt, out, B, C))
            and A.dtype in (torch.bfloat16, torch.float32)
            and D.dtype in (torch.bfloat16, torch.float32)
            and (dt_bias is None or dt_bias.dtype == D.dtype)
            and A.dim() == 3
            and B.dim() == 3
            and C.dim() == 3
            and D.dim() == 2
            and state.shape[1] == x.shape[1]
            and state.shape[2] == x.shape[2]
            and state.shape[3] == A.shape[2]
            and 0 < state.shape[3] <= 128
            and B.shape[1] > 0
            and x.shape[1] % B.shape[1] == 0
            and x.shape[0] <= 65535
            and x.shape[1] <= 65535
            and A.shape[0] == x.shape[1]
            and A.shape[1] == x.shape[2]
            and B.shape[0] == x.shape[0]
            and C.shape == B.shape
            and B.shape[2] == state.shape[3]
            and D.shape == (x.shape[1], x.shape[2])
            and (dt_bias is None or dt_bias.shape == (x.shape[1], x.shape[2]))
            and state_batch_indices.dtype in (torch.int32, torch.int64)
            and dst_state_batch_indices.dtype in (torch.int32, torch.int64)
            and (
                state_batch_indices.dim() == 1
                or (state_batch_indices.dim() == 2 and state_batch_indices.size(1) == 1)
            )
            and (
                dst_state_batch_indices.dim() == 1
                or (
                    dst_state_batch_indices.dim() == 2
                    and dst_state_batch_indices.size(1) == 1
                )
            )
            and state_batch_indices.size(0) >= x.shape[0]
            and dst_state_batch_indices.size(0) >= x.shape[0]
            and A.stride(2) == 0
            and A.stride(1) == 0
            and dt.stride(2) == 0
            and D.stride(1) == 0
            and (dt_bias is None or dt_bias.stride(1) == 0)
        )
        if not supported:
            _log_once(
                "libstrix: Cascade Mamba2 selective_state_update -> Triton (layout): "
                f"state={state.dtype}/{tuple(state.shape)} x={x.dtype}/{tuple(x.shape)} "
                f"A={A.dtype}/{tuple(A.shape)} D={D.dtype}/{tuple(D.shape)} "
                f"indices={getattr(state_batch_indices, 'shape', None)}/"
                f"{getattr(dst_state_batch_indices, 'shape', None)}"
            )
            return orig(
                state,
                x,
                dt,
                A,
                B,
                C,
                D,
                dt_bias,
                z=z,
                dt_softplus=dt_softplus,
                state_batch_indices=state_batch_indices,
                dst_state_batch_indices=dst_state_batch_indices,
                null_block_id=null_block_id,
                out=out,
                num_accepted_tokens=num_accepted_tokens,
                cu_seqlens=cu_seqlens,
                is_blackwell=is_blackwell,
                enable_stochastic_rounding=enable_stochastic_rounding,
                cache_philox_rounds=cache_philox_rounds,
            )
        csi = state_batch_indices
        if csi.dtype != torch.int32:
            csi = csi.to(torch.int32)
        dst = dst_state_batch_indices
        if dst.dtype != torch.int32:
            dst = dst.to(torch.int32)
        _log_once("libstrix: Cascade Mamba2 selective_state_update -> HIP")
        torch.ops.strix.mamba_selective_scan_update(
            out, state, x, dt, A, B, C, D, dt_bias, csi, dst, null_block_id,
            bool(dt_softplus)
        )
        return out

    selective_state_update.strix_wrapped = True
    return selective_state_update


def register() -> None:
    patch_conv = not disabled("mamba_conv")
    patch_ssd = not disabled("mamba_ssd")
    if not patch_conv and not patch_ssd:
        return
    if patch_conv:
        try:
            import vllm.model_executor.layers.mamba.mamba_mixer2 as mixer
            import vllm.model_executor.layers.mamba.ops.causal_conv1d as conv
        except ImportError:
            pass
        else:
            for module in (conv, mixer):
                if not getattr(module.causal_conv1d_fn, "strix_wrapped", False):
                    module.causal_conv1d_fn = _wrap_conv(module.causal_conv1d_fn)
                if not getattr(module.causal_conv1d_update, "strix_wrapped", False):
                    module.causal_conv1d_update = _wrap_conv_update(
                        module.causal_conv1d_update
                    )
    if patch_ssd:
        try:
            import vllm.model_executor.layers.mamba.ops.ssd_combined as combined
            import vllm.model_executor.layers.mamba.ops.ssd_chunk_state as chunk_state
            import vllm.model_executor.layers.mamba.ops.ssd_chunk_scan as chunk_scan
            import vllm.model_executor.layers.mamba.ops.ssd_state_passing as state_passing
            import vllm.model_executor.layers.mamba.ops.ssd_bmm as bmm_module
            import vllm.model_executor.layers.mamba.ops.mamba_ssm as ssm
            import vllm.model_executor.layers.mamba.mamba_mixer2 as mixer
        except ImportError:
            return
        for module in (combined, chunk_state, state_passing):
            if hasattr(module, "_chunk_cumsum_fwd") and not getattr(
                module._chunk_cumsum_fwd, "strix_wrapped", False
            ):
                module._chunk_cumsum_fwd = _wrap_chunk_cumsum(module._chunk_cumsum_fwd)
            if hasattr(module, "_state_passing_fwd") and not getattr(
                module._state_passing_fwd, "strix_wrapped", False
            ):
                module._state_passing_fwd = _wrap_state_passing(module._state_passing_fwd)
        for module in (combined, chunk_state):
            if hasattr(module, "_chunk_state_fwd") and not getattr(
                module._chunk_state_fwd, "strix_wrapped", False
            ):
                module._chunk_state_fwd = _wrap_chunk_state_fwd(
                    module._chunk_state_fwd
                )
        for module in (combined, chunk_scan):
            if hasattr(module, "_chunk_scan_fwd") and not getattr(
                module._chunk_scan_fwd, "strix_wrapped", False
            ):
                module._chunk_scan_fwd = _wrap_chunk_scan_fwd(
                    module._chunk_scan_fwd
                )
        for module in (combined, bmm_module):
            if hasattr(module, "_bmm_chunk_fwd") and not getattr(
                module._bmm_chunk_fwd, "strix_wrapped", False
            ):
                module._bmm_chunk_fwd = _wrap_bmm_chunk_fwd(module._bmm_chunk_fwd)
        for module in (ssm, mixer):
            if hasattr(module, "selective_state_update") and not getattr(
                module.selective_state_update, "strix_wrapped", False
            ):
                module.selective_state_update = _wrap_selective_state_update(
                    module.selective_state_update
                )

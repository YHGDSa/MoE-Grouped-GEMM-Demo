"""Inference-only grouped projections. Offsets must be a valid device prefix sum."""
import torch
import triton as tr
import triton.language as tl


@tr.jit
def _linear(X, W, O, Y, N: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
            E: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Compact variable-length tile space: locate expert entirely on device.
    tile = tl.program_id(0)
    col = tl.program_id(1) * BN + tl.arange(0, BN)
    base = 0
    for e in range(E):
        start = tl.load(O + e).to(tl.int32)
        end = tl.load(O + e + 1).to(tl.int32)
        tiles = tl.cdiv(end - start, BM)
        if (tile >= base) & (tile < base + tiles):
            row = start + (tile - base) * BM + tl.arange(0, BM)
            kk = tl.arange(0, BK)
            acc = tl.full((BM, BN), 0, tl.float32)
            for k in range(tl.cdiv(H, BK)):
                ix = k * BK + kk
                a = tl.load(X + row[:, None] * H + ix[None, :],
                            (row[:, None] < end) & (ix[None, :] < H), 0)
                b = tl.load(W + e * D * H + col[None, :] * H + ix[:, None],
                            (col[None, :] < D) & (ix[:, None] < H), 0)
                acc += tl.dot(a, b, input_precision="ieee")
            tl.store(Y + row[:, None] * D + col[None, :], acc,
                     (row[:, None] < end) & (col[None, :] < D))
        base += tiles


def segment_matmul(x, offsets, weight):
    """[N,H] @ [E,D,H].T; FP32 accumulation, output in input dtype.

    Trusted offsets: monotone, offsets[0]=0, offsets[-1]=N. No host reads.
    """
    if x.ndim != 2 or weight.ndim != 3 or offsets.ndim != 1:
        raise ValueError("expected x[N,H], weight[E,D,H], offsets[E+1]")
    if not x.is_cuda or weight.device != x.device or offsets.device != x.device:
        raise ValueError("all tensors must be on the same CUDA device")
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32) or weight.dtype != x.dtype:
        raise ValueError("matching FP16/BF16/FP32 inputs required")
    if offsets.dtype not in (torch.int32, torch.int64):
        raise ValueError("integer offsets required")
    if not all(t.is_contiguous() for t in (x, offsets, weight)):
        raise ValueError("contiguous tensors required")
    e, d, h = weight.shape
    if x.shape[1] != h or offsets.numel() != e + 1:
        raise ValueError("incompatible dimensions")
    if torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad):
        raise RuntimeError("Triton path is inference-only; use torch.no_grad()")
    n = x.shape[0]
    if max(n, e * d * h, n * d, n * h) >= 2**31:
        raise ValueError("this initial kernel requires 32-bit indexable tensors")
    y = torch.empty((n, d), device=x.device, dtype=x.dtype)
    if n:
        # sum ceil(count/BM) <= floor(N/BM)+E, includes empty experts.
        _linear[(n // 32 + e, tr.cdiv(d, 64))](
            x, weight, offsets, y, n, h, d, e, 32, 64, 32)
    return y


def grouped_expert_ffn(x, offsets, gate, up, down):
    import torch.nn.functional as F
    return segment_matmul(F.silu(segment_matmul(x, offsets, gate)) *
                          segment_matmul(x, offsets, up), offsets, down)


def triton_moe(hidden_states, router_weight, gate_proj, up_proj, down_proj,
               config, router_logits=None):
    from moe.reference import _finalize_routing, MoEOutput
    from moe.permute import permute_tokens, unpermute_tokens
    r = _finalize_routing(hidden_states, router_weight, router_logits, config)
    x = permute_tokens(hidden_states, r.flat_token, r.sort_idx)
    y = grouped_expert_ffn(x, r.offsets, gate_proj, up_proj, down_proj)
    y = y * r.flat_weights.index_select(0, r.sort_idx).unsqueeze(-1)
    return MoEOutput(unpermute_tokens(y, r.flat_token, r.sort_idx,
                                     hidden_states.shape[0]), r, x)

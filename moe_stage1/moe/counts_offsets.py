"""F prototype: one-CTA integer histogram and prefix sum, no host data reads."""
import torch
import triton
import triton.language as tl


@triton.jit
def _build(IDS,C,O,N:tl.constexpr,E:tl.constexpr,S:tl.constexpr,
           B:tl.constexpr,EB:tl.constexpr):
    p=tl.arange(0,B)
    ids=tl.load(IDS+p*S,p<N,0).to(tl.int32)
    counts=tl.histogram(ids,EB,mask=p<N)
    q=tl.arange(0,EB)
    prefix=tl.cumsum(counts,0)
    tl.store(C+q,counts.to(tl.int64),q<E)
    tl.store(O+q,(prefix-counts).to(tl.int64),q<E)
    tl.store(O+E,N)


def build_counts_offsets(ids,experts):
    """Trusted internal Top-K IDs; bounded experiment N<=4096, 1<=E<=128.

    Returns int64 counts[E], offsets[E+1]. External ID range validation remains
    in the unchanged public routing API; this private-path primitive trusts it.
    """
    if ids.ndim!=1 or not ids.is_cuda or ids.dtype not in (torch.int32,torch.int64):
        raise ValueError('expected one-dimensional CUDA integer IDs')
    n=ids.numel()
    if not 1<=experts<=128 or n>4096:
        raise ValueError('prototype supports E=1..128 and N<=4096')
    c=torch.empty(experts,device=ids.device,dtype=torch.long)
    o=torch.empty(experts+1,device=ids.device,dtype=torch.long)
    _build[(1,)](ids,c,o,n,experts,ids.stride(0),max(32,triton.next_power_of_2(n)),
                 triton.next_power_of_2(experts))
    return c,o


def moe_counts_offsets(hidden,router,g,u,d,cfg,logits=None):
    from moe.inverse_ablation import moe_no_inverse
    return moe_no_inverse(hidden,router,g,u,d,cfg,logits,
                          counts_offsets_impl=build_counts_offsets)

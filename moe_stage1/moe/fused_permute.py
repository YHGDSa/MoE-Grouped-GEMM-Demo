"""E prototype: combine flat_token[sort_idx] and hidden gather in one launch."""
import torch
import triton
import triton.language as tl


@triton.jit
def _gather(X,T,S,Y,N:tl.constexpr,H:tl.constexpr,XS0:tl.constexpr,
            XS1:tl.constexpr,TS:tl.constexpr,SS:tl.constexpr,
            BM:tl.constexpr,BN:tl.constexpr):
    row=tl.program_id(0)*BM+tl.arange(0,BM)
    col=tl.program_id(1)*BN+tl.arange(0,BN)
    slot=tl.load(S+row*SS,row<N,0)
    token=tl.load(T+slot*TS,row<N,0)
    value=tl.load(X+token[:,None]*XS0+col[None,:]*XS1,
                  (row[:,None]<N)&(col[None,:]<H),0)
    tl.store(Y+row[:,None]*H+col[None,:],value,
             (row[:,None]<N)&(col[None,:]<H))


def fused_permute(hidden,flat_token,sort_idx):
    """Inference gather, trusted in-range routing indices; no host index reads.

    Same-length flat_token/sort_idx must come from validated routing. Like the
    grouped FFN, this prototype has no autograd implementation.
    """
    if hidden.ndim!=2 or flat_token.ndim!=1 or sort_idx.ndim!=1:
        raise ValueError('expected hidden[T,H] and one-dimensional routing indices')
    if flat_token.numel()!=sort_idx.numel():raise ValueError('routing length mismatch')
    if not hidden.is_cuda or flat_token.device!=hidden.device or sort_idx.device!=hidden.device:
        raise ValueError('all tensors must be on the same CUDA device')
    if hidden.dtype not in (torch.float16,torch.bfloat16,torch.float32):
        raise ValueError('FP16/BF16/FP32 only')
    if any(t.dtype not in (torch.int32,torch.int64) for t in (flat_token,sort_idx)):
        raise ValueError('integer indices required')
    if torch.is_grad_enabled() and hidden.requires_grad:
        raise RuntimeError('inference-only fused permute')
    n,h=sort_idx.numel(),hidden.shape[1]
    result=torch.empty((n,h),device=hidden.device,dtype=hidden.dtype)
    if n and h:
        _gather[(triton.cdiv(n,32),triton.cdiv(h,128))](
            hidden,flat_token,sort_idx,result,n,h,*hidden.stride(),
            flat_token.stride(0),sort_idx.stride(0),32,128)
    return result


def moe_fused_permute(hidden,router,g,u,d,cfg,logits=None):
    from moe.inverse_ablation import moe_no_inverse
    return moe_no_inverse(hidden,router,g,u,d,cfg,logits,permute_impl=fused_permute)

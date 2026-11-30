"""Explicit BM experiment, same existing JIT body, no autotune or T dispatch."""
import torch
import triton
from moe.triton_grouped import _linear


def projection(x,offsets,weight,*,bm,compiled=None):
    if bm not in (16,32):raise ValueError('BM must be 16/32')
    if x.ndim!=2 or weight.ndim!=3 or offsets.ndim!=1:raise ValueError('invalid ranks')
    if not x.is_cuda or weight.device!=x.device or offsets.device!=x.device:raise ValueError('CUDA device mismatch')
    if x.dtype not in (torch.float16,torch.bfloat16,torch.float32) or weight.dtype!=x.dtype:raise ValueError('dtype mismatch')
    if offsets.dtype not in (torch.int32,torch.int64):raise ValueError('integer offsets required')
    if not all(t.is_contiguous() for t in (x,offsets,weight)):raise ValueError('contiguous tensors required')
    e,d,h=weight.shape;n=x.shape[0]
    if x.shape[1]!=h or offsets.numel()!=e+1:raise ValueError('shape mismatch')
    if max(n,e*d*h,n*d,n*h)>=2**31:raise ValueError('32 bit indexing limit')
    if torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad):raise RuntimeError('inference-only')
    y=torch.empty((n,d),device=x.device,dtype=x.dtype)
    if n:
        kernel=_linear[(n//bm+e,triton.cdiv(d,64))](x,weight,offsets,y,n,h,d,e,bm,64,32,
                                                   num_warps=4,num_stages=3)
        if compiled is not None:
            compiled.append(dict(BM=bm,BN=64,BK=32,N=n,H=h,D=d,E=e,
                grid=[n//bm+e,triton.cdiv(d,64)],num_warps=kernel.metadata.num_warps,
                num_stages=kernel.metadata.num_stages,n_regs=kernel.n_regs,
                shared_bytes=kernel.metadata.shared,input_precision='ieee',accumulator='fp32'))
    return y


def ffn(x,offsets,gate,up,down,*,bm):
    a=projection(x,offsets,gate,bm=bm);b=projection(x,offsets,up,bm=bm)
    return projection(torch.nn.functional.silu(a)*b,offsets,down,bm=bm)

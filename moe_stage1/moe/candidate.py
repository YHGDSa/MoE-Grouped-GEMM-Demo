"""Explicit opt-in only; default A is unchanged. No new kernels."""
import torch
from moe.inverse_ablation import moe_no_inverse
from moe.counts_offsets import moe_counts_offsets


def candidate_backend(hidden,config):
    """Metadata-only dispatch. Performance claims cover measured shapes only.

    F eligibility: CUDA FP16/BF16, [T,H], T*K<=4096 and 1<=E<=128.
    Other inputs use D (which retains its own CUDA/dtype/inference checks).
    """
    if (hidden.ndim==2 and hidden.is_cuda and
        hidden.dtype in (torch.float16,torch.bfloat16) and
        hidden.shape[0]*config.top_k<=4096 and 1<=config.num_experts<=128):
        return 'F'
    return 'D'


def moe_candidate(hidden,router,g,u,d,config,logits=None):
    """Same InferenceOutput/RoutingView and on-demand inverse contract as D/F."""
    fn=moe_counts_offsets if candidate_backend(hidden,config)=='F' else moe_no_inverse
    return fn(hidden,router,g,u,d,config,logits)

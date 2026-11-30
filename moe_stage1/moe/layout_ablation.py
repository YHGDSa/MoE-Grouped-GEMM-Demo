"""Isolated A/B/C experiment. Existing public strict routing stays unchanged."""
import torch
from moe.routing import (RoutingResult, topk_router, flatten_routing,
                         compute_expert_counts, compute_expert_offsets,
                         sort_tokens_by_expert)
from moe.reference import _finalize_routing, MoEOutput
from moe.permute import permute_tokens, unpermute_tokens
from moe.triton_grouped import grouped_expert_ffn


def _trusted_counts(ids, experts, variant):
    """Private: ids MUST come directly from topk over exactly experts columns."""
    if variant == 'A':
        return compute_expert_counts(ids, experts)
    if variant == 'B':
        return torch.bincount(ids, minlength=experts).to(torch.long)
    if variant == 'C':
        return torch.zeros(experts,device=ids.device,dtype=torch.long).scatter_add_(
            0,ids,torch.ones_like(ids,dtype=torch.long))
    raise ValueError('variant must be A/B/C')


def _layout(ids, tokens, hidden, experts, variant):
    counts = _trusted_counts(ids,experts,variant)
    offsets = compute_expert_offsets(counts)
    order, inverse = sort_tokens_by_expert(ids)
    xp = permute_tokens(hidden,tokens,order)
    return counts,offsets,order,inverse,xp


def routing(hidden,router,cfg,logits=None,variant='A'):
    if variant == 'A':
        return _finalize_routing(hidden,router,logits,cfg)
    if variant not in ('B','C'):
        raise ValueError('variant must be A/B/C')
    if logits is None:
        weights,ids = topk_router(hidden,router,cfg)
    else:
        if tuple(logits.shape)!=(hidden.shape[0],cfg.num_experts):
            raise ValueError('router_logits shape must be (T,E)')
        weights,ids = logits.softmax(-1).topk(cfg.top_k,dim=-1)
        if cfg.norm_topk_prob:
            weights=weights/weights.sum(-1,keepdim=True)
    flat_ids,tokens=flatten_routing(ids)
    counts=_trusted_counts(flat_ids,cfg.num_experts,variant)
    offsets=compute_expert_offsets(counts)
    order,inverse=sort_tokens_by_expert(flat_ids)
    return RoutingResult(weights,ids,flat_ids,weights.reshape(-1).contiguous(),
                         tokens,counts,offsets,order,inverse)


def moe(hidden,router,g,u,d,cfg,logits=None,variant='A'):
    r=routing(hidden,router,cfg,logits,variant)
    xp=permute_tokens(hidden,r.flat_token,r.sort_idx)
    yp=grouped_expert_ffn(xp,r.offsets,g,u,d)
    yp=yp*r.flat_weights.index_select(0,r.sort_idx).unsqueeze(-1)
    return MoEOutput(unpermute_tokens(yp,r.flat_token,r.sort_idx,len(hidden)),r,xp)

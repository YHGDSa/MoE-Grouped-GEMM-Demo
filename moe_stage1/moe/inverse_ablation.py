"""Experimental C variant omitting ONLY eagerly materialized inverse diagnostics.

RoutingView has no inverse_perm field. materialize_inverse() explicitly returns
valid diagnostics on demand; existing RoutingResult and default A are unchanged.
"""
from typing import NamedTuple
import torch
from moe.routing import topk_router,flatten_routing,compute_expert_offsets
from moe.layout_ablation import _trusted_counts
from moe.permute import permute_tokens,unpermute_tokens,inverse_permutation
from moe.triton_grouped import grouped_expert_ffn


class RoutingView(NamedTuple):
    topk_weights: torch.Tensor
    topk_ids: torch.Tensor
    flat_ids: torch.Tensor
    flat_weights: torch.Tensor
    flat_token: torch.Tensor
    counts: torch.Tensor
    offsets: torch.Tensor
    sort_idx: torch.Tensor

    def materialize_inverse(self):
        return inverse_permutation(self.sort_idx)


class InferenceOutput(NamedTuple):
    output: torch.Tensor
    routing: RoutingView
    expert_input: torch.Tensor


def moe_no_inverse(hidden,router,g,u,d,cfg,logits=None,*,permute_impl=permute_tokens,
                   counts_offsets_impl=None):
    if logits is None:
        weights,ids=topk_router(hidden,router,cfg)
    else:
        if tuple(logits.shape)!=(len(hidden),cfg.num_experts):
            raise ValueError('router_logits shape must be (T,E)')
        weights,ids=logits.softmax(-1).topk(cfg.top_k,dim=-1)
        if cfg.norm_topk_prob:weights=weights/weights.sum(-1,keepdim=True)
    flat_ids,tokens=flatten_routing(ids)
    if counts_offsets_impl is None:
        counts=_trusted_counts(flat_ids,cfg.num_experts,'C')
        offsets=compute_expert_offsets(counts)
    else:
        counts,offsets=counts_offsets_impl(flat_ids,cfg.num_experts)
    order=torch.argsort(flat_ids,stable=True)
    routing=RoutingView(weights,ids,flat_ids,weights.reshape(-1).contiguous(),
                        tokens,counts,offsets,order)
    xp=permute_impl(hidden,tokens,order)
    yp=grouped_expert_ffn(xp,offsets,g,u,d)
    yp=yp*routing.flat_weights.index_select(0,order).unsqueeze(-1)
    return InferenceOutput(unpermute_tokens(yp,tokens,order,len(hidden)),routing,xp)

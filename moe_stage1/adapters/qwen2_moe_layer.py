"""Pinned Qwen2MoeSparseMoeBlock adapter, preserving FP32 routing/shared expert."""
from dataclasses import dataclass
import torch
from torch import nn
from moe.config import MoEConfig
from moe.candidate import candidate_backend
from moe.counts_offsets import build_counts_offsets
from moe.layout_ablation import _trusted_counts
from moe.routing import flatten_routing,compute_expert_offsets
from moe.permute import permute_tokens,unpermute_tokens
from moe.triton_grouped import grouped_expert_ffn
from moe.inverse_ablation import RoutingView


class QwenLayerAdapter(nn.Module):
    """Use a real reference block plus packed expert buffers sharing its storage.

    forward keeps the official (output[B,S,H],router_logits[T,E]) contract.
    diagnose is explicit, retaining intermediates; inverse stays on demand.
    No autograd, autocast conversion, or runtime-error fallback is added.
    """
    def __init__(self,reference,gate,up,down,*,expert_ffn=grouped_expert_ffn):
        super().__init__()
        self.reference=reference
        self.expert_ffn=expert_ffn
        e,i,h=gate.shape
        if up.shape!=gate.shape or down.shape!=(e,h,i) or e!=reference.num_experts:
            raise ValueError('incompatible packed expert weights')
        for expert in reference.experts:
            if expert.gate_proj.bias is not None or expert.up_proj.bias is not None or expert.down_proj.bias is not None:
                raise ValueError('bias is unsupported')
            if expert.config.hidden_act!='silu':raise ValueError('SwiGLU required')
        self.config=MoEConfig(e,h,i,reference.top_k,reference.norm_topk_prob)
        for name,value in [('gate_packed',gate),('up_packed',up),('down_packed',down)]:
            self.register_buffer(name,value,persistent=False)

    def _run(self,hidden_states,diagnostics):
        if hidden_states.ndim!=3:raise ValueError('expected [B,S,H]')
        b,s,h=hidden_states.shape
        x=hidden_states.reshape(-1,h)
        logits=self.reference.gate(x)
        probs=torch.softmax(logits,dim=1,dtype=torch.float32)
        weights_fp32,ids=torch.topk(probs,self.config.top_k,dim=-1)
        if self.config.norm_topk_prob:
            weights_fp32=weights_fp32/weights_fp32.sum(dim=-1,keepdim=True)
        weights=weights_fp32.to(x.dtype)
        flat_ids,tokens=flatten_routing(ids)
        backend=candidate_backend(x,self.config)
        if backend=='F':counts,offsets=build_counts_offsets(flat_ids,self.config.num_experts)
        else:
            counts=_trusted_counts(flat_ids,self.config.num_experts,'C')
            offsets=compute_expert_offsets(counts)
        order=torch.argsort(flat_ids,stable=True)
        routing=RoutingView(weights,ids,flat_ids,weights.reshape(-1).contiguous(),tokens,counts,offsets,order)
        xp=permute_tokens(x,tokens,order)
        yp=self.expert_ffn(xp,offsets,self.gate_packed,self.up_packed,self.down_packed)
        weighted=yp*routing.flat_weights.index_select(0,order).unsqueeze(-1)
        routed=unpermute_tokens(weighted,tokens,order,len(x))
        shared_raw=self.reference.shared_expert(x)
        shared_gate=torch.sigmoid(self.reference.shared_expert_gate(x))
        shared=shared_gate*shared_raw
        output=(routed+shared).reshape(b,s,h)
        if not diagnostics:return output,logits
        return dict(output=output,logits=logits,probabilities=probs,weights_fp32=weights_fp32,
                    weights=weights,routing=routing,backend=backend,expert_input=xp,
                    experts_sorted=yp,routed=routed,shared_raw=shared_raw,
                    shared_gate=shared_gate,shared=shared)

    def forward(self,hidden_states):return self._run(hidden_states,False)
    def diagnose(self,hidden_states):return self._run(hidden_states,True)


def pack_and_share(reference,device='cuda'):
    """CPU pack then transfer; reference expert Parameters become read-only views."""
    packed=[]
    for name in ['gate_proj','up_proj','down_proj']:
        cpu=torch.stack([getattr(expert,name).weight.detach().cpu() for expert in reference.experts])
        gpu=cpu.to(device)
        for e,expert in enumerate(reference.experts):
            getattr(expert,name).weight=nn.Parameter(gpu[e],requires_grad=False)
        packed.append(gpu)
    reference.gate.to(device);reference.shared_expert.to(device);reference.shared_expert_gate.to(device)
    reference.requires_grad_(False).eval()
    adapter=QwenLayerAdapter(reference,*packed).eval()
    checks=[]
    for e,expert in enumerate(reference.experts):
        for name,p in zip(['gate_proj','up_proj','down_proj'],packed):
            value=getattr(expert,name).weight
            checks.append(value.untyped_storage().data_ptr()==p.untyped_storage().data_ptr()
                          and value.data_ptr()==p[e].data_ptr() and torch.equal(value,p[e]))
    assert all(checks)
    return adapter,dict(scheme='one packed GPU copy, original expert Parameters are slice views',
                        alias_checks=len(checks),all_shared=all(checks))

"""Explicit opt-in demonstration: default MoELayer dispatch is not modified."""
import torch
from moe.config import MoEConfig
from moe.reference import MoELayer
from moe.candidate import moe_candidate,candidate_backend

cfg=MoEConfig(32,256,512,2)
layer=MoELayer(cfg).cuda().half()
x=torch.randn(128,256,device='cuda',dtype=torch.float16)
with torch.no_grad():
    result=moe_candidate(x,layer.router_weight,layer.gate_proj,layer.up_proj,layer.down_proj,cfg)
    print('backend:',candidate_backend(x,cfg),'shape:',tuple(result.output.shape))
    print('counts:',result.routing.counts.tolist())
    print('explicit inverse shape:',tuple(result.routing.materialize_inverse().shape))

"""Pinned real-shard loading, official-reference diagnostics and real prefix.

Diagnostic ordering follows Qwen2MoeSparseMoeBlock in Transformers v4.40.2
(Apache-2.0, Copyright 2024 The Qwen team, Alibaba Group and HuggingFace).
https://github.com/huggingface/transformers/blob/v4.40.2/src/transformers/models/qwen2_moe/modeling_qwen2_moe.py
"""
import gc
import hashlib
import json
from pathlib import Path
import subprocess
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoTokenizer
from transformers.models.qwen2_moe.configuration_qwen2_moe import Qwen2MoeConfig
from transformers.models.qwen2_moe.modeling_qwen2_moe import Qwen2MoeSparseMoeBlock,Qwen2MoeAttention,Qwen2MoeRMSNorm
from transformers.modeling_attn_mask_utils import _prepare_4d_causal_attention_mask
from fetch_qwen import DEST,digest,REV


def tensor_hash(t):
    return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def gpu_state():
    free,total=torch.cuda.mem_get_info()
    return dict(free=free,total=total,allocated=torch.cuda.memory_allocated(),
                reserved=torch.cuda.memory_reserved(),peak_allocated=torch.cuda.max_memory_allocated(),
                peak_reserved=torch.cuda.max_memory_reserved(),nvidia_smi=subprocess.check_output(
                    ['nvidia-smi','--query-gpu=memory.used,memory.free','--format=csv,noheader,nounits'],text=True).strip())


def load_real():
    shard=DEST/'model-00001-of-00008.safetensors'
    expected='44f12f5b3d4e8eebeb55fa733e9dbbd7e119c9bf1502251638223e0dc2a926f0'
    assert shard.stat().st_size==3999614664 and digest(shard)==expected
    cfg=Qwen2MoeConfig.from_json_file(str(DEST/'config.json'))
    cfg._attn_implementation='eager'
    with torch.device('meta'):block=Qwen2MoeSparseMoeBlock(cfg)
    specs={f'model.layers.0.mlp.{k}':list(v.shape) for k,v in block.state_dict().items()}
    attention=Qwen2MoeAttention(cfg,layer_idx=0).to(torch.bfloat16)
    prefix_specs={'model.embed_tokens.weight':[cfg.vocab_size,cfg.hidden_size],
                  'model.layers.0.input_layernorm.weight':[cfg.hidden_size],
                  'model.layers.0.post_attention_layernorm.weight':[cfg.hidden_size]}
    prefix_specs.update({f'model.layers.0.self_attn.{k}':list(v.shape) for k,v in attention.state_dict().items()})
    assert len(specs)==185 and len(prefix_specs)==10
    values={};manifest=[]
    with safe_open(str(shard),framework='pt',device='cpu') as f:
        for name,shape in {**specs,**prefix_specs}.items():
            assert name in f.keys(),name
            value=f.get_tensor(name)
            assert list(value.shape)==shape and value.dtype==torch.bfloat16,(name,value.shape,value.dtype)
            values[name]=value
            manifest.append(dict(name=name,shape=shape,dtype=str(value.dtype),bytes=value.numel()*value.element_size(),sha256=tensor_hash(value)))
    block.load_state_dict({k.removeprefix('model.layers.0.mlp.'):values[k] for k in specs},strict=True,assign=True)
    block.requires_grad_(False).eval()
    return cfg,block,attention,{k:values[k] for k in prefix_specs},dict(revision=REV,shard_sha256=expected,
        mlp_tensors=185,prefix_tensors=10,tensors=manifest,
        mlp_bytes=sum(q['bytes'] for q in manifest if q['name'] in specs),
        prefix_bytes=sum(q['bytes'] for q in manifest if q['name'] in prefix_specs))


@torch.no_grad()
def create_prefix(cfg,attention,values,dest):
    tokenizer=AutoTokenizer.from_pretrained(str(DEST),local_files_only=True,trust_remote_code=False)
    text=('Mixture of experts selects specialized networks for each token. '
          'This fixed text produces reproducible first-layer activations. ')*256
    ids=tokenizer.encode(text,add_special_tokens=False)
    assert len(ids)>=1025
    embedding=torch.nn.Embedding.from_pretrained(values['model.embed_tokens.weight'],freeze=True).cuda()
    attention.load_state_dict({k.removeprefix('model.layers.0.self_attn.'):v for k,v in values.items() if '.self_attn.' in k},assign=True)
    attention=attention.cuda().eval()
    ln1=Qwen2MoeRMSNorm(cfg.hidden_size,eps=cfg.rms_norm_eps).to(dtype=torch.bfloat16,device='cuda')
    ln2=Qwen2MoeRMSNorm(cfg.hidden_size,eps=cfg.rms_norm_eps).to(dtype=torch.bfloat16,device='cuda')
    ln1.weight.copy_(values['model.layers.0.input_layernorm.weight'])
    ln2.weight.copy_(values['model.layers.0.post_attention_layernorm.weight'])
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    metadata=dict(text=text,tokenizer_revision=REV,attention='official Qwen2MoeAttention eager',
        dtype='torch.bfloat16',eval=True,use_cache=False,autocast=False,
        causal_mask='official _prepare_4d_causal_attention_mask; no sliding window',
        rope=dict(theta=cfg.rope_theta,max_position_embeddings=cfg.max_position_embeddings),
        generation_scope='embedding -> input LN -> layer0 attention -> embedding residual -> post-attention LN; not full-model comparison',cases=[])
    hidden={}
    for t in [1,128,1024,1025]:
        token_ids=torch.tensor([ids[:t]],device='cuda',dtype=torch.long)
        position_ids=torch.arange(t,device='cuda').unsqueeze(0)
        emb=embedding(token_ids)
        mask=_prepare_4d_causal_attention_mask(None,(1,t),emb,0,sliding_window=None)
        attn,_,_=attention(ln1(emb),attention_mask=mask,position_ids=position_ids,use_cache=False,output_attentions=False)
        output=ln2(emb+attn)
        hidden[t]=output.cpu()
        path=dest/f'prefix_T{t}.safetensors'
        tensors=dict(hidden=hidden[t],token_ids=token_ids.cpu(),position_ids=position_ids.cpu())
        if mask is not None:tensors['causal_mask']=mask.cpu()
        save_file(tensors,str(path))
        metadata['cases'].append(dict(T=t,token_ids=ids[:t],position_start=0,position_stop=t,
            hidden_sha256=tensor_hash(output),mask_sha256=None if mask is None else tensor_hash(mask),
            artifact=str(path),artifact_sha256=digest(path)))
        print('real prefix generated',t,flush=True)
    metadata['memory']=gpu_state()
    del embedding,attention,ln1,ln2,emb,mask,attn,output,token_ids,position_ids
    gc.collect();torch.cuda.empty_cache()
    return hidden,metadata


@torch.no_grad()
def reference_diagnostics(block,hidden):
    """Mirror official diagnostic loop; normal forward is ALSO checked separately."""
    b,s,h=hidden.shape;x=hidden.reshape(-1,h)
    logits=block.gate(x);probs=logits.softmax(1,dtype=torch.float32)
    weights32,ids=probs.topk(block.top_k,dim=-1)
    if block.norm_topk_prob:weights32=weights32/weights32.sum(-1,keepdim=True)
    weights=weights32.to(x.dtype)
    flat=torch.empty((len(x)*block.top_k,h),device=x.device,dtype=x.dtype)
    routed=torch.zeros_like(x)
    mask=torch.nn.functional.one_hot(ids,num_classes=block.num_experts).permute(2,1,0)
    for e,expert in enumerate(block.experts):
        idx,top_x=torch.where(mask[e])
        y=expert(x[None,top_x].reshape(-1,h))
        flat.index_copy_(0,top_x*block.top_k+idx,y)
        routed.index_add_(0,top_x,(y*weights[top_x,idx,None]).to(x.dtype))
    shared_raw=block.shared_expert(x)
    shared_gate=torch.sigmoid(block.shared_expert_gate(x))
    shared=shared_gate*shared_raw
    return dict(output=(routed+shared).reshape(b,s,h),logits=logits,probabilities=probs,
                weights_fp32=weights32,weights=weights,ids=ids,experts_flat=flat,
                routed=routed,shared_raw=shared_raw,shared_gate=shared_gate,shared=shared)

"""Fine-grained C attribution; event boundaries only used for stage experiments."""
import json
from pathlib import Path
import statistics
import time
from contextlib import nullcontext
import torch
from torch.profiler import record_function,profile,ProfilerActivity
from moe.routing import flatten_routing,compute_expert_offsets
from moe.layout_ablation import _trusted_counts,moe
from moe.triton_grouped import grouped_expert_ffn
from moe.permute import unpermute_tokens

STAGES=['routing','flat_tokens','counts_offsets','stable_sort','inverse',
        'token_positions','hidden_gather','FFN','weight_alignment','weighted_merge']


def staged(x,router,g,u,d,cfg,logits,events=False,annotate=False):
    stamps=[]
    def mark():
        if events:
            ev=torch.cuda.Event(enable_timing=True);ev.record();stamps.append(ev)
    def scope(name):return record_function(name) if annotate else nullcontext()
    mark()
    with scope('routing'):
        weights,ids=logits.softmax(-1).topk(cfg.top_k,dim=-1)
        weights=weights/weights.sum(-1,keepdim=True)
    mark()
    with scope('flat_tokens'):
        flat_ids,tokens=flatten_routing(ids)
        weights=weights.reshape(-1).contiguous()
    mark()
    with scope('counts_offsets'):
        counts=_trusted_counts(flat_ids,cfg.num_experts,'C');offsets=compute_expert_offsets(counts)
    mark()
    with scope('stable_sort'):order=torch.argsort(flat_ids,stable=True)
    mark()
    with scope('inverse'):
        inverse=torch.empty_like(order)
        inverse[order]=torch.arange(order.numel(),device=order.device)
    mark()
    with scope('token_positions'):positions=tokens.index_select(0,order)
    mark()
    with scope('hidden_gather'):xp=x.index_select(0,positions)
    mark()
    with scope('FFN'):yp=grouped_expert_ffn(xp,offsets,g,u,d)
    mark()
    with scope('weight_alignment'):aligned=weights.index_select(0,order).unsqueeze(-1)
    mark()
    with scope('weighted_merge'):
        weighted=yp*aligned
        y=unpermute_tokens(weighted,tokens,order,len(x))
    mark()
    if events:
        stamps[-1].synchronize()
        return [stamps[j].elapsed_time(stamps[j+1]) for j in range(len(STAGES))]
    return y,(counts,offsets,order,inverse)


@torch.no_grad()
def pilot():
    torch.manual_seed(2029)
    from moe.config import MoEConfig
    from moe.loadgen import make_load_logits
    cfg=MoEConfig(32,256,512,2)
    x=torch.randn(1024,256,device='cuda',dtype=torch.float16)
    r=torch.randn(32,256,device='cuda',dtype=x.dtype)*.1
    g,u=[torch.randn(32,512,256,device='cuda',dtype=x.dtype)/16 for _ in range(2)]
    d=torch.randn(32,256,512,device='cuda',dtype=x.dtype)/512**.5
    logits=make_load_logits(1024,32,'zipf',zipf_alpha=2.,seed=2029,device='cuda').to(x.dtype)
    for _ in range(10):staged(x,r,g,u,d,cfg,logits)
    samples=[staged(x,r,g,u,d,cfg,logits,True) for _ in range(40)]
    med={n:statistics.median(row[j] for row in samples) for j,n in enumerate(STAGES)}
    root=Path(__file__).parent/'round4_results';root.mkdir(exist_ok=True)
    (root/'pilot.json').write_text(json.dumps(dict(stages=STAGES,samples_ms=samples,medians=med),indent=2))
    print(med)


if __name__=='__main__':pilot()

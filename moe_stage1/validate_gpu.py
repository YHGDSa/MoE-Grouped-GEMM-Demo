"""Reproducible GPU correctness and CUDA-event latency report (inference)."""
import argparse
import json
from pathlib import Path
import statistics
import torch
import triton
from moe.config import MoEConfig
from moe.loadgen import make_load_logits
from moe.reference import permute_moe, expert_mlp, _finalize_routing
from moe.grouped import grouped_expert_ffn as torch_ffn, segment_matmul as torch_linear
from moe.triton_grouped import grouped_expert_ffn as gpu_ffn, segment_matmul, triton_moe
from moe.permute import permute_tokens


def error(y, ref, atol, rtol):
    a, b = y.double(), ref.double()
    delta = (a-b).abs()
    result = dict(max_abs=delta.max().item() if delta.numel() else 0,
                  relative_l2=((a-b).norm()/b.norm().clamp_min(1e-30)).item(),
                  violations=int((delta > atol+rtol*b.abs()).sum()), atol=atol, rtol=rtol)
    assert result['violations'] == 0, result
    return result


def route_minimal(x, router, cfg, logits):
    # Only the routing actually used by the per-expert baseline: no sort/count/offsets.
    probs = (x @ router.T if logits is None else logits).softmax(-1)
    weights, ids = probs.topk(cfg.top_k, dim=-1)
    if cfg.norm_topk_prob:
        weights = weights / weights.sum(-1, keepdim=True)
    tokens = torch.arange(x.shape[0], device=x.device).repeat_interleave(cfg.top_k)
    return ids.flatten(), weights.flatten(), tokens


def expert_loop(x, route, g, u, d, cfg):
    ids, weights, tokens = route
    out = torch.zeros_like(x)
    for e in range(cfg.num_experts):
        slots = (ids == e).nonzero().flatten()
        if slots.numel():
            pos = tokens[slots]
            y = expert_mlp(x.index_select(0, pos), g[e], u[e], d[e])
            out.index_add_(0, pos, y * weights[slots, None])
    return out


def measure(fn, warmup, iters):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        times.append(a.elapsed_time(b))
    return dict(median_ms=statistics.median(times), min_ms=min(times),
                p90_ms=sorted(times)[int(.9*(len(times)-1))],
                max_ms=max(times),stdev_ms=statistics.pstdev(times),samples_ms=times)


@torch.no_grad()
def run(args):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(2026)
    report = dict(torch=torch.__version__, cuda=torch.version.cuda,
                  triton=triton.__version__, gpu=torch.cuda.get_device_name(),
                  warmup=args.warmup, iters=args.iters, seed=2026,
                  precision='FP32 accumulation; FP32 dot uses IEEE, TF32 disabled',
                  timing='CUDA events per call; median/min/p90; allocations and host-induced GPU gaps included; compilation excluded',
                  cases=[])
    cases = [(35,8,37,73,1,'sparse_experts'), (65,8,37,73,3,'zipf'),
             (256,8,128,256,1,'uniform'), (256,8,128,256,2,'zipf'),
             (1024,8,256,512,2,'uniform'), (1024,8,256,512,2,'zipf')]
    for dtype in (torch.float32, torch.float16):
        for t,e,h,i,k,mode in cases:
            cfg = MoEConfig(e,h,i,k)
            x = torch.randn(t,h,device='cuda',dtype=dtype)
            router = torch.randn(e,h,device='cuda',dtype=dtype)*.1
            g,u = [torch.randn(e,i,h,device='cuda',dtype=dtype)*h**-.5 for _ in range(2)]
            d = torch.randn(e,h,i,device='cuda',dtype=dtype)*i**-.5
            logits = make_load_logits(t,e,mode,seed=2026,device='cuda').to(dtype)
            r = _finalize_routing(x,router,logits,cfg)
            xp = permute_tokens(x,r.flat_token,r.sort_idx)
            atol,rtol = (2e-5,2e-4) if dtype==torch.float32 else (4e-3,1e-2)
            linear_errors=[]
            for inp, w in ((xp,g),(xp,u),(torch.randn(t*k,i,device='cuda',dtype=dtype),d)):
                linear_errors.append(error(segment_matmul(inp,r.offsets,w),torch_linear(inp,r.offsets,w),atol,rtol))
            ref = permute_moe(x,router,g,u,d,cfg,logits).output
            layer_error = error(triton_moe(x,router,g,u,d,cfg,logits).output,ref,atol,rtol)
            minimal = route_minimal(x,router,cfg,logits)
            baseline_error = error(expert_loop(x,minimal,g,u,d,cfg),ref,atol,rtol)
            counts = r.counts.tolist()
            inputs = xp.split(counts)
            def pregrouped_experts():
                return torch.cat([expert_mlp(part,g[j],u[j],d[j])
                                  for j,part in enumerate(inputs) if part.shape[0]])
            error(pregrouped_experts(), torch_ffn(xp,r.offsets,g,u,d),atol,rtol)
            funcs = {
                'ffn_torch_permute':lambda:torch_ffn(xp,r.offsets,g,u,d),
                'ffn_triton':lambda:gpu_ffn(xp,r.offsets,g,u,d),
                'ffn_torch_presegmented':pregrouped_experts,
                'experts_torch_gather_merge':lambda:expert_loop(x,minimal,g,u,d,cfg),
                'layer_torch_permute':lambda:permute_moe(x,router,g,u,d,cfg,logits),
                'layer_triton':lambda:triton_moe(x,router,g,u,d,cfg,logits),
                'layer_torch_per_expert':lambda:expert_loop(x,route_minimal(x,router,cfg,logits),g,u,d,cfg),
            }
            row=dict(shape=dict(T=t,E=e,H=h,I=i,K=k),dtype=str(dtype),mode=mode,
                     counts=r.counts.tolist(),router_matmul_included=False,
                     linear_errors=linear_errors,layer_error=layer_error,baseline_error=baseline_error,
                     timing={name:measure(fn,args.warmup,args.iters) for name,fn in funcs.items()})
            # Also validate real-router full path; injected rows above exclude router matmul.
            error(triton_moe(x,router,g,u,d,cfg).output,
                  permute_moe(x,router,g,u,d,cfg).output,atol,rtol)
            report['cases'].append(row)
            Path(args.output).write_text(json.dumps(report,indent=2))
            print(dtype,t,mode,'counts',row['counts'],
                  {n:round(v['median_ms'],4) for n,v in row['timing'].items()},flush=True)
    # Zero rows must not launch, including all-empty experts.
    z=torch.empty(0,17,device='cuda')
    assert segment_matmul(z,torch.zeros(5,device='cuda',dtype=torch.long),
                          torch.randn(4,23,17,device='cuda')).shape==(0,23)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--warmup',type=int,default=10)
    p.add_argument('--iters',type=int,default=30)
    p.add_argument('--output',default='gpu_results.json')
    run(p.parse_args())

"""Independent CPU FP64 oracle and interleaved wall/event timing; no source edits."""
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'moe_stage1'))
import torch
import triton
from moe.config import MoEConfig
from moe.triton_grouped import segment_matmul, triton_moe, grouped_expert_ffn
from moe.reference import permute_moe
from moe.grouped import grouped_expert_ffn as torch_ffn
from validate_gpu import route_minimal, expert_loop


def metrics(y, ref, dtype):
    a, b = y.detach().cpu().double(), ref.double()
    diff = (a-b).abs()
    # FP16 oracle keeps intermediates in FP64, so budget includes projection,
    # activation, routing-weight and output rounding (not only GEMM error).
    atol, rtol = (2e-5, 2e-4) if dtype == torch.float32 else (.008, .02)
    return dict(max_abs=diff.max().item() if diff.numel() else 0.,
                relative_l2=(diff.norm()/b.norm().clamp_min(1e-30)).item(),
                violations=int((diff > atol+rtol*b.abs()).sum()),atol=atol,rtol=rtol)


def oracle(x, logits, g, u, d, k, norm):
    # Does not call any project routing, layout, expert or merge helper.
    x, logits, g, u, d = [v.cpu().double() for v in (x, logits, g, u, d)]
    probs = logits.softmax(-1)
    weights, ids = probs.topk(k, dim=-1)
    if norm:
        weights = weights / weights.sum(-1, keepdim=True)
    y = torch.zeros_like(x)
    for t in range(len(x)):
        for s in range(k):
            e = int(ids[t,s])
            gate = g[e] @ x[t]
            hidden = gate * gate.sigmoid() * (u[e] @ x[t])
            y[t] += weights[t,s] * (d[e] @ hidden)
    return y


@torch.no_grad()
def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(9127)
    report = dict(torch=torch.__version__,triton=triton.__version__,
                  gpu=torch.cuda.get_device_name(),seed=9127,correctness=[],timing=[])
    specs=[(0,8,13,29,2,True,'empty'),(1,8,13,29,1,False,'hot'),
           (35,8,37,73,1,True,'hot'),(65,8,37,73,3,False,'zipf'),
           (33,8,37,73,8,True,'uniform'),(65,32,37,73,2,True,'zipf')]
    for dtype in (torch.float32,torch.float16):
        for t,e,h,i,k,norm,mode in specs:
            x=torch.randn(t,h,device='cuda',dtype=dtype)
            g,u=[torch.randn(e,i,h,device='cuda',dtype=dtype)*h**-.5 for _ in range(2)]
            d=torch.randn(e,h,i,device='cuda',dtype=dtype)*i**-.5
            logits=torch.randn(t,e,device='cuda',dtype=dtype)
            if mode=='hot':
                logits[:]=-30
                logits[:,0]=5
            if mode=='zipf':
                logits-=2*torch.arange(1,e+1,device='cuda',dtype=dtype).log()
            cfg=MoEConfig(e,h,i,k,norm)
            router=torch.zeros(e,h,device='cuda',dtype=dtype)
            expected=oracle(x,logits,g,u,d,k,norm)
            result=metrics(triton_moe(x,router,g,u,d,cfg,logits).output,expected,dtype)
            # Independently constructed segments include leading/interior/trailing empties.
            counts=[0]*e
            if t: counts[1]=1; counts[e-2]=t-1
            offsets=torch.tensor([0]+list(torch.tensor(counts).cumsum(0).tolist()),device='cuda')
            expected_linear=torch.empty(t,i,dtype=torch.float64)
            start=0
            for j,count in enumerate(counts):
                expected_linear[start:start+count]=x[start:start+count].cpu().double() @ g[j].cpu().double().T
                start+=count
            linear=metrics(segment_matmul(x,offsets,g),expected_linear,dtype)
            report['correctness'].append(dict(dtype=str(dtype),shape=[t,e,h,i,k],norm=norm,mode=mode,layer=result,linear=linear))
    # Representative shapes, round-robin methods per sample, event + wall clocks.
    for mode in ('uniform','zipf'):
        dtype=torch.float16;t,e,h,i,k=1024,8,256,512,2
        x=torch.randn(t,h,device='cuda',dtype=dtype)
        router=torch.randn(e,h,device='cuda',dtype=dtype)*.1
        g,u=[torch.randn(e,i,h,device='cuda',dtype=dtype)*h**-.5 for _ in range(2)]
        d=torch.randn(e,h,i,device='cuda',dtype=dtype)*i**-.5
        from moe.loadgen import make_load_logits
        logits=make_load_logits(t,e,mode,seed=2026,device='cuda').to(dtype)
        cfg=MoEConfig(e,h,i,k)
        full=permute_moe(x,router,g,u,d,cfg,logits)
        xp=full.expert_input; offsets=full.routing.offsets
        funcs={'ffn_torch':lambda:torch_ffn(xp,offsets,g,u,d),
               'ffn_triton':lambda:grouped_expert_ffn(xp,offsets,g,u,d),
               'layer_torch':lambda:permute_moe(x,router,g,u,d,cfg,logits),
               'layer_per_expert':lambda:expert_loop(x,route_minimal(x,router,cfg,logits),g,u,d,cfg),
               'layer_triton':lambda:triton_moe(x,router,g,u,d,cfg,logits),
               'real_router_torch':lambda:permute_moe(x,router,g,u,d,cfg),
               'real_router_triton':lambda:triton_moe(x,router,g,u,d,cfg)}
        for fn in funcs.values():
            for _ in range(10):fn()
        samples={name:[] for name in funcs}
        torch.cuda.reset_peak_memory_stats()
        for trial in range(30):
            names=list(funcs)
            names=names[trial%len(names):]+names[:trial%len(names)]
            for name in names:
                torch.cuda.synchronize()
                a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
                start=time.perf_counter();a.record();funcs[name]();b.record();b.synchronize()
                wall=(time.perf_counter()-start)*1000
                samples[name].append(dict(event_ms=a.elapsed_time(b),wall_ms=wall))
        report['timing'].append(dict(mode=mode,shape=[t,e,h,i,k],counts=full.routing.counts.tolist(),
            real_router_label='uncontrolled load; mode applies only to injected-logit rows',
            warmup=10,iters=30,peak_allocated=torch.cuda.max_memory_allocated(),samples=samples,
            medians={n:{key:statistics.median(v[key] for v in rows) for key in ('event_ms','wall_ms')} for n,rows in samples.items()}))
    report['hashes']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'moe_stage1').rglob('*.py') if '__pycache__' not in p.parts}
    out=ROOT/'supervisor_evidence/stage2-audit-results.json'
    out.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in ('hashes','timing')},indent=2))
    for row in report['timing']:print(row['mode'],json.dumps(row['medians']))
    assert all(v['violations']==0 for row in report['correctness'] for v in (row['layer'],row['linear']))


if __name__=='__main__':main()

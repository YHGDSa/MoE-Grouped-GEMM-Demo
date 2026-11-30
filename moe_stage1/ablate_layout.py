"""Three rotated rounds; paired CUDA-event and synchronized wall samples."""
import hashlib
import json
from pathlib import Path
import statistics
import time
import torch
from torch.profiler import profile,ProfilerActivity,record_function
from moe.config import MoEConfig
from moe.loadgen import make_load_logits
from moe.layout_ablation import moe,_layout
from moe.triton_grouped import triton_moe
from validate_gpu import route_minimal,expert_loop


def measure(fn):
    for _ in range(10): fn()
    torch.cuda.synchronize()
    events=[];wall=[]
    a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for _ in range(40):
        torch.cuda.synchronize()
        start=time.perf_counter()
        a.record();fn();b.record();b.synchronize()
        wall.append((time.perf_counter()-start)*1000)
        events.append(a.elapsed_time(b))
    return dict(event_ms=events,wall_ms=wall)


@torch.no_grad()
def main():
    torch.backends.cuda.matmul.allow_tf32=False
    torch.manual_seed(2028)
    root=Path(__file__).parent;dest=root/'round3_results';dest.mkdir(exist_ok=True)
    report=dict(torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),
                seed=2028,warmup=10,iters=40,rounds=3,router_matmul_included=False,
                frozen_sha256={n:hashlib.sha256((root/n).read_bytes()).hexdigest()
                               for n in ['moe/triton_grouped.py','profile_round2.py']},cases=[])
    for dtype in [torch.float16,torch.bfloat16]:
        for mode in ['uniform','zipf']:
            t,e,h,i,k=1024,32,256,512,2;cfg=MoEConfig(e,h,i,k)
            x=torch.randn(t,h,device='cuda',dtype=dtype)
            router=torch.randn(e,h,device='cuda',dtype=dtype)*.1
            g,u=[torch.randn(e,i,h,device='cuda',dtype=dtype)/h**.5 for _ in range(2)]
            d=torch.randn(e,h,i,device='cuda',dtype=dtype)/i**.5
            logits=make_load_logits(t,e,mode,zipf_alpha=2.,seed=2028,device='cuda').to(dtype)
            a=triton_moe(x,router,g,u,d,cfg,logits)
            for v in 'ABC':
                y=moe(x,router,g,u,d,cfg,logits,v)
                for av,bv in zip(a.routing,y.routing): assert torch.equal(av,bv)
                torch.testing.assert_close(a.output,y.output,atol=0,rtol=0)
            ids,_,tokens=route_minimal(x,router,cfg,logits)
            funcs={v:(lambda v=v:moe(x,router,g,u,d,cfg,logits,v)) for v in 'ABC'}
            funcs['per_expert']=lambda:expert_loop(x,route_minimal(x,router,cfg,logits),g,u,d,cfg)
            torch.testing.assert_close(funcs['per_expert'](),a.output,
                                      atol=.004 if dtype==torch.float16 else .03,
                                      rtol=.015 if dtype==torch.float16 else .06)
            layouts={v:(lambda v=v:_layout(ids,tokens,x,e,v)) for v in 'ABC'}
            timing={n:[] for n in funcs};lt={n:[] for n in layouts}
            # Four implementations, rotated start; preserve explicit measurement order.
            orders=[]
            for rep in range(3):
                names=list(funcs);order=names[rep:]+names[:rep];orders.append(order)
                for n in order: timing[n].append(measure(funcs[n]))
                names=list(layouts);order=names[rep:]+names[:rep]
                for n in order: lt[n].append(measure(layouts[n]))
            key=str(dtype).split('.')[-1]+'_'+mode
            traces={}
            for v in 'ABC':
                with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA]) as prof:
                    for _ in range(3):
                        with record_function('production_layer_'+v): funcs[v]()
                    for _ in range(3):
                        with record_function('isolated_layout_'+v): layouts[v]()
                    torch.cuda.synchronize()
                prof.export_chrome_trace(str(dest/(key+'_'+v+'_trace.json')))
                traces[v]=[dict(name=ev.key,count=ev.count,cpu_total_us=ev.cpu_time_total)
                           for ev in prof.key_averages() if any(n in ev.key.lower()
                           for n in ['synchronize','item','_local_scalar','bincount','scatter_add'])]
            row=dict(dtype=str(dtype),mode=mode,alpha=2. if mode=='zipf' else None,
                     shape=[t,e,h,i,k],counts=a.routing.counts.tolist(),
                     offsets=a.routing.offsets.tolist(),sort_idx=a.routing.sort_idx.tolist(),
                     orders=orders,layer=timing,layout=lt,profiles=traces)
            report['cases'].append(row)
            (dest/'results.json').write_text(json.dumps(report,indent=2))
            print(key,{n:[round(statistics.median(q['event_ms']),4) for q in runs]
                       for n,runs in timing.items()},flush=True)
    print('complete',flush=True)


if __name__=='__main__':main()

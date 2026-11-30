"""Balanced C/inverse-only ablation, staged evidence, paired wall/event samples."""
import json
import statistics
from pathlib import Path
import torch
from torch.profiler import profile,ProfilerActivity,record_function
from ablate_layout import measure
from cost_round4 import staged,STAGES
from moe.config import MoEConfig
from moe.loadgen import make_load_logits
from moe.layout_ablation import moe
from moe.inverse_ablation import moe_no_inverse
from moe.routing import sort_tokens_by_expert
from validate_gpu import route_minimal,expert_loop


@torch.no_grad()
def main():
    torch.manual_seed(2029);torch.backends.cuda.matmul.allow_tf32=False
    dest=Path(__file__).parent/'round4_results';dest.mkdir(exist_ok=True)
    report=dict(seed=2029,torch=torch.__version__,cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(),warmup=10,iters=40,rounds=4,
                router_matmul_included=False,cases=[])
    # Williams design: each implementation occupies every slot once, all directed
    # adjacent pairs occur once. Same input/weights for every implementation.
    orders=[['A','C','per_expert','D'],['C','D','A','per_expert'],
            ['D','per_expert','C','A'],['per_expert','A','D','C']]
    for t in [1024,128]:
        for dtype in [torch.float16,torch.bfloat16]:
            for mode in ['uniform','zipf']:
                e,h,i,k=32,256,512,2;cfg=MoEConfig(e,h,i,k)
                x=torch.randn(t,h,device='cuda',dtype=dtype)
                router=torch.randn(e,h,device='cuda',dtype=dtype)*.1
                g,u=[torch.randn(e,i,h,device='cuda',dtype=dtype)/h**.5 for _ in range(2)]
                d=torch.randn(e,h,i,device='cuda',dtype=dtype)/i**.5
                logits=make_load_logits(t,e,mode,zipf_alpha=2.,seed=2029,device='cuda').to(dtype)
                args=(x,router,g,u,d,cfg,logits)
                a=moe(*args,'A');c=moe(*args,'C');dv=moe_no_inverse(*args)
                for av,cv in zip(a.routing,c.routing):assert torch.equal(av,cv)
                for n in dv.routing._fields:assert torch.equal(getattr(c.routing,n),getattr(dv.routing,n))
                assert torch.equal(c.routing.inverse_perm,dv.routing.materialize_inverse())
                torch.testing.assert_close(dv.output,c.output,atol=0,rtol=0)
                sy,meta=staged(*args)
                torch.testing.assert_close(sy,c.output,atol=0,rtol=0)
                for expected,actual in zip([c.routing.counts,c.routing.offsets,c.routing.sort_idx,c.routing.inverse_perm],meta):assert torch.equal(expected,actual)
                funcs={'A':lambda:moe(*args,'A'),'C':lambda:moe(*args,'C'),
                       'D':lambda:moe_no_inverse(*args),
                       'per_expert':lambda:expert_loop(x,route_minimal(x,router,cfg,logits),g,u,d,cfg)}
                torch.testing.assert_close(funcs['per_expert'](),c.output,
                                          atol=.004 if dtype==torch.float16 else .03,
                                          rtol=.015 if dtype==torch.float16 else .06)
                times={n:[] for n in funcs}
                local={n:[] for n in ['C','D']}
                ids=c.routing.flat_ids
                for rep,order in enumerate(orders):
                    for n in order:times[n].append(measure(funcs[n]))
                    for n in (['C','D'] if rep%2==0 else ['D','C']):
                        fn=(lambda:sort_tokens_by_expert(ids)) if n=='C' else (lambda:torch.argsort(ids,stable=True))
                        local[n].append(measure(fn))
                for _ in range(10):staged(*args)
                samples=[staged(*args,events=True) for _ in range(40)]
                key=f'{t}_{dtype}_{mode}'.replace('torch.','')
                with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA]) as prof:
                    for _ in range(3):
                        for n in ['A','C','D']:
                            with record_function('whole_'+n):funcs[n]()
                        with record_function('C_detailed'):staged(*args,annotate=True)
                    torch.cuda.synchronize()
                prof.export_chrome_trace(str(dest/(key+'_trace.json')))
                (dest/(key+'_profile.txt')).write_text(prof.key_averages().table(sort_by='self_cpu_time_total',row_limit=60))
                row=dict(T=t,dtype=str(dtype),mode=mode,alpha=2. if mode=='zipf' else None,
                         shape=[t,e,h,i,k],counts=c.routing.counts.tolist(),orders=orders,
                         layer=times,sort_inverse_local=local,stage_names=STAGES,stage_samples_ms=samples)
                report['cases'].append(row)
                (dest/'results.json').write_text(json.dumps(report,indent=2))
                print(key,{n:[round(statistics.median(q['event_ms']),4) for q in runs] for n,runs in times.items()},flush=True)
    print('complete',flush=True)


if __name__=='__main__':main()

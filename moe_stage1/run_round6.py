"""D -> F only: balanced paired event/wall timings and allocation-aware trace."""
import json
import statistics
from pathlib import Path
import torch
from torch.profiler import profile,ProfilerActivity,record_function
from ablate_layout import measure
from moe.config import MoEConfig
from moe.loadgen import make_load_logits
from moe.layout_ablation import moe
from moe.inverse_ablation import moe_no_inverse
from moe.counts_offsets import moe_counts_offsets,build_counts_offsets
from moe.layout_ablation import _trusted_counts
from moe.routing import compute_expert_offsets
from moe.permute import permute_tokens
from independent_gpu import oracle,TOLERANCES
from validate_gpu import error,route_minimal,expert_loop


@torch.no_grad()
def main():
    torch.manual_seed(2032);torch.backends.cuda.matmul.allow_tf32=False
    dest=Path(__file__).parent/'round6_results';dest.mkdir(exist_ok=True)
    report=dict(seed=2032,torch=torch.__version__,cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(),warmup=10,iters=40,rounds=4,
                router_matmul_included=False,cases=[])
    orders=[['A','D','per_expert','F'],['D','F','A','per_expert'],
            ['F','per_expert','D','A'],['per_expert','A','F','D']]
    for t in [1024,128]:
        for dtype in [torch.float16,torch.bfloat16]:
            for mode in ['uniform','zipf']:
                e,h,i,k=32,256,512,2;cfg=MoEConfig(e,h,i,k)
                x=torch.randn(t,h,device='cuda',dtype=dtype)
                router=torch.randn(e,h,device='cuda',dtype=dtype)*.1
                g,u=[torch.randn(e,i,h,device='cuda',dtype=dtype)/h**.5 for _ in range(2)]
                d=torch.randn(e,h,i,device='cuda',dtype=dtype)/i**.5
                logits=make_load_logits(t,e,mode,zipf_alpha=2.,seed=2032,device='cuda').to(dtype)
                args=(x,router,g,u,d,cfg,logits)
                dv=moe_no_inverse(*args);ev=moe_counts_offsets(*args)
                for a,b in zip(dv.routing,ev.routing):assert torch.equal(a,b)
                assert torch.equal(dv.routing.materialize_inverse(),ev.routing.materialize_inverse())
                assert torch.equal(dv.expert_input.view(torch.int16),ev.expert_input.view(torch.int16))
                layer_error=error(ev.output,dv.output,*TOLERANCES[dtype])
                expected,ids=oracle(x[:19],router,g,u,d,k,logits=logits[:19])
                small=moe_counts_offsets(x[:19],router,g,u,d,cfg,logits[:19])
                assert torch.equal(ids,small.routing.topk_ids.cpu())
                independent_error=error(small.output.cpu(),expected,*TOLERANCES[dtype])
                funcs={'A':lambda:moe(*args,'A'),'D':lambda:moe_no_inverse(*args),
                       'F':lambda:moe_counts_offsets(*args),
                       'per_expert':lambda:expert_loop(x,route_minimal(x,router,cfg,logits),g,u,d,cfg)}
                error(funcs['per_expert'](),dv.output,*TOLERANCES[dtype])
                r=dv.routing
                def local_d():
                    counts=_trusted_counts(r.flat_ids,e,'C')
                    return counts,compute_expert_offsets(counts)
                local={'D':local_d,'F':lambda:build_counts_offsets(r.flat_ids,e)}
                integers=[0]*e
                for value in r.flat_ids.cpu().tolist():integers[value]+=1
                prefix=[0]
                for count in integers:prefix.append(prefix[-1]+count)
                assert r.counts.tolist()==integers and r.offsets.tolist()==prefix
                fc,fo=local['F']()
                assert fc.tolist()==integers and fo.tolist()==prefix
                times={n:[] for n in funcs};lt={n:[] for n in local}
                for rep,order in enumerate(orders):
                    for n in order:times[n].append(measure(funcs[n]))
                    for n in (['D','F'] if rep%2==0 else ['F','D']):lt[n].append(measure(local[n]))
                key=f'{t}_{dtype}_{mode}'.replace('torch.','')
                with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA],
                             profile_memory=True,record_shapes=True) as prof:
                    for _ in range(3):
                        for n in ['D','F']:
                            with record_function('counts_offsets_'+n):local[n]()
                        for n in ['A','D','F']:
                            with record_function('whole_'+n):funcs[n]()
                    torch.cuda.synchronize()
                prof.export_chrome_trace(str(dest/(key+'_trace.json')))
                (dest/(key+'_profile.txt')).write_text(prof.key_averages().table(sort_by='self_cpu_time_total',row_limit=60))
                row=dict(T=t,dtype=str(dtype),mode=mode,alpha=2. if mode=='zipf' else None,
                         shape=[t,e,h,i,k],counts=r.counts.tolist(),offsets=r.offsets.tolist(),orders=orders,
                         layer=times,counts_offsets=lt,layer_error=layer_error,independent_error=independent_error)
                report['cases'].append(row)
                (dest/'results.json').write_text(json.dumps(report,indent=2))
                print(key,{n:[round(statistics.median(q['event_ms']),4) for q in runs] for n,runs in times.items()},flush=True)
    print('complete',flush=True)


if __name__=='__main__':main()

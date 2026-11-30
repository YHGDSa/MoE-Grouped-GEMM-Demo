"""No fusion changes: independent checks, fair baselines, staged events and trace."""
import json
import time
from pathlib import Path
import torch
from torch.profiler import profile, ProfilerActivity, record_function
from validate_gpu import measure, error, route_minimal, expert_loop
from independent_gpu import oracle,TOLERANCES
from moe.config import MoEConfig
from moe.loadgen import make_load_logits
from moe.reference import permute_moe
from moe.triton_grouped import triton_moe,grouped_expert_ffn
from moe.routing import compute_expert_counts,compute_expert_offsets,sort_tokens_by_expert
from moe.permute import permute_tokens,unpermute_tokens


@torch.no_grad()
def main():
    torch.backends.cuda.matmul.allow_tf32=False
    torch.manual_seed(2027)
    dest=Path(__file__).parent/'round2_results'
    dest.mkdir(exist_ok=True)
    report=dict(seed=2027,warmup=10,iters=40,torch=torch.__version__,cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(),router_matmul_included=False,cases=[])
    for dtype in (torch.float16,torch.bfloat16,torch.float32):
        for mode in ('uniform','zipf'):
            t,e,h,i,k=1024,32,256,512,2
            cfg=MoEConfig(e,h,i,k)
            x=torch.randn(t,h,device='cuda',dtype=dtype)
            router=torch.randn(e,h,device='cuda',dtype=dtype)*.1
            g,u=[torch.randn(e,i,h,device='cuda',dtype=dtype)/h**.5 for _ in range(2)]
            d=torch.randn(e,h,i,device='cuda',dtype=dtype)/i**.5
            logits=make_load_logits(t,e,mode,seed=2027,zipf_alpha=2.,device='cuda').to(dtype)
            # Full independent oracle on a small subset, same quantized values, FP64 arithmetic.
            ref,ids=oracle(x[:19],router,g,u,d,k,logits=logits[:19])
            small=triton_moe(x[:19],router,g,u,d,cfg,logits[:19])
            assert torch.equal(ids,small.routing.topk_ids.cpu()),'routing tie or precision changed selection'
            independent_error=error(small.output.cpu(),ref,*TOLERANCES[dtype])
            actual=triton_moe(x,router,g,u,d,cfg,logits)
            error(actual.output,permute_moe(x,router,g,u,d,cfg,logits).output,*TOLERANCES[dtype])
            error(expert_loop(x,route_minimal(x,router,cfg,logits),g,u,d,cfg),actual.output,*TOLERANCES[dtype])
            funcs={'original':lambda:permute_moe(x,router,g,u,d,cfg,logits),
                   'triton':lambda:triton_moe(x,router,g,u,d,cfg,logits),
                   'per_expert':lambda:expert_loop(x,route_minimal(x,router,cfg,logits),g,u,d,cfg)}
            # Three rounds, rotated order to expose drift/order sensitivity.
            timing={name:[] for name in funcs}
            names=list(funcs)
            for repeat in range(3):
                for name in names[repeat:]+names[:repeat]:
                    timing[name].append(measure(funcs[name],10,40))

            def staged(events=False):
                stamps=[]
                def start():
                    ev=torch.cuda.Event(enable_timing=True);ev.record()
                    stamps.append((ev,time.perf_counter()))
                start()
                with record_function('routing_softmax_topk'):
                    flat_ids,weights,tokens=route_minimal(x,router,cfg,logits)
                start()
                with record_function('layout_counts_sort_permute'):
                    counts=compute_expert_counts(flat_ids,e)
                    offsets=compute_expert_offsets(counts)
                    sort_idx,_=sort_tokens_by_expert(flat_ids)
                    xp=permute_tokens(x,tokens,sort_idx)
                start()
                with record_function('triton_FFN'):
                    yp=grouped_expert_ffn(xp,offsets,g,u,d)
                start()
                with record_function('weighted_merge'):
                    weighted=yp*weights.index_select(0,sort_idx).unsqueeze(-1)
                    y=unpermute_tokens(weighted,tokens,sort_idx,t)
                start()
                if events:
                    stamps[-1][0].synchronize()
                    return ([stamps[j][0].elapsed_time(stamps[j+1][0]) for j in range(4)],
                            [(stamps[j+1][1]-stamps[j][1])*1000 for j in range(4)])
                return y
            error(staged(),actual.output,*TOLERANCES[dtype])
            for _ in range(10): staged()
            samples=[staged(True) for _ in range(40)]
            key=str(dtype).split('.')[-1]+'_'+mode
            try:
                with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA],record_shapes=True) as prof:
                    for _ in range(3): staged()
                    torch.cuda.synchronize()
                prof.export_chrome_trace(str(dest/(key+'_trace.json')))
                (dest/(key+'_profile.txt')).write_text(prof.key_averages().table(sort_by='self_cpu_time_total',row_limit=40))
                sync=[dict(name=ev.key,count=ev.count,cpu_total_us=ev.cpu_time_total)
                      for ev in prof.key_averages() if any(s in ev.key.lower() for s in ('synchronize','item','nonzero','bincount','_local_scalar'))]
            except Exception as exc:
                sync=[dict(profiler_error=str(exc))]
            row=dict(dtype=str(dtype),shape=[t,e,h,i,k],mode=mode,zipf_alpha=2. if mode=='zipf' else None,
                     counts=actual.routing.counts.tolist(),independent_error=independent_error,
                     timing=timing,stages=['routing','layout','FFN','weighted_merge'],
                     stage_event_ms=[s[0] for s in samples],stage_host_submission_ms=[s[1] for s in samples],
                     sync_profile=sync)
            report['cases'].append(row)
            (dest/'results.json').write_text(json.dumps(report,indent=2))
            print(key,'counts',row['counts'],'sync',sync,flush=True)
    print('finished',flush=True)


if __name__=='__main__': main()

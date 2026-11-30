"""Three independent sequential worker processes; real-router full-layer timings."""
import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import torch
from ablate_layout import measure
from moe.config import MoEConfig
from moe.loadgen import make_load_logits
from moe.layout_ablation import moe
from moe.inverse_ablation import moe_no_inverse
from moe.candidate import moe_candidate,candidate_backend
from independent_gpu import oracle,TOLERANCES
from validate_gpu import error,route_minimal,expert_loop


@torch.no_grad()
def worker(rep):
    torch.manual_seed(2033);torch.backends.cuda.matmul.allow_tf32=False
    root=Path(__file__).parent/'round7_results';root.mkdir(exist_ok=True)
    report=dict(replicate=rep,pid=os.getpid(),seed=2033,torch=torch.__version__,
                cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),
                warmup=10,iters=40,rounds=4,cases=[])
    orders=[['A','D','per_expert','candidate'],['D','candidate','A','per_expert'],
            ['candidate','per_expert','D','A'],['per_expert','A','candidate','D']]
    cases=[(t,dtype,'real-router/uncontrolled') for t in [1024,128]
           for dtype in [torch.float16,torch.bfloat16]]+[(1024,torch.float16,'zipf')]
    for t,dtype,mode in cases:
        e,h,i,k=32,256,512,2;cfg=MoEConfig(e,h,i,k)
        x=torch.randn(t,h,device='cuda',dtype=dtype)
        router=torch.randn(e,h,device='cuda',dtype=dtype)*.1
        g,u=[torch.randn(e,i,h,device='cuda',dtype=dtype)/h**.5 for _ in range(2)]
        d=torch.randn(e,h,i,device='cuda',dtype=dtype)/i**.5
        logits=None if mode.startswith('real') else make_load_logits(t,e,'zipf',zipf_alpha=2.,seed=2033,device='cuda').to(dtype)
        args=(x,router,g,u,d,cfg,logits)
        selected=moe_candidate(*args);dv=moe_no_inverse(*args)
        for a,b in zip(selected.routing,dv.routing):assert torch.equal(a,b)
        layer_error=error(selected.output,dv.output,*TOLERANCES[dtype])
        expected,ids=oracle(x[:19],router,g,u,d,k,logits=None if logits is None else logits[:19])
        small=moe_candidate(x[:19],router,g,u,d,cfg,None if logits is None else logits[:19])
        assert torch.equal(ids,small.routing.topk_ids.cpu())
        independent_error=error(small.output.cpu(),expected,*TOLERANCES[dtype])
        funcs={'A':lambda:moe(*args,'A'),'D':lambda:moe_no_inverse(*args),
               'candidate':lambda:moe_candidate(*args),
               'per_expert':lambda:expert_loop(x,route_minimal(x,router,cfg,logits),g,u,d,cfg)}
        error(funcs['A']().output,selected.output,*TOLERANCES[dtype])
        error(funcs['per_expert'](),selected.output,*TOLERANCES[dtype])
        times={n:[] for n in funcs}
        for order in orders:
            for n in order:times[n].append(measure(funcs[n]))
        row=dict(T=t,dtype=str(dtype),mode=mode,alpha=2. if mode=='zipf' else None,
                 router_matmul_included=logits is None,shape=[t,e,h,i,k],
                 counts=selected.routing.counts.tolist(),backend=candidate_backend(x,cfg),
                 orders=orders,layer=times,layer_error=layer_error,independent_error=independent_error)
        report['cases'].append(row)
        (root/f'process_{rep}.json').write_text(json.dumps(report,indent=2))
        print(rep,mode,t,dtype,{n:round(statistics.median(statistics.median(q['event_ms']) for q in runs),4) for n,runs in times.items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--worker',type=int);a=p.parse_args()
    if a.worker is not None:worker(a.worker)
    else:
        root=Path(__file__).parent/'round7_results';root.mkdir(exist_ok=True)
        for rep in range(3):
            with (root/f'process_{rep}.log').open('w',encoding='utf-8') as log:
                subprocess.run([sys.executable,str(Path(__file__).resolve()),'--worker',str(rep)],stdout=log,stderr=subprocess.STDOUT,check=True)
            print('finished independent process',rep,flush=True)

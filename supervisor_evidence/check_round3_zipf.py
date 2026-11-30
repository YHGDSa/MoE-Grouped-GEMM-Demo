"""Targeted FP16 Zipf repeat: three processes, all six A/B/C orders per process."""
import itertools
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def worker(session):
    sys.path.insert(0, str(ROOT/'moe_stage1'))
    import torch
    from moe.config import MoEConfig
    from moe.loadgen import make_load_logits
    from moe.layout_ablation import moe
    torch.backends.cuda.matmul.allow_tf32=False
    torch.manual_seed(2028)
    with torch.no_grad():
        # Replay original FP16 uniform then Zipf input construction exactly.
        for mode in ('uniform','zipf'):
            t,e,h,i,k=1024,32,256,512,2
            cfg=MoEConfig(e,h,i,k)
            x=torch.randn(t,h,device='cuda',dtype=torch.float16)
            router=torch.randn(e,h,device='cuda',dtype=torch.float16)*.1
            g,u=[torch.randn(e,i,h,device='cuda',dtype=torch.float16)/h**.5 for _ in range(2)]
            d=torch.randn(e,h,i,device='cuda',dtype=torch.float16)/i**.5
            logits=make_load_logits(t,e,mode,zipf_alpha=2.,seed=2028,device='cuda').to(torch.float16)
        fns={v:(lambda v=v:moe(x,router,g,u,d,cfg,logits,v)) for v in 'ABC'}
        outputs={v:fn() for v,fn in fns.items()}
        recorded=json.loads((ROOT/'moe_stage1/round3_results/results.json').read_text())['cases'][1]
        assert outputs['A'].routing.counts.tolist()==recorded['counts']
        for v in 'BC':
            torch.testing.assert_close(outputs[v].output,outputs['A'].output,atol=.004,rtol=.015)
        # Warm all variants together before measuring; no profiler in timed runs.
        for _ in range(30):
            for fn in fns.values():fn()
        torch.cuda.synchronize()
        orders=list(itertools.permutations('ABC'))
        # Rotate permutation order across fresh processes, each position balanced.
        orders=orders[session:]+orders[:session]
        blocks=[]
        a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
        for order in orders:
            samples={v:[] for v in 'ABC'}
            for v in order:
                for _ in range(10):
                    torch.cuda.synchronize()
                    start=time.perf_counter()
                    a.record();fns[v]();b.record();b.synchronize()
                    samples[v].append(dict(event_ms=a.elapsed_time(b),wall_ms=(time.perf_counter()-start)*1000))
            blocks.append(dict(order=order,samples=samples,medians={v:{m:statistics.median(q[m] for q in a) for m in ('event_ms','wall_ms')} for v,a in samples.items()}))
        result=dict(session=session,torch=torch.__version__,gpu=torch.cuda.get_device_name(),
                    seed=2028,shape=[t,e,h,i,k],dtype='float16',mode='zipf',alpha=2.,
                    router_matmul_included=False,warmup_per_variant=30,counts=recorded['counts'],blocks=blocks)
        result['medians']={v:{m:statistics.median(q[m] for block in blocks for q in block['samples'][v]) for m in ('event_ms','wall_ms')} for v in 'ABC'}
        (ROOT/f'supervisor_evidence/round3-zipf-session{session}.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        print(json.dumps(dict(session=session,medians=result['medians'])))


if __name__=='__main__':
    if len(sys.argv)>1:
        worker(int(sys.argv[1]))
    else:
        os.environ['TRITON_CACHE_DIR']=str(ROOT/'.triton-cache')
        for session in range(3):
            subprocess.run([sys.executable,__file__,str(session)],check=True)

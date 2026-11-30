"""BM32 vs BM16, explicit FFN injection; frozen weights/inputs and shared JIT."""
import argparse
from functools import partial
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import torch
from torch.profiler import profile,ProfilerActivity,record_function
from safetensors.torch import load_file
from qwen_validation import load_real,tensor_hash,gpu_state
from adapters.qwen2_moe_layer import pack_and_share,QwenLayerAdapter
from run_qwen_layer import measure,metric
from moe.bm_experiment import projection,ffn
from moe.triton_grouped import _linear

ROOT=Path(__file__).parent;DEST=ROOT/'bm_results'

def check(a,b):
    r=metric(a,b);assert r['violations']==0 and all(torch.isfinite(torch.tensor(r[k])) for k in ['max_abs','relative_l2']),r
    return r


@torch.no_grad()
def worker(rep):
    DEST.mkdir(exist_ok=True);torch.manual_seed(2036);torch.backends.cuda.matmul.allow_tf32=False
    cfg,block,attention,values,_=load_real();del attention,values
    base,sharing=pack_and_share(block)
    weights=(base.gate_packed,base.up_packed,base.down_packed)
    models={bm:QwenLayerAdapter(block,*weights,expert_ffn=partial(ffn,bm=bm)).eval() for bm in [32,16]}
    old=json.loads((ROOT/'qwen_results/results.json').read_text())
    result=dict(pid=os.getpid(),replicate=rep,sharing=sharing,BN=64,BK=32,num_warps=4,num_stages=3,
                warmup=10,iters=20,rounds=4,validation=[],cases=[],resources=[])
    save=lambda:(DEST/f'process_{rep}.json').write_text(json.dumps(result,indent=2))
    targets=old['cases'] if rep==0 else [c for c in old['cases'] if c['label']=='real_weights/real_prefix_hidden' and c['T'] in [1,128,1024]]
    for c in targets:
        x=load_file(c['input_artifact'])['hidden'].cuda();assert tensor_hash(x)==c['input_sha256']
        a=models[32].diagnose(x);b=models[16].diagnose(x)
        for av,bv in zip(a['routing'],b['routing']):assert torch.equal(av,bv)
        assert torch.equal(a['routing'].materialize_inverse(),b['routing'].materialize_inverse())
        row=dict(T=c['T'],label=c['label'],backend=b['backend'],counts=c['counts'],input_sha256=c['input_sha256'],errors={})
        assert a['routing'].counts.tolist()==c['counts']
        row['errors']['full16_vs32']=check(b['output'],a['output'])
        row['errors']['full16_vs_official']=check(models[16](x)[0],block(x)[0])
        row['errors']['explicit32_vs_default']=check(models[32](x)[0],base(x)[0])
        xp=a['expert_input'];offsets=a['routing'].offsets;counts=c['counts']
        if rep==0:
            gate=projection(xp,offsets,weights[0],bm=32)
            up=projection(xp,offsets,weights[1],bm=32)
            act=torch.nn.functional.silu(gate)*up
            for name,inp,w in [('gate',xp,weights[0]),('up',xp,weights[1]),('down',act,weights[2])]:
                ref=torch.cat([torch.nn.functional.linear(part,w[e]) for e,part in enumerate(inp.split(counts)) if part.shape[0]])
                captures=[]
                y32=projection(inp,offsets,w,bm=32,compiled=captures)
                y16=projection(inp,offsets,w,bm=16,compiled=captures)
                # Actual old implicit options are checked against explicit 4/3.
                n,h=inp.shape;e,d,_=w.shape
                old_kernel=_linear[(n//32+e,(d+63)//64)](inp,w,offsets,y32,n,h,d,e,32,64,32)
                assert old_kernel.metadata.num_warps==4 and old_kernel.metadata.num_stages==3
                row['errors'][name+'_16_vs32']=check(y16,y32)
                row['errors'][name+'_16_vs_torch']=check(y16,ref)
                for q in captures:q.update(T=c['T'],label=c['label'],projection=name)
                result['resources'].extend(captures)
            ff32=ffn(xp,offsets,*weights,bm=32);ff16=ffn(xp,offsets,*weights,bm=16)
            ref_ffn=torch.cat([block.experts[e](part) for e,part in enumerate(xp.split(counts)) if part.shape[0]])
            row['errors']['FFN16_vs32']=check(ff16,ff32)
            row['errors']['FFN16_vs_torch']=check(ff16,ref_ffn)
            del gate,up,act,inp,w,ref,y32,y16,ff32,ff16,ref_ffn
        result['validation'].append(row);save()
        if c['label']=='real_weights/real_prefix_hidden' and c['T'] in [1,128,1024]:
            funcs={'layer32':lambda:models[32](x),'layer16':lambda:models[16](x),
                   'ffn32':lambda:ffn(xp,offsets,*weights,bm=32),'ffn16':lambda:ffn(xp,offsets,*weights,bm=16)}
            timing={n:[] for n in funcs}
            orders=[['layer32','layer16','ffn16','ffn32'],['layer16','ffn32','layer32','ffn16'],
                    ['ffn32','ffn16','layer16','layer32'],['ffn16','layer32','ffn32','layer16']]
            # Release diagnostic outputs; retain only required prepared FFN inputs.
            del a,b
            for order in orders:
                for n in order:timing[n].append(measure(funcs[n]))
            memory={}
            for bm in [32,16]:
                torch.cuda.synchronize();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
                models[bm](x);torch.cuda.synchronize();memory[str(bm)]=gpu_state()
            result['cases'].append(dict(T=c['T'],counts=counts,input_sha256=c['input_sha256'],
                backend=row['backend'],orders=orders,timing=timing,memory=memory,
                grid={str(bm):len(xp)//bm+60 for bm in [32,16]},
                logical_efficiency={str(bm):len(xp)/(sum((v+bm-1)//bm for v in counts)*bm) for bm in [32,16]}))
            save();print(rep,'measured',c['T'],flush=True)
            if rep==0 and c['T'] in [128,1024]:
                with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA]) as prof:
                    for _ in range(3):
                        for bm in [32,16]:
                            for name,w in zip(['gate','up'],weights[:2]):
                                with record_function(f'BM{bm}_{name}'):projection(xp,offsets,w,bm=bm)
                            act=torch.nn.functional.silu(projection(xp,offsets,weights[0],bm=bm))*projection(xp,offsets,weights[1],bm=bm)
                            with record_function(f'BM{bm}_down'):projection(act,offsets,weights[2],bm=bm)
                    torch.cuda.synchronize()
                prof.export_chrome_trace(str(DEST/f'T{c["T"]}_trace.json'))
                del act
            del funcs
        else:del a,b
        del x,xp,offsets
        gc.collect();torch.cuda.empty_cache()
    save()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--worker',type=int);a=p.parse_args()
    if a.worker is not None:worker(a.worker)
    else:
        DEST.mkdir(exist_ok=True)
        # Restore pre-injection source text as a separate historical copy.
        source=(ROOT/'adapters/qwen2_moe_layer.py').read_bytes().decode()
        baseline=source.replace('def __init__(self,reference,gate,up,down,*,expert_ffn=grouped_expert_ffn):','def __init__(self,reference,gate,up,down):').replace('        self.expert_ffn=expert_ffn\n','').replace('yp=self.expert_ffn(','yp=grouped_expert_ffn(')
        accepted=json.loads((ROOT/'qwen_results/delivery_manifest.json').read_text())
        assert hashlib.sha256(baseline.encode()).hexdigest()==accepted['moe_stage1/adapters/qwen2_moe_layer.py']
        (DEST/'accepted_adapter_source.py.txt').write_bytes(baseline.encode())
        for rep in range(3):
            with (DEST/f'process_{rep}.log').open('w',encoding='utf-8') as log:
                subprocess.run([sys.executable,str(Path(__file__).resolve()),'--worker',str(rep)],stdout=log,stderr=subprocess.STDOUT,check=True)
            print('completed process',rep,flush=True)

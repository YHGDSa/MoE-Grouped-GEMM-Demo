"""Measurement only: frozen Qwen adapter, real prefix, no new kernels."""
import argparse
from contextlib import nullcontext
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import torch
from torch.profiler import profile,ProfilerActivity,record_function
from safetensors.torch import load_file
from qwen_validation import load_real,tensor_hash
from adapters.qwen2_moe_layer import pack_and_share
from run_qwen_layer import measure,metric
from moe.counts_offsets import build_counts_offsets
from moe.routing import flatten_routing
from moe.permute import permute_tokens,unpermute_tokens
from moe.triton_grouped import segment_matmul,grouped_expert_ffn

ROOT=Path(__file__).parent
DEST=ROOT/'qwen_profile_results'
STAGES=['router_matmul','fp32_softmax_topk_cast','flat_tokens','counts_offsets',
        'stable_sort','permute','expert_gate','expert_up','expert_silu_mul',
        'expert_down','weighted_merge','shared_expert','shared_gate_mul','final_add_restore']


def staged(adapter,hidden,timed=False,annotate=False):
    """Mirror frozen forward; instrumentation is not normal-layer timing."""
    stamps=[]
    def mark():
        if timed:
            ev=torch.cuda.Event(enable_timing=True);ev.record()
            stamps.append((ev,time.perf_counter()))
    def scope(name):return record_function(name) if annotate else nullcontext()
    b,s,h=hidden.shape;x=hidden.reshape(-1,h);block=adapter.reference
    mark()
    with scope('router_matmul'):logits=block.gate(x)
    mark()
    with scope('fp32_softmax_topk_cast'):
        probs=logits.softmax(1,dtype=torch.float32)
        weights,ids=probs.topk(block.top_k,dim=-1)
        if block.norm_topk_prob:weights=weights/weights.sum(-1,keepdim=True)
        weights=weights.to(x.dtype)
    mark()
    with scope('flat_tokens'):
        flat_ids,tokens=flatten_routing(ids);flat_weights=weights.reshape(-1).contiguous()
    mark()
    with scope('counts_offsets'):counts,offsets=build_counts_offsets(flat_ids,block.num_experts)
    mark()
    with scope('stable_sort'):order=torch.argsort(flat_ids,stable=True)
    mark()
    with scope('permute'):xp=permute_tokens(x,tokens,order)
    mark()
    with scope('expert_gate'):gate=segment_matmul(xp,offsets,adapter.gate_packed)
    mark()
    with scope('expert_up'):up=segment_matmul(xp,offsets,adapter.up_packed)
    mark()
    with scope('expert_silu_mul'):act=torch.nn.functional.silu(gate)*up
    mark()
    with scope('expert_down'):yp=segment_matmul(act,offsets,adapter.down_packed)
    mark()
    with scope('weighted_merge'):
        weighted=yp*flat_weights.index_select(0,order).unsqueeze(-1)
        routed=unpermute_tokens(weighted,tokens,order,len(x))
    mark()
    with scope('shared_expert'):shared_raw=block.shared_expert(x)
    mark()
    with scope('shared_gate_mul'):shared=torch.sigmoid(block.shared_expert_gate(x))*shared_raw
    mark()
    with scope('final_add_restore'):output=(routed+shared).reshape(b,s,h)
    mark()
    if timed:
        stamps[-1][0].synchronize()
        return dict(event_ms=[stamps[j][0].elapsed_time(stamps[j+1][0]) for j in range(len(STAGES))],
                    host_submission_ms=[(stamps[j+1][1]-stamps[j][1])*1000 for j in range(len(STAGES))])
    return output,logits


@torch.no_grad()
def worker(rep):
    DEST.mkdir(exist_ok=True)
    torch.manual_seed(2035);torch.backends.cuda.matmul.allow_tf32=False
    cfg,block,attention,values,_=load_real()
    del attention,values
    adapter,sharing=pack_and_share(block)
    prefix=json.loads((ROOT/'qwen_results/prefix_manifest.json').read_text())
    frozen={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [ROOT/'adapters/qwen2_moe_layer.py',ROOT/'moe/triton_grouped.py',ROOT/'moe/counts_offsets.py']}
    result=dict(replicate=rep,pid=os.getpid(),torch=torch.__version__,cuda=torch.version.cuda,
        dtype='torch.bfloat16',scope='fixed real Qwen layer0 SparseMoeBlock',sharing=sharing,
        seed=2035,frozen=frozen,warmup=10,iters=20,rounds=4,normal_cases=[],profiles=[])
    save=lambda:(DEST/f'process_{rep}.json').write_text(json.dumps(result,indent=2))
    for t in [1,128,1024]:
        artifact=next(p for p in prefix['cases'] if p['T']==t)
        hidden=load_file(artifact['artifact'])['hidden'].cuda()
        assert tensor_hash(hidden)==artifact['hidden_sha256']
        official=block(hidden)[0];actual=adapter(hidden)[0]
        error=metric(actual,official);assert error['violations']==0
        diag=adapter.diagnose(hidden)
        counts=diag['routing'].counts.tolist();assert diag['backend']=='F'
        del diag,official,actual
        funcs={'official':lambda:block(hidden),'adapter':lambda:adapter(hidden)}
        orders=[['official','adapter'],['adapter','official'],['adapter','official'],['official','adapter']]
        timing={n:[] for n in funcs}
        for order in orders:
            for n in order:timing[n].append(measure(funcs[n]))
        result['normal_cases'].append(dict(T=t,input_sha256=artifact['hidden_sha256'],
            load_mode='real-router/uncontrolled',router_matmul_included=True,
            shared_included=True,counts=counts,backend='F',error=error,orders=orders,timing=timing))
        save();print('normal',rep,t,flush=True)
        del hidden,funcs
        gc.collect();torch.cuda.empty_cache()
    # Profiling and branch experiments only in worker 0, AFTER its normal timing.
    if rep==0:
        for t in [128,1024]:
            artifact=next(p for p in prefix['cases'] if p['T']==t)
            hidden=load_file(artifact['artifact'])['hidden'].cuda()
            diag=adapter.diagnose(hidden);counts=diag['routing'].counts.tolist()
            xp=diag['expert_input'];offsets=diag['routing'].offsets
            views=xp.split(counts)
            experts=[(view,block.experts[e]) for e,view in enumerate(views) if view.shape[0]]
            def presegmented():return torch.cat([expert(view) for view,expert in experts])
            def grouped():return grouped_expert_ffn(xp,offsets,adapter.gate_packed,adapter.up_packed,adapter.down_packed)
            branch_error=metric(presegmented(),grouped());assert branch_error['violations']==0
            stage_error=metric(staged(adapter,hidden)[0],adapter(hidden)[0]);assert stage_error['violations']==0
            del diag
            branches={'triton_grouped':grouped,'torch_presegmented':presegmented}
            branch_timing={n:[] for n in branches}
            branch_orders=[['triton_grouped','torch_presegmented'],['torch_presegmented','triton_grouped'],
                           ['torch_presegmented','triton_grouped'],['triton_grouped','torch_presegmented']]
            for order in branch_orders:
                for n in order:branch_timing[n].append(measure(branches[n]))
            for _ in range(10):staged(adapter,hidden)
            samples=[staged(adapter,hidden,timed=True) for _ in range(40)]
            with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA],record_shapes=True) as prof:
                for _ in range(3):
                    with record_function('instrumented_adapter'):staged(adapter,hidden,annotate=True)
                torch.cuda.synchronize()
            prof.export_chrome_trace(str(DEST/f'T{t}_trace.json'))
            (DEST/f'T{t}_profile.txt').write_text(prof.key_averages().table(sort_by='self_cpu_time_total',row_limit=80))
            summaries=[dict(name=e.key,count=e.count,cpu_total_us=e.cpu_time_total,
                           self_cpu_us=e.self_cpu_time_total,device_total_us=e.device_time_total)
                       for e in prof.key_averages() if e.key in STAGES or 'synchronize' in e.key.lower()]
            result['profiles'].append(dict(T=t,counts=counts,input_sha256=artifact['hidden_sha256'],
                branch_error=branch_error,stage_error=stage_error,branch_orders=branch_orders,
                branch_timing=branch_timing,stage_names=STAGES,stage_samples=samples,profiler=summaries,
                row_tile_utilization_32=t*4/(sum((c+31)//32 for c in counts)*32),
                row_tile_utilization_16_hypothetical=t*4/(sum((c+15)//16 for c in counts)*16),
                host_segmentation_cached=True))
            save();print('profile',t,flush=True)
            del hidden,xp,offsets,views,experts,branches
            gc.collect();torch.cuda.empty_cache()
    save()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--worker',type=int);args=parser.parse_args()
    if args.worker is not None:worker(args.worker)
    else:
        DEST.mkdir(exist_ok=True)
        for rep in range(3):
            with (DEST/f'process_{rep}.log').open('w',encoding='utf-8') as log:
                subprocess.run([sys.executable,str(Path(__file__).resolve()),'--worker',str(rep)],
                               stdout=log,stderr=subprocess.STDOUT,check=True)
            print('completed independent process',rep,flush=True)

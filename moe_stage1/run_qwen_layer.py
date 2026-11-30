"""Real BF16 Qwen layer0 verification: synthetic vs real-prefix inputs."""
import gc
import inspect
import json
from pathlib import Path
import statistics
import sys
import time
import torch
import transformers
from qwen_validation import load_real,create_prefix,tensor_hash,gpu_state,reference_diagnostics
from adapters.qwen2_moe_layer import pack_and_share

ROOT=Path(__file__).parent/'qwen_results'


def metric(a,b,atol=.03,rtol=.06):
    x=a.detach().cpu().double();y=b.detach().cpu().double()
    delta=(x-y).abs()
    return dict(max_abs=float(delta.max()) if delta.numel() else 0.,
                relative_l2=float((x-y).norm()/y.norm().clamp_min(1e-30)),
                violations=int((delta>atol+rtol*y.abs()).sum()),atol=atol,rtol=rtol)


def measure(fn):
    for _ in range(10):fn()
    torch.cuda.synchronize()
    a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
    events=[];wall=[]
    for _ in range(20):
        torch.cuda.synchronize();start=time.perf_counter()
        a.record();fn();b.record();b.synchronize()
        events.append(a.elapsed_time(b));wall.append((time.perf_counter()-start)*1000)
    return dict(event_ms=events,wall_ms=wall)


@torch.no_grad()
def main():
    ROOT.mkdir(exist_ok=True)
    assert transformers.__version__=='4.40.2'
    torch.manual_seed(2034);torch.backends.cuda.matmul.allow_tf32=False
    report=dict(torch=torch.__version__,cuda=torch.version.cuda,transformers=transformers.__version__,
        dtype='torch.bfloat16',seed=2034,scope='Qwen2MoeSparseMoeBlock only',
        router_matmul_included=True,shared_expert_included=True,autocast=False,
        warmup=10,iters=20,rounds=4,cases=[],startup=gpu_state())
    def save():(ROOT/'results.json').write_text(json.dumps(report,indent=2))
    cfg,block,attention,prefix_values,manifest=load_real()
    (ROOT/'weight_manifest.json').write_text(json.dumps(manifest,indent=2))
    print('195 real BF16 tensors verified',manifest['mlp_bytes'],manifest['prefix_bytes'],flush=True)
    hidden,prefix_manifest=create_prefix(cfg,attention,prefix_values,ROOT)
    (ROOT/'prefix_manifest.json').write_text(json.dumps(prefix_manifest,indent=2))
    del attention,prefix_values
    gc.collect();torch.cuda.empty_cache()
    adapter,sharing=pack_and_share(block)
    report['sharing']=sharing
    report['packed_weights']={name:dict(shape=list(getattr(adapter,name).shape),sha256=tensor_hash(getattr(adapter,name))) for name in ['gate_packed','up_packed','down_packed']}
    report['resident']=gpu_state();save()
    for t in [1,128,1024,1025]:
        for label in ['real_weights/synthetic_hidden','real_weights/real_prefix_hidden']:
            if torch.cuda.mem_get_info()[0]<512*1024**2:
                report['blocked']=dict(T=t,label=label,reason='less than 512 MiB free before case');save();return 2
            x=(torch.randn(1,t,cfg.hidden_size,dtype=torch.bfloat16) if 'synthetic' in label else hidden[t]).cuda()
            input_path=ROOT/f"{'synthetic' if 'synthetic' in label else 'real'}_T{t}.safetensors"
            from safetensors.torch import save_file
            save_file({'hidden':x.cpu()},str(input_path))
            row=dict(T=t,N=t*4,label=label,load_mode='real-router/uncontrolled',
                     input_sha256=tensor_hash(x),input_artifact=str(input_path),errors={},exact={})
            ref,router_logits=block(x)
            rd=reference_diagnostics(block,x);ad=adapter.diagnose(x)
            out,out_logits=adapter(x)
            row['backend']=ad['backend'];row['counts']=ad['routing'].counts.tolist()
            for name in ['logits','probabilities','weights_fp32','weights']:
                row['exact'][name]=torch.equal(ad[name],rd[name])
                row['errors'][name]=metric(ad[name],rd[name],0,0)
            row['exact']['IDs']=torch.equal(ad['routing'].topk_ids,rd['ids'])
            row['exact']['normal_router_logits']=torch.equal(out_logits,router_logits)
            integer=[0]*cfg.num_experts
            for e in rd['ids'].flatten().tolist():integer[e]+=1
            offsets=[0]
            for n in integer:offsets.append(offsets[-1]+n)
            row['exact']['counts']=row['counts']==integer
            row['exact']['offsets']=ad['routing'].offsets.tolist()==offsets
            order=torch.argsort(rd['ids'].cpu().flatten(),stable=True)
            row['exact']['stable_sort']=torch.equal(ad['routing'].sort_idx.cpu(),order)
            inverse=ad['routing'].materialize_inverse()
            row['exact']['inverse']=torch.equal(ad['routing'].sort_idx[inverse],torch.arange(t*4,device='cuda'))
            row['errors']['experts_sorted']=metric(ad['experts_sorted'],rd['experts_flat'].index_select(0,ad['routing'].sort_idx))
            for name in ['routed','shared_raw','shared_gate','shared','output']:
                row['errors'][name]=metric(ad[name],rd[name])
            row['errors']['normal_forward']=metric(out,ref)
            row['errors']['reference_diagnostic_vs_official']=metric(rd['output'],ref)
            row['passed']=all(row['exact'].values()) and all(err['violations']==0 for err in row['errors'].values())
            del ref,router_logits,rd,ad,out,out_logits,inverse
            gc.collect();torch.cuda.empty_cache()
            row['memory']={}
            funcs={'official':lambda:block(x),'adapter':lambda:adapter(x)}
            for name,fn in funcs.items():
                for _ in range(2):fn()
                torch.cuda.synchronize();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
                before=gpu_state();fn();torch.cuda.synchronize();after=gpu_state()
                after['nvidia_used_delta_MiB']=int(after['nvidia_smi'].split(',')[0])-int(before['nvidia_smi'].split(',')[0])
                row['memory'][name]=dict(before=before,after=after)
            row['timing']={name:[] for name in funcs}
            row['orders']=[['official','adapter'],['adapter','official'],['adapter','official'],['official','adapter']]
            for order_names in row['orders']:
                for name in order_names:row['timing'][name].append(measure(funcs[name]))
            report['cases'].append(row);save()
            print(t,label,'backend',row['backend'],'passed',row['passed'],
                  'violations',{n:e['violations'] for n,e in row['errors'].items()},
                  'latency',{n:round(statistics.median(statistics.median(q['event_ms']) for q in runs),4) for n,runs in row['timing'].items()},flush=True)
            del x,funcs,fn
            gc.collect();torch.cuda.empty_cache()
    report['all_passed']=all(c['passed'] for c in report['cases']);save()
    return 0 if report['all_passed'] else 1


if __name__=='__main__':sys.exit(main())

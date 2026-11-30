"""CPU audit plus CPU-range -> launch correlation -> GPU-kernel attribution."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import statistics as s
ROOT=Path(__file__).parent;DEST=ROOT/'qwen_profile_results'
reports=[json.loads((DEST/f'process_{j}.json').read_text()) for j in range(3)]
assert len({r['pid'] for r in reports})==3
assert all(len(r['normal_cases'])==3 and r['sharing']['all_shared'] for r in reports)
assert all(r['sharing']['alias_checks']==180 for r in reports)
for r in reports:
    for path,h in r['frozen'].items():assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==h
prefix=json.loads((ROOT/'qwen_results/prefix_manifest.json').read_text())
accepted_cases=json.loads((ROOT/'qwen_results/results.json').read_text())['cases']
audit=dict(pids=[r['pid'] for r in reports],normal_paired_samples=1440,
           branch_paired_samples=320,stage_vectors=80,normal=[],traces=[])
for j,t in enumerate([1,128,1024]):
    cases=[r['normal_cases'][j] for r in reports]
    artifact=next(c for c in prefix['cases'] if c['T']==t)
    old=next(c for c in accepted_cases if c['T']==t and c['label']=='real_weights/real_prefix_hidden')
    assert all(c['T']==t and c['counts']==cases[0]['counts'] and c['input_sha256']==cases[0]['input_sha256'] for c in cases)
    assert cases[0]['input_sha256']==artifact['hidden_sha256'] and cases[0]['counts']==old['counts']
    row=dict(T=t,counts=cases[0]['counts'],processes=[])
    for r,c in zip(reports,cases):
        assert sum(c['counts'])==t*4 and c['backend']=='F' and c['error']['violations']==0
        assert math.isfinite(c['error']['max_abs']) and math.isfinite(c['error']['relative_l2'])
        assert c['router_matmul_included'] and c['shared_included']
        assert c['load_mode']=='real-router/uncontrolled'
        assert Counter(tuple(o) for o in c['orders'])==Counter({('official','adapter'):2,('adapter','official'):2})
        vals={}
        for n,runs in c['timing'].items():
            assert len(runs)==4
            vals[n]={}
            for metric in ['event_ms','wall_ms']:
                for q in runs:assert len(q[metric])==20 and all(math.isfinite(v) and v>0 for v in q[metric])
                vals[n][metric]=s.median(s.median(q[metric]) for q in runs)
        row['processes'].append(dict(pid=r['pid'],medians=vals))
    audit['normal'].append(row)
for c in reports[0]['profiles']:
    normal=next(n for n in reports[0]['normal_cases'] if n['T']==c['T'])
    assert c['counts']==normal['counts'] and c['input_sha256']==normal['input_sha256']
    for bm,field in [(32,'row_tile_utilization_32'),(16,'row_tile_utilization_16_hypothetical')]:
        assert c[field]==c['T']*4/(sum((n+bm-1)//bm for n in c['counts'])*bm)
    assert c['host_segmentation_cached'] and c['branch_error']['violations']==c['stage_error']['violations']==0
    assert Counter(tuple(o) for o in c['branch_orders'])==Counter({('triton_grouped','torch_presegmented'):2,('torch_presegmented','triton_grouped'):2})
    assert all(math.isfinite(c[name][metric]) for name in ['branch_error','stage_error'] for metric in ['max_abs','relative_l2'])
    assert len(c['stage_samples'])==40
    for q in c['stage_samples']:
        for metric in ['event_ms','host_submission_ms']:
            assert len(q[metric])==len(c['stage_names']) and all(math.isfinite(v) and v>=0 for v in q[metric])
    for runs in c['branch_timing'].values():
        assert len(runs)==4
        for q in runs:
            for metric in ['event_ms','wall_ms']:assert len(q[metric])==20 and all(math.isfinite(v) and v>0 for v in q[metric])
    trace=json.loads((DEST/f"T{c['T']}_trace.json").read_text())['traceEvents']
    kernel_events=[ev for ev in trace if ev.get('cat')=='kernel']
    launch_names={'cudaLaunchKernel','cuLaunchKernel','cuLaunchKernelEx','cudaLaunchKernelExC'}
    stages=[]
    for stage in c['stage_names']:
        regions=[ev for ev in trace if ev.get('cat')=='user_annotation' and ev.get('name')==stage]
        assert len(regions)==3
        inside=[ev for ev in trace if any(ev.get('pid')==reg['pid'] and ev.get('tid')==reg['tid']
                    and reg['ts']<=ev.get('ts',-1) and ev.get('ts',-1)+ev.get('dur',0)<=reg['ts']+reg['dur'] for reg in regions)]
        launches=[ev for ev in inside if ev.get('name') in launch_names]
        correlations={ev.get('args',{}).get('correlation') for ev in launches}
        kernels=[ev for ev in kernel_events if ev.get('args',{}).get('correlation') in correlations]
        all_correlations={ev.get('args',{}).get('correlation') for ev in inside if 'correlation' in ev.get('args',{})}
        transfers=[ev for ev in trace if ev.get('cat') in ['gpu_memcpy','gpu_memset']
                   and ev.get('args',{}).get('correlation') in all_correlations]
        assert kernels,(c['T'],stage,correlations)
        assert len(kernels)==len(launches),(c['T'],stage,len(kernels),len(launches))
        stages.append(dict(stage=stage,cpu_region_total_us=sum(ev['dur'] for ev in regions),
            launch_count=len(launches),kernel_count=len(kernels),gpu_kernel_total_us=sum(ev['dur'] for ev in kernels),
            gpu_transfer_total_us=sum(ev['dur'] for ev in transfers),
            gpu_activity_total_us=sum(ev['dur'] for ev in kernels+transfers),
            kernel_names=sorted({ev['name'] for ev in kernels}),
            stream_sync_count=sum(ev.get('name')=='cudaStreamSynchronize' for ev in inside),
            item_count=sum(ev.get('name')=='aten::item' for ev in inside)))
    audit['traces'].append(dict(T=c['T'],calls=3,stages=stages))
# Accepted files are read only; no normal-layer timing source was modified.
manifest=json.loads((ROOT/'qwen_results/delivery_manifest.json').read_text())
project=ROOT.parent
bad=[name for name,h in manifest.items() if hashlib.sha256((project/name).read_bytes()).hexdigest()!=h]
assert not bad,bad
audit['accepted_delivery_entries']=len(manifest);audit['accepted_delivery_mismatches']=bad
(DEST/'audit.json').write_text(json.dumps(audit,indent=2))
print('PASS: 3 PIDs; 1440 normal + 320 branch paired samples; 80 stage vectors; correlated CPU/CUDA traces; accepted files unchanged')
for tr in audit['traces']:
    print(tr['T'],{q['stage']:round(q['gpu_kernel_total_us']/3000,4) for q in tr['stages']})

import hashlib,json,math,re
from pathlib import Path
import statistics as s
ROOT=Path(__file__).parent;DEST=ROOT/'bm_results'
reports=[json.loads((DEST/f'process_{j}.json').read_text()) for j in range(3)]
assert len({r['pid'] for r in reports})==3
assert all(len(r['cases'])==3 and r['sharing']['all_shared'] for r in reports)
assert len(reports[0]['validation'])==8
for r in reports:
    for v in r['validation']:
        assert v['backend']==('F' if v['T']<=1024 else 'D')
        assert all(e['violations']==0 and math.isfinite(e['max_abs']) and math.isfinite(e['relative_l2']) for e in v['errors'].values())
out=dict(pids=[r['pid'] for r in reports],normal_and_FFN_paired_samples=2880,cases=[],traces=[])
for j,t in enumerate([1,128,1024]):
    rows=[r['cases'][j] for r in reports]
    assert all(c['T']==t and c['counts']==rows[0]['counts'] and c['input_sha256']==rows[0]['input_sha256'] for c in rows)
    row=dict(T=t,processes=[])
    for r,c in zip(reports,rows):
        assert sum(c['counts'])==t*4
        for bm in [32,16]:assert c['grid'][str(bm)]==t*4//bm+60
        for pos in range(4):assert len({o[pos] for o in c['orders']})==4
        assert len({(o[k],o[k+1]) for o in c['orders'] for k in range(3)})==12
        med={}
        for name,runs in c['timing'].items():
            assert len(runs)==4
            med[name]={}
            for metric in ['event_ms','wall_ms']:
                for q in runs:assert len(q[metric])==20 and all(math.isfinite(v) and v>0 for v in q[metric])
                med[name][metric]=s.median(s.median(q[metric]) for q in runs)
        row['processes'].append(dict(pid=r['pid'],medians=med,
            layer_gain={m:1-med['layer16'][m]/med['layer32'][m] for m in ['event_ms','wall_ms']}))
    out['cases'].append(row)
for q in reports[0]['resources']:
    assert q['BN']==64 and q['BK']==32 and q['num_warps']==4 and q['num_stages']==3
    assert q['grid'][0]==q['N']//q['BM']+q['E']
    assert q['n_regs']>0 and q['shared_bytes']>=0
for t in [128,1024]:
    trace=json.loads((DEST/f'T{t}_trace.json').read_text())['traceEvents'];rows=[]
    for bm in [32,16]:
        for name in ['gate','up','down']:
            regs=[e for e in trace if e.get('cat')=='user_annotation' and e.get('name')==f'BM{bm}_{name}']
            assert len(regs)==3
            launches=[e for e in trace if e.get('name') in ['cuLaunchKernel','cuLaunchKernelEx','cudaLaunchKernel']
                      and any(e.get('pid')==r['pid'] and e.get('tid')==r['tid'] and r['ts']<=e.get('ts',-1)
                              and e.get('ts',-1)+e.get('dur',0)<=r['ts']+r['dur'] for r in regs)]
            corr={e['args']['correlation'] for e in launches}
            kernels=[e for e in trace if e.get('cat')=='kernel' and e.get('args',{}).get('correlation') in corr]
            assert len(launches)==len(kernels)==3
            rows.append(dict(BM=bm,projection=name,gpu_kernel_mean_ms=sum(e['dur'] for e in kernels)/3000))
    out['traces'].append(dict(T=t,rows=rows))
old=json.loads((ROOT/'qwen_results/delivery_manifest.json').read_text())
assert hashlib.sha256((DEST/'accepted_adapter_source.py.txt').read_bytes()).hexdigest()==old['moe_stage1/adapters/qwen2_moe_layer.py']
out['historical_differences']=[name for name,h in old.items() if hashlib.sha256((ROOT.parent/name).read_bytes()).hexdigest()!=h]
assert out['historical_differences']==['moe_stage1/adapters/qwen2_moe_layer.py']
testlog=(ROOT/'bm_regression.log').read_text();assert '366 passed' in testlog
out['regression_summary']=testlog.strip().splitlines()[-1]
(DEST/'audit.json').write_text(json.dumps(out,indent=2))
print('PASS: 3 processes, 2880 paired samples, fixed compile settings, trace correlation, only declared adapter injection changed')
for c in out['cases']:print(c['T'],[(round(p['layer_gain']['event_ms']*100,2),round(p['layer_gain']['wall_ms']*100,2)) for p in c['processes']])

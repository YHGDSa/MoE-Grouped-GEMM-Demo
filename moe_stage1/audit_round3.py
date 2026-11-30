"""Check raw sample sizes, trace-local synchronization and frozen source hashes."""
import hashlib
import json
from pathlib import Path
root=Path(__file__).parent
r=json.loads((root/'round3_results/results.json').read_text())
assert len(r['cases'])==4
for name,expected in r['frozen_sha256'].items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==expected
rows=[]
for case in r['cases']:
    assert len(case['counts'])==32 and sum(case['counts'])==2048
    assert case['offsets']==[sum(case['counts'][:j]) for j in range(33)]
    assert sorted(case['sort_idx'])==list(range(2048))
    for scope in ('layer','layout'):
        for runs in case[scope].values():
            assert len(runs)==3
            for run in runs:
                for metric in ('event_ms','wall_ms'):
                    assert len(run[metric])==40 and all(x>0 for x in run[metric])
    key=case['dtype'].split('.')[-1]+'_'+case['mode']
    for v in 'ABC':
        trace=json.loads((root/'round3_results'/(key+'_'+v+'_trace.json')).read_text())['traceEvents']
        for scope in ('production_layer_','isolated_layout_'):
            regions=[ev for ev in trace if ev.get('name')==scope+v and ev.get('ph')=='X'
                     and ev.get('cat')=='user_annotation']
            assert len(regions)==3
            counts={}
            for ev in trace:
                if any(ev.get('tid')==reg['tid'] and reg['ts']<=ev.get('ts',-1)
                       and ev.get('ts',-1)+ev.get('dur',0)<=reg['ts']+reg['dur']
                       for reg in regions):
                    name=ev.get('name')
                    if name in ('aten::item','aten::_local_scalar_dense','cudaStreamSynchronize'):
                        counts[name]=counts.get(name,0)+1
            expected={'A':(9,12),'B':(3,6),'C':(0,0)}[v]
            assert counts.get('aten::item',0)==expected[0],(key,v,scope,counts)
            assert counts.get('cudaStreamSynchronize',0)==expected[1],(key,v,scope,counts)
            rows.append(dict(case=key,variant=v,scope=scope,counts=counts))
(root/'round3_results/audit.json').write_text(json.dumps(rows,indent=2))
print('PASS: frozen hashes, 3360 paired samples, 24 trace regions (3 calls each)')

import json
from pathlib import Path
from collections import Counter
root=Path(__file__).parent/'round4_results'
r=json.loads((root/'results.json').read_text());assert len(r['cases'])==8
evidence=[]
for c in r['cases']:
    assert len(c['counts'])==32 and sum(c['counts'])==c['T']*2
    orders=c['orders'];assert all(Counter(o)==Counter(['A','C','D','per_expert']) for o in orders)
    for slot in range(4):assert len({o[slot] for o in orders})==4
    assert len(set((o[j],o[j+1]) for o in orders for j in range(3)))==12
    for scope in ('layer','sort_inverse_local'):
        for runs in c[scope].values():
            assert len(runs)==4
            for q in runs:
                for metric in ('event_ms','wall_ms'):
                    assert len(q[metric])==40 and all(x>0 for x in q[metric])
    assert len(c['stage_samples_ms'])==40 and all(len(q)==10 for q in c['stage_samples_ms'])
    key=f"{c['T']}_{c['dtype']}_{c['mode']}".replace('torch.','')
    events=json.loads((root/(key+'_trace.json')).read_text())['traceEvents']
    counts={}
    for v in ['A','C','D']:
        regs=[ev for ev in events if ev.get('cat')=='user_annotation' and ev.get('name')=='whole_'+v]
        assert len(regs)==3
        vals={n:sum(ev.get('name')==n and any(ev.get('tid')==reg['tid'] and reg['ts']<=ev.get('ts',-1)<reg['ts']+reg['dur'] for reg in regs) for ev in events)
              for n in ['aten::index_put_','aten::item','cudaStreamSynchronize']}
        assert vals=={'aten::index_put_':0 if v=='D' else 3,
                      'aten::item':9 if v=='A' else 0,
                      'cudaStreamSynchronize':12 if v=='A' else 0}
        counts[v]=vals
    evidence.append(dict(case=key,trace_counts=counts))
(root/'audit.json').write_text(json.dumps(evidence,indent=2))
print('PASS: 7680 paired samples, 320 stage vectors, balanced orders, 8 traces')

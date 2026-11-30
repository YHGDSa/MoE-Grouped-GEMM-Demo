import json
import math
import statistics as s
from pathlib import Path
root=Path(__file__).parent/'round7_results'
r=[json.loads((root/f'process_{j}.json').read_text()) for j in range(3)]
assert len({p['pid'] for p in r})==3
assert all(p['seed']==2033 and len(p['cases'])==5 for p in r)
audit=[]
for index in range(5):
    rows=[p['cases'][index] for p in r]
    assert all(c['counts']==rows[0]['counts'] for c in rows)
    summary=dict(T=rows[0]['T'],dtype=rows[0]['dtype'],mode=rows[0]['mode'],
                 router_matmul_included=rows[0]['router_matmul_included'],counts=rows[0]['counts'],processes=[])
    for p,c in zip(r,rows):
        assert c['backend']=='F' and sum(c['counts'])==c['T']*2 and len(c['counts'])==32
        assert c['router_matmul_included']==c['mode'].startswith('real-router')
        assert c['independent_error']['violations']==c['layer_error']['violations']==0
        for slot in range(4):assert len({o[slot] for o in c['orders']})==4
        assert len(set((o[j],o[j+1]) for o in c['orders'] for j in range(3)))==12
        medians={}
        for name,runs in c['layer'].items():
            assert len(runs)==4
            medians[name]={}
            for metric in ['event_ms','wall_ms']:
                for q in runs:assert len(q[metric])==40 and all(math.isfinite(x) and x>0 for x in q[metric])
                medians[name][metric]=s.median(s.median(q[metric]) for q in runs)
        summary['processes'].append(dict(pid=p['pid'],medians=medians,
            gain_over_D={m:1-medians['candidate'][m]/medians['D'][m] for m in ['event_ms','wall_ms']},
            gain_over_A={m:1-medians['candidate'][m]/medians['A'][m] for m in ['event_ms','wall_ms']}))
    audit.append(summary)
(root/'audit.json').write_text(json.dumps(dict(pids=[p['pid'] for p in r],paired_samples=9600,cases=audit),indent=2))
print('PASS: 3 independent PIDs, reproducible counts, 9600 paired samples, balanced orders, correct router labels')
for a in audit:print(a['T'],a['dtype'],a['mode'], 'D event/wall gains',[(round(p['gain_over_D']['event_ms']*100,2),round(p['gain_over_D']['wall_ms']*100,2)) for p in a['processes']])

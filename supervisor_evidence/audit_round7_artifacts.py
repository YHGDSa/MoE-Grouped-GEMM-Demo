"""Independent read-only audit of candidate multi-process delivery evidence."""
import hashlib
import json
import math
import statistics as st
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
base=ROOT/'moe_stage1/round7_results'
records=[json.loads((base/f'process_{j}.json').read_text()) for j in range(3)]
assert len({r['pid'] for r in records})==3
assert [r['replicate'] for r in records]==[0,1,2]
assert all(r['seed']==2033 and len(r['cases'])==5 for r in records)
summary=[];pairs=0
for index in range(5):
    rows=[r['cases'][index] for r in records]
    assert all(c['counts']==rows[0]['counts'] for c in rows)
    result=dict(shape=rows[0]['shape'],dtype=rows[0]['dtype'],mode=rows[0]['mode'],processes=[])
    for r,c in zip(records,rows):
        assert c['backend']=='F' and sum(c['counts'])==c['T']*2 and len(c['counts'])==32
        assert c['router_matmul_included']==c['mode'].startswith('real-router')
        assert c['independent_error']['violations']==c['layer_error']['violations']==0
        orders=c['orders'];assert len(orders)==4
        for o in orders:assert Counter(o)==Counter(['A','D','candidate','per_expert'])
        for j in range(4):assert len({o[j] for o in orders})==4
        assert Counter((o[j],o[j+1]) for o in orders for j in range(3))==Counter((a,b) for a in orders[0] for b in orders[0] if a!=b)
        med={}
        for name,runs in c['layer'].items():
            assert len(runs)==4
            for q in runs:
                assert len(q['event_ms'])==len(q['wall_ms'])==40
                assert all(math.isfinite(x) and x>0 for m in ('event_ms','wall_ms') for x in q[m])
                pairs+=40
            med[name]={m:st.median(st.median(q[m]) for q in runs) for m in ('event_ms','wall_ms')}
        gains={m:100*(1-med['candidate'][m]/med['D'][m]) for m in ('event_ms','wall_ms')}
        assert all(v>0 for v in gains.values())
        result['processes'].append(dict(pid=r['pid'],medians=med,gain_percent_over_D=gains))
    summary.append(result)
assert pairs==9600
old=json.loads((ROOT/'supervisor_evidence/stage2-audit-results.json').read_text())
for name in ('moe/triton_grouped.py','moe/reference.py','moe/routing.py','moe/permute.py','moe/grouped.py'):
    key='moe_stage1/'+name
    expected=next(v for k,v in old['hashes'].items() if k.replace(chr(92),'/')==key)
    assert hashlib.sha256((ROOT/key).read_bytes()).hexdigest()==expected,name
out=dict(pids=[r['pid'] for r in records],paired_samples=pairs,cases=summary)
(ROOT/'supervisor_evidence/round7-artifact-audit.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
# Pin the reviewed source and the specific evidence files without modifying them.
source=list((ROOT/'moe_stage1').rglob('*.py'))
evidence=[ROOT/'moe_stage1/ROUND7_OPT_IN.md',*[base/f'process_{j}.json' for j in range(3)],base/'audit.json']
manifest={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in source+evidence if '__pycache__' not in p.parts}
(ROOT/'supervisor_evidence/round7-accepted-manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print('PASS: 3 distinct PIDs, 9600 paired samples, balanced orders, counts, labels, errors and median gains')
for c in summary:print(c['shape'][0],c['dtype'],c['mode'],[q['gain_percent_over_D'] for q in c['processes']])

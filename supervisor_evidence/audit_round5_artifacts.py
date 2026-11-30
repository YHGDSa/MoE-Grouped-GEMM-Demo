"""Read-only verification of E artifacts; preserve the submitted audit/results."""
import hashlib
import json
import math
import statistics as st
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
base=ROOT/'moe_stage1/round5_results'
r=json.loads((base/'results.json').read_text())
old=json.loads((ROOT/'supervisor_evidence/stage2-audit-results.json').read_text())
for name in ('moe/triton_grouped.py','moe/reference.py','moe/routing.py','moe/permute.py','moe/grouped.py'):
    key='moe_stage1/'+name
    expected=next(v for k,v in old['hashes'].items() if k.replace(chr(92),'/')==key)
    assert hashlib.sha256((ROOT/key).read_bytes()).hexdigest()==expected,name
assert len(r['cases'])==8
summary=[];pairs=0
for c in r['cases']:
    assert len(c['counts'])==32 and sum(c['counts'])==c['T']*2
    orders=c['orders'];assert len(orders)==4
    for o in orders:assert Counter(o)==Counter(['A','D','E','per_expert'])
    for j in range(4):assert len({o[j] for o in orders})==4
    assert Counter((o[j],o[j+1]) for o in orders for j in range(3))==Counter((a,b) for a in orders[0] for b in orders[0] if a!=b)
    for scope in ('layer','permute'):
        for runs in c[scope].values():
            assert len(runs)==4
            for q in runs:
                assert len(q['event_ms'])==len(q['wall_ms'])==40
                assert all(math.isfinite(v) and v>0 for m in ('event_ms','wall_ms') for v in q[m])
                pairs+=40
    assert c['layer_error']['violations']==c['independent_error']['violations']==0
    med={name:{m:[st.median(q[m]) for q in runs] for m in ('event_ms','wall_ms')} for name,runs in c['layer'].items()}
    gain=100*(1-st.median(med['E']['event_ms'])/st.median(med['D']['event_ms']))
    separated={m:max(med['E'][m])<min(med['D'][m]) for m in ('event_ms','wall_ms')}
    key=f"{c['T']}_{c['dtype']}_{c['mode']}".replace('torch.','')
    events=json.loads((base/(key+'_trace.json')).read_text())['traceEvents']
    trace={}
    for scope in ('permute','whole'):
        trace[scope]={}
        for v in ('D','E'):
            regs=[q for q in events if q.get('ph')=='X' and q.get('cat')=='user_annotation' and q.get('name')==scope+'_'+v]
            assert len(regs)==3
            inside=[q for q in events if any(q.get('pid')==p.get('pid') and q.get('tid')==p.get('tid') and p['ts']<=q.get('ts',-1) and q.get('ts',-1)+q.get('dur',0)<=p['ts']+p['dur'] for p in regs)]
            launches=sum(q.get('name') in ('cudaLaunchKernel','cuLaunchKernel','cuLaunchKernelEx','cudaLaunchKernelExC') for q in inside)
            alloc=[q['args']['Bytes'] for q in inside if q.get('name')=='[memory]' and q.get('args',{}).get('Device Type')==1 and q['args']['Bytes']>0]
            trace[scope][v]=dict(launches=launches,allocation_count=len(alloc),allocated_bytes=sum(alloc))
        a,b=trace[scope]['D'],trace[scope]['E']
        assert a['launches']-b['launches']==3
        assert a['allocation_count']-b['allocation_count']==3
        assert a['allocated_bytes']-b['allocated_bytes']==3*c['T']*2*8
    assert trace['permute']['D']['launches']==6 and trace['permute']['E']['launches']==3
    summary.append(dict(case=key,gain_percent=gain,ranges_separate=separated,trace=trace,medians=med,independent_error=c['independent_error']))
assert pairs==7680
result=dict(paired_samples=pairs,regressions=sum(q['gain_percent']<0 for q in summary),
            ranges_both_separate=sum(all(q['ranges_separate'].values()) for q in summary),cases=summary)
(ROOT/'supervisor_evidence/round5-artifact-audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print('PASS: frozen sources, 7680 paired samples, balanced order, zero error violations, eight trace allocation/launch checks')
for q in summary:print(q['case'],round(q['gain_percent'],3),q['ranges_separate'])
print('Regression / both ranges separate:',result['regressions'],result['ranges_both_separate'])

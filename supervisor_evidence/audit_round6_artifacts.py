"""Independent read-only review of F samples and allocator/runtime traces."""
import hashlib
import json
import math
import statistics as st
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
base=ROOT/'moe_stage1/round6_results'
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
    assert c['offsets']==[sum(c['counts'][:j]) for j in range(33)]
    orders=c['orders'];assert len(orders)==4
    for o in orders:assert Counter(o)==Counter(['A','D','F','per_expert'])
    for j in range(4):assert len({o[j] for o in orders})==4
    assert Counter((o[j],o[j+1]) for o in orders for j in range(3))==Counter((a,b) for a in orders[0] for b in orders[0] if a!=b)
    for scope in ('layer','counts_offsets'):
        for runs in c[scope].values():
            assert len(runs)==4
            for q in runs:
                assert len(q['event_ms'])==len(q['wall_ms'])==40
                assert all(math.isfinite(v) and v>0 for m in ('event_ms','wall_ms') for v in q[m])
                pairs+=40
    assert c['layer_error']['violations']==c['independent_error']['violations']==0
    med={name:{m:[st.median(q[m]) for q in runs] for m in ('event_ms','wall_ms')} for name,runs in c['layer'].items()}
    gain=100*(1-st.median(med['F']['event_ms'])/st.median(med['D']['event_ms']))
    separated={m:max(med['F'][m])<min(med['D'][m]) for m in ('event_ms','wall_ms')}
    wins={m:all(a<b for a,b in zip(med['F'][m],med['D'][m])) for m in ('event_ms','wall_ms')}
    key=f"{c['T']}_{c['dtype']}_{c['mode']}".replace('torch.','')
    events=json.loads((base/(key+'_trace.json')).read_text())['traceEvents']
    trace={}
    for scope in ('counts_offsets','whole'):
        trace[scope]={}
        for v in ('D','F'):
            regs=[q for q in events if q.get('ph')=='X' and q.get('cat')=='user_annotation' and q.get('name')==scope+'_'+v]
            assert len(regs)==3
            inside=[q for q in events if any(q.get('pid')==p.get('pid') and q.get('tid')==p.get('tid') and p['ts']<=q.get('ts',-1) and q.get('ts',-1)+q.get('dur',0)<=p['ts']+p['dur'] for p in regs)]
            launches=sum(q.get('name') in ('cudaLaunchKernel','cuLaunchKernel','cuLaunchKernelEx','cudaLaunchKernelExC') for q in inside)
            alloc=[q['args']['Bytes'] for q in inside if q.get('name')=='[memory]' and q.get('args',{}).get('Device Type')==1 and q['args']['Bytes']>0]
            sync=Counter(q.get('name') for q in inside if q.get('name') in ('aten::item','cudaStreamSynchronize'))
            assert not sync
            trace[scope][v]=dict(launches=launches,allocation_count=len(alloc),allocated_bytes=sum(alloc))
        a,b=trace[scope]['D'],trace[scope]['F']
        assert a['launches']-b['launches']==18
        assert a['allocation_count']-b['allocation_count']==12
        assert a['allocated_bytes']-b['allocated_bytes']==3*(18944 if c['T']==1024 else 4608)
    assert trace['counts_offsets']['D']['launches']==21 and trace['counts_offsets']['F']['launches']==3
    assert trace['counts_offsets']['D']['allocation_count']==18 and trace['counts_offsets']['F']['allocation_count']==6
    summary.append(dict(case=key,gain_percent=gain,ranges_separate=separated,all_rounds_improve=wins,trace=trace,medians=med))
assert pairs==7680
result=dict(paired_samples=pairs,all_configs_all_rounds_improve=all(all(q['all_rounds_improve'].values()) for q in summary),
            ranges_both_separate=sum(all(q['ranges_separate'].values()) for q in summary),cases=summary)
(ROOT/'supervisor_evidence/round6-artifact-audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print('PASS: frozen sources, 7680 samples, offsets, balanced order, error checks, eight allocation/launch/sync traces')
for q in summary:print(q['case'],round(q['gain_percent'],3),q['ranges_separate'],q['all_rounds_improve'])
print('All rounds improve / both ranges separate:',result['all_configs_all_rounds_improve'],result['ranges_both_separate'])

"""Read-only audit of supplied round4 artifacts; writes separate review summary."""
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
import statistics as st

ROOT=Path(__file__).resolve().parents[1]
base=ROOT/'moe_stage1/round4_results'
report=json.loads((base/'results.json').read_text())
prior=json.loads((ROOT/'supervisor_evidence/stage2-audit-results.json').read_text())
for name in ('moe/triton_grouped.py','moe/reference.py','moe/routing.py','moe/permute.py','moe/grouped.py'):
    key='moe_stage1/'+name
    expected=next(v for k,v in prior['hashes'].items() if k.replace(chr(92),'/')==key)
    assert hashlib.sha256((ROOT/key).read_bytes()).hexdigest()==expected,name
assert len(report['cases'])==8
summary=[];sample_count=0
for c in report['cases']:
    assert len(c['counts'])==32 and sum(c['counts'])==c['T']*2
    orders=c['orders']
    assert len(orders)==4
    for order in orders:assert Counter(order)==Counter(['A','C','D','per_expert'])
    for j in range(4):assert len({order[j] for order in orders})==4
    assert Counter((order[j],order[j+1]) for order in orders for j in range(3))==Counter((a,b) for a in orders[0] for b in orders[0] if a!=b)
    for scope in ('layer','sort_inverse_local'):
        for rounds in c[scope].values():
            assert len(rounds)==4
            for r in rounds:
                assert len(r['event_ms'])==len(r['wall_ms'])==40
                assert all(math.isfinite(x) and x>0 for metric in ('event_ms','wall_ms') for x in r[metric])
                sample_count+=40
    assert len(c['stage_samples_ms'])==40
    assert all(len(row)==10 and all(math.isfinite(x) and x>=0 for x in row) for row in c['stage_samples_ms'])
    med={name:{metric:[st.median(r[metric]) for r in rounds] for metric in ('event_ms','wall_ms')} for name,rounds in c['layer'].items()}
    separated={metric:max(med['D'][metric])<min(med['C'][metric]) for metric in ('event_ms','wall_ms')}
    key=f"{c['T']}_{c['dtype']}_{c['mode']}".replace('torch.','')
    events=json.loads((base/(key+'_trace.json')).read_text())['traceEvents']
    trace_counts={}
    for v in ('A','C','D'):
        regs=[q for q in events if q.get('cat')=='user_annotation' and q.get('ph')=='X' and q.get('name')=='whole_'+v]
        assert len(regs)==3
        names=('aten::index_put_','aten::item','cudaStreamSynchronize')
        counts=Counter(q.get('name') for q in events if q.get('ph')=='X' and q.get('name') in names and any(q.get('pid')==p.get('pid') and q.get('tid')==p.get('tid') and p['ts']<=q['ts'] and q['ts']+q.get('dur',0)<=p['ts']+p['dur'] for p in regs))
        assert [counts[n] for n in names]==([3,9,12] if v=='A' else [3,0,0] if v=='C' else [0,0,0])
        trace_counts[v]=dict(counts)
    local={name:st.median(st.median(r['event_ms']) for r in rounds) for name,rounds in c['sort_inverse_local'].items()}
    gain=100*(1-st.median(med['D']['event_ms'])/st.median(med['C']['event_ms']))
    summary.append(dict(case=key,layer_round_medians=med,event_gain_percent=gain,
                        local_saved_ms=local['C']-local['D'],ranges_separate=separated,trace_counts=trace_counts,
                        stage_medians={name:st.median(row[j] for row in c['stage_samples_ms']) for j,name in enumerate(c['stage_names'])}))
assert sample_count==7680
result=dict(paired_sample_count=sample_count,frozen_source_matches_prior_review=True,cases=summary)
(ROOT/'supervisor_evidence/round4-artifact-audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print('PASS: frozen production sources, 7680 paired samples, balanced orders and eight traces')
for row in summary:print(row['case'],round(row['event_gain_percent'],2),row['ranges_separate'])
print('Both ranges separate:',sum(all(q['ranges_separate'].values()) for q in summary))

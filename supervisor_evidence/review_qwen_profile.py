"""Run submitted CPU audit without writes, then independently recompute ratios."""
import ast
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
source=ROOT/'moe_stage1/audit_qwen_profile.py'
tree=ast.parse(source.read_text(encoding='utf-8'),filename=str(source))
tree.body=[n for n in tree.body if not (isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Attribute) and n.value.func.attr=='write_text')]
ns={'__file__':str(source),'__name__':'__main__'}
exec(compile(tree,str(source),'exec'),ns)
audit=ns['audit']
frozen=json.loads((ROOT/'supervisor_evidence/qwen-accepted-manifest.json').read_text())
assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in frozen.items())
rows=[]
for trace in audit['traces']:
    stages=trace['stages']
    assert len(stages)==14
    total=sum(s['gpu_activity_total_us'] for s in stages)
    projection=sum(s['gpu_activity_total_us'] for s in stages if s['stage'] in ('expert_gate','expert_up','expert_down'))
    assert all(s['launch_count']==s['kernel_count'] for s in stages)
    rows.append(dict(T=trace['T'],projection_activity_fraction=projection/total,
                     denominator='sum of correlated GPU kernel+transfer durations for 14 instrumented stages; excludes idle gaps',
                     total_gpu_activity_ms_per_call=total/3000))
    print('Projection share',trace['T'],projection/total)
reports=ns['reports'];profiles=reports[0]['profiles']
for c in profiles:
    n=c['T']*4;e=60
    counts=c['counts']
    values={bm:dict(logical_utilization=n/(sum((v+bm-1)//bm for v in counts)*bm),
                    row_grid_upper_bound=n//bm+e,
                    useful_row_tiles=sum((v+bm-1)//bm for v in counts)) for bm in (32,16)}
    print('BM metadata',c['T'],values)
    next(row for row in rows if row['T']==c['T'])['BM_logical_metadata']=values
out=dict(accepted=True,normal_pairs=1440,branch_pairs=320,stage_vectors=80,
         distinct_pids=audit['pids'],projection_analysis=rows,normal=audit['normal'],
         note='CPU artifact/trace audit only; unchanged GPU tests and timing not rerun')
(ROOT/'supervisor_evidence/qwen-profile-review-audit.json').write_text(json.dumps(out,indent=2),encoding='utf-8')

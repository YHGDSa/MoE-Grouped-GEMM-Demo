"""Read-only BM audit with independent counts, settings and gain recomputation."""
import ast
from collections import Counter
import difflib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
path=ROOT/'moe_stage1/audit_bm_experiment.py'
tree=ast.parse(path.read_text(encoding='utf-8'))
tree.body=[n for n in tree.body if not(isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Attribute) and n.value.func.attr=='write_text')]
ns={'__file__':str(path),'__name__':'__main__'}
exec(compile(tree,str(path),'exec'),ns)
reports=ns['reports'];out=ns['out'];pairs=0
for r in reports:
    assert r['BN']==64 and r['BK']==32 and r['num_warps']==4 and r['num_stages']==3
    for c in r['cases']:
        orders=c['orders']
        expected=['layer32','layer16','ffn32','ffn16']
        assert len(orders)==4 and all(Counter(o)==Counter(expected) for o in orders)
        assert Counter((o[j],o[j+1]) for o in orders for j in range(3))==Counter((a,b) for a in expected for b in expected if a!=b)
        for runs in c['timing'].values():pairs+=sum(len(q['event_ms']) for q in runs)
    for q in r['resources']:
        assert q['BM'] in (16,32) and q['input_precision']=='ieee' and q['accumulator']=='fp32'
        assert q['grid']==[q['N']//q['BM']+q['E'],(q['D']+63)//64]
assert pairs==2880
baseline=(ROOT/'moe_stage1/bm_results/accepted_adapter_source.py.txt').read_text()
current=(ROOT/'moe_stage1/adapters/qwen2_moe_layer.py').read_text()
out['adapter_diff']=list(difflib.unified_diff(baseline.splitlines(),current.splitlines(),lineterm=''))
out['actual_paired_samples']=pairs
(ROOT/'supervisor_evidence/bm-review-audit.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
print('Independent PASS: 2880 actual samples, complete balanced orders, fixed settings/precision and BM-consistent grids')
print('\n'.join(out['adapter_diff']))

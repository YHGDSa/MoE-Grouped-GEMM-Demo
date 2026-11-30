"""Reproduce the unchanged independent-reference failure and FP64 check."""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]/'.venv/Lib/site-packages'))
import importlib.util
import json
import torch
from moe.config import MoEConfig
from moe.reference import naive_moe, permute_moe
s=importlib.util.spec_from_file_location('ind',Path(__file__).parent/'tests/test_independent.py')
m=importlib.util.module_from_spec(s)
s.loader.exec_module(m)
torch.manual_seed(0)
inputs=(torch.randn(65,24),torch.randn(10,24),torch.randn(10,40,24),
        torch.randn(10,40,24),torch.randn(10,24,40))
rows=[]
for dtype in (torch.float32,torch.float64):
    args=[t.to(dtype) for t in inputs]
    ref=m.independent_moe_forward(*args,2,True)
    for fn in (naive_moe,permute_moe):
        y=fn(*args,MoEConfig(10,24,40,2)).output
        diff=(y-ref).abs()
        lim=1e-5+1e-4*ref.abs()
        rows.append(dict(dtype=str(dtype),path=fn.__name__,max_abs=diff.max().item(),
                         rel_l2=(diff.norm()/ref.norm()).item(),
                         bad=[dict(index=i,got=y[tuple(i)].item(),ref=ref[tuple(i)].item(),
                                   abs=diff[tuple(i)].item(),limit=lim[tuple(i)].item())
                              for i in (diff>lim).nonzero().tolist()]))
result=json.dumps(rows,indent=2)
print(result)
(Path(__file__).parent/'cpu_error_results.json').write_text(result)

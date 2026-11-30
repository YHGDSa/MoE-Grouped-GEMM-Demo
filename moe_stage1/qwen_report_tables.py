"""Render report tables from final raw artifacts, without GPU execution."""
import json
from pathlib import Path
import statistics as s
root=Path(__file__).parent
r=json.loads((root/'qwen_results/results.json').read_text())
vm=json.loads((root/'qwen_results/validation_memory.json').read_text())
lines=['\n## 最终实测表（ms）\n','中位数为四轮中位数再取中位数；均为完整正常SparseMoeBlock，不含前缀生成。','\n| T/输入 | 后端 | 官方event | 适配event | 官方wall | 适配wall |','|---|---|---:|---:|---:|---:|']
for c in r['cases']:
    med=lambda n,m:s.median(s.median(q[m]) for q in c['timing'][n])
    lines.append(f"| {c['T']}/{c['label']} | {c['backend']} | {med('official','event_ms'):.4f} | {med('adapter','event_ms'):.4f} | {med('official','wall_ms'):.4f} | {med('adapter','wall_ms'):.4f} |")
lines+=['\n## 分支误差（BF16）\n','全部逐元素超限数为0；max_abs与relative L2是不同口径。','\n| T/输入 | 专家max_abs | routed max_abs | shared max_abs | normal最终max_abs | normal最终relative L2 |','|---|---:|---:|---:|---:|---:|']
for c in r['cases']:
    e=c['errors']
    lines.append(f"| {c['T']}/{c['label']} | {e['experts_sorted']['max_abs']:.6g} | {e['routed']['max_abs']:.6g} | {e['shared']['max_abs']:.6g} | {e['normal_forward']['max_abs']:.6g} | {e['normal_forward']['relative_l2']:.6g} |")
lines+=['\n## 显存实测（MiB）\n','所有峰值含常驻权重，reserved不是其他进程占用；诊断列来自单独memory-only进程。','\n| T/输入 | 官方allocated/reserved | 适配allocated/reserved | 双方诊断同时保留allocated/reserved |','|---|---:|---:|---:|']
for c,v in zip(r['cases'],vm['cases']):
    assert c['T']==v['T'] and c['label']==v['label']
    fmt=lambda d:f"{d['peak_allocated']/2**20:.2f} / {d['peak_reserved']/2**20:.2f}"
    lines.append(f"| {c['T']}/{c['label']} | {fmt(c['memory']['official']['after'])} | {fmt(c['memory']['adapter']['after'])} | {fmt(v['after'])} |")
lines+=['\n## 四轮延迟与分位（ms）\n','p10–p90来自每实现80个原始样本，不是置信区间。','\n| T/输入 | 实现 | 四轮event中位数 | 四轮wall中位数 | event p10–p90 | wall p10–p90 |','|---|---|---:|---:|---:|---:|']
for c in r['cases']:
    for n,runs in c['timing'].items():
        fmt=lambda m:' / '.join(f'{s.median(q[m]):.4f}' for q in runs)
        span=lambda m:sorted(x for q in runs for x in q[m])
        a,b=span('event_ms'),span('wall_ms')
        lines.append(f"| {c['T']}/{c['label']} | {n} | {fmt('event_ms')} | {fmt('wall_ms')} | {a[7]:.4f}–{a[71]:.4f} | {b[7]:.4f}–{b[71]:.4f} |")
lines+=['\n## 实际路由counts\n']
for c in r['cases']:lines.append(f"- {c['T']}/{c['label']} ({c['backend']}): {c['counts']}")
p=root/'QWEN_LAYER_RESULTS.md'
content=p.read_text(encoding='utf-8').split('\n## 最终实测表（ms）')[0]
p.write_text(content+'\n'.join(lines)+'\n',encoding='utf-8')
print('generated final tables from raw artifacts')

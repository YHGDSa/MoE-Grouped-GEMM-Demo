"""CPU-only generation of tables from raw profile artifacts."""
import json
from pathlib import Path
import statistics as s
ROOT=Path(__file__).parent;DEST=ROOT/'qwen_profile_results'
reports=[json.loads((DEST/f'process_{j}.json').read_text()) for j in range(3)]
audit=json.loads((DEST/'audit.json').read_text())
lines=['\n## 三进程正常层中位数（ms）\n','每值为四轮中位数再取中位数，真实前缀、router/shared均包含。','\n| 进程/PID | T | 官方event/wall | 适配event/wall |','|---|---:|---:|---:|']
for r in reports:
    for c in r['normal_cases']:
        vals=[]
        for name in ['official','adapter']:
            vals.append(' / '.join(f"{s.median(s.median(q[m]) for q in c['timing'][name]):.4f}" for m in ['event_ms','wall_ms']))
        lines.append(f"| {r['replicate']}/{r['pid']} | {c['T']} | "+' | '.join(vals)+' |')
lines+=['\n## FFN分支（ms，非整层）\n','| T | Triton event/wall | PyTorch预分段event/wall | PyTorch减少的event比例 |','|---|---:|---:|---:|']
for c in reports[0]['profiles']:
    med=lambda name,m:s.median(s.median(q[m]) for q in c['branch_timing'][name])
    tr,pt=med('triton_grouped','event_ms'),med('torch_presegmented','event_ms')
    lines.append(f"| {c['T']} | {tr:.4f} / {med('triton_grouped','wall_ms'):.4f} | {pt:.4f} / {med('torch_presegmented','wall_ms'):.4f} | {(tr-pt)/tr*100:.2f}% |")
lines+=['\n## 相关GPU活动/CPU提交与边界event（ms/调用）\n',
        'GPU为三次trace相关kernel+传输时长之和除3；CPU region同样除3，含profiler扰动。event/host为40次阶段中位数，含边界开销。不得机械相加。',
        '\n| T/阶段 | GPU活动均值 | CPU region均值 | event中位数 | host提交中位数 |','|---|---:|---:|---:|---:|']
for c,tr in zip(reports[0]['profiles'],audit['traces']):
    assert c['T']==tr['T']
    for j,stage in enumerate(c['stage_names']):
        evidence=next(q for q in tr['stages'] if q['stage']==stage)
        lines.append(f"| {c['T']}/{stage} | {evidence['gpu_activity_total_us']/3000:.4f} | {evidence['cpu_region_total_us']/3000:.4f} | {s.median(q['event_ms'][j] for q in c['stage_samples']):.4f} | {s.median(q['host_submission_ms'][j] for q in c['stage_samples']):.4f} |")
lines+=['\n## 普通/分支四轮中位数及分位\n','p10–p90不是置信区间；所有原始样本保留。','\n| 范围 | 实现 | 四轮event | 四轮wall | event p10–p90 | wall p10–p90 |','|---|---|---:|---:|---:|---:|']
rows=[]
for r in reports:
    rows.extend((f"normal/P{r['replicate']}/T{c['T']}",c['timing']) for c in r['normal_cases'])
rows.extend((f"branch/T{c['T']}",c['branch_timing']) for c in reports[0]['profiles'])
for label,times in rows:
    for name,runs in times.items():
        fmt=lambda m:' / '.join(f'{s.median(q[m]):.4f}' for q in runs)
        span=lambda m:sorted(x for q in runs for x in q[m])
        a,b=span('event_ms'),span('wall_ms')
        lines.append(f"| {label} | {name} | {fmt('event_ms')} | {fmt('wall_ms')} | {a[7]:.4f}–{a[71]:.4f} | {b[7]:.4f}–{b[71]:.4f} |")
lines+=['\n## 实际counts与分支误差\n']
for c in reports[0]['normal_cases']:lines.append(f"- T{c['T']}: {c['counts']}")
for c in reports[0]['profiles']:lines.append(f"- T{c['T']} branch_error={c['branch_error']}; reconstructed_output_error={c['stage_error']}")
p=ROOT/'QWEN_PERFORMANCE_PROFILE.md'
text=p.read_text(encoding='utf-8').split('\n## 三进程正常层中位数（ms）')[0]
p.write_text(text+'\n'.join(lines)+'\n',encoding='utf-8')
print('generated profile report tables')

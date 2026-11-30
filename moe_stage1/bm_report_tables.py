import json,statistics as s
from pathlib import Path
ROOT=Path(__file__).parent;D=ROOT/'bm_results'
reports=[json.loads((D/f'process_{j}.json').read_text()) for j in range(3)]
audit=json.loads((D/'audit.json').read_text())
lines=['\n## 三进程增量结果（ms）\n','每个值为四轮中位数再取中位数；正百分比表示BM16改善。','\n| T/PID | FFN BM32→16 event | layer BM32→16 event | layer BM32→16 wall | layer event改善 |','|---|---:|---:|---:|---:|']
for r in reports:
 for c in r['cases']:
  med=lambda n,m='event_ms':s.median(s.median(q[m]) for q in c['timing'][n])
  a,b=med('layer32'),med('layer16')
  lines.append(f"| {c['T']}/{r['pid']} | {med('ffn32'):.4f}→{med('ffn16'):.4f} | {a:.4f}→{b:.4f} | {med('layer32','wall_ms'):.4f}→{med('layer16','wall_ms'):.4f} | {(a-b)/a*100:.2f}% |")
lines+=['\n## 真实GPU投影时长（ms，三次trace均值）\n','| T | BM | gate | up | down |','|---|---:|---:|---:|---:|']
for c in audit['traces']:
 for bm in [32,16]:
  vals=[next(q['gpu_kernel_mean_ms'] for q in c['rows'] if q['BM']==bm and q['projection']==name) for name in ['gate','up','down']]
  lines.append(f"| {c['T']} | {bm} | "+' | '.join(f'{v:.4f}' for v in vals)+' |')
lines+=['\n## 编译资源（真实前缀，gate/up同shape）\n','| T | 投影 | BM | grid | warps/stages | registers/thread | shared bytes |','|---|---|---:|---|---|---:|---:|']
for q in reports[0]['resources']:
 if q['label']=='real_weights/real_prefix_hidden':
  lines.append(f"| {q['T']} | {q['projection']} | {q['BM']} | {q['grid']} | {q['num_warps']}/{q['num_stages']} | {q['n_regs']} | {q['shared_bytes']} |")
lines+=['\n## 普通整层峰值allocated/reserved（MiB，含常驻权重及预备FFN输入）\n','| T/PID | BM32 | BM16 |','|---|---:|---:|']
for r in reports:
 for c in r['cases']:
  vals=[f"{c['memory'][bm]['peak_allocated']/2**20:.2f} / {c['memory'][bm]['peak_reserved']/2**20:.2f}" for bm in ['32','16']]
  lines.append(f"| {c['T']}/{r['pid']} | "+' | '.join(vals)+' |')
lines+=['\n## 四轮中位数与原始分位（ms）\n','| T/PID | 范围 | 四轮event | 四轮wall | event p10–p90 | wall p10–p90 |','|---|---|---:|---:|---:|---:|']
for r in reports:
 for c in r['cases']:
  for name,runs in c['timing'].items():
   fmt=lambda m:' / '.join(f'{s.median(q[m]):.4f}' for q in runs)
   a,b=[sorted(v for q in runs for v in q[m]) for m in ['event_ms','wall_ms']]
   lines.append(f"| {c['T']}/{r['pid']} | {name} | {fmt('event_ms')} | {fmt('wall_ms')} | {a[7]:.4f}–{a[71]:.4f} | {b[7]:.4f}–{b[71]:.4f} |")
lines+=['\n## 正确性、counts与grid\n']
for c in reports[0]['validation']:lines.append(f"- T{c['T']}/{c['label']}，{c['backend']}，errors={c['errors']}")
for c in reports[0]['cases']:lines.append(f"- T{c['T']}: counts={c['counts']}; grid={c['grid']}; logical_efficiency={c['logical_efficiency']}")
p=ROOT/'BM16_EXPERIMENT.md';text=p.read_text(encoding='utf-8').split('\n## 三进程增量结果（ms）')[0]
p.write_text(text+'\n'.join(lines)+'\n',encoding='utf-8')
print('tables saved')

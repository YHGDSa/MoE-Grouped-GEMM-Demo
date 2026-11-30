import json
from pathlib import Path
import statistics as s
root=Path(__file__).parent/'qwen_profile_results'
r=json.loads((root/'process_0.json').read_text())
for c in r['profiles']:
    print('T',c['T'],'row utilization',c['row_tile_utilization_32'],c['row_tile_utilization_16_hypothetical'])
    print('stage event medians',dict(zip(c['stage_names'],[round(s.median(q['event_ms'][j] for q in c['stage_samples']),4) for j in range(len(c['stage_names']))])))
    print('FFN branches',{n:[round(s.median(q['event_ms']),4) for q in runs] for n,runs in c['branch_timing'].items()})
    print('profiler',c['profiler'])
for p in sorted(root.glob('process_*.json')):
    data=json.loads(p.read_text());print('PROCESS',data['pid'])
    for c in data['normal_cases']:
        print(c['T'],{n:dict(event=s.median(s.median(q['event_ms']) for q in runs),wall=s.median(s.median(q['wall_ms']) for q in runs)) for n,runs in c['timing'].items()})

import json
from pathlib import Path
import statistics as s
root=Path(__file__).parent/'qwen_results'
r=json.loads((root/'results.json').read_text())
p=json.loads((root/'prefix_manifest.json').read_text())
print('startup',r['startup'])
print('prefix peak MiB',p['memory']['peak_allocated']/2**20,p['memory']['peak_reserved']/2**20)
print('resident',r['resident'])
for c in r['cases']:
    med=lambda n,m='event_ms':s.median(s.median(q[m]) for q in c['timing'][n])
    print(c['T'],c['label'],'normal error',c['errors']['normal_forward'],
          'experts error',c['errors']['experts_sorted'],
          'event ms',med('official'),med('adapter'),
          'memory MiB',{n:dict(allocated=v['after']['peak_allocated']/2**20,
              reserved=v['after']['peak_reserved']/2**20,nvidia=v['after']['nvidia_smi']) for n,v in c['memory'].items()})

import json
from pathlib import Path
from collections import Counter
root=Path(__file__).parent/'round5_results'
r=json.loads((root/'results.json').read_text());assert len(r['cases'])==8
evidence=[]
for c in r['cases']:
    assert len(c['counts'])==32 and sum(c['counts'])==c['T']*2
    for slot in range(4):assert len({o[slot] for o in c['orders']})==4
    assert len(set((o[j],o[j+1]) for o in c['orders'] for j in range(3)))==12
    for scope in ['layer','permute']:
        for runs in c[scope].values():
            assert len(runs)==4
            for q in runs:
                for metric in ['event_ms','wall_ms']:
                    assert len(q[metric])==40 and all(x>0 for x in q[metric])
    key=f"{c['T']}_{c['dtype']}_{c['mode']}".replace('torch.','')
    events=json.loads((root/(key+'_trace.json')).read_text())['traceEvents']
    row=dict(case=key)
    for scope in ['permute','whole']:
        row[scope]={}
        for v in ['D','E']:
            regs=[ev for ev in events if ev.get('name')==scope+'_'+v and ev.get('cat')=='user_annotation']
            assert len(regs)==3
            inside=[ev for ev in events if any(ev.get('pid')==reg['pid'] and ev.get('tid')==reg['tid']
                    and reg['ts']<=ev.get('ts',-1) and ev.get('ts',-1)+ev.get('dur',0)<=reg['ts']+reg['dur'] for reg in regs)]
            launch=sum(ev.get('name') in ['cudaLaunchKernel','cuLaunchKernel','cuLaunchKernelEx','cudaLaunchKernelExC'] for ev in inside)
            alloc=[ev['args']['Bytes'] for ev in inside if ev.get('name')=='[memory]' and ev.get('args',{}).get('Device Type')==1 and ev['args']['Bytes']>0]
            row[scope][v]=dict(launch=launch,allocation_count=len(alloc),allocated_bytes=sum(alloc),allocation_sizes=alloc)
        dv,ev=row[scope]['D'],row[scope]['E']
        assert dv['launch']-ev['launch']==3,(key,scope,row[scope])
        assert dv['allocation_count']-ev['allocation_count']==3,(key,scope,row[scope])
        assert dv['allocated_bytes']-ev['allocated_bytes']==3*c['T']*2*8,(key,scope,row[scope])
    assert row['permute']['D']['launch']==6 and row['permute']['E']['launch']==3
    evidence.append(row)
(root/'audit.json').write_text(json.dumps(evidence,indent=2))
print('PASS: 7680 paired samples; 8 traces confirm one fewer launch/allocation per permute and whole layer')

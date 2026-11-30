import json
from pathlib import Path
root=Path(__file__).parent/'round6_results'
r=json.loads((root/'results.json').read_text());assert len(r['cases'])==8
evidence=[]
for c in r['cases']:
    assert len(c['counts'])==32 and sum(c['counts'])==c['T']*2
    assert c['offsets']==[sum(c['counts'][:j]) for j in range(33)]
    for slot in range(4):assert len({o[slot] for o in c['orders']})==4
    assert len(set((o[j],o[j+1]) for o in c['orders'] for j in range(3)))==12
    for scope in ['layer','counts_offsets']:
        for runs in c[scope].values():
            assert len(runs)==4
            for q in runs:
                for metric in ['event_ms','wall_ms']:
                    assert len(q[metric])==40 and all(x>0 for x in q[metric])
    key=f"{c['T']}_{c['dtype']}_{c['mode']}".replace('torch.','')
    events=json.loads((root/(key+'_trace.json')).read_text())['traceEvents']
    row=dict(case=key)
    for scope in ['counts_offsets','whole']:
        row[scope]={}
        for v in ['D','F']:
            regs=[ev for ev in events if ev.get('name')==scope+'_'+v and ev.get('cat')=='user_annotation']
            assert len(regs)==3
            inside=[ev for ev in events if any(ev.get('pid')==reg['pid'] and ev.get('tid')==reg['tid']
                    and reg['ts']<=ev.get('ts',-1) and ev.get('ts',-1)+ev.get('dur',0)<=reg['ts']+reg['dur'] for reg in regs)]
            launch=sum(ev.get('name') in ['cudaLaunchKernel','cuLaunchKernel','cuLaunchKernelEx','cudaLaunchKernelExC'] for ev in inside)
            alloc=[ev['args']['Bytes'] for ev in inside if ev.get('name')=='[memory]' and ev.get('args',{}).get('Device Type')==1 and ev['args']['Bytes']>0]
            sync={n:sum(ev.get('name')==n for ev in inside) for n in ['aten::item','cudaStreamSynchronize']}
            assert all(x==0 for x in sync.values())
            row[scope][v]=dict(launch=launch,allocation_count=len(alloc),allocated_bytes=sum(alloc),allocation_sizes=alloc,sync=sync)
        dv,fv=row[scope]['D'],row[scope]['F']
        for metric in ['launch','allocation_count','allocated_bytes']:
            assert dv[metric]>fv[metric],(key,scope,metric)
    assert row['counts_offsets']['F']['launch']==3
    for metric in ['launch','allocation_count','allocated_bytes']:
        assert row['whole']['D'][metric]-row['whole']['F'][metric]==row['counts_offsets']['D'][metric]-row['counts_offsets']['F'][metric]
    evidence.append(row)
(root/'audit.json').write_text(json.dumps(evidence,indent=2))
print('PASS: 7680 paired samples, balanced orders, 8 traces; local/whole reductions match; no item/stream sync')
for c in evidence:
    print(c['case'],{v:{k:c['counts_offsets'][v][k] for k in ['launch','allocation_count','allocated_bytes']} for v in ['D','F']})

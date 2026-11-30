"""Independent artifact audit and untimed replay; preserve submitted evidence."""
import hashlib
import inspect
import json
import math
from pathlib import Path
import statistics as st
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'moe_stage1'))
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoTokenizer
from transformers.models.qwen2_moe.modeling_qwen2_moe import Qwen2MoeSparseMoeBlock
from qwen_validation import load_real,tensor_hash,reference_diagnostics
from adapters.qwen2_moe_layer import pack_and_share
from run_qwen_layer import metric
from fetch_qwen import DEST

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024**2),b''):h.update(chunk)
    return h.hexdigest()

@torch.no_grad()
def main():
    base=ROOT/'moe_stage1/qwen_results'
    r=json.loads((base/'results.json').read_text())
    w=json.loads((base/'weight_manifest.json').read_text())
    p=json.loads((base/'prefix_manifest.json').read_text())
    memory=json.loads((base/'validation_memory.json').read_text())
    assert r['all_passed'] and len(r['cases'])==8
    old=json.loads((ROOT/'supervisor_evidence/round7-accepted-manifest.json').read_text())
    assert all(sha(ROOT/name)==h for name,h in old.items())
    assert sha(inspect.getfile(Qwen2MoeSparseMoeBlock))=='b4eadaf6026de8ea0dd17f86b4c83e5024663fcba676e276f643c5547c85db6d'
    shard=DEST/'model-00001-of-00008.safetensors'
    assert shard.stat().st_size==3999614664
    assert sha(shard)=='44f12f5b3d4e8eebeb55fa733e9dbbd7e119c9bf1502251638223e0dc2a926f0'
    assert len(w['tensors'])==len({q['name'] for q in w['tensors']})==195
    with safe_open(str(shard),framework='pt',device='cpu') as f:
        for q in w['tensors']:
            t=f.get_tensor(q['name'])
            assert t.dtype==torch.bfloat16 and list(t.shape)==q['shape']
            assert tensor_hash(t)==q['sha256']
    tokenizer=AutoTokenizer.from_pretrained(str(DEST),local_files_only=True,trust_remote_code=False)
    ids=tokenizer.encode(p['text'],add_special_tokens=False)
    for q in p['cases']:
        t=q['T'];a=load_file(q['artifact'])
        assert sha(q['artifact'])==q['artifact_sha256']
        assert tensor_hash(a['hidden'])==q['hidden_sha256']
        assert a['token_ids'].tolist()==[ids[:t]]==[q['token_ids']]
        assert a['position_ids'].tolist()==[list(range(t))]
        if 'causal_mask' in a:
            mask=a['causal_mask']
            assert torch.equal(mask,torch.full((t,t),torch.finfo(mask.dtype).min,dtype=mask.dtype).triu(1)[None,None])
    pairs=0;summary=[]
    for c in r['cases']:
        assert c['passed'] and all(c['exact'].values()) and sum(c['counts'])==c['N']
        assert c['backend']==('F' if c['N']<=4096 else 'D')
        assert all(q['violations']==0 for q in c['errors'].values())
        assert tensor_hash(load_file(c['input_artifact'])['hidden'])==c['input_sha256']
        assert sorted(c['orders'])==[['adapter','official']]*2+[['official','adapter']]*2
        med={}
        for name,runs in c['timing'].items():
            assert len(runs)==4
            for q in runs:
                assert len(q['event_ms'])==len(q['wall_ms'])==20
                assert all(math.isfinite(v) and v>0 for m in ('event_ms','wall_ms') for v in q[m])
                pairs+=20
            med[name]={m:st.median(st.median(q[m]) for q in runs) for m in ('event_ms','wall_ms')}
        summary.append(dict(T=c['T'],label=c['label'],backend=c['backend'],medians=med))
    assert pairs==1280
    print('Artifact audit PASS: 195 tensors, prefix provenance, 1280 timing pairs, 51 historical hashes',flush=True)
    assert torch.cuda.mem_get_info()[0]>2*1024**3,'not enough free memory for replay'
    torch.backends.cuda.matmul.allow_tf32=False
    cfg,block,attention,values,_=load_real()
    del attention,values
    adapter,sharing=pack_and_share(block)
    replay=[]
    for c in r['cases']:
        x=load_file(c['input_artifact'])['hidden'].cuda()
        official,rl=block(x);actual,al=adapter(x)
        rd=reference_diagnostics(block,x);ad=adapter.diagnose(x)
        checks={name:metric(ad[name],rd[name]) for name in ('routed','shared_raw','shared_gate','shared','output')}
        checks['normal_forward']=metric(actual,official)
        assert torch.equal(rl,al) and torch.equal(rd['ids'],ad['routing'].topk_ids)
        assert all(torch.equal(rd[n],ad[n]) for n in ('probabilities','weights_fp32','weights'))
        assert all(v['violations']==0 for v in checks.values())
        assert ad['backend']==c['backend'] and ad['routing'].counts.tolist()==c['counts']
        replay.append(dict(T=c['T'],label=c['label'],backend=ad['backend'],errors=checks))
        print('Replay PASS',c['T'],c['label'],flush=True)
        del x,official,rl,actual,al,rd,ad
    peak_alloc=max(c['after']['peak_allocated'] for c in memory['cases'])/2**20
    peak_reserved=max(c['after']['peak_reserved'] for c in memory['cases'])/2**20
    result=dict(artifact_audit=True,paired_samples=pairs,sharing=sharing,untimed_replay=replay,
                recorded_diagnostic_peak_MiB=dict(allocated=peak_alloc,reserved=peak_reserved),timing_summary=summary,
                note='Untimed replay; peak numbers above audited from submitted memory-only process, not new peak measurements')
    (ROOT/'supervisor_evidence/qwen-delivery-audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print('PASS',len(replay),'replays; recorded diagnostic peaks',peak_alloc,peak_reserved,flush=True)

if __name__=='__main__':main()

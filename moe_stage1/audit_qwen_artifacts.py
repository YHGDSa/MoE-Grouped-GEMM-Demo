"""Independent CPU artifact audit; does not rerun or time GPU workloads."""
import hashlib
import inspect
import json
import math
import re
from pathlib import Path
import sys
import torch,transformers,safetensors,tokenizers,huggingface_hub
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoTokenizer
from transformers.models.qwen2_moe.modeling_qwen2_moe import Qwen2MoeSparseMoeBlock
from fetch_qwen import DEST,digest
from qwen_validation import tensor_hash

root=Path(__file__).parent/'qwen_results'
r=json.loads((root/'results.json').read_text());w=json.loads((root/'weight_manifest.json').read_text())
p=json.loads((root/'prefix_manifest.json').read_text())
assert r['all_passed'] and len(r['cases'])==8
assert w['mlp_tensors']==185 and w['prefix_tensors']==10 and len(w['tensors'])==195
assert len({v['name'] for v in w['tensors']})==195
assert all(q['dtype']=='torch.bfloat16' for q in w['tensors'])
assert w['mlp_bytes']==1107546112 and w['prefix_bytes']==655904768
shard=DEST/'model-00001-of-00008.safetensors'
assert digest(shard)==w['shard_sha256']
with safe_open(str(shard),framework='pt',device='cpu') as f:
    for q in w['tensors']:
        value=f.get_tensor(q['name'])
        assert list(value.shape)==q['shape'] and tensor_hash(value)==q['sha256']
    for name,projection in [('gate_packed','gate_proj'),('up_packed','up_proj'),('down_packed','down_proj')]:
        h=hashlib.sha256()
        for e in range(60):
            h.update(f.get_tensor(f'model.layers.0.mlp.experts.{e}.{projection}.weight').view(torch.uint8).numpy().tobytes())
        assert h.hexdigest()==r['packed_weights'][name]['sha256']
tokenizer=AutoTokenizer.from_pretrained(str(DEST),local_files_only=True,trust_remote_code=False)
all_ids=tokenizer.encode(p['text'],add_special_tokens=False)
for c in p['cases']:
    assert c['token_ids']==all_ids[:c['T']]
    assert digest(Path(c['artifact']))==c['artifact_sha256']
    tensors=load_file(c['artifact']);t=c['T']
    assert tensor_hash(tensors['hidden'])==c['hidden_sha256']
    assert tensors['token_ids'].tolist()==[c['token_ids']]
    assert tensors['position_ids'].tolist()==[list(range(t))]
    if 'causal_mask' in tensors:
        mask=tensors['causal_mask'];assert tensor_hash(mask)==c['mask_sha256']
        expected=torch.full((t,t),torch.finfo(mask.dtype).min,dtype=mask.dtype).triu(1)
        assert torch.equal(mask,expected[None,None])
for c in r['cases']:
    assert c['passed'] and all(c['exact'].values())
    assert c['backend']==('F' if c['N']<=4096 else 'D') and sum(c['counts'])==c['N']
    assert all(q['violations']==0 for q in c['errors'].values())
    assert all(math.isfinite(q['max_abs']) and math.isfinite(q['relative_l2']) for q in c['errors'].values())
    assert tensor_hash(load_file(c['input_artifact'])['hidden'])==c['input_sha256']
    assert sorted(c['orders'])==[['adapter','official'],['adapter','official'],['official','adapter'],['official','adapter']]
    for runs in c['timing'].values():
        assert len(runs)==4
        for q in runs:
            for metric in ['event_ms','wall_ms']:
                assert len(q[metric])==20 and all(math.isfinite(v) and v>0 for v in q[metric])
assert r['sharing']['all_shared'] and r['sharing']['alias_checks']==180
memory=json.loads((root/'validation_memory.json').read_text())
assert memory['sharing']['all_shared'] and len(memory['cases'])==8
for measured,case in zip(memory['cases'],r['cases']):
    assert (measured['T'],measured['label'])==(case['T'],case['label'])
    assert measured['after']['peak_allocated']>=measured['before']['allocated']>0
    assert measured['after']['peak_reserved']>=measured['after']['peak_allocated']
project=Path(__file__).resolve().parents[1]
old=json.loads((project/'supervisor_evidence/round7-accepted-manifest.json').read_text())
mismatches=[name for name,h in old.items() if hashlib.sha256((project/name).read_bytes()).hexdigest()!=h]
assert not mismatches
source=Path(inspect.getfile(Qwen2MoeSparseMoeBlock))
env=dict(python=sys.version,executable=sys.executable,prefix=sys.prefix,torch=torch.__version__,
         torch_source=torch.__file__,transformers=transformers.__version__,safetensors=safetensors.__version__,
         tokenizers=tokenizers.__version__,huggingface_hub=huggingface_hub.__version__,
         reference_source=str(source),reference_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
(root/'environment.json').write_text(json.dumps(env,indent=2))
log=(root/'regression.log').read_text()
match=re.search(r'(\d+) passed in ([\d.]+)s',log)
assert match and int(match[1])==357 and 'failed' not in log.splitlines()[-1].lower()
result=dict(passed=True,shard_verified=True,target_tensors=195,packed_hashes_verified=True,
            prefix_artifacts_verified=4,cases=8,paired_samples=1280,alias_checks=180,memory_cases_verified=8,
            regression=dict(passed=int(match[1]),failed=0,elapsed_s=float(match[2])),historical_manifest_entries=len(old),
            historical_mismatches=mismatches,full_model_comparison=False,
            clean_result='results.json',initial_run_not_for_final_timing='results_initial_last_case_overlapped_regression.json')
(root/'audit.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))

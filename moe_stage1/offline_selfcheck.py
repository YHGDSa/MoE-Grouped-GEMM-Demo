"""Offline correctness only. Never runs benchmarks or writes acceptance data."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

PROJECT=Path(__file__).resolve().parents[1]

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path);p.add_argument('--manifest-only',action='store_true');a=p.parse_args()
    if a.output is not None and a.output.exists():raise FileExistsError('output exists; choose a new path')
    manifest=json.loads((PROJECT/'PUBLIC_MANIFEST.json').read_text())
    for item in manifest['files']+manifest['artifact_references']:
        path=PROJECT/item['path']
        assert path.exists() and sha(path)==item['sha256'],str(path)
    result=dict(manifest_verified=True,offline=True,performance_executed=False,real_cases=[])
    if not a.manifest_only:
        env=os.environ.copy();env.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1',
            HF_HOME=str(PROJECT/'.hf-cache'),TRITON_CACHE_DIR=str(PROJECT/'.triton-cache'))
        os.environ.update(env)
        test=subprocess.run([sys.executable,'-m','pytest',str(PROJECT/'moe_stage1'),'-q','--tb=short','-p','no:cacheprovider'],
                            capture_output=True,text=True,env=env)
        result['pytest_stdout']=test.stdout;result['pytest_stderr']=test.stderr
        assert test.returncode==0,test.stdout+test.stderr
        import torch
        from functools import partial
        from safetensors.torch import load_file
        from qwen_validation import load_real
        from adapters.qwen2_moe_layer import pack_and_share,QwenLayerAdapter
        from moe.bm_experiment import ffn
        from run_qwen_layer import metric
        torch.backends.cuda.matmul.allow_tf32=False
        with torch.no_grad():
            cfg,block,attention,values,_=load_real();del attention,values
            base,sharing=pack_and_share(block);result['sharing']=sharing
            models={bm:QwenLayerAdapter(block,base.gate_packed,base.up_packed,base.down_packed,
                       expert_ffn=partial(ffn,bm=bm)).eval() for bm in [32,16]}
            accepted=json.loads((PROJECT/'moe_stage1/qwen_results/results.json').read_text())
            for c in accepted['cases']:
                # Basename resolves immutable accepted artifacts in this checkout.
                path=PROJECT/'moe_stage1/qwen_results'/Path(c['input_artifact']).name
                x=load_file(str(path))['hidden'].cuda()
                ref=block(x)[0];d32=models[32].diagnose(x);d16=models[16].diagnose(x)
                errors={str(bm):metric(diag['output'],ref) for bm,diag in [(32,d32),(16,d16)]}
                assert all(e['violations']==0 and math.isfinite(e['max_abs']) and math.isfinite(e['relative_l2']) for e in errors.values())
                for v,w in zip(d32['routing'],d16['routing']):assert torch.equal(v,w)
                assert d32['backend']==d16['backend']==('F' if c['T']<=1024 else 'D')
                assert d32['routing'].counts.tolist()==c['counts']
                assert torch.equal(d32['routing'].materialize_inverse(),d16['routing'].materialize_inverse())
                result['real_cases'].append(dict(T=c['T'],label=c['label'],backend=d16['backend'],errors=errors))
                del x,ref,d32,d16
    result['passed']=True
    text=json.dumps(result,indent=2)
    if a.output is not None:
        a.output.parent.mkdir(parents=True,exist_ok=True)
        with a.output.open('x',encoding='utf-8') as f:f.write(text)
    print(text)

if __name__=='__main__':main()
"""Offline correctness only. Never runs benchmarks or writes acceptance data."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

PROJECT=Path(__file__).resolve().parents[1]

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path);p.add_argument('--manifest-only',action='store_true');a=p.parse_args()
    if a.output is not None and a.output.exists():raise FileExistsError('output exists; choose a new path')
    manifest=json.loads((PROJECT/'stage2_delivery/manifest.json').read_text())
    for item in manifest['files']+manifest['artifact_references']:
        path=PROJECT/item['path']
        assert path.exists() and sha(path)==item['sha256'],str(path)
    result=dict(manifest_verified=True,offline=True,performance_executed=False,real_cases=[])
    if not a.manifest_only:
        env=os.environ.copy();env.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1',
            HF_HOME=str(PROJECT/'.hf-cache'),TRITON_CACHE_DIR=str(PROJECT/'.triton-cache'))
        os.environ.update(env)
        test=subprocess.run([sys.executable,'-m','pytest',str(PROJECT/'moe_stage1'),'-q','--tb=short','-p','no:cacheprovider'],
                            capture_output=True,text=True,env=env)
        result['pytest_stdout']=test.stdout;result['pytest_stderr']=test.stderr
        assert test.returncode==0,test.stdout+test.stderr
        import torch
        from functools import partial
        from safetensors.torch import load_file
        from qwen_validation import load_real
        from adapters.qwen2_moe_layer import pack_and_share,QwenLayerAdapter
        from moe.bm_experiment import ffn
        from run_qwen_layer import metric
        torch.backends.cuda.matmul.allow_tf32=False
        with torch.no_grad():
            cfg,block,attention,values,_=load_real();del attention,values
            base,sharing=pack_and_share(block);result['sharing']=sharing
            models={bm:QwenLayerAdapter(block,base.gate_packed,base.up_packed,base.down_packed,
                       expert_ffn=partial(ffn,bm=bm)).eval() for bm in [32,16]}
            accepted=json.loads((PROJECT/'moe_stage1/qwen_results/results.json').read_text())
            for c in accepted['cases']:
                # Basename resolves immutable accepted artifacts in this checkout.
                path=PROJECT/'moe_stage1/qwen_results'/Path(c['input_artifact']).name
                x=load_file(str(path))['hidden'].cuda()
                ref=block(x)[0];d32=models[32].diagnose(x);d16=models[16].diagnose(x)
                errors={str(bm):metric(diag['output'],ref) for bm,diag in [(32,d32),(16,d16)]}
                assert all(e['violations']==0 and math.isfinite(e['max_abs']) and math.isfinite(e['relative_l2']) for e in errors.values())
                for v,w in zip(d32['routing'],d16['routing']):assert torch.equal(v,w)
                assert d32['backend']==d16['backend']==('F' if c['T']<=1024 else 'D')
                assert d32['routing'].counts.tolist()==c['counts']
                assert torch.equal(d32['routing'].materialize_inverse(),d16['routing'].materialize_inverse())
                result['real_cases'].append(dict(T=c['T'],label=c['label'],backend=d16['backend'],errors=errors))
                del x,ref,d32,d16
    result['passed']=True
    text=json.dumps(result,indent=2)
    if a.output is not None:
        a.output.parent.mkdir(parents=True,exist_ok=True)
        with a.output.open('x',encoding='utf-8') as f:f.write(text)
    print(text)

if __name__=='__main__':main()

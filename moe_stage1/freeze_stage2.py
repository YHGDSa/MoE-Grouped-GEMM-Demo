"""Create a NEW final manifest and lean code zip; preserve all old snapshots."""
import hashlib
import importlib.metadata as md
import json
from pathlib import Path
import platform
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1];DEST=ROOT/'stage2_delivery'
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def main():
    if DEST.exists():raise FileExistsError('final directory exists; do not overwrite a freeze')
    DEST.mkdir()
    env=dict(python=platform.python_version(),interpreter=str(Path(sys.executable).relative_to(ROOT)),
        base_environment='<BASE_PYTHON_ENV>',system_site_packages=True,
        versions={n:md.version(n) for n in ['torch','triton-windows','transformers','safetensors','tokenizers','huggingface-hub','pytest']})
    (DEST/'environment.json').write_text(json.dumps(env,indent=2))
    files=[ROOT/'README.md',DEST/'environment.json']
    files += [p for p in (ROOT/'moe_stage1').rglob('*') if p.is_file() and p.suffix in ['.py','.md','.json','.txt','.log'] and '__pycache__' not in p.parts and '.pytest_cache' not in p.parts]
    files += [p for p in (ROOT/'supervisor_evidence').rglob('*') if p.is_file() and p.suffix in ['.json','.md','.py']]
    artifacts=list((ROOT/'moe_stage1/qwen_results').glob('*.safetensors'))
    revision='9f55e3d9d56a29aeac19d3d38329e58e63d38f61'
    cache=ROOT/'.models'/('qwen-'+revision)
    artifacts += [p for p in cache.iterdir() if p.is_file()]
    encode=lambda paths:[dict(path=str(p.relative_to(ROOT)).replace('\\','/'),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(set(paths))]
    manifest=dict(status='stage2-delivery-complete',date='2026-11-30',default='PyTorch Permute reference',
        model_default_BM=32,BM16='explicit experiment, mixed result, no T dispatch',
        files=encode(files),artifact_references=encode(artifacts),
        exclusions=['.venv','.venv-qwen','.triton-cache','.hf-cache','4GB weights from code zip'],
        verification='moe_stage1/offline_selfcheck.py',historical_snapshots_preserved=True)
    (DEST/'manifest.json').write_text(json.dumps(manifest,indent=2))
    bundle=DEST/'stage2_source.zip'
    with zipfile.ZipFile(bundle,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(set(files)):
            if p.suffix in ['.py','.md'] or p==DEST/'environment.json' or p.name=='isolated_requirements.txt' or p.name.startswith('round8-official-'):
                z.write(p,str(p.relative_to(ROOT)))
        z.write(DEST/'manifest.json','stage2_delivery/manifest.json')
    (DEST/'bundle.sha256').write_text(sha(bundle)+'  stage2_source.zip\n')
    print('frozen',len(manifest['files']),'files,',len(manifest['artifact_references']),'external artifact references; code zip bytes',bundle.stat().st_size)

if __name__=='__main__':main()
"""Create a NEW final manifest and lean code zip; preserve all old snapshots."""
import hashlib
import importlib.metadata as md
import json
from pathlib import Path
import platform
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1];DEST=ROOT/'stage2_delivery'
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def main():
    if DEST.exists():raise FileExistsError('final directory exists; do not overwrite a freeze')
    DEST.mkdir()
    env=dict(python=platform.python_version(),interpreter=str(Path(sys.executable).relative_to(ROOT)),
        base_environment='E:/Anaconda/envs/pytorch',system_site_packages=True,
        versions={n:md.version(n) for n in ['torch','triton-windows','transformers','safetensors','tokenizers','huggingface-hub','pytest']})
    (DEST/'environment.json').write_text(json.dumps(env,indent=2))
    files=[ROOT/'README.md',DEST/'environment.json']
    files += [p for p in (ROOT/'moe_stage1').rglob('*') if p.is_file() and p.suffix in ['.py','.md','.json','.txt','.log'] and '__pycache__' not in p.parts and '.pytest_cache' not in p.parts]
    files += [p for p in (ROOT/'supervisor_evidence').rglob('*') if p.is_file() and p.suffix in ['.json','.md','.py']]
    artifacts=list((ROOT/'moe_stage1/qwen_results').glob('*.safetensors'))
    revision='9f55e3d9d56a29aeac19d3d38329e58e63d38f61'
    cache=ROOT/'.models'/('qwen-'+revision)
    artifacts += [p for p in cache.iterdir() if p.is_file()]
    encode=lambda paths:[dict(path=str(p.relative_to(ROOT)).replace('\\','/'),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(set(paths))]
    manifest=dict(status='stage2-delivery-complete',date='2026-11-30',default='PyTorch Permute reference',
        model_default_BM=32,BM16='explicit experiment, mixed result, no T dispatch',
        files=encode(files),artifact_references=encode(artifacts),
        exclusions=['.venv','.venv-qwen','.triton-cache','.hf-cache','4GB weights from code zip'],
        verification='moe_stage1/offline_selfcheck.py',historical_snapshots_preserved=True)
    (DEST/'manifest.json').write_text(json.dumps(manifest,indent=2))
    bundle=DEST/'stage2_source.zip'
    with zipfile.ZipFile(bundle,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(set(files)):
            if p.suffix in ['.py','.md'] or p==DEST/'environment.json' or p.name=='isolated_requirements.txt' or p.name.startswith('round8-official-'):
                z.write(p,str(p.relative_to(ROOT)))
        z.write(DEST/'manifest.json','stage2_delivery/manifest.json')
    (DEST/'bundle.sha256').write_text(sha(bundle)+'  stage2_source.zip\n')
    print('frozen',len(manifest['files']),'files,',len(manifest['artifact_references']),'external artifact references; code zip bytes',bundle.stat().st_size)

if __name__=='__main__':main()

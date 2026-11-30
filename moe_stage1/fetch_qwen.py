"""Fetch ONLY reviewed shard one and small config/tokenizer files; verify hashes."""
import hashlib
import json
from pathlib import Path
import time
import urllib.request

REV='9f55e3d9d56a29aeac19d3d38329e58e63d38f61'
ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'.models'/('qwen-'+REV)
FILES=['config.json','tokenizer.json','tokenizer_config.json','vocab.json','merges.txt',
       'model-00001-of-00008.safetensors']


def digest(path,git=False):
    h=hashlib.sha1() if git else hashlib.sha256()
    if git:h.update(f'blob {path.stat().st_size}\0'.encode())
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def main():
    DEST.mkdir(parents=True,exist_ok=True)
    tree=json.loads((ROOT/'supervisor_evidence/round8-official-tree.json').read_text())
    tree={f['path']:f for f in tree}
    manifest=dict(revision=REV,files=[])
    for name in FILES:
        meta=tree[name];target=DEST/name;git='lfs' not in meta
        expected=meta['oid'] if git else meta['lfs']['oid']
        if not (target.exists() and target.stat().st_size==meta['size'] and digest(target,git)==expected):
            if target.exists():raise RuntimeError('existing file failed hash; preserve and inspect: '+str(target))
            url=f'https://huggingface.co/Qwen/Qwen1.5-MoE-A2.7B/resolve/{REV}/{name}?download=true&request_time={int(time.time())}'
            req=urllib.request.Request(url,headers={'User-Agent':'MoE-single-layer-verification/1.0'})
            partial=target.with_suffix(target.suffix+'.partial')
            with urllib.request.urlopen(req,timeout=120) as response,partial.open('wb') as out:
                size=0;reported=0
                while True:
                    block=response.read(8*1024*1024)
                    if not block:break
                    out.write(block);size+=len(block)
                    if size-reported>=256*1024*1024:
                        print(name,size,'/',meta['size'],flush=True);reported=size
            assert partial.stat().st_size==meta['size'],(name,partial.stat().st_size)
            actual=digest(partial,git)
            assert actual==expected,(name,actual,expected)
            partial.replace(target)
        manifest['files'].append(dict(name=name,size=target.stat().st_size,
            upstream_hash=expected,hash_kind='git-blob-sha1' if git else 'sha256',sha256=digest(target)))
        print('verified',name,flush=True)
        (DEST/'verified_manifest.json').write_text(json.dumps(manifest,indent=2))


if __name__=='__main__':main()

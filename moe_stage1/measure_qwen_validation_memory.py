"""Separate memory-only pass retaining official/diagnostic/adapter tensors."""
import gc
import json
from pathlib import Path
import torch
from safetensors.torch import load_file
from qwen_validation import load_real,gpu_state,reference_diagnostics
from adapters.qwen2_moe_layer import pack_and_share


@torch.no_grad()
def main():
    root=Path(__file__).parent/'qwen_results'
    existing=json.loads((root/'results.json').read_text())
    cfg,block,attention,values,_=load_real()
    del attention,values
    gc.collect();torch.cuda.empty_cache()
    adapter,sharing=pack_and_share(block)
    result=dict(scope='memory-only: normal outputs plus both diagnostic tensor sets retained',sharing=sharing,cases=[])
    for c in existing['cases']:
        x=load_file(c['input_artifact'])['hidden'].cuda()
        block(x);adapter(x);torch.cuda.synchronize();torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats();before=gpu_state()
        official=block(x);rd=reference_diagnostics(block,x);ad=adapter.diagnose(x);output=adapter(x)
        torch.cuda.synchronize();after=gpu_state()
        result['cases'].append(dict(T=c['T'],label=c['label'],before=before,after=after))
        print(c['T'],c['label'],'validation peak MiB',after['peak_allocated']/2**20,after['peak_reserved']/2**20,flush=True)
        del official,rd,ad,output,x
        gc.collect();torch.cuda.empty_cache()
    (root/'validation_memory.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':main()

import hashlib
import inspect
import json
from pathlib import Path
import torch,transformers,triton
from transformers.models.qwen2_moe.modeling_qwen2_moe import Qwen2MoeSparseMoeBlock,Qwen2MoeAttention
assert transformers.__version__=='4.40.2'
p=Path(inspect.getfile(Qwen2MoeSparseMoeBlock))
print(json.dumps(dict(torch=torch.__version__,cuda=torch.version.cuda,
                     transformers=transformers.__version__,triton=triton.__version__,
                     source=str(p),source_sha256=hashlib.sha256(p.read_bytes()).hexdigest()),indent=2))
print(inspect.signature(Qwen2MoeAttention.forward))

"""Analytical budget only. No model load, allocation experiment, or benchmark."""
import json
from pathlib import Path
H,I,E,S,K=2048,1408,60,5632,4
weights={'routed':3*E*H*I,'shared':3*H*S,'router':E*H,'shared_gate':H}
result=dict(model='Qwen/Qwen1.5-MoE-A2.7B',revision='9f55e3d9d56a29aeac19d3d38329e58e63d38f61',
            scope='one SparseMoeBlock only; BF16/FP16 2 bytes; no attention/residual/KV',
            dimensions=dict(H=H,I=I,E=E,shared_I=S,K=K),parameters=weights,
            weight_bytes={k:v*2 for k,v in weights.items()},weight_MiB=sum(weights.values())*2/2**20,cases=[])
for t in [128,1024,1025]:
    n=t*K
    buffers={'input':t*H*2,'permuted':n*H*2,'gate_up_activation_silu_temp':4*n*I*2,
             'ffn_output':n*H*2,'weighted_output':n*H*2,'routed_output':t*H*2,
             'shared_four_intermediates':4*t*S*2,'shared_outputs_final':4*t*H*2,
             'router_logits_probs_allowance':t*E*12,'routing_workspace_allowance':8*2**20}
    # Conservative accounting envelope, NOT a measured allocator peak.
    activation=sum(buffers.values())
    common_weights=sum(weights.values())*2
    single_copy_budget=common_weights+2*activation+2*1024**3
    result['cases'].append(dict(T=t,N=n,backend='F' if n<=4096 else 'D',
        buffers_bytes=buffers,activation_envelope_MiB=activation/2**20,
        shared_weight_budget_MiB=single_copy_budget/2**20,
        duplicate_routed_budget_MiB=(single_copy_budget+weights['routed']*2)/2**20))
dest=Path(__file__).with_name('qwen_single_layer_budget.json')
dest.write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result,indent=2))

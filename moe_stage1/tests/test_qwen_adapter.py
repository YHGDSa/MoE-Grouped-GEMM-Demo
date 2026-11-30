import pytest
import torch
pytest.importorskip('triton')
transformers=pytest.importorskip('transformers')
pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')


@pytest.mark.parametrize('norm',[False,True])
@pytest.mark.parametrize('dtype',[torch.bfloat16,torch.float16])
@torch.no_grad()
def test_synthetic_qwen_precheck(norm,dtype):
    from transformers.models.qwen2_moe.configuration_qwen2_moe import Qwen2MoeConfig
    from transformers.models.qwen2_moe.modeling_qwen2_moe import Qwen2MoeSparseMoeBlock
    from adapters.qwen2_moe_layer import pack_and_share
    from independent_gpu import TOLERANCES
    cfg=Qwen2MoeConfig(hidden_size=37,moe_intermediate_size=73,
                       shared_expert_intermediate_size=91,num_experts=8,
                       num_experts_per_tok=3,norm_topk_prob=norm)
    torch.manual_seed(2034)
    block=Qwen2MoeSparseMoeBlock(cfg).to(dtype)
    # Standalone Module init is not model post_init; use controlled weight scale.
    for p in block.parameters():p.normal_(0,.05)
    adapter,sharing=pack_and_share(block)
    x=torch.randn(1,19,37,device='cuda',dtype=dtype)
    expected,logits=block(x);actual,out_logits=adapter(x);diag=adapter.diagnose(x)
    assert torch.equal(logits,out_logits)
    probs=logits.softmax(-1,dtype=torch.float32);w,ids=probs.topk(3,dim=-1)
    if norm:w=w/w.sum(-1,keepdim=True)
    assert torch.equal(ids,diag['routing'].topk_ids)
    assert torch.equal(w,diag['weights_fp32'])
    assert torch.equal(w.to(dtype),diag['weights'])
    torch.testing.assert_close(actual,expected,atol=TOLERANCES[dtype][0],rtol=TOLERANCES[dtype][1])
    assert sharing['all_shared'] and diag['backend']=='F'
    assert not hasattr(diag['routing'],'inverse_perm')
    inv=diag['routing'].materialize_inverse()
    assert torch.equal(diag['routing'].sort_idx[inv],torch.arange(inv.numel(),device='cuda'))

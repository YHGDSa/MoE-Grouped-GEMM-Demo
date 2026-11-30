import pytest
import torch
pytest.importorskip('triton')
pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')


@pytest.mark.parametrize('dtype',[torch.float16,torch.bfloat16,torch.float32])
@pytest.mark.parametrize('kind',['empty','single','sparse','real'])
@pytest.mark.parametrize('implementation',['D','E','F','candidate'])
@pytest.mark.parametrize('norm',[True,False])
@torch.no_grad()
def test_inverse_contract(dtype,kind,implementation,norm):
    from moe.inverse_ablation import moe_no_inverse
    if implementation=='E':
        from moe.fused_permute import moe_fused_permute as moe_no_inverse
    if implementation=='F':
        from moe.counts_offsets import moe_counts_offsets as moe_no_inverse
    if implementation=='candidate':
        from moe.candidate import moe_candidate as moe_no_inverse
    from moe.layout_ablation import moe
    from moe.config import MoEConfig
    from independent_gpu import oracle,TOLERANCES
    torch.manual_seed(2030)
    t,e,h,i,k=(0 if kind=='empty' else 19),32,37,73,(1 if kind=='single' else 3)
    cfg=MoEConfig(e,h,i,k,norm)
    x=torch.randn(t,h,device='cuda',dtype=dtype)
    r=torch.randn(e,h,device='cuda',dtype=dtype)*.1
    g,u=[torch.randn(e,i,h,device='cuda',dtype=dtype)/h**.5 for _ in range(2)]
    d=torch.randn(e,h,i,device='cuda',dtype=dtype)/i**.5
    logits=torch.randn(t,e,device='cuda',dtype=dtype)
    if kind=='single':logits[:,1:]=-100
    if kind=='sparse':logits[:,8:]=-100
    if kind=='real':logits=None
    a=moe(x,r,g,u,d,cfg,logits,'C');b=moe_no_inverse(x,r,g,u,d,cfg,logits)
    assert not hasattr(b.routing,'inverse_perm')
    for name in b.routing._fields:assert torch.equal(getattr(a.routing,name),getattr(b.routing,name))
    assert torch.equal(a.routing.inverse_perm,b.routing.materialize_inverse())
    atol,rtol=TOLERANCES[dtype]
    torch.testing.assert_close(b.output,a.output,atol=atol,rtol=rtol)
    if t:
        expected,ids=oracle(x,r,g,u,d,k,norm,logits=logits)
        assert torch.equal(ids,b.routing.topk_ids.cpu())
        torch.testing.assert_close(b.output.cpu().double(),expected,atol=atol,rtol=rtol)


def test_invalid_logits():
    from moe.inverse_ablation import moe_no_inverse
    from moe.config import MoEConfig
    with pytest.raises(ValueError):
        moe_no_inverse(torch.zeros(2,3,device='cuda'),None,None,None,None,
                       MoEConfig(4,3,5,2),torch.zeros(1,4,device='cuda'))

import pytest
import torch

pytest.importorskip('triton')
pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')


@pytest.mark.parametrize('dtype',[torch.float16,torch.bfloat16,torch.float32])
@pytest.mark.parametrize('kind',['empty','single_hot','sparse','real'])
@torch.no_grad()
def test_abc(dtype,kind):
    from moe.layout_ablation import moe
    from moe.triton_grouped import triton_moe
    from moe.config import MoEConfig
    from independent_gpu import oracle,TOLERANCES
    torch.manual_seed(2028)
    t,e,h,i,k=(0 if kind=='empty' else 19),32,37,73,(1 if kind=='single_hot' else 3)
    cfg=MoEConfig(e,h,i,k)
    x=torch.randn(t,h,device='cuda',dtype=dtype)
    r=torch.randn(e,h,device='cuda',dtype=dtype)*.1
    g,u=[torch.randn(e,i,h,device='cuda',dtype=dtype)/h**.5 for _ in range(2)]
    d=torch.randn(e,h,i,device='cuda',dtype=dtype)/i**.5
    logits=torch.randn(t,e,device='cuda',dtype=dtype)
    if kind=='single_hot': logits[:,1:]=-100
    if kind=='sparse': logits[:,8:]=-100
    if kind=='real': logits=None
    a=triton_moe(x,r,g,u,d,cfg,logits)
    for v in 'ABC':
        b=moe(x,r,g,u,d,cfg,logits,v)
        for av,bv in zip(a.routing,b.routing):
            assert torch.equal(av,bv)
        # K=3 index_add uses CUDA atomics: addition order may vary even for A/A.
        atol,rtol=TOLERANCES[dtype]
        torch.testing.assert_close(a.output,b.output,atol=atol,rtol=rtol)
        if t:
            expected,ids=oracle(x,r,g,u,d,k,logits=logits)
            assert torch.equal(ids,b.routing.topk_ids.cpu())
            atol,rtol=TOLERANCES[dtype]
            torch.testing.assert_close(b.output.cpu().double(),expected,atol=atol,rtol=rtol)


@pytest.mark.parametrize('ids',[[-1],[32],[0,33]])
def test_external_invalid_ids(ids):
    from moe.routing import compute_expert_counts
    with pytest.raises(IndexError):
        compute_expert_counts(torch.tensor(ids,device='cuda'),32)


@pytest.mark.parametrize('v',list('ABC'))
def test_external_logits_shape(v):
    from moe.layout_ablation import routing
    from moe.config import MoEConfig
    with pytest.raises(ValueError):
        routing(torch.zeros(2,3,device='cuda'),torch.zeros(4,3,device='cuda'),
                MoEConfig(4,3,5,2),torch.zeros(1,4,device='cuda'),v)

"""Optional GPU regression tests; CPU reference remains independently usable."""
import pytest
import torch

pytest.importorskip('triton')
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')


@pytest.mark.parametrize('dtype',[torch.float32,torch.float16,torch.bfloat16])
@torch.no_grad()
def test_grouped_projection_edges(dtype):
    from moe.triton_grouped import segment_matmul
    from moe.grouped import segment_matmul as reference
    torch.manual_seed(41)
    x=torch.randn(35,37,device='cuda',dtype=dtype)
    w=torch.randn(5,73,37,device='cuda',dtype=dtype)
    offsets=torch.tensor([0,0,1,1,35,35],device='cuda')
    # Unit-scale, unnormalized linear inputs; low precision rounds the output.
    atol,rtol={torch.float32:(2e-5,2e-4),torch.float16:(.008,.01),
               torch.bfloat16:(.08,.03)}[dtype]
    torch.testing.assert_close(segment_matmul(x,offsets,w),reference(x,offsets,w),
                               atol=atol,rtol=rtol)


@torch.no_grad()
def test_empty_and_module_forward():
    from moe.triton_grouped import segment_matmul
    from moe.reference import MoELayer
    from moe.config import MoEConfig
    empty=segment_matmul(torch.empty(0,17,device='cuda'),
                         torch.zeros(4,device='cuda',dtype=torch.long),
                         torch.randn(3,23,17,device='cuda'))
    assert empty.shape==(0,23)
    layer=MoELayer(MoEConfig(4,37,73,2)).cuda()
    x=torch.randn(35,37,device='cuda')
    ref=layer(x)
    layer.dispatch='triton'
    torch.testing.assert_close(layer(x),ref,atol=2e-5,rtol=2e-4)


@pytest.mark.parametrize('dtype',[torch.float32,torch.float16,torch.bfloat16])
@pytest.mark.parametrize('k,norm',[(1,True),(3,True),(2,False)])
@pytest.mark.parametrize('injected',[True,False])
@torch.no_grad()
def test_independent_full_layer(dtype,k,norm,injected):
    from independent_gpu import oracle,TOLERANCES
    from moe.config import MoEConfig
    from moe.triton_grouped import triton_moe
    torch.manual_seed(2027)
    t,e,h,i=19,32,37,73
    x=torch.randn(t,h,device='cuda',dtype=dtype)
    router=torch.randn(e,h,device='cuda',dtype=dtype)*.1
    g,u=[torch.randn(e,i,h,device='cuda',dtype=dtype)/h**.5 for _ in range(2)]
    d=torch.randn(e,h,i,device='cuda',dtype=dtype)/i**.5
    # Force empty experts; no top-k ties among active experts.
    logits=torch.randn(t,e,device='cuda',dtype=dtype)
    logits[:,8:]=-100
    if not injected:
        logits=None
    expected,ids=oracle(x,router,g,u,d,k,norm,logits)
    actual=triton_moe(x,router,g,u,d,MoEConfig(e,h,i,k,norm),logits)
    assert torch.equal(actual.routing.topk_ids.cpu(),ids)
    atol,rtol=TOLERANCES[dtype]
    torch.testing.assert_close(actual.output.cpu().double(),expected,atol=atol,rtol=rtol)

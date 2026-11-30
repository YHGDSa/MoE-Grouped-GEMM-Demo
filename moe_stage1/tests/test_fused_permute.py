import pytest
import torch
pytest.importorskip('triton')
pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')


@pytest.mark.parametrize('dtype',[torch.float16,torch.bfloat16,torch.float32])
@pytest.mark.parametrize('t,h,k',[(0,37,2),(1,1,1),(19,37,3),(128,256,2)])
@pytest.mark.parametrize('strided',[False,True])
@torch.no_grad()
def test_bitwise(dtype,t,h,k,strided):
    from moe.fused_permute import fused_permute
    from moe.permute import permute_tokens
    torch.manual_seed(2031)
    x=torch.randn(t,h*2 if strided else h,device='cuda',dtype=dtype)
    if strided:x=x[:,::2]
    tokens=torch.arange(t,device='cuda').repeat_interleave(k)
    order=torch.randperm(t*k,device='cuda')
    if strided:
        a=torch.empty(len(tokens)*2,device='cuda',dtype=torch.long);a[::2]=tokens;tokens=a[::2]
        b=torch.empty(len(order)*2,device='cuda',dtype=torch.long);b[::2]=order;order=b[::2]
    expected=permute_tokens(x,tokens,order)
    actual=fused_permute(x,tokens,order)
    integer=torch.int32 if dtype==torch.float32 else torch.int16
    assert torch.equal(actual.view(integer),expected.view(integer))

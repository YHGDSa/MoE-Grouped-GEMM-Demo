import pytest
import torch
pytest.importorskip('triton')
pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')

@pytest.mark.parametrize('n',[0,1,35])
@pytest.mark.parametrize('dtype',[torch.float32,torch.float16,torch.bfloat16])
@torch.no_grad()
def test_projection_ffn_edges(n,dtype):
    from moe.bm_experiment import projection,ffn
    from moe.grouped import segment_matmul,grouped_expert_ffn
    from independent_gpu import TOLERANCES
    torch.manual_seed(2036)
    x=torch.randn(n,37,device='cuda',dtype=dtype)
    offsets=torch.tensor([0,0,min(1,n),n,n],device='cuda')
    g,u=[torch.randn(4,73,37,device='cuda',dtype=dtype)/37**.5 for _ in range(2)]
    d=torch.randn(4,37,73,device='cuda',dtype=dtype)/73**.5
    atol,rtol=TOLERANCES[dtype]
    for bm in [32,16]:
        torch.testing.assert_close(projection(x,offsets,g,bm=bm),segment_matmul(x,offsets,g),atol=atol,rtol=rtol)
        torch.testing.assert_close(ffn(x,offsets,g,u,d,bm=bm),grouped_expert_ffn(x,offsets,g,u,d),atol=atol,rtol=rtol)

import pytest
import torch
pytest.importorskip('triton')
pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')


@pytest.mark.parametrize('n,e,dtype,expected',[
    (0,1,torch.float16,'F'),(1,1,torch.bfloat16,'F'),
    (4095,128,torch.float16,'F'),(4096,128,torch.bfloat16,'F'),
    (4097,128,torch.float16,'D'),(4096,129,torch.bfloat16,'D'),
    (1,32,torch.float32,'D')])
@torch.no_grad()
def test_boundaries(n,e,dtype,expected):
    from moe.candidate import moe_candidate,candidate_backend
    from moe.counts_offsets import moe_counts_offsets
    from moe.inverse_ablation import moe_no_inverse
    from moe.config import MoEConfig
    from independent_gpu import TOLERANCES,oracle
    torch.manual_seed(2033)
    cfg=MoEConfig(e,7,9,1)
    x=torch.randn(n,7,device='cuda',dtype=dtype)
    r=torch.randn(e,7,device='cuda',dtype=dtype)*.1
    g,u=[torch.randn(e,9,7,device='cuda',dtype=dtype)/7**.5 for _ in range(2)]
    d=torch.randn(e,7,9,device='cuda',dtype=dtype)/3
    assert candidate_backend(x,cfg)==expected
    y=moe_candidate(x,r,g,u,d,cfg)
    ref=moe_no_inverse(x,r,g,u,d,cfg)
    for a,b in zip(y.routing,ref.routing):assert torch.equal(a,b)
    assert type(y)==type(ref) and not hasattr(y.routing,'inverse_perm')
    assert torch.equal(y.routing.materialize_inverse(),ref.routing.materialize_inverse())
    atol,rtol=TOLERANCES[dtype]
    torch.testing.assert_close(y.output,ref.output,atol=atol,rtol=rtol)
    if expected=='F':
        direct=moe_counts_offsets(x,r,g,u,d,cfg)
        torch.testing.assert_close(y.output,direct.output,atol=atol,rtol=rtol)
    elif dtype!=torch.float32:
        with pytest.raises(ValueError):moe_counts_offsets(x,r,g,u,d,cfg)
    if n:
        small=moe_candidate(x[:19],r,g,u,d,cfg)
        independent,ids=oracle(x[:19],r,g,u,d,1)
        assert torch.equal(ids,small.routing.topk_ids.cpu())
        torch.testing.assert_close(small.output.cpu().double(),independent,atol=atol,rtol=rtol)


@torch.no_grad()
def test_k_replication_boundary_and_strict_logits():
    from moe.candidate import candidate_backend,moe_candidate
    from moe.config import MoEConfig
    cfg=MoEConfig(32,7,9,2)
    for t,backend in [(2048,'F'),(2049,'D')]:
        x=torch.zeros(t,7,device='cuda',dtype=torch.float16)
        assert candidate_backend(x,cfg)==backend
    with pytest.raises(ValueError):
        moe_candidate(x,None,None,None,None,cfg,torch.zeros(1,32,device='cuda'))


def test_autograd_not_silently_disabled():
    from moe.candidate import moe_candidate
    from moe.config import MoEConfig
    cfg=MoEConfig(4,7,9,2)
    x=torch.randn(3,7,device='cuda',dtype=torch.float16,requires_grad=True)
    r=torch.randn(4,7,device='cuda',dtype=x.dtype)
    g,u=[torch.randn(4,9,7,device='cuda',dtype=x.dtype) for _ in range(2)]
    d=torch.randn(4,7,9,device='cuda',dtype=x.dtype)
    with pytest.raises(RuntimeError,match='inference-only'):
        moe_candidate(x,r,g,u,d,cfg)

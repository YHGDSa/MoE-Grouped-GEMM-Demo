import pytest
import torch
pytest.importorskip('triton')
pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')


@pytest.mark.parametrize('e,n',[(1,0),(1,1),(3,35),(32,256),(32,2048),(65,129),(128,4096)])
@pytest.mark.parametrize('kind',['random','single','sparse'])
@pytest.mark.parametrize('dtype',[torch.int32,torch.int64])
def test_integer_oracle(e,n,kind,dtype):
    from moe.counts_offsets import build_counts_offsets
    gen=torch.Generator().manual_seed(2032)
    ids=torch.randint(e,(n,),generator=gen)
    if kind=='single':ids.fill_(e-1)
    if kind=='sparse':ids=ids%max(1,e//4)
    # Independent Python integer histogram and exclusive scan, no project helpers.
    counts=[0]*e
    for value in ids.tolist():counts[value]+=1
    offsets=[0]
    for count in counts:offsets.append(offsets[-1]+count)
    storage=torch.empty(n*2,device='cuda',dtype=dtype)
    storage[::2]=ids.to(device='cuda',dtype=dtype)
    c,o=build_counts_offsets(storage[::2],e)
    assert c.dtype==torch.int64 and o.dtype==torch.int64
    assert c.tolist()==counts and o.tolist()==offsets


def test_explicit_bounds():
    from moe.counts_offsets import build_counts_offsets
    for n,e in [(4097,32),(1,129),(1,0)]:
        with pytest.raises(ValueError):build_counts_offsets(torch.zeros(n,device='cuda',dtype=torch.long),e)

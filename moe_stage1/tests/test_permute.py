"""Token Permute / Unpermute 数据排布的独立测试。"""

import torch

from moe.loadgen import make_load_logits
from moe.permute import inverse_permutation, permute_tokens, unpermute_tokens
from moe.routing import (
    compute_expert_counts,
    compute_expert_offsets,
    flatten_routing,
    sort_tokens_by_expert,
)


def make_layout(T, E, K, seed):
    """构造一套真实形态的 flat 布局（借用 loadgen logits 产生路由）。"""
    torch.manual_seed(seed)
    logits = make_load_logits(T, E, "uniform", seed=seed)
    probs = torch.softmax(logits, dim=-1)
    _, topk_ids = torch.topk(probs, k=K, dim=-1)
    flat_ids, flat_token = flatten_routing(topk_ids)
    counts = compute_expert_counts(flat_ids, E)
    offsets = compute_expert_offsets(counts)
    sort_idx, inv = sort_tokens_by_expert(flat_ids)
    return flat_ids, flat_token, counts, offsets, sort_idx, inv


class TestPermute:
    def test_permute_rows_grouped_by_expert(self):
        T, E, K, H = 11, 5, 2, 4
        flat_ids, flat_token, _, offsets, sort_idx, _ = make_layout(T, E, K, seed=10)
        h = torch.randn(T, H)
        x_perm = permute_tokens(h, flat_token, sort_idx)
        assert x_perm.shape == (T * K, H)
        # 区间内行的 expert id 一致
        sorted_ids = flat_ids[sort_idx]
        for e in range(E):
            lo, hi = int(offsets[e]), int(offsets[e + 1])
            if hi > lo:
                assert (sorted_ids[lo:hi] == e).all()

    def test_permute_row_content(self):
        """permuted 第 p 行必须等于原 token 的对应行。"""
        T, E, K, H = 7, 3, 3, 6
        flat_ids, flat_token, _, _, sort_idx, _ = make_layout(T, E, K, seed=11)
        h = torch.randn(T, H)
        x_perm = permute_tokens(h, flat_token, sort_idx)
        for p in range(T * K):
            src_token = int(flat_token[sort_idx[p]])
            assert torch.equal(x_perm[p], h[src_token])

    def test_permute_is_one_hot_indexing(self):
        """与手写 gather 循环等价（覆盖非整除、奇异尺寸）。"""
        T, E, K, H = 9, 4, 2, 5
        flat_ids, flat_token, _, _, sort_idx, _ = make_layout(T, E, K, seed=12)
        h = torch.randn(T, H)
        x_perm = permute_tokens(h, flat_token, sort_idx)
        expected = torch.stack([h[int(flat_token[int(i)])] for i in sort_idx])
        assert torch.equal(x_perm, expected)


class TestUnpermute:
    def test_unpermute_identity_when_single_slot(self):
        """K=1 时 unpermute 是恒等映射。"""
        T, E, H = 8, 4, 3
        flat_ids, flat_token, _, _, sort_idx, _ = make_layout(T, E, 1, seed=13)
        h = torch.randn(T, H)
        x_perm = permute_tokens(h, flat_token, sort_idx)
        out = unpermute_tokens(x_perm, flat_token, sort_idx, T)
        assert torch.allclose(out, h, atol=1e-6)

    def test_unpermute_sums_all_slots(self):
        """K>1 时输出等于各 slot 贡献之和（模拟路由权重全为 1）。"""
        T, E, K, H = 6, 3, 3, 4
        flat_ids, flat_token, _, _, sort_idx, _ = make_layout(T, E, K, seed=14)
        y_perm = torch.randn(T * K, H)
        out = unpermute_tokens(y_perm, flat_token, sort_idx, T)
        expected = torch.zeros(T, H)
        for p in range(T * K):
            expected[int(flat_token[sort_idx[p]])] += y_perm[p]
        assert torch.allclose(out, expected, atol=1e-5)

    def test_unpermute_weighted_merge(self):
        """加权散射：out[t] = Σ_k w[t,k] * y[slot(t,k)]。"""
        T, E, K, H = 10, 4, 2, 5
        flat_ids, flat_token, _, _, sort_idx, _ = make_layout(T, E, K, seed=16)
        weights = torch.rand(T, K)
        flat_weights = weights.reshape(-1)
        y_perm = torch.randn(T * K, H)
        y_weighted = y_perm * flat_weights[sort_idx].unsqueeze(-1)
        out = unpermute_tokens(y_weighted, flat_token, sort_idx, T)
        # 通过逆映射逐 slot 累加验证
        _, inv = sort_tokens_by_expert(flat_ids)
        expected = torch.zeros(T, H)
        for t in range(T):
            for k in range(K):
                f = t * K + k
                expected[t] += weights[t, k] * y_perm[int(inv[f])]
        assert torch.allclose(out, expected, atol=1e-5)


class TestInversePermutation:
    def test_inverse_of_identity(self):
        idx = torch.arange(9)
        assert torch.equal(inverse_permutation(idx), idx)

    def test_inverse_random(self):
        torch.manual_seed(17)
        perm = torch.randperm(23)
        inv = inverse_permutation(perm)
        assert torch.equal(perm[inv], torch.arange(23))
        assert torch.equal(inv[perm], torch.arange(23))

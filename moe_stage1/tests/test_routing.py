"""Router Top-K 与数据排布工具的独立测试。"""

import torch
import pytest

from moe.config import MoEConfig
from moe.loadgen import make_load_logits
from moe.routing import (
    align_routed_weights,
    compute_expert_counts,
    compute_expert_offsets,
    flatten_routing,
    route_and_layout,
    sort_tokens_by_expert,
    topk_router,
)


def make_cfg(E=6, H=16, K=2, norm=True):
    return MoEConfig(num_experts=E, hidden_size=H, intermediate_size=2 * H, top_k=K,
                     norm_topk_prob=norm)


class TestTopkRouter:
    def test_shapes_and_range(self):
        T, E, H, K = 13, 5, 8, 3
        cfg = make_cfg(E=E, H=H, K=K)
        h = torch.randn(T, H)
        w = torch.randn(E, H)
        weights, ids = topk_router(h, w, cfg)
        assert weights.shape == (T, K) and ids.shape == (T, K)
        assert ids.dtype == torch.long
        assert (ids >= 0).all() and (ids < E).all()

    def test_topk_weights_sum(self):
        """归一化开启时权重和为 1；关闭时等于对应 softmax 概率。"""
        cfg_norm = make_cfg(K=3, norm=True)
        cfg_nonorm = make_cfg(K=3, norm=False)
        h = torch.randn(9, cfg_norm.hidden_size)
        w = torch.randn(cfg_norm.num_experts, cfg_norm.hidden_size)
        wn, _ = topk_router(h, w, cfg_norm)
        assert torch.allclose(wn.sum(-1), torch.ones(9), atol=1e-6)
        wnn, ids_nn = topk_router(h, w, cfg_nonorm)
        probs = torch.softmax(h @ w.T, dim=-1)
        for t in range(9):
            # 未归一化时，权重就是所选专家的 softmax 概率
            assert torch.allclose(wnn[t], probs[t, ids_nn[t]], atol=1e-6)
        assert not torch.allclose(wnn.sum(-1), torch.ones(9), atol=1e-6)

    def test_topk1_norm_contract(self):
        """K=1 契约：norm=True 时权重和为 1（权重恒为 1）；norm=False 时等于所选专家 softmax 概率。"""
        h = torch.randn(7, 16)
        w = torch.randn(5, 16)
        probs = torch.softmax(h @ w.T, dim=-1)

        cfg_norm = make_cfg(E=5, H=16, K=1, norm=True)
        weights_n, _ = topk_router(h, w, cfg_norm)
        assert torch.allclose(weights_n.sum(-1), torch.ones(7), atol=1e-6)
        assert torch.allclose(weights_n, torch.ones_like(weights_n), atol=1e-6)

        cfg_nonorm = make_cfg(E=5, H=16, K=1, norm=False)
        weights_nn, ids_nn = topk_router(h, w, cfg_nonorm)
        for t in range(7):
            assert torch.allclose(weights_nn[t], probs[t, ids_nn[t]], atol=1e-6)

    def test_deterministic_and_topk_matches_probabilities(self):
        torch.manual_seed(0)
        cfg = make_cfg(E=8, H=32, K=4, norm=False)
        h = torch.randn(20, 32)
        w = torch.randn(8, 32)
        weights, ids = topk_router(h, w, cfg)
        probs = torch.softmax(h @ w.T, dim=-1)
        ref_w, ref_ids = torch.topk(probs, k=4, dim=-1)
        assert torch.equal(ids, ref_ids)
        assert torch.allclose(weights, ref_w, atol=1e-6)

    def test_h_mismatch_raises(self):
        cfg = make_cfg(E=4, H=8, K=1)
        with pytest.raises(ValueError):
            topk_router(torch.randn(3, 9), torch.randn(4, 8), cfg)


class TestFlatLayout:
    def test_flatten_layout(self):
        T, K = 5, 3
        ids = torch.arange(T * K).reshape(T, K) % 7
        flat_ids, flat_token = flatten_routing(ids)
        assert flat_ids.shape == (T * K,)
        assert flat_token.shape == (T * K,)
        # 第 t 个 token 占据槽位 [t*K, (t+1)*K)
        assert torch.equal(flat_token, torch.arange(T).repeat_interleave(K))
        assert torch.equal(flat_ids, ids.reshape(-1))

    def test_counts_and_offsets(self):
        flat_ids = torch.tensor([3, 0, 3, 1, 3, 1])
        counts = compute_expert_counts(flat_ids, num_experts=5)
        assert counts.tolist() == [1, 2, 0, 3, 0]  # expert 2、4 为空
        offsets = compute_expert_offsets(counts)
        assert offsets.tolist() == [0, 1, 3, 3, 6, 6]
        # 空 expert 区间长度为 0
        assert offsets[3] - offsets[2] == 0

    def test_counts_out_of_range_raises(self):
        with pytest.raises(IndexError):
            compute_expert_counts(torch.tensor([0, 3]), num_experts=3)


class TestSortAndPermutation:
    def test_stable_sort_preserves_within_expert_order(self):
        """稳定排序：同 expert 内保持 flat 顺序（token 序 → slot 序）。"""
        flat_ids = torch.tensor([2, 0, 2, 1, 2, 0])
        sort_idx, inv = sort_tokens_by_expert(flat_ids)
        sorted_ids = flat_ids[sort_idx]
        assert sorted_ids.tolist() == [0, 0, 1, 2, 2, 2]
        # expert 0 的两个槽位: flat 位置 1、5，顺序保持
        assert sort_idx[:2].tolist() == [1, 5]

    def test_inverse_permutation_roundtrip(self):
        torch.manual_seed(1)
        flat_ids = torch.randint(0, 4, (37,))
        sort_idx, inv = sort_tokens_by_expert(flat_ids)
        assert torch.equal(sort_idx[inv], torch.arange(37))
        assert torch.equal(inv[sort_idx], torch.arange(37))
        # 排序后按逆置换散回，恢复原布局
        assert torch.equal(sort_idx[inv[torch.arange(37)]], torch.arange(37))

    def test_align_routed_weights_follows_tokens(self):
        """权重对齐：permuted 布局中每行的权重对应其原 flat 槽位的权重。"""
        T, K = 6, 2
        torch.manual_seed(2)
        flat_weights = torch.rand(T * K)
        flat_ids = torch.randint(0, 3, (T * K,))
        sort_idx, _ = sort_tokens_by_expert(flat_ids)
        aligned = align_routed_weights(flat_weights, sort_idx)
        assert torch.allclose(aligned, flat_weights[sort_idx])
        # 与 ids 一致性：aligned[p] 属于 expert(flat_ids[sort_idx[p]])
        sorted_ids = flat_ids[sort_idx]
        assert torch.equal(sorted_ids, sorted_ids.sort().values)  # 非降序


class TestRouteAndLayout:
    def test_full_consistency(self):
        """offsets[-1] == T*K，counts 求和 == T*K，sort 后 ids 非降序。"""
        cfg = make_cfg(E=7, H=16, K=2)
        torch.manual_seed(3)
        h = torch.randn(23, 16)
        w = torch.randn(7, 16)
        r = route_and_layout(h, w, cfg)
        assert r.flat_ids.numel() == 23 * 2
        assert int(r.offsets[-1]) == 23 * 2
        assert int(r.counts.sum()) == 23 * 2
        sorted_ids = r.flat_ids[r.sort_idx]
        assert torch.equal(sorted_ids, sorted_ids.sort().values)
        for e in range(7):
            lo, hi = int(r.offsets[e]), int(r.offsets[e + 1])
            if hi > lo:
                assert (sorted_ids[lo:hi] == e).all()
            else:
                assert int(r.counts[e]) == 0  # 空 expert

    def test_empty_experts_with_loadgen(self):
        """sparse_experts 负载下 offsets 正确标记空 expert。"""
        cfg = make_cfg(E=8, H=8, K=2)
        logits = make_load_logits(30, 8, "sparse_experts", seed=0)
        probs = torch.softmax(logits, dim=-1)
        _, topk_ids = torch.topk(probs, k=2, dim=-1)
        flat_ids, _ = flatten_routing(topk_ids)
        counts = compute_expert_counts(flat_ids, 8)
        assert int((counts == 0).sum()) >= 1  # 至少一个空 expert
        offsets = compute_expert_offsets(counts)
        assert int(offsets[-1]) == 60

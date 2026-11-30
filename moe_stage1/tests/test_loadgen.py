"""负载分布生成器测试。"""

import torch
import pytest

from moe.loadgen import MODES, expert_load_stats, make_load_logits
from moe.routing import compute_expert_counts, flatten_routing


def ids_from_logits(logits, K):
    probs = torch.softmax(logits, dim=-1)
    _, topk_ids = torch.topk(probs, k=K, dim=-1)
    return topk_ids


class TestMakeLoadLogits:
    def test_shapes_and_valid_range(self):
        for mode in MODES:
            logits = make_load_logits(20, 6, mode, seed=0)
            assert logits.shape == (20, 6)
            assert torch.isfinite(logits).all()

    def test_no_duplicate_expert_within_token(self):
        """Gumbel-top-k 保证同一 token 不重复选专家。"""
        for mode in MODES:
            logits = make_load_logits(40, 8, mode, seed=1)
            _, ids = torch.topk(logits, k=3, dim=-1)
            for row in ids:
                assert row.unique().numel() == 3

    def test_uniform_is_balanced(self):
        logits = make_load_logits(2000, 8, "uniform", seed=2)
        _, ids = torch.topk(logits, k=2, dim=-1)
        counts = compute_expert_counts(flatten_routing(ids)[0], 8)
        stats = expert_load_stats(counts)
        # 均匀模式下 max/min 不应过分悬殊（统计意义，宽松阈值）
        assert stats["max"] < 3 * stats["mean"]
        assert stats["num_nonempty"] == 8

    def test_zipf_is_long_tail(self):
        logits = make_load_logits(2000, 16, "zipf", seed=3, zipf_alpha=1.5)
        _, ids = torch.topk(logits, k=1, dim=-1)
        counts = compute_expert_counts(flatten_routing(ids)[0], 16)
        stats = expert_load_stats(counts)
        assert stats["max"] > 4 * stats["mean"]   # 热点 expert
        assert stats["std"] > stats["mean"]        # 高离散度
        assert counts[0] > counts[-1]              # rank 0 最热

    def test_single_hot_concentrates(self):
        logits = make_load_logits(500, 10, "single_hot", seed=4)
        _, ids = torch.topk(logits, k=1, dim=-1)
        counts = compute_expert_counts(flatten_routing(ids)[0], 10)
        assert counts.max().item() > 400  # >80% 集中在一个 expert

    def test_multi_hot_concentrates(self):
        logits = make_load_logits(500, 10, "multi_hot", seed=5, num_hot=3)
        _, ids = torch.topk(logits, k=1, dim=-1)
        counts = compute_expert_counts(flatten_routing(ids)[0], 10)
        hot = counts.argsort(descending=True)[:3]
        assert counts[hot].sum().item() > 400  # 3 个 expert 吃掉 >80%

    def test_sparse_experts_produces_empty_expert(self):
        logits = make_load_logits(200, 8, "sparse_experts", seed=6)
        _, ids = torch.topk(logits, k=2, dim=-1)
        counts = compute_expert_counts(flatten_routing(ids)[0], 8)
        assert int((counts == 0).sum()) >= 1

    def test_deterministic_with_seed(self):
        a = make_load_logits(30, 5, "zipf", seed=9)
        b = make_load_logits(30, 5, "zipf", seed=9)
        assert torch.equal(a, b)

    def test_different_seeds_differ(self):
        a = make_load_logits(30, 5, "zipf", seed=9)
        b = make_load_logits(30, 5, "zipf", seed=10)
        assert not torch.equal(a, b)

    def test_invalid_mode_raises(self):
        with pytest.raises(ValueError):
            make_load_logits(10, 4, "nope", seed=0)

    def test_various_token_counts(self):
        """不同 T（含 1、非整除数）与 top_k 配置都能生成。"""
        for T, E, K in [(1, 4, 1), (7, 5, 3), (33, 12, 2), (128, 8, 8)]:
            logits = make_load_logits(T, E, "zipf", seed=11)
            _, ids = torch.topk(logits, k=K, dim=-1)
            assert ids.shape == (T, K)


class TestExpertLoadStats:
    def test_stats_values(self):
        counts = torch.tensor([0, 10, 20, 30])
        s = expert_load_stats(counts)
        assert s["min"] == 0 and s["max"] == 30
        assert s["mean"] == pytest.approx(15.0)
        assert s["num_nonempty"] == 3
        assert s["std"] > 0

    def test_single_expert_std(self):
        s = expert_load_stats(torch.tensor([5]))
        assert s["std"] == 0.0

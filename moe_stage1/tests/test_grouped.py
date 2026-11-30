"""Grouped GEMM（segment_matmul / grouped_expert_ffn / swiglu）测试。"""

import math

import torch
import torch.nn.functional as F
import pytest

from moe.grouped import grouped_expert_ffn, segment_matmul, swiglu
from moe.routing import compute_expert_counts, compute_expert_offsets, flatten_routing, sort_tokens_by_expert


class TestSwiglu:
    def test_hand_computed_values(self):
        """手算数值对拍（不用 F.silu 生成期望）：silu(0)=0, silu(1)=1/(1+e^-1), silu(-1)=-1/(1+e^1)。"""
        s1 = 1.0 / (1.0 + math.exp(-1.0))    # 0.7310585786300049
        s2 = -1.0 / (1.0 + math.exp(1.0))    # -0.2689414213699951
        g = torch.tensor([0.0, 1.0, -1.0, 2.0])
        u = torch.tensor([1.0, 2.0, 3.0, 0.5])
        expected = torch.tensor([0.0, 2.0 * s1, 3.0 * s2, 0.5 * (2.0 / (1.0 + math.exp(-2.0)))])
        assert torch.allclose(swiglu(g, u), expected, atol=1e-7)

    def test_formula_matches_definition(self):
        """公式定义对拍：silu(g)*u == g*sigmoid(g)*u。"""
        torch.manual_seed(0)
        g, u = torch.randn(16), torch.randn(16)
        assert torch.allclose(swiglu(g, u), g * torch.sigmoid(g) * u, atol=1e-6)


class TestSegmentMatmul:
    def _layout(self, T, E, K, seed):
        torch.manual_seed(seed)
        topk_ids = torch.randint(0, E, (T, K))
        flat_ids, flat_token = flatten_routing(topk_ids)
        counts = compute_expert_counts(flat_ids, E)
        offsets = compute_expert_offsets(counts)
        sort_idx, _ = sort_tokens_by_expert(flat_ids)
        return flat_ids, offsets, sort_idx

    def test_matches_per_expert_loop(self):
        """segment 结果与逐 expert 循环 matmul 完全一致。"""
        T, E, K, H, I = 15, 5, 2, 8, 6
        flat_ids, offsets, sort_idx = self._layout(T, E, K, seed=20)
        x_perm = torch.randn(T * K, H)
        weight = torch.randn(E, I, H)
        y = segment_matmul(x_perm, offsets, weight)
        assert y.shape == (T * K, I)
        for e in range(E):
            lo, hi = int(offsets[e]), int(offsets[e + 1])
            if hi > lo:
                assert torch.allclose(y[lo:hi], x_perm[lo:hi] @ weight[e].T, atol=1e-5)

    def test_all_experts_empty(self):
        """全空路由：T*K=0，输出空张量不报错。"""
        offsets = torch.zeros(4, dtype=torch.long)  # [E+1] = [0,0,0,0]
        x = torch.zeros(0, 8)
        weight = torch.randn(3, 5, 8)
        y = segment_matmul(x, offsets, weight)
        assert y.shape == (0, 5)

    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError):
            segment_matmul(torch.randn(4, 8), torch.tensor([0, 2, 4, 6]), torch.randn(2, 5, 8))
        with pytest.raises(ValueError):
            segment_matmul(torch.randn(5, 8), torch.tensor([0, 2, 4, 6]), torch.randn(3, 5, 8))


class TestGroupedExpertFFN:
    def test_matches_naive_single_expert_math(self):
        """对每个非空 expert，grouped 区间结果 = 单专家 FFN 逐行结果。"""
        T, E, K, H, I = 12, 6, 2, 8, 10
        torch.manual_seed(21)
        topk_ids = torch.randint(0, E, (T, K))
        flat_ids, flat_token = flatten_routing(topk_ids)
        counts = compute_expert_counts(flat_ids, E)
        offsets = compute_expert_offsets(counts)
        sort_idx, _ = sort_tokens_by_expert(flat_ids)
        h = torch.randn(T, H)
        x_perm = h[flat_token[sort_idx]]
        gate = torch.randn(E, I, H)
        up = torch.randn(E, I, H)
        down = torch.randn(E, H, I)

        y = grouped_expert_ffn(x_perm, offsets, gate, up, down)
        assert y.shape == (T * K, H)
        for e in range(E):
            lo, hi = int(offsets[e]), int(offsets[e + 1])
            if hi > lo:
                xe = x_perm[lo:hi]
                ref = F.linear(F.silu(F.linear(xe, gate[e])) * F.linear(xe, up[e]), down[e])
                assert torch.allclose(y[lo:hi], ref, atol=1e-5)

    def test_empty_expert_segments_content(self):
        """含空 expert 的 offsets：逐行对照独立计算的行内容，空区间行数正确。"""
        # 行分配: rows 0-1 -> expert 1, rows 2-3 -> expert 3; expert 0/2 空
        offsets = torch.tensor([0, 0, 2, 2, 4], dtype=torch.long)
        x = torch.randn(4, 4)
        gate = torch.randn(4, 6, 4)
        up = torch.randn(4, 6, 4)
        down = torch.randn(4, 4, 6)
        y = grouped_expert_ffn(x, offsets, gate, up, down)
        assert y.shape == (4, 4)
        # 独立逐行计算（不走 segment_matmul）
        assign = [1, 1, 3, 3]
        for row, e in enumerate(assign):
            xe = x[row]
            ref = F.linear(F.silu(F.linear(xe, gate[e])) * F.linear(xe, up[e]), down[e])
            assert torch.allclose(y[row], ref, atol=1e-5)

    def test_grad_flows_through(self):
        """grouped 路径可反传，专家权重梯度非零。"""
        offsets = torch.tensor([0, 2, 4], dtype=torch.long)
        x = torch.randn(4, 4, requires_grad=True)
        gate = torch.randn(2, 6, 4, requires_grad=True)
        up = torch.randn(2, 6, 4, requires_grad=True)
        down = torch.randn(2, 4, 6, requires_grad=True)
        y = grouped_expert_ffn(x, offsets, gate, up, down)
        y.sum().backward()
        assert gate.grad is not None and gate.grad.abs().sum() > 0
        assert down.grad is not None and down.grad.abs().sum() > 0

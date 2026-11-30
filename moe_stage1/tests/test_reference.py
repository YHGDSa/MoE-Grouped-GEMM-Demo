"""Naive 与 Permute-based MoE 的一致性、边界与梯度测试。"""

import itertools

import pytest
import torch

from moe.config import MoEConfig
from moe.loadgen import make_load_logits
from moe.reference import MoELayer, naive_moe, permute_moe

ATOL = 1e-5
RTOL = 1e-4


def build(T, cfg, mode="uniform", seed=0, logits=None):
    """构造输入并返回两个版本的输出与公共权重。"""
    torch.manual_seed(seed)
    layer = MoELayer(cfg, dispatch="permute")
    h = torch.randn(T, cfg.hidden_size)
    if logits is None:
        logits = make_load_logits(T, cfg.num_experts, mode, seed=seed + 100)
    args = (h, layer.router_weight, layer.gate_proj, layer.up_proj, layer.down_proj, cfg)
    out_n = naive_moe(*args, router_logits=logits)
    out_p = permute_moe(*args, router_logits=logits)
    return out_n, out_p, layer


class TestNaiveVsPermuteAlignment:
    @pytest.mark.parametrize("E,H,I,K,norm", [
        (4, 8, 12, 1, True),
        (4, 8, 12, 2, True),
        (7, 16, 24, 3, True),
        (6, 32, 17, 2, False),   # 非整除 I
        (3, 8, 16, 3, False),
        (5, 64, 128, 2, True),
    ])
    def test_output_aligned_small_configs(self, E, H, I, K, norm):
        cfg = MoEConfig(num_experts=E, hidden_size=H, intermediate_size=I, top_k=K,
                         norm_topk_prob=norm)
        out_n, out_p, _ = build(19, cfg, mode="uniform", seed=1)
        assert torch.allclose(out_n.output, out_p.output, atol=ATOL, rtol=RTOL)

    def test_extreme_long_tail(self):
        """极端长尾（zipf_alpha=2.0）：少数 expert 承接绝大多数 token。"""
        cfg = MoEConfig(num_experts=16, hidden_size=16, intermediate_size=32, top_k=2)
        logits = make_load_logits(50, 16, "zipf", seed=7, zipf_alpha=2.0)
        out_n, out_p, _ = build(50, cfg, logits=logits, seed=2)
        assert torch.allclose(out_n.output, out_p.output, atol=ATOL, rtol=RTOL)
        s = out_p.routing.counts.to(torch.float64)
        assert float(s.max()) > 4 * float(s.mean())  # 确实长尾

    def test_empty_experts(self):
        """部分 expert 完全为空时输出仍对齐。"""
        cfg = MoEConfig(num_experts=8, hidden_size=16, intermediate_size=32, top_k=2)
        logits = make_load_logits(24, 8, "sparse_experts", seed=3)
        out_n, out_p, _ = build(24, cfg, logits=logits, seed=4)
        assert int((out_p.routing.counts == 0).sum()) >= 1
        assert torch.allclose(out_n.output, out_p.output, atol=ATOL, rtol=RTOL)

    def test_single_expert_concentration(self):
        cfg = MoEConfig(num_experts=6, hidden_size=16, intermediate_size=32, top_k=2)
        logits = make_load_logits(30, 6, "single_hot", seed=5)
        out_n, out_p, _ = build(30, cfg, logits=logits, seed=6)
        assert torch.allclose(out_n.output, out_p.output, atol=ATOL, rtol=RTOL)

    def test_multi_expert_concentration(self):
        cfg = MoEConfig(num_experts=10, hidden_size=16, intermediate_size=32, top_k=3)
        logits = make_load_logits(30, 10, "multi_hot", seed=8)
        out_n, out_p, _ = build(30, cfg, logits=logits, seed=9)
        assert torch.allclose(out_n.output, out_p.output, atol=ATOL, rtol=RTOL)

    def test_non_divisible_dims(self):
        """T、H、I 均为质数/非 block 大小倍数。"""
        cfg = MoEConfig(num_experts=5, hidden_size=13, intermediate_size=29, top_k=2)
        out_n, out_p, _ = build(7, cfg, seed=10)
        assert torch.allclose(out_n.output, out_p.output, atol=ATOL, rtol=RTOL)

    def test_one_token(self):
        cfg = MoEConfig(num_experts=4, hidden_size=8, intermediate_size=16, top_k=2)
        out_n, out_p, _ = build(1, cfg, seed=11)
        assert torch.allclose(out_n.output, out_p.output, atol=ATOL, rtol=RTOL)

    def test_topk_equals_num_experts(self):
        """top_k == E：所有 expert 都被每个 token 选中。"""
        cfg = MoEConfig(num_experts=4, hidden_size=8, intermediate_size=16, top_k=4)
        out_n, out_p, _ = build(5, cfg, seed=12)
        assert torch.allclose(out_n.output, out_p.output, atol=ATOL, rtol=RTOL)
        assert int((out_p.routing.counts == 0).sum()) == 0


class TestGradients:
    def _backward_both(self, cfg, T, seed):
        torch.manual_seed(seed)
        layer = MoELayer(cfg, dispatch="permute")
        h = torch.randn(T, cfg.hidden_size)
        params = [layer.router_weight, layer.gate_proj, layer.up_proj, layer.down_proj]
        outs = []
        for dispatch_fn in (naive_moe, permute_moe):
            for p in params:
                p.grad = None
            h_req = h.clone().requires_grad_(True)
            out = dispatch_fn(h_req, *params, cfg).output
            out.square().mean().backward()
            outs.append((out.detach().clone(), h_req.grad.clone(), [p.grad.clone() for p in params]))
        return outs

    @pytest.mark.parametrize("K", [1, 2, 3])
    def test_gradients_match(self, K):
        """两个版本的输入梯度与参数梯度一致（autograd 语义相同）。"""
        cfg = MoEConfig(num_experts=5, hidden_size=12, intermediate_size=20, top_k=K)
        (out_n, g_n, ps_n), (out_p, g_p, ps_p) = self._backward_both(cfg, 14, seed=20)
        assert torch.allclose(out_n, out_p, atol=ATOL, rtol=RTOL)
        assert torch.allclose(g_n, g_p, atol=ATOL, rtol=RTOL)
        for a, b in zip(ps_n, ps_p):
            assert torch.allclose(a, b, atol=ATOL, rtol=RTOL)

    def test_all_grads_nonzero(self):
        """router 与三组专家权重都能收到非零梯度。"""
        cfg = MoEConfig(num_experts=4, hidden_size=8, intermediate_size=16, top_k=2)
        (_, g_n, ps_n), _ = self._backward_both(cfg, 10, seed=21)
        assert g_n.abs().sum() > 0
        for g in ps_n:
            assert g.abs().sum() > 0

    def test_module_backward_interface(self):
        """MoELayer 作为 nn.Module 端到端 backward 可用。"""
        cfg = MoEConfig(num_experts=4, hidden_size=8, intermediate_size=16, top_k=2)
        torch.manual_seed(22)
        layer = MoELayer(cfg, dispatch="naive")
        h = torch.randn(6, 8, requires_grad=True)
        loss = layer(h).sum()
        loss.backward()
        assert h.grad is not None
        for name in ("router_weight", "gate_proj", "up_proj", "down_proj"):
            assert getattr(layer, name).grad is not None

    def test_optimizer_step(self):
        """梯度可被优化器消费（反向接口可用性的集成检查）。"""
        cfg = MoEConfig(num_experts=3, hidden_size=8, intermediate_size=12, top_k=2)
        torch.manual_seed(23)
        layer = MoELayer(cfg, dispatch="permute")
        opt = torch.optim.SGD(layer.parameters(), lr=0.1)
        h = torch.randn(8, 8)
        before = layer.down_proj.detach().clone()
        loss = layer(h).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        assert not torch.allclose(layer.down_proj, before)


class TestAuxOutputs:
    def test_expert_input_shape(self):
        cfg = MoEConfig(num_experts=4, hidden_size=8, intermediate_size=16, top_k=3)
        out_n, out_p, _ = build(9, cfg, seed=30)
        assert out_p.expert_input.shape == (9 * 3, 8)
        assert out_n.expert_input is None

    def test_routing_metadata(self):
        cfg = MoEConfig(num_experts=4, hidden_size=8, intermediate_size=16, top_k=2)
        out_n, out_p, _ = build(9, cfg, seed=31)
        for r in (out_n.routing, out_p.routing):
            assert r.counts.sum() == 18
            assert r.offsets.numel() == 5
            assert r.sort_idx.numel() == 18
            assert r.inverse_perm.numel() == 18
        # 两版本排布元数据完全一致
        assert torch.equal(out_n.routing.sort_idx, out_p.routing.sort_idx)
        assert torch.equal(out_n.routing.offsets, out_p.routing.offsets)


class TestConfigValidation:
    @pytest.mark.parametrize("kwargs", [
        {"top_k": 0}, {"top_k": 5}, {"num_experts": 0},
        {"hidden_size": 0}, {"activation": "gelu"},
    ])
    def test_invalid_config_raises(self, kwargs):
        base = dict(num_experts=4, hidden_size=8, intermediate_size=16, top_k=2)
        with pytest.raises(ValueError):
            MoEConfig(**{**base, **kwargs})

    def test_invalid_dispatch_raises(self):
        with pytest.raises(ValueError):
            MoELayer(MoEConfig(), dispatch="nope")

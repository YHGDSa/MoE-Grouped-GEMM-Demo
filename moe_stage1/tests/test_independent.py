"""独立完整 MoE Reference 对拍与路由契约测试。

本文件刻意**不复用** moe.routing / moe.permute / moe.grouped / moe.reference
中的任何路由与排布逻辑：独立实现逐 token 逐 slot 的朴素前向（纯 torch
基础算子 + Python 循环），用于发现两个项目版本共享同一错误时测试全绿
的盲区（如 K=1 归一化契约错误）。

契约测试同时覆盖：
- norm_topk_prob=True 时任意 K（含 K=1）权重和必须为 1；
- K=1 + norm=True 的 MoE 输出必须等于所选专家的完整 FFN 输出；
- 注入 logits 形状不匹配必须显式报错（不得静默丢弃 token）。
"""

import pytest
import torch
import torch.nn.functional as F

from moe.benchmark import run_benchmark
from moe.config import MoEConfig
from moe.reference import MoELayer, naive_moe, permute_moe

ATOL = 1e-5
RTOL = 1e-4


# ---------------------------------------------------------------------------
# 独立参考实现（与项目代码零依赖）
# ---------------------------------------------------------------------------


def independent_moe_forward(
    hidden: torch.Tensor,
    router_weight: torch.Tensor,
    gate: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
    top_k: int,
    norm_topk_prob: bool,
) -> torch.Tensor:
    """逐 token、逐 slot 的朴素 MoE 前向，只使用基础 torch 算子。"""
    T = hidden.shape[0]
    # F.linear 与项目实现同属基础原语，仅用于消除不同 matmul 路径的
    # 归约顺序噪声；路由决策（softmax/topk/归一化）仍为独立实现。
    probs = torch.softmax(F.linear(hidden, router_weight), dim=-1)
    weights, ids = torch.topk(probs, k=top_k, dim=-1)
    if norm_topk_prob:
        weights = weights / weights.sum(dim=-1, keepdim=True)
    out = torch.zeros_like(hidden)
    for t in range(T):
        for k in range(top_k):
            e = int(ids[t, k])
            x = hidden[t]
            h = F.silu(gate[e] @ x) * (up[e] @ x)
            y = down[e] @ h
            out[t] += weights[t, k] * y  # 保持张量形式，保证 router 梯度可回传
    return out


def independent_moe_forward_and_grads(
    hidden: torch.Tensor,
    router_weight: torch.Tensor,
    gate: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
    top_k: int,
    norm_topk_prob: bool,
):
    """独立参考前向 + 对 mean(out^2) 的 backward，返回输出与各梯度。"""
    h = hidden.clone().requires_grad_(True)
    r = router_weight.clone().requires_grad_(True)
    g = gate.clone().requires_grad_(True)
    u = up.clone().requires_grad_(True)
    d = down.clone().requires_grad_(True)
    out = independent_moe_forward(h, r, g, u, d, top_k, norm_topk_prob)
    out.square().mean().backward()
    return out.detach(), h.grad, r.grad, g.grad, u.grad, d.grad


def project_forward_and_grads(fn, hidden, router_weight, gate, up, down, cfg):
    h = hidden.clone().requires_grad_(True)
    params = [router_weight.clone().requires_grad_(True),
              gate.clone().requires_grad_(True),
              up.clone().requires_grad_(True),
              down.clone().requires_grad_(True)]
    out = fn(h, *params, cfg).output
    out.square().mean().backward()
    return out.detach(), h.grad, [p.grad for p in params]


# ---------------------------------------------------------------------------
# 多配置多种子前向/梯度对拍
# ---------------------------------------------------------------------------

CONFIG_CASES = [
    # (T, E, H, I, K, norm, seeds)
    (9, 4, 8, 16, 1, True, (0, 1)),
    (9, 4, 8, 16, 1, False, (0,)),
    (13, 6, 12, 21, 2, True, (0, 1, 2)),
    (37, 8, 16, 32, 3, True, (0,)),
    (7, 5, 13, 29, 2, False, (0,)),   # 非整除维度
    (5, 4, 8, 16, 4, True, (0,)),     # K == E
    (65, 10, 24, 40, 2, True, (0,)),  # 非整除 T
]


def _grad_close(a: torch.Tensor | None, ref: torch.Tensor | None) -> bool:
    """梯度比较：相对范数 <= 1e-5，或绝对 max-diff <= 1e-4。

    双判据的原因：
    - 大梯度下 fp32 归约顺序噪声与幅度成正比，逐元素 allclose 会误报；
    - K=1 + norm=True 时 router 梯度数学上恒为 0，残余是 fp32 除法
      舍入尘埃（~1e-6），相对判据反而会被尘埃的微小范数误报。
    """
    if a is None or ref is None:
        return a is None and ref is None
    rel = float((a - ref).norm()) / max(float(ref.norm()), 1e-30)
    abs_max = float((a - ref).abs().max())
    return rel <= 1e-5 or abs_max <= 1e-4


@pytest.mark.parametrize("T,E,H,I,K,norm,seeds", CONFIG_CASES)
def test_forward_and_grads_vs_independent(T, E, H, I, K, norm, seeds):
    cfg = MoEConfig(num_experts=E, hidden_size=H, intermediate_size=I,
                    top_k=K, norm_topk_prob=norm)
    for seed in seeds:
        torch.manual_seed(seed)
        hidden = torch.randn(T, H)
        router = torch.randn(E, H)
        gate, up, down = torch.randn(E, I, H), torch.randn(E, I, H), torch.randn(E, H, I)

        ref_out, ref_hg, ref_rg, ref_gg, ref_ug, ref_dg = \
            independent_moe_forward_and_grads(hidden, router, gate, up, down, K, norm)

        for fn in (naive_moe, permute_moe):
            out, hg, pgs = project_forward_and_grads(fn, hidden, router, gate, up, down, cfg)
            # CPU FP32 GEMV/GEMM reduction-order evidence: at [22,6],
            # abs error 5.2154e-5 exceeded 4.3749e-5; FP64 max error 4.55e-13.
            # This allowance applies only to this multi-config forward check.
            cpu_fp32 = out.device.type == "cpu" and out.dtype == torch.float32
            atol, rtol = (2e-5, 2e-4) if cpu_fp32 else (ATOL, RTOL)
            assert torch.allclose(out, ref_out, atol=atol, rtol=rtol)
            assert _grad_close(hg, ref_hg)
            assert _grad_close(pgs[0], ref_rg)
            assert _grad_close(pgs[1], ref_gg)
            assert _grad_close(pgs[2], ref_ug)
            assert _grad_close(pgs[3], ref_dg)


# ---------------------------------------------------------------------------
# 路由契约测试
# ---------------------------------------------------------------------------

class TestRoutingContract:
    def test_norm_weights_sum_to_one_all_k(self):
        """norm_topk_prob=True 时，任意 K（含 1）权重和必须为 1。"""
        torch.manual_seed(0)
        h, w = torch.randn(12, 16), torch.randn(6, 16)
        for K in (1, 2, 3, 6):
            cfg = MoEConfig(num_experts=6, hidden_size=16, intermediate_size=24,
                            top_k=K, norm_topk_prob=True)
            from moe.routing import topk_router
            weights, _ = topk_router(h, w, cfg)
            assert torch.allclose(weights.sum(-1), torch.ones(12), atol=1e-6), f"K={K}"

    def test_k1_norm_output_not_scaled_by_prob(self):
        """K=1 + norm=True：MoE 输出必须等于所选专家的完整 FFN 输出（缩放系数为 1）。"""
        torch.manual_seed(0)
        E, H, I = 4, 8, 16
        cfg = MoEConfig(num_experts=E, hidden_size=H, intermediate_size=I,
                        top_k=1, norm_topk_prob=True)
        hidden = torch.randn(6, H)
        router = torch.randn(E, H)
        gate, up, down = torch.randn(E, I, H), torch.randn(E, I, H), torch.randn(E, H, I)

        ref_out = independent_moe_forward(hidden, router, gate, up, down, 1, True)
        out = permute_moe(hidden, router, gate, up, down, cfg).output
        assert torch.allclose(out, ref_out, atol=ATOL, rtol=RTOL)
        # 关键断言：不因 softmax 概率被额外缩放（此前 bug 的直接复现检查）
        probs = torch.softmax(hidden @ router.T, dim=-1)
        max_prob = probs.max(-1).values
        full = independent_moe_forward(hidden, router, gate, up, down, 1, False) \
            / max_prob.unsqueeze(-1)
        assert torch.allclose(out, full, atol=ATOL, rtol=RTOL)

    def test_k1_norm_module_forward(self):
        """MoELayer 端到端 K=1：输出与独立参考一致。"""
        cfg = MoEConfig(num_experts=3, hidden_size=8, intermediate_size=12,
                        top_k=1, norm_topk_prob=True)
        torch.manual_seed(1)
        layer = MoELayer(cfg, dispatch="permute")
        h = torch.randn(5, 8)
        ref = independent_moe_forward(h, layer.router_weight.detach(),
                                      layer.gate_proj.detach(), layer.up_proj.detach(),
                                      layer.down_proj.detach(), 1, True)
        assert torch.allclose(layer(h), ref, atol=ATOL, rtol=RTOL)


class TestInjectedLogitsValidation:
    def test_router_logits_wrong_shape_raises(self):
        """注入 logits 形状与 (T, E) 不符必须报错，不得静默丢 token。"""
        cfg = MoEConfig(num_experts=4, hidden_size=8, intermediate_size=16, top_k=2)
        h = torch.randn(3, 8)
        router = torch.randn(4, 8)
        gate, up, down = torch.randn(4, 16, 8), torch.randn(4, 16, 8), torch.randn(4, 8, 16)
        bad_logits = torch.randn(1, 3)  # [1,3] != [3,4]
        for fn in (naive_moe, permute_moe):
            with pytest.raises(ValueError):
                fn(h, router, gate, up, down, cfg, router_logits=bad_logits)

    def test_router_weight_wrong_shape_raises(self):
        """router_weight 形状与 (E, H) 不符必须报错。"""
        cfg = MoEConfig(num_experts=4, hidden_size=8, intermediate_size=16, top_k=2)
        with pytest.raises(ValueError):
            permute_moe(torch.randn(3, 8), torch.randn(3, 8),  # E 不匹配
                        torch.randn(4, 16, 8), torch.randn(4, 16, 8),
                        torch.randn(4, 8, 16), cfg)


# ---------------------------------------------------------------------------
# Benchmark 负载标签契约
# ---------------------------------------------------------------------------

class TestBenchmarkLoadLabel:
    def test_layer_router_mode_label_uncontrolled(self):
        """真实 router 模式不得沿用请求的负载 mode 标签。"""
        cfg = MoEConfig(num_experts=8, hidden_size=16, intermediate_size=24, top_k=2)
        report = run_benchmark(cfg, 256, "single_hot", seed=4, warmup=0, iters=1,
                               use_layer_router=True)
        assert "uncontrolled" in report["load_mode"] or "layer_router" in report["load_mode"]
        assert report["requested_mode"] == "single_hot"
        assert report["use_layer_router"] is True
        assert report["router_matmul_included"] is True

    def test_injected_mode_timing_scope_declared(self):
        """注入模式必须声明排除 router matmul 的计时范围。"""
        cfg = MoEConfig(num_experts=4, hidden_size=16, intermediate_size=24, top_k=2)
        report = run_benchmark(cfg, 64, "zipf", seed=0, warmup=0, iters=1)
        assert report["load_mode"] == "zipf"
        assert report["router_matmul_included"] is False
        assert "excludes router matmul" in report["timing_scope"]
        assert "seed" in report and "warmup" in report and "iters" in report

"""负载分布生成器。

目标：为测试与 benchmark 构造可控的 router 输入，覆盖
均匀 / Zipf 长尾 / 单 expert 集中 / 多 expert 集中 / 空 expert 等场景。

实现方式：为每个 expert 构造一个先验采样权重 prior [E]，在每个 token
上叠加 Gumbel 噪声（Gumbel-top-k 技巧）得到 logits [T, E]：
    logits[t, e] = log(prior[e]) + Gumbel noise
对 logits 取 Top-K 即为「按先验分布无放回抽 K 个专家」，天然保证
同一 token 内不重复选专家，且权重可由 softmax(logits) 推出，与
真实 router 的输出形态一致。

注意：GPU 阶段会直接用真实训练数据产生长尾；本生成器用于在无数据
条件下复现负载形态。
"""

import math

import torch

MODES = ("uniform", "zipf", "single_hot", "multi_hot", "sparse_experts")


def make_load_logits(
    num_tokens: int,
    num_experts: int,
    mode: str = "uniform",
    *,
    seed: int = 0,
    zipf_alpha: float = 1.3,
    num_hot: int | None = None,
    empty_ratio: float = 0.25,
    device: str = "cpu",
) -> torch.Tensor:
    """生成 [T, E] 的 router logits，使其 Top-K 负载服从指定分布形态。

    Args:
        num_tokens: T。
        num_experts: E。
        mode: 见 MODES。
        seed: 随机种子（生成器完全确定）。
        zipf_alpha: Zipf 指数 s，越大越长尾（prior ∝ 1/(rank+1)^s）。
        num_hot: single_hot / multi_hot 模式下集中 expert 的数量
            （single_hot 固定为 1，multi_hot 默认 max(2, E//8)）。
        empty_ratio: sparse_experts 模式下被置空的 expert 比例
            （这些 expert 的 prior 极小，实际不会被选中 → 空 expert）。
        device: 输出设备。

    Returns:
        logits [T, E] float32。
    """
    if mode not in MODES:
        raise ValueError(f"mode 仅支持 {MODES}, got {mode!r}")
    if num_tokens < 1 or num_experts < 1:
        raise ValueError("num_tokens / num_experts 必须为正")
    gen = torch.Generator(device="cpu").manual_seed(seed)

    prior = torch.ones(num_experts, dtype=torch.float64)

    if mode == "zipf":
        ranks = torch.arange(num_experts, dtype=torch.float64)
        prior = 1.0 / torch.pow(ranks + 1.0, zipf_alpha)
    elif mode == "single_hot":
        hot = int(torch.randint(0, num_experts, (1,), generator=gen))
        prior = torch.full((num_experts,), 1e-6, dtype=torch.float64)
        prior[hot] = 1.0
    elif mode == "multi_hot":
        k = num_hot if num_hot is not None else max(2, num_experts // 8)
        k = min(k, num_experts)
        hot = torch.randperm(num_experts, generator=gen)[:k]
        prior = torch.full((num_experts,), 1e-6, dtype=torch.float64)
        prior[hot] = torch.linspace(1.0, 0.3, k, dtype=torch.float64)
    elif mode == "sparse_experts":
        n_empty = max(1, int(round(num_experts * empty_ratio)))
        empty = torch.randperm(num_experts, generator=gen)[:n_empty]
        prior[empty] = 1e-30  # Gumbel 噪声无法弥补 log(prior) 的差距 → 必空

    # Gumbel-top-k：无放回地按 prior 采样 top_k 个 expert
    gumbel = -torch.log(-torch.log(torch.rand(num_tokens, num_experts, generator=gen, dtype=torch.float64)))
    logits = torch.log(prior).unsqueeze(0) + gumbel
    return logits.to(torch.float32).to(device)


def expert_load_stats(counts: torch.Tensor) -> dict[str, float]:
    """expert 负载统计：min / mean / max / std / 非空 expert 数。"""
    c = counts.to(torch.float64)
    return {
        "min": float(c.min()),
        "max": float(c.max()),
        "mean": float(c.mean()),
        "std": float(c.std()) if c.numel() > 1 else 0.0,
        "num_nonempty": int((c > 0).sum()),
    }

"""Router Top-K 与数据排布的核心工具。

统一约定（docs/design.md 有完整说明）:

- 输入 hidden_states: [T, H]，router_weight: [E, H]。
- 路由: logits = hidden @ router_weight.T，对**全部专家**做 softmax 得到
  概率，再取 Top-K。norm_topk_prob=True 时对选中的 K 个概率再归一化。
- flat 布局: topk_ids [T, K] 展平为 flat_ids [T*K]，第 t 个 token 占据
  槽位 [t*K, (t+1)*K)，即 flat_token[t] = t (K 次重复)。
- expert_sort: 对 flat_ids 做稳定排序得到 sort_idx（permuted 位置 p 收纳
  flat 位置 sort_idx[p]）与 inverse_perm（flat 位置 f 应写入 permuted 位置
  inverse_perm[f]）。稳定排序保证同 expert 内 token 顺序不变，是
  Naive 与 Permute 两版本数值可比性的前提。
- offsets: 长度 E+1 的独占前缀和，Expert e 的区间是
  [offsets[e], offsets[e+1])，空专家区间长度为 0。
"""

from typing import NamedTuple

import torch
import torch.nn.functional as F

from moe.config import MoEConfig


class RoutingResult(NamedTuple):
    """一次路由的完整输出，供上层与测试复用。

    - topk_weights/topk_ids: [T, K]
    - flat_ids / flat_weights / flat_token: [T*K]
    - counts: [E] 每个 expert 收到的 (token, slot) 数
    - offsets: [E+1] 独占前缀和
    - sort_idx: [T*K] expert 稳定排序的 gather 索引
    - inverse_perm: [T*K] sort_idx 的逆置换
    """

    topk_weights: torch.Tensor
    topk_ids: torch.Tensor
    flat_ids: torch.Tensor
    flat_weights: torch.Tensor
    flat_token: torch.Tensor
    counts: torch.Tensor
    offsets: torch.Tensor
    sort_idx: torch.Tensor
    inverse_perm: torch.Tensor


def topk_router(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    config: MoEConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Router Top-K。

    Args:
        hidden_states: [T, H]。
        router_weight: [E, H]。
        config: 路由配置（使用 top_k 与 norm_topk_prob）。

    Returns:
        (topk_weights [T, K], topk_ids [T, K] long)。
        始终先 softmax 全部专家再取 Top-K；norm_topk_prob=True 时把
        选中的 K 个权重归一化到和为 1（Mixtral 语义，对 K=1 同样执行：
        归一化后权重恒为 1，不再等于 softmax 概率）。
    """
    if hidden_states.dim() != 2:
        raise ValueError(f"hidden_states 需要 [T, H], got {tuple(hidden_states.shape)}")
    expected_router_shape = (config.num_experts, hidden_states.shape[-1])
    if tuple(router_weight.shape) != expected_router_shape:
        raise ValueError(
            f"router_weight 形状 {tuple(router_weight.shape)} 与 "
            f"(E, H)={expected_router_shape} 不匹配"
        )
    logits = F.linear(hidden_states, router_weight)  # [T, E]
    probs = torch.softmax(logits, dim=-1)
    topk_weights, topk_ids = torch.topk(probs, k=config.top_k, dim=-1)
    if config.norm_topk_prob:
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    return topk_weights, topk_ids


def flatten_routing(topk_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """[T, K] 的路由结果展平为 flat 布局。

    Returns:
        (flat_ids [T*K], flat_token [T*K])，flat_token 为
        arange(T) repeat_interleave(K)。
    """
    if topk_ids.dim() != 2:
        raise ValueError(f"topk_ids 需要 [T, K], got {tuple(topk_ids.shape)}")
    num_tokens, top_k = topk_ids.shape
    flat_ids = topk_ids.reshape(-1).contiguous()
    flat_token = torch.arange(
        num_tokens, device=topk_ids.device, dtype=torch.long
    ).repeat_interleave(top_k)
    return flat_ids, flat_token


def compute_expert_counts(flat_ids: torch.Tensor, num_experts: int) -> torch.Tensor:
    """统计每个 expert 的 (token, slot) 数。空 expert 计数为 0。

    Returns:
        counts [E] (long)。
    """
    if flat_ids.numel() and (flat_ids.min() < 0 or flat_ids.max() >= num_experts):
        raise IndexError("flat_ids 存在越界的 expert id")
    counts = torch.bincount(flat_ids, minlength=num_experts)
    return counts.to(torch.long)


def compute_expert_offsets(counts: torch.Tensor) -> torch.Tensor:
    """counts -> 独占前缀和 offsets [E+1]。

    Expert e 的变长区间为 [offsets[e], offsets[e+1])；空专家区间长度 0。
    """
    return torch.cat(
        [counts.new_zeros(1), torch.cumsum(counts, dim=0)]
    )


def sort_tokens_by_expert(flat_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """对 flat_ids 做稳定排序，产出 permute / unpermute 所需的两个置换。

    Returns:
        (sort_idx, inverse_perm)，均为 [T*K] long:
        - sort_idx[p] = permuted 位置 p 对应的 flat 位置；
        - inverse_perm[f] = flat 位置 f 在 permuted 布局中的位置。
        满足 sort_idx[inverse_perm[f]] == f。
    """
    sort_idx = torch.argsort(flat_ids, stable=True)
    inverse_perm = torch.empty_like(sort_idx)
    inverse_perm[sort_idx] = torch.arange(sort_idx.numel(), device=sort_idx.device)
    return sort_idx, inverse_perm


def align_routed_weights(
    flat_weights: torch.Tensor, sort_idx: torch.Tensor
) -> torch.Tensor:
    """把 [T*K] 的路由权重按 expert 排序对齐到 permuted 布局。"""
    return flat_weights.index_select(0, sort_idx)


def route_and_layout(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    config: MoEConfig,
) -> RoutingResult:
    """一步完成路由 + 全部数据排布推导，供两个 MoE 版本共用。

    这是 Naive / Permute-based 语义一致性的关键：两个版本看到的是
    完全相同的路由决策与排序结果。
    """
    topk_weights, topk_ids = topk_router(hidden_states, router_weight, config)
    flat_ids, flat_token = flatten_routing(topk_ids)
    flat_weights = topk_weights.reshape(-1).contiguous()
    counts = compute_expert_counts(flat_ids, config.num_experts)
    offsets = compute_expert_offsets(counts)
    sort_idx, inverse_perm = sort_tokens_by_expert(flat_ids)
    return RoutingResult(
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        flat_ids=flat_ids,
        flat_weights=flat_weights,
        flat_token=flat_token,
        counts=counts,
        offsets=offsets,
        sort_idx=sort_idx,
        inverse_perm=inverse_perm,
    )

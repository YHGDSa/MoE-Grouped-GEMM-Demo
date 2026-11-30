"""MoE 参考实现：Naive 与 Permute-based 两个语义一致的版本。

两个版本共用 moe.routing.route_and_layout 产生的**同一份**路由决策与
数据排布，因此输出差异只来自数据移动与矩阵乘的组织方式：

A. naive_moe:
   对每个 expert，用布尔掩码从 flat 布局中 gather 出其 token 行，
   循环执行 expert FFN，再把结果乘路由权重 index_add_ 回 token 顺序。
   路由负载不均衡时 gather 出的行数随 expert 变化，访存零散。

B. permute_moe:
   用 sort_idx 一次性把全部 token permute 成 expert 分组布局，
   交给 grouped_expert_ffn 按 offsets 区间做 Grouped GEMM，
   最后 unpermute + 路由权重合并。

两者都是纯可微算子组合，backward 由 autograd 完成。
"""

from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from moe.config import MoEConfig
from moe.grouped import grouped_expert_ffn, swiglu
from moe.permute import permute_tokens, unpermute_tokens
from moe.routing import RoutingResult, route_and_layout


class MoEOutput(NamedTuple):
    """MoE 前向输出。

    output: [T, H] 合并后的输出。
    routing: route_and_layout 结果（测试 / benchmark / 诊断用）。
    expert_input: [T*K, H] expert 分组布局下的输入（permute 版；
        naive 版为 None，避免额外复制）。
    """

    output: torch.Tensor
    routing: RoutingResult
    expert_input: torch.Tensor | None


def expert_mlp(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    up_weight: torch.Tensor,
    down_weight: torch.Tensor,
) -> torch.Tensor:
    """单专家 FFN: down( swiglu(gate(x), up(x)) )。

    参数为该 expert 的权重张量: gate/up [I, H]，down [H, I]。
    """
    h = swiglu(F.linear(x, gate_weight), F.linear(x, up_weight))
    return F.linear(h, down_weight)


def _finalize_routing(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    router_logits: torch.Tensor | None,
    config: MoEConfig,
) -> RoutingResult:
    """统一入口：router_logits 为 None 时由 router_weight 现算。

    benchmark / 负载实验可通过注入 loadgen 生成的 logits 精确控制
    负载形态，而不改变 MoE 主体的代码路径。
    """
    if router_logits is None:
        return route_and_layout(hidden_states, router_weight, config)
    from moe.routing import (
        compute_expert_counts,
        compute_expert_offsets,
        flatten_routing,
        sort_tokens_by_expert,
    )
    import torch.nn.functional as F

    expected_shape = (hidden_states.shape[0], config.num_experts)
    if tuple(router_logits.shape) != expected_shape:
        raise ValueError(
            f"router_logits 形状 {tuple(router_logits.shape)} 与 "
            f"(T, E)={expected_shape} 不匹配"
        )
    probs = torch.softmax(router_logits, dim=-1)
    topk_weights, topk_ids = torch.topk(probs, k=config.top_k, dim=-1)
    if config.norm_topk_prob:
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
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


def naive_moe(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    gate_proj: torch.Tensor,
    up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    config: MoEConfig,
    router_logits: torch.Tensor | None = None,
) -> MoEOutput:
    """Naive MoE：逐 expert 掩码 gather + 循环计算 + 加权散射合并。"""
    routing = _finalize_routing(hidden_states, router_weight, router_logits, config)
    E = config.num_experts

    out = torch.zeros_like(hidden_states)
    for e in range(E):
        mask = routing.flat_ids == e
        slot_pos = mask.nonzero(as_tuple=False).squeeze(-1)  # 该 expert 的 flat 槽位
        if slot_pos.numel() == 0:  # 空 expert
            continue
        token_pos = routing.flat_token[slot_pos]
        x_e = hidden_states.index_select(0, token_pos)             # [n_e, H]
        y_e = expert_mlp(x_e, gate_proj[e], up_proj[e], down_proj[e])
        w_e = routing.flat_weights.index_select(0, slot_pos).unsqueeze(-1)
        out.index_add_(0, token_pos, y_e * w_e)
    return MoEOutput(output=out, routing=routing, expert_input=None)


def permute_moe(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    gate_proj: torch.Tensor,
    up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    config: MoEConfig,
    router_logits: torch.Tensor | None = None,
) -> MoEOutput:
    """Permute-based MoE：排序 permute + 变长 Grouped GEMM + unpermute 合并。"""
    routing = _finalize_routing(hidden_states, router_weight, router_logits, config)
    T = hidden_states.shape[0]

    x_perm = permute_tokens(hidden_states, routing.flat_token, routing.sort_idx)
    y_perm = grouped_expert_ffn(x_perm, routing.offsets, gate_proj, up_proj, down_proj)
    y_weighted = y_perm * routing.flat_weights.index_select(0, routing.sort_idx).unsqueeze(-1)
    out = unpermute_tokens(y_weighted, routing.flat_token, routing.sort_idx, T)
    return MoEOutput(output=out, routing=routing, expert_input=x_perm)


class MoELayer(nn.Module):
    """可替换 PyTorch MoE 层的参考组件。

    持有 router 与专家参数，forward 按 dispatch 选择实现路径。
    参数与 F.linear 约定一致：
        router_weight: [E, H]
        gate_proj / up_proj: [E, I, H]
        down_proj: [E, H, I]
    """

    def __init__(self, config: MoEConfig, dispatch: str = "permute", dtype: torch.dtype = torch.float32):
        super().__init__()
        if dispatch not in ("naive", "permute", "triton"):
            raise ValueError(f"dispatch 仅支持 naive/permute/triton, got {dispatch!r}")
        self.config = config
        self.dispatch = dispatch
        E, H, I = config.num_experts, config.hidden_size, config.intermediate_size
        self.router_weight = nn.Parameter(torch.empty(E, H, dtype=dtype))
        self.gate_proj = nn.Parameter(torch.empty(E, I, H, dtype=dtype))
        self.up_proj = nn.Parameter(torch.empty(E, I, H, dtype=dtype))
        self.down_proj = nn.Parameter(torch.empty(E, H, I, dtype=dtype))
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        nn.init.normal_(self.router_weight, std=0.02)
        nn.init.normal_(self.gate_proj, std=0.02)
        nn.init.normal_(self.up_proj, std=0.02)
        nn.init.normal_(self.down_proj, std=0.02)

    def forward(
        self, hidden_states: torch.Tensor, router_logits: torch.Tensor | None = None
    ) -> torch.Tensor:
        fn = naive_moe if self.dispatch == "naive" else permute_moe
        if self.dispatch == "triton":
            from moe.triton_grouped import triton_moe
            fn = triton_moe
        return fn(
            hidden_states,
            self.router_weight,
            self.gate_proj,
            self.up_proj,
            self.down_proj,
            self.config,
            router_logits=router_logits,
        ).output

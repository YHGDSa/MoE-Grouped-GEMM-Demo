"""变长 Grouped GEMM（CPU Reference 实现）。

第一阶段不做任何 fused kernel：按 expert_offsets 把 permuted 输入切成
变长区间，每个区间对对应专家做普通线性层。空专家区间长度为 0，直接跳过。

这个切片循环正是 GPU 阶段要用 Triton grouped GEMM（一次 launch 按 offsets
读取区间边界）替换的部分，接口刻意保持一致：
    y_perm = grouped_expert_ffn(x_perm, offsets, gate, up, down)
"""

import torch
import torch.nn.functional as F


def swiglu(gate_out: torch.Tensor, up_out: torch.Tensor) -> torch.Tensor:
    """SwiGLU: silu(gate_out) * up_out。"""
    return F.silu(gate_out) * up_out


def segment_matmul(
    x_perm: torch.Tensor,
    offsets: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    """按 offsets 区间执行变长 grouped linear（无 bias）。

    Args:
        x_perm: [N, H]，N = offsets[-1]，行按 expert 分组。
        offsets: [E+1] 独占前缀和。
        weight: [E, out_dim, H]，专家 e 的线性权重（F.linear 约定）。

    Returns:
        y_perm [N, out_dim]，第 p 行 = x_perm[p] @ weight[expert(p)].T。
    """
    num_experts = weight.shape[0]
    if offsets.numel() != num_experts + 1:
        raise ValueError(
            f"offsets 长度 {offsets.numel()} 与 expert 数 {num_experts} 不匹配"
        )
    out_rows = int(offsets[-1].item())
    if out_rows != x_perm.shape[0]:
        raise ValueError(
            f"x_perm 行数 {x_perm.shape[0]} 与 offsets[-1]={out_rows} 不一致"
        )
    y_perm = torch.empty(
        (out_rows, weight.shape[1]), dtype=x_perm.dtype, device=x_perm.device
    )
    for e in range(num_experts):
        start = int(offsets[e].item())
        end = int(offsets[e + 1].item())
        if end > start:  # 空 expert（end == start）直接跳过
            y_perm[start:end] = F.linear(x_perm[start:end], weight[e])
    return y_perm


def grouped_expert_ffn(
    x_perm: torch.Tensor,
    offsets: torch.Tensor,
    gate_proj: torch.Tensor,
    up_proj: torch.Tensor,
    down_proj: torch.Tensor,
) -> torch.Tensor:
    """变长 Grouped GEMM 专家 FFN: down( swiglu(gate(x), up(x)) )。

    Args:
        x_perm: [N, H] expert 分组后的 token。
        offsets: [E+1]。
        gate_proj / up_proj: [E, I, H]。
        down_proj: [E, H, I]。

    Returns:
        y_perm [N, H]。
    """
    h_gate = segment_matmul(x_perm, offsets, gate_proj)  # [N, I]
    h_up = segment_matmul(x_perm, offsets, up_proj)      # [N, I]
    h_act = swiglu(h_gate, h_up)                          # [N, I]
    return segment_matmul(h_act, offsets, down_proj)      # [N, H]

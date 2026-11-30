"""Token Permute / Unpermute 数据排布。

permute:   按 sort_idx 把 [T, H] 的 hidden_states 收集成 [T*K, H]，
           行序为 expert 分组后的顺序。
unpermute: 把 [T*K, H] 的专家输出加权后用 index_add_ 散射回 [T, H]，
           同一 token 的 K 个 slot 贡献相加（等价于路由权重合并）。

两个操作都只使用可微算子（index_select / index_add_ / 乘法），
autograd 可以直接反传，第一阶段不做任何手动 backward。
"""

import torch


def permute_tokens(
    hidden_states: torch.Tensor,
    flat_token: torch.Tensor,
    sort_idx: torch.Tensor,
) -> torch.Tensor:
    """收集 token 到 expert 分组布局。

    Args:
        hidden_states: [T, H]。
        flat_token: [T*K] 每个 flat slot 对应的 token id。
        sort_idx: [T*K] expert 稳定排序索引。

    Returns:
        x_perm [T*K, H]，第 p 行 = hidden[flat_token[sort_idx[p]]]。
    """
    if flat_token.numel() != sort_idx.numel():
        raise ValueError(
            f"flat_token 长度 {flat_token.numel()} 与 sort_idx 长度 {sort_idx.numel()} 不一致"
        )
    gather_pos = flat_token.index_select(0, sort_idx)  # [T*K]
    return hidden_states.index_select(0, gather_pos)


def unpermute_tokens(
    y_perm: torch.Tensor,
    flat_token: torch.Tensor,
    sort_idx: torch.Tensor,
    num_tokens: int,
) -> torch.Tensor:
    """把 permuted 布局的专家输出散射回 token 顺序并求和合并。

    调用方需先按路由权重加权（或把权重乘进 y_perm）。

    Args:
        y_perm: [T*K, H] 已按路由权重加权的专家输出。
        flat_token: [T*K]。
        sort_idx: [T*K]。
        num_tokens: T。

    Returns:
        out [T, H]，out[t] = sum over slots of y_perm 对应行。
    """
    out = torch.zeros(
        (num_tokens, y_perm.shape[-1]),
        dtype=y_perm.dtype,
        device=y_perm.device,
    )
    token_pos = flat_token.index_select(0, sort_idx)
    # index_add_ 对重复索引做累加，覆盖 top_k > 1 的多 slot 合并；
    # autograd 下等价于 scatter-add，梯度可正确回传。
    out.index_add_(0, token_pos, y_perm)
    return out


def inverse_permutation(sort_idx: torch.Tensor) -> torch.Tensor:
    """计算置换的逆：inverse_perm[sort_idx[p]] = p。

    独立导出以便测试与 GPU 阶段复用（scatter 型 kernel 需要）。
    """
    inverse_perm = torch.empty_like(sort_idx)
    inverse_perm[sort_idx] = torch.arange(sort_idx.numel(), device=sort_idx.device)
    return inverse_perm

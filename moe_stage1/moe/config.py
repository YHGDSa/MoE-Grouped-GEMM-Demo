"""MoE 配置定义。

所有第一阶段（CPU Reference）共享的模型形状与路由开关都集中在这里，
保证 Naive / Permute-based 两个版本、测试和 Benchmark 使用同一份配置语义。
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class MoEConfig:
    """MoE 层配置。

    属性:
        num_experts: 专家数 E。
        hidden_size: 隐层维度 H。
        intermediate_size: 专家 FFN 中间维度 I。
        top_k: 每 token 激活的专家数 K，必须满足 1 <= top_k <= num_experts。
        norm_topk_prob: 是否对 Top-K 路由权重做归一化（重新归一到和为 1）。
            路由始终先对全部专家做 softmax 再取 Top-K；本开关只控制
            选中的 K 个权重是否再次归一化（Mixtral 风格）。
        activation: 激活函数，第一阶段仅支持 "swiglu"。
    """

    num_experts: int = 8
    hidden_size: int = 64
    intermediate_size: int = 128
    top_k: int = 2
    norm_topk_prob: bool = True
    activation: str = "swiglu"

    def __post_init__(self) -> None:
        if self.num_experts < 1:
            raise ValueError(f"num_experts 必须 >= 1, got {self.num_experts}")
        if self.hidden_size < 1 or self.intermediate_size < 1:
            raise ValueError(
                "hidden_size / intermediate_size 必须为正, got "
                f"H={self.hidden_size}, I={self.intermediate_size}"
            )
        if not (1 <= self.top_k <= self.num_experts):
            raise ValueError(
                f"top_k 必须在 [1, num_experts] 内, got top_k={self.top_k}, "
                f"num_experts={self.num_experts}"
            )
        if self.activation != "swiglu":
            raise ValueError(
                f"第一阶段仅支持 swiglu 激活, got {self.activation!r}"
            )

    def expert_param_shapes(self):
        """返回专家权重形状 (gate/up 为 [E, I, H]，down 为 [E, H, I])。"""
        E, H, I = self.num_experts, self.hidden_size, self.intermediate_size
        return {
            "gate_proj": (E, I, H),
            "up_proj": (E, I, H),
            "down_proj": (E, H, I),
        }

    def router_param_shape(self):
        """返回 router_weight 形状 [E, H]。"""
        return (self.num_experts, self.hidden_size)

    def num_parameters(self) -> int:
        """参数量统计（router + 三组专家权重）。"""
        E, H, I = self.num_experts, self.hidden_size, self.intermediate_size
        router = E * H
        experts = E * (2 * I * H + H * I)
        return router + experts

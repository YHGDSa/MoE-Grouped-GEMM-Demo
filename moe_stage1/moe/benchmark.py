"""CPU Benchmark 框架。

=============================== important ================================
本 benchmark 全部在 CPU 上运行，数据仅用于验证正确性、数据排布逻辑与
相对开销趋势，**不代表 GPU 性能**。不得将本文件的任何耗时数字引用为
GPU 加速比或 kernel 性能。GPU 阶段的计划见 docs/gpu-plan.md。
=============================== important ================================
"""

import argparse
import time

import torch

from moe.config import MoEConfig
from moe.loadgen import MODES, expert_load_stats, make_load_logits
from moe.reference import MoELayer, naive_moe, permute_moe


def run_benchmark(
    config: MoEConfig,
    num_tokens: int,
    mode: str = "uniform",
    *,
    seed: int = 0,
    warmup: int = 1,
    iters: int = 5,
    use_layer_router: bool = False,
) -> dict:
    """运行一次 CPU benchmark，返回结构化结果并打印表格。

    Args:
        config: MoE 配置。
        num_tokens: T。
        mode: 负载形态（见 moe.loadgen）。
        seed: 随机种子。
        warmup / iters: 计时设置。
        use_layer_router: True 时用 layer 自身 router_weight 做路由
            （包含 router matmul 开销，负载形态不受控）；
            False 时注入 loadgen 生成的 logits，精确控制负载形态，
            benchmark 只测 MoE 主体（permute + grouped GEMM）。

    Returns:
        dict，包含规模、负载统计、两版本耗时与中间张量形状。
    """
    if mode not in MODES:
        raise ValueError(f"mode 仅支持 {MODES}, got {mode!r}")
    torch.manual_seed(seed)
    layer = MoELayer(config, dispatch="permute")
    gen = torch.Generator().manual_seed(seed + 1)
    hidden = torch.randn(num_tokens, config.hidden_size, generator=gen)
    load_logits = make_load_logits(num_tokens, config.num_experts, mode, seed=seed + 2)
    logits = None if use_layer_router else load_logits
    # 负载标签：注入 logits 模式下负载形态由 loadgen 精确控制，可信；
    # 真实 router 模式下负载不受控，必须如实标注，不得沿用请求的 mode。
    load_mode_label = mode if not use_layer_router else "layer_router(uncontrolled)"
    if use_layer_router:
        timing_scope = (
            "includes router matmul + routing post-process (softmax/topk/counts/"
            "offsets/sort) + permute + grouped GEMM + weighted merge"
        )
        router_matmul_included = True
    else:
        timing_scope = (
            "injects loadgen logits: excludes router matmul; includes routing "
            "post-process (softmax/topk/counts/offsets/sort) + permute + "
            "grouped GEMM + weighted merge (NOT the full end-to-end chain)"
        )
        router_matmul_included = False

    def run(dispatch: str) -> None:
        with torch.no_grad():
            fn = naive_moe if dispatch == "naive" else permute_moe
            fn(hidden, layer.router_weight, layer.gate_proj,
               layer.up_proj, layer.down_proj, config, router_logits=logits)

    for d in ("naive", "permute"):
        for _ in range(warmup):
            run(d)

    timings: dict[str, float] = {}
    for d in ("naive", "permute"):
        t0 = time.perf_counter()
        for _ in range(iters):
            run(d)
        timings[d] = (time.perf_counter() - t0) / iters * 1e3  # ms/iter

    # 负载统计与中间形状（来自一次 permute 前向）
    result = permute_moe(hidden, layer.router_weight, layer.gate_proj,
                         layer.up_proj, layer.down_proj, config, router_logits=logits)
    routing = result.routing
    stats = expert_load_stats(routing.counts)

    report = {
        "platform": "CPU reference only — NOT representative of GPU performance",
        "num_tokens": num_tokens,
        "num_experts": config.num_experts,
        "top_k": config.top_k,
        "hidden_size": config.hidden_size,
        "intermediate_size": config.intermediate_size,
        "load_mode": load_mode_label,
        "requested_mode": mode,
        "use_layer_router": use_layer_router,
        "router_matmul_included": router_matmul_included,
        "timing_scope": timing_scope,
        "seed": seed,
        "warmup": warmup,
        "iters": iters,
        "load_stats": stats,
        "naive_ms": timings["naive"],
        "permute_ms": timings["permute"],
        "ratio_naive_over_permute": timings["naive"] / timings["permute"],
        "intermediate_shapes": {
            "hidden_states": list(hidden.shape),
            "topk_ids": list(routing.topk_ids.shape),
            "flat_ids": list(routing.flat_ids.shape),
            "x_perm": list(result.expert_input.shape),
            "counts": list(routing.counts.shape),
            "offsets": list(routing.offsets.shape),
            "sort_idx": list(routing.sort_idx.shape),
            "inverse_perm": list(routing.inverse_perm.shape),
        },
        "num_parameters": config.num_parameters(),
        "iters": iters,
    }
    _print_report(report)
    return report


def _print_report(report: dict) -> None:
    s = report["load_stats"]
    print("=" * 72)
    print("[CPU REFERENCE BENCHMARK] 仅验证正确性/数据排布，不代表 GPU 性能")
    print("=" * 72)
    print(
        f"T={report['num_tokens']}  E={report['num_experts']}  K={report['top_k']}  "
        f"H={report['hidden_size']}  I={report['intermediate_size']}  "
        f"mode={report['load_mode']}  params={report['num_parameters']:,}"
    )
    print(
        f"timing scope: {report['timing_scope']}"
    )
    print(
        f"run config: use_layer_router={report['use_layer_router']} "
        f"router_matmul_included={report['router_matmul_included']} "
        f"seed={report['seed']} warmup={report['warmup']} iters={report['iters']}"
    )
    print(
        f"expert load: min={s['min']:.0f} mean={s['mean']:.1f} max={s['max']:.0f} "
        f"std={s['std']:.1f}  nonempty={s['num_nonempty']}/{report['num_experts']}"
    )
    print(f"naive   : {report['naive_ms']:.3f} ms/iter")
    print(
        f"permute : {report['permute_ms']:.3f} ms/iter  "
        f"(naive/permute = {report['ratio_naive_over_permute']:.2f}x, CPU)"
    )
    print(f"intermediate shapes: {report['intermediate_shapes']}")
    print("=" * 72)


def main() -> None:
    parser = argparse.ArgumentParser(description="MoE CPU reference benchmark")
    parser.add_argument("--tokens", type=int, default=1024)
    parser.add_argument("--experts", type=int, default=8)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--inter", type=int, default=1024)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--mode", default="zipf", choices=MODES)
    parser.add_argument("--iters", type=int, default=5)
    args = parser.parse_args()

    config = MoEConfig(
        num_experts=args.experts,
        hidden_size=args.hidden,
        intermediate_size=args.inter,
        top_k=args.top_k,
    )
    run_benchmark(config, args.tokens, args.mode, iters=args.iters)


if __name__ == "__main__":
    main()

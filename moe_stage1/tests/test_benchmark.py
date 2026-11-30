"""Benchmark 框架测试（小尺寸，只验证结构与正确性，不验证性能数值）。"""

import pytest
import torch

from moe.benchmark import run_benchmark
from moe.config import MoEConfig


def small_cfg():
    return MoEConfig(num_experts=6, hidden_size=32, intermediate_size=48, top_k=2)


REQUIRED_KEYS = {
    "num_tokens", "num_experts", "top_k", "load_stats", "naive_ms",
    "permute_ms", "ratio_naive_over_permute", "intermediate_shapes",
    "num_parameters", "platform",
}


class TestRunBenchmark:
    def test_report_structure(self):
        report = run_benchmark(small_cfg(), num_tokens=32, mode="uniform",
                               warmup=0, iters=1)
        assert REQUIRED_KEYS <= set(report.keys())
        assert "CPU" in report["platform"]
        assert "GPU" in report["platform"] or "NOT" in report["platform"]

    def test_load_stats_present(self):
        report = run_benchmark(small_cfg(), num_tokens=48, mode="zipf",
                               warmup=0, iters=1)
        s = report["load_stats"]
        assert set(s) == {"min", "max", "mean", "std", "num_nonempty"}
        assert s["max"] >= s["mean"] >= s["min"]

    @pytest.mark.parametrize("mode", ["uniform", "zipf", "single_hot", "multi_hot", "sparse_experts"])
    def test_all_modes_run(self, mode):
        report = run_benchmark(small_cfg(), num_tokens=24, mode=mode,
                               warmup=0, iters=1)
        assert report["load_mode"] == mode
        assert report["naive_ms"] >= 0 and report["permute_ms"] >= 0

    def test_intermediate_shapes(self):
        cfg = small_cfg()
        report = run_benchmark(cfg, num_tokens=17, mode="uniform",
                               warmup=0, iters=1)  # 非 block 整除的 T
        shapes = report["intermediate_shapes"]
        assert shapes["hidden_states"] == [17, 32]
        assert shapes["topk_ids"] == [17, 2]
        assert shapes["flat_ids"] == [34]
        assert shapes["x_perm"] == [34, 32]
        assert shapes["offsets"] == [7]
        assert report["num_parameters"] == cfg.num_parameters()
        assert report["num_parameters"] > 0

    def test_empty_expert_mode_reports_nonempty_lt_E(self):
        cfg = MoEConfig(num_experts=8, hidden_size=16, intermediate_size=24, top_k=2)
        report = run_benchmark(cfg, num_tokens=30, mode="sparse_experts",
                               warmup=0, iters=1)
        assert report["load_stats"]["num_nonempty"] < 8

    def test_layer_router_mode(self):
        report = run_benchmark(small_cfg(), num_tokens=32, mode="uniform",
                               warmup=0, iters=1, use_layer_router=True)
        assert report["naive_ms"] >= 0 and report["permute_ms"] >= 0
        # 真实 router 模式负载不受控，必须标记而非沿用请求的 mode
        assert "layer_router" in report["load_mode"]
        assert report["router_matmul_included"] is True
        assert report["requested_mode"] == "uniform"

    def test_timing_scope_declared(self):
        report = run_benchmark(small_cfg(), num_tokens=32, mode="uniform",
                               warmup=0, iters=1)
        assert "excludes router matmul" in report["timing_scope"]
        assert report["router_matmul_included"] is False
        for k in ("seed", "warmup", "iters"):
            assert k in report

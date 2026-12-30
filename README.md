<p align="right"><a href="README.zh-CN.md">简体中文</a> · <b>English</b></p>

# MoE Grouped GEMM

> [!IMPORTANT]
> **Active Engineering Successor → [`YHGDSa/ai-infra-moe` (v0.2.0)](https://github.com/YHGDSa/ai-infra-moe)**
>
> Full-model inference optimization and packaging have moved to the new standalone repository **[`YHGDSa/ai-infra-moe`](https://github.com/YHGDSa/ai-infra-moe)** — featuring a clean zero-dependency Python package, **`T=1` Fused Grouped GEMV**, **`StaticCache` CUDA Graph**, and lossless **`W_bf16(experts) / A_fp32`** mixed storage on RTX 4060 8GB (**`8.21–8.23 ms/token` / ~121.7 tok/s**, **`2.91 GiB`** peak VRAM, strict FP32 numerical fidelity, 162 layered tests & CI).
>
> This repository is preserved as the frozen **Stage 2 single-layer & Qwen1.5-MoE-A2.7B** research archive.

A PyTorch and Triton sparse Mixture-of-Experts (MoE) inference component. It implements token routing, permutation, single-launch grouped FFN computation (`gate` / `up` / `down` projections with FP32 accumulation), and weighted scatter-merge, paired with controlled micro-architectural ablations on launch overhead, index construction, and GEMM tile sizing.

![MoE routing, permutation, grouped FFN, and weighted merge](docs/assets/flow.svg)

## Latest Progress — 2026-12-22

Research has progressed through Stage7. See the [Stage3–7 progress report (Chinese)](docs/PROGRESS-2026-12-22.zh-CN.md) for results, local evidence locators, and limitations.

- **Full-model FP32 validation:** Granite 24-layer integration passed the recorded English/Chinese logits/cache and 64-token greedy checks on RTX 4060 8GB. Full BF16 generation remains unaccepted under the original numerical gate.
- **Scheduling ablation:** The Stage6 candidate passed correctness checks but slowed T1 by about 3%–4% across three processes; it was not promoted.
- **Bounded Stage7 result:** Disabling extra uninitialized-memory filling reduced wall latency by **19.3%–26.3%** for a fixed BF16 T1 MoE block across three independent processes, with bitwise-equal outputs and deterministic algorithms enabled. This is not a measured full-model throughput gain; defaults remain unchanged.
- This update publishes progress documentation. Stage3–7 source and raw artifacts are not included; the quick start below still targets the existing public single-layer delivery. Cross-shape fill coverage and full-model timing A/B remain pending.

## Key Highlights & Benchmark Results

- **Triton Grouped GEMM FFN**: Processes variable token counts per expert within a single kernel launch per projection, handling empty experts, non-divisible tiles, and FP32 accumulation.
- **Routing & Index Optimization**: Consolidates `counts`/`offsets` construction from 7 kernel launches down to 1, materializes `inverse_perm` lazily on demand, and dispatches between optimized paths purely from tensor metadata without GPU-to-CPU sync.
- **Real-Model Single-Layer Verification**: Adapted to `Qwen/Qwen1.5-MoE-A2.7B` (BF16 layer 0 `SparseMoeBlock`), preserving FP32 softmax/Top-K routing, `norm_topk_prob`, shared expert, and output contract — **8/8** real-weight/real-prefix checks pass within tolerance (`atol=0.03`, `rtol=0.06`), alongside **366/366** unit and regression tests.

| Optimization / Study | Measured Outcome | Detailed Report |
| --- | --- | --- |
| Single-launch `counts/offsets` kernel vs. eager baseline | **8.02%–15.08%** layer median latency reduction across 8 FP16/BF16 configs (uniform & Zipf α=2.0) | [Ablation report](moe_stage1/ROUND6_RESULTS.md) |
| Real-weight `Qwen1.5-MoE-A2.7B` BF16 layer | **8/8** numerical checks passed with shared weights and real prefix inputs (`BM=32` default) | [Qwen layer report](moe_stage1/QWEN_LAYER_RESULTS.md) |
| GEMM tile size `BM=16` vs. `BM=32` | **3.12%–6.38%** improvement at `T=1024`; mixed at `T=128/1`, so `BM=32` remains default | [Tile experiment](moe_stage1/BM16_EXPERIMENT.md) |
| Fused permute kernel | Reduced launches/allocations without consistent whole-layer gain (kept as negative ablation) | [Detailed guide](README-DETAILS.zh-CN.md) |

## Quick Start

Tested with Python 3.10, PyTorch 2.11.0+cu130, and `triton-windows` 3.6.0 on an RTX 4060 8GB (Windows). Prepare a compatible CUDA PyTorch environment first:

```bash
git clone https://github.com/YHGDSa/MoE-Grouped-GEMM-Demo.git
cd MoE-Grouped-GEMM-Demo
python -m pip install -r requirements-public.txt
python -m pytest moe_stage1 -q --tb=short -p no:cacheprovider
```

To run the real-weight `Qwen1.5-MoE-A2.7B` layer verification (downloads the ~3.73 GiB first shard with SHA-256 verification):

```bash
python moe_stage1/fetch_qwen.py
python moe_stage1/offline_selfcheck.py --output selfcheck-local.json
```

### Usage Example

```python
from moe.candidate import moe_candidate, candidate_backend

with torch.no_grad():
    result = moe_candidate(x, router, gate, up, down, config)
    y = result.output
    backend = candidate_backend(x, config)
```

## Repository Structure

| Path | Description |
| --- | --- |
| `moe_stage1/moe/` | PyTorch reference (`MoELayer`), Triton grouped FFN, and metadata-dispatched inference candidate |
| `moe_stage1/adapters/` | `Qwen1.5-MoE-A2.7B` single-layer adapter |
| `moe_stage1/tests/` | 366 routing, numerical equivalence, interface, and fallback tests |
| `moe_stage1/*_results/` | Saved timing traces, error logs, and experiment artifacts |
| `README-DETAILS.zh-CN.md` | Full mathematical formulation, API reference, fallback rules, and per-round ablations |

## Scope & Notes

- This repository focuses on **single-layer CUDA forward inference** (PyTorch Permute remains the default module path; the Triton grouped path is opt-in under `torch.no_grad()`). Full-model serving and backward training are outside scope.
- Latency measurements were collected on an RTX 4060 8GB under Windows WDDM; cross-stage speedups are measured independently and should not be multiplied together. Linux environment validation is future work.
- Full offline self-check requires CUDA, the downloaded Qwen shard, and local input fixtures. For fresh benchmarks, run scripts in a separate copy so saved reports are not overwritten. See [Third-party notices](THIRD_PARTY_NOTICES.md) for upstream attributions.

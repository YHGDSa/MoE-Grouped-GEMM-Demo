<p align="right"><a href="README.zh-CN.md">简体中文</a> · <b>English</b></p>

# MoE Grouped GEMM

A PyTorch and Triton sparse-expert inference component. It studies routing, token permutation, grouped feed-forward computation, and weighted merging, with explicit experiments on synchronization, index construction, and GEMM tile size.

![MoE routing, permutation, grouped FFN, and weighted merge](docs/assets/flow.svg)

## Recorded results

Stage 2 recorded **366 passing regression tests** and **8 passing real-weight correctness cases** at a fixed Qwen revision. The default module uses the PyTorch Permute reference. The Triton F/D candidate is an explicit opt-in.

| Experiment | Result and scope |
| --- | --- |
| F counts/offsets versus D | **8.02%–15.08%** improvement across eight tested low-precision configurations |
| Real Qwen BF16 layer | Fixed revision, shared weight storage, real prefix inputs; BM32 default |
| BM16 versus BM32 | **3.12%–6.38%** event-time improvement at T1024; mixed results at T128/T1 |
| Fused-permute E | Fewer launches/allocations; whole-layer benefit remained unproven |

Measurements used an RTX 4060 8GB under Windows WDDM. Improvements from different stages cannot be multiplied. [Round 6](moe_stage1/ROUND6_RESULTS.md) · [Qwen layer](moe_stage1/QWEN_LAYER_RESULTS.md) · [BM16 experiment](moe_stage1/BM16_EXPERIMENT.md)

## Install and verify

The validated environment used Windows, Python 3.10, PyTorch 2.11.0+cu130, and triton-windows 3.6.0.post26. Prepare a compatible CUDA PyTorch environment first.

```bash
git clone https://github.com/YHGDSa/MoE-Grouped-GEMM-Demo.git
cd MoE-Grouped-GEMM-Demo
python -m pip install -r requirements-public.txt
python moe_stage1/offline_selfcheck.py --manifest-only
python -m pytest moe_stage1 -q --tb=short -p no:cacheprovider
```

Real-weight replay additionally needs the fixed first model shard, approximately 3.725 GiB. The fetch script checks its revision and SHA-256.

```bash
python moe_stage1/fetch_qwen.py
python moe_stage1/offline_selfcheck.py --output selfcheck-new.json
```

The full self-check requires CUDA, the weight cache, and the accepted input artifacts. A clean public checkout currently lacks several manifest-referenced safetensors inputs. The manifest also retains export byte hashes that may differ after Git line-ending conversion. Restore the matching artifacts and export bytes before expecting a successful self-check. Linux awaits project-specific validation. Performance scripts write to fixed result directories. Use a separate working copy for new measurements.

## Source and evidence

| Path | Contents |
| --- | --- |
| `moe_stage1/moe/` | PyTorch reference, Triton grouped FFN, and explicit F/D candidate |
| `moe_stage1/adapters/` | Qwen-specific single-layer adapter |
| `moe_stage1/tests/` | Routing, numerical, interface, and candidate tests |
| `moe_stage1/*_results/` | Timings, traces, error measurements, and input artifacts |
| `PUBLIC_MANIFEST.json` | Current public file hashes |
| `supervisor_evidence/`, `stage2_delivery/` | Historical acceptance and frozen provenance |

The [detailed Chinese technical guide](README-DETAILS.zh-CN.md) documents equations, APIs, fallback rules, and ablations. [Third-party notices](THIRD_PARTY_NOTICES.md) identify upstream components. Validation covers a CUDA inference layer. Full-model inference, training, and other devices require additional evaluation.

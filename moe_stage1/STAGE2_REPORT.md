# Stage 2 round 1: RTX 4060 Triton grouped GEMM

## Environment and verification

Windows WDDM; RTX 4060 8 GB; driver 617.42; Python <BASE_PYTHON_ENV>/python.exe; PyTorch 2.11.0+cu130; CUDA runtime 13.0; Triton 3.6.0 (triton-windows 3.6.0.post26).

Original tests: 139 passed, 1 failed, same independent FP32 test as supervisor. No original test tolerance changed. Both CPU paths fail at [22,6]: got 0.3375408053 versus 0.3374886513; abs error 5.2154064e-5 > limit 4.3748863e-5. Maximum absolute error over tensor 1.8310547e-4, relative L2 about 2.054e-7. FP64 maximum absolute error 4.54747e-13. See cpu_error_results.json.

GPU regression: 4 passed (FP32/FP16/BF16 grouped projection, empty rows, module dispatch). The benchmark script additionally checks three projections and full MoE for 12 FP32/FP16 cases, including real router and injected logits. All assertions passed. BF16 only has grouped linear coverage.

## Implementation

CPU path is retained. moe/triton_grouped.py supplies a shared grouped linear for gate/up/down and triton_moe; MoELayer accepts dispatch="triton". This is inference-only (use torch.no_grad). Each projection launches one kernel; each program scans device offsets to locate a variable-length expert tile. Empty experts consume no tiles, excess grid programs do no stores, and row/column/reduction tails are masked. No host offset reads. Contiguous matching CUDA tensors and valid monotone prefix offsets are required. FP32 accumulation, IEEE FP32 dot (TF32 disabled); FP16/BF16 output rounds at each projection. SwiGLU and weighted combine use existing PyTorch operations. No backward, router fusion, quantization, persistent scheduling or production-shape tuning.

## Correctness

Identical input/weights/routing per comparison. Random input std=1, gate/up std=H^-0.5, down std=I^-0.5, seed=2026. Error is max absolute and relative L2; elementwise acceptance |y-ref| <= atol+rtol*|ref|. GPU FP32 uses atol=2e-5, rtol=2e-4; FP16 uses atol=.004, rtol=.01 (localized new GPU checks only). Existing CPU acceptance is unchanged. Full per-case metrics are in gpu_results.json.

| dtype | T,E,H,I,K | load | max linear abs | layer max abs | layer rel L2 |
|---|---|---|---:|---:|---:|
| torch.float32 | 35,8,37,73,1 | sparse_experts | 1.013e-06 | 1.669e-06 | 2.835e-07 |
| torch.float32 | 65,8,37,73,3 | zipf | 1.431e-06 | 8.345e-07 | 2.811e-07 |
| torch.float32 | 256,8,128,256,1 | uniform | 2.623e-06 | 1.669e-06 | 4.55e-07 |
| torch.float32 | 256,8,128,256,2 | zipf | 2.623e-06 | 1.907e-06 | 4.701e-07 |
| torch.float32 | 1024,8,256,512,2 | uniform | 4.53e-06 | 2.623e-06 | 6.092e-07 |
| torch.float32 | 1024,8,256,512,2 | zipf | 4.292e-06 | 2.503e-06 | 6.282e-07 |
| torch.float16 | 35,8,37,73,1 | sparse_experts | 0 | 0 | 0 |
| torch.float16 | 65,8,37,73,3 | zipf | 1.526e-05 | 0.0009766 | 0.0001208 |
| torch.float16 | 256,8,128,256,1 | uniform | 0 | 0 | 0 |
| torch.float16 | 256,8,128,256,2 | zipf | 0 | 0 | 0 |
| torch.float16 | 1024,8,256,512,2 | uniform | 0 | 0 | 0 |
| torch.float16 | 1024,8,256,512,2 | zipf | 0.001953 | 0.001953 | 4.441e-05 |

## CUDA event measurements

Warmup 10 calls per function, 30 samples, median ms shown; JSON includes minimum and p90. Compilation excluded. FFN timing starts from pre-permuted input and existing device offsets, includes gate/up/activation/down and output allocations. Full layer includes softmax/top-k, layout, sort, permute, FFN, weight and scatter merge. Injected logits are generated outside timing: ALL table rows EXCLUDE router matmul. Real-router paths are correctness checked only.

Original PyTorch Permute has offsets .item() synchronizations; CUDA event elapsed time includes GPU idle gaps induced by Python/host synchronization. These numbers are end-to-end implementation latency, not isolated GEMM throughput. WDDM desktop GPU is not exclusive and measurements show variability; compare scopes, avoid treating these ratios as universal GPU kernel speedups.

Presegmented FFN: inputs split outside timing, expert FFNs plus concatenation inside timing; no routing cost. Per-expert full layer computes only softmax/top-k/normalization/token IDs then mask/nonzero/gather/expert FFNs/weighted index_add; NO unused counts, offsets, sorting or inverse permutation. Its fixed-routing gather+merge scope is also in JSON.

| dtype | T,H,I,K / load | FFN original | FFN presegmented | FFN Triton | layer original | layer per-expert | layer Triton | layer speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| torch.float32 | 35,8,37,73,1 / sparse_experts | 1.7162 | 0.5085 | 0.1260 | 2.3079 | 3.5458 | 0.6816 | 3.39x |
| torch.float32 | 65,8,37,73,3 / zipf | 3.3873 | 1.8676 | 0.1367 | 5.3911 | 4.2619 | 1.3245 | 4.07x |
| torch.float32 | 256,8,128,256,1 / uniform | 3.3781 | 1.8020 | 0.1377 | 4.6118 | 2.7707 | 1.3353 | 3.45x |
| torch.float32 | 256,8,128,256,2 / zipf | 4.6168 | 1.7494 | 0.2636 | 5.7017 | 2.8790 | 1.1433 | 4.99x |
| torch.float32 | 1024,8,256,512,2 / uniform | 4.4781 | 0.7451 | 1.1094 | 3.6244 | 4.3013 | 1.9817 | 1.83x |
| torch.float32 | 1024,8,256,512,2 / zipf | 4.3033 | 1.7123 | 1.0418 | 4.8164 | 4.4762 | 2.0862 | 2.31x |
| torch.float16 | 35,8,37,73,1 / sparse_experts | 3.6972 | 1.2121 | 0.2763 | 4.8511 | 3.4551 | 1.3862 | 3.50x |
| torch.float16 | 65,8,37,73,3 / zipf | 4.6326 | 0.8565 | 0.1201 | 5.2193 | 4.1071 | 1.4197 | 3.68x |
| torch.float16 | 256,8,128,256,1 / uniform | 4.6582 | 1.2120 | 0.2607 | 5.6258 | 2.8617 | 0.6652 | 8.46x |
| torch.float16 | 256,8,128,256,2 / zipf | 4.6034 | 1.5939 | 0.2703 | 5.9334 | 3.0956 | 1.4172 | 4.19x |
| torch.float16 | 1024,8,256,512,2 / uniform | 5.3176 | 1.5775 | 0.2911 | 6.0814 | 4.1976 | 1.3713 | 4.43x |
| torch.float16 | 1024,8,256,512,2 / zipf | 4.6376 | 1.6527 | 0.2733 | 4.7400 | 4.0091 | 1.3220 | 3.59x |

### Actual expert counts

- torch.float32 35,8,37,73,1 sparse_experts: [8, 0, 5, 3, 8, 6, 5, 0]
- torch.float32 65,8,37,73,3 zipf: [57, 42, 31, 21, 12, 13, 11, 8]
- torch.float32 256,8,128,256,1 uniform: [27, 32, 32, 32, 31, 40, 28, 34]
- torch.float32 256,8,128,256,2 zipf: [181, 105, 74, 40, 35, 33, 25, 19]
- torch.float32 1024,8,256,512,2 uniform: [251, 247, 275, 241, 237, 263, 280, 254]
- torch.float32 1024,8,256,512,2 zipf: [732, 409, 288, 175, 142, 117, 105, 80]
- torch.float16 35,8,37,73,1 sparse_experts: [8, 0, 5, 3, 8, 6, 5, 0]
- torch.float16 65,8,37,73,3 zipf: [57, 42, 31, 21, 12, 13, 11, 8]
- torch.float16 256,8,128,256,1 uniform: [27, 32, 32, 32, 31, 40, 28, 34]
- torch.float16 256,8,128,256,2 zipf: [181, 105, 74, 40, 35, 33, 25, 19]
- torch.float16 1024,8,256,512,2 uniform: [251, 247, 275, 241, 237, 263, 280, 254]
- torch.float16 1024,8,256,512,2 zipf: [733, 409, 288, 175, 142, 117, 104, 80]

## Reproduce (PowerShell from workspace root)

```powershell
$env:TRITON_CACHE_DIR='./.triton-cache'
& <BASE_PYTHON_ENV>/python.exe moe_stage1/run_tests.py moe_stage1 -q --tb=short
& <BASE_PYTHON_ENV>/python.exe moe_stage1/diagnose_cpu.py
& <BASE_PYTHON_ENV>/python.exe moe_stage1/validate_gpu.py --warmup 10 --iters 30 --output moe_stage1/gpu_results.json
```

run_tests.py and diagnose_cpu.py reuse pure-Python pytest installed in project .venv; torch is taken from the selected Anaconda interpreter. Final full-suite rerun: 143 passed, 1 failed in 4.37 s; the known independent CPU failure remains, and all four GPU regressions pass. In Codex, Triton compiler execution requires outside-sandbox permissions because bundled tcc fails DLL loading inside sandbox.

## Findings

Grouped projection reduces Python launches and device-to-host offset synchronization. For FP16 T=1024,H=256,I=512,K=2, full layer improves 4.43x uniform and 3.59x Zipf over original Permute in this run. FP32 IEEE grouped compute can be slower than presegmented PyTorch (uniform 1024 case); the result does not establish universal GEMM superiority. Next prioritize removal of routing host synchronization (validation/bincount/nonzero) and layout overhead, then tune FP32 dot and scheduling using more stable profiling. Router fusion remains deferred.# Stage 2 round 1: RTX 4060 Triton grouped GEMM

## Environment and verification

Windows WDDM; RTX 4060 8 GB; driver 617.42; Python E:/Anaconda/envs/pytorch/python.exe; PyTorch 2.11.0+cu130; CUDA runtime 13.0; Triton 3.6.0 (triton-windows 3.6.0.post26).

Original tests: 139 passed, 1 failed, same independent FP32 test as supervisor. No original test tolerance changed. Both CPU paths fail at [22,6]: got 0.3375408053 versus 0.3374886513; abs error 5.2154064e-5 > limit 4.3748863e-5. Maximum absolute error over tensor 1.8310547e-4, relative L2 about 2.054e-7. FP64 maximum absolute error 4.54747e-13. See cpu_error_results.json.

GPU regression: 4 passed (FP32/FP16/BF16 grouped projection, empty rows, module dispatch). The benchmark script additionally checks three projections and full MoE for 12 FP32/FP16 cases, including real router and injected logits. All assertions passed. BF16 only has grouped linear coverage.

## Implementation

CPU path is retained. moe/triton_grouped.py supplies a shared grouped linear for gate/up/down and triton_moe; MoELayer accepts dispatch="triton". This is inference-only (use torch.no_grad). Each projection launches one kernel; each program scans device offsets to locate a variable-length expert tile. Empty experts consume no tiles, excess grid programs do no stores, and row/column/reduction tails are masked. No host offset reads. Contiguous matching CUDA tensors and valid monotone prefix offsets are required. FP32 accumulation, IEEE FP32 dot (TF32 disabled); FP16/BF16 output rounds at each projection. SwiGLU and weighted combine use existing PyTorch operations. No backward, router fusion, quantization, persistent scheduling or production-shape tuning.

## Correctness

Identical input/weights/routing per comparison. Random input std=1, gate/up std=H^-0.5, down std=I^-0.5, seed=2026. Error is max absolute and relative L2; elementwise acceptance |y-ref| <= atol+rtol*|ref|. GPU FP32 uses atol=2e-5, rtol=2e-4; FP16 uses atol=.004, rtol=.01 (localized new GPU checks only). Existing CPU acceptance is unchanged. Full per-case metrics are in gpu_results.json.

| dtype | T,E,H,I,K | load | max linear abs | layer max abs | layer rel L2 |
|---|---|---|---:|---:|---:|
| torch.float32 | 35,8,37,73,1 | sparse_experts | 1.013e-06 | 1.669e-06 | 2.835e-07 |
| torch.float32 | 65,8,37,73,3 | zipf | 1.431e-06 | 8.345e-07 | 2.811e-07 |
| torch.float32 | 256,8,128,256,1 | uniform | 2.623e-06 | 1.669e-06 | 4.55e-07 |
| torch.float32 | 256,8,128,256,2 | zipf | 2.623e-06 | 1.907e-06 | 4.701e-07 |
| torch.float32 | 1024,8,256,512,2 | uniform | 4.53e-06 | 2.623e-06 | 6.092e-07 |
| torch.float32 | 1024,8,256,512,2 | zipf | 4.292e-06 | 2.503e-06 | 6.282e-07 |
| torch.float16 | 35,8,37,73,1 | sparse_experts | 0 | 0 | 0 |
| torch.float16 | 65,8,37,73,3 | zipf | 1.526e-05 | 0.0009766 | 0.0001208 |
| torch.float16 | 256,8,128,256,1 | uniform | 0 | 0 | 0 |
| torch.float16 | 256,8,128,256,2 | zipf | 0 | 0 | 0 |
| torch.float16 | 1024,8,256,512,2 | uniform | 0 | 0 | 0 |
| torch.float16 | 1024,8,256,512,2 | zipf | 0.001953 | 0.001953 | 4.441e-05 |

## CUDA event measurements

Warmup 10 calls per function, 30 samples, median ms shown; JSON includes minimum and p90. Compilation excluded. FFN timing starts from pre-permuted input and existing device offsets, includes gate/up/activation/down and output allocations. Full layer includes softmax/top-k, layout, sort, permute, FFN, weight and scatter merge. Injected logits are generated outside timing: ALL table rows EXCLUDE router matmul. Real-router paths are correctness checked only.

Original PyTorch Permute has offsets .item() synchronizations; CUDA event elapsed time includes GPU idle gaps induced by Python/host synchronization. These numbers are end-to-end implementation latency, not isolated GEMM throughput. WDDM desktop GPU is not exclusive and measurements show variability; compare scopes, avoid treating these ratios as universal GPU kernel speedups.

Presegmented FFN: inputs split outside timing, expert FFNs plus concatenation inside timing; no routing cost. Per-expert full layer computes only softmax/top-k/normalization/token IDs then mask/nonzero/gather/expert FFNs/weighted index_add; NO unused counts, offsets, sorting or inverse permutation. Its fixed-routing gather+merge scope is also in JSON.

| dtype | T,H,I,K / load | FFN original | FFN presegmented | FFN Triton | layer original | layer per-expert | layer Triton | layer speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| torch.float32 | 35,8,37,73,1 / sparse_experts | 1.7162 | 0.5085 | 0.1260 | 2.3079 | 3.5458 | 0.6816 | 3.39x |
| torch.float32 | 65,8,37,73,3 / zipf | 3.3873 | 1.8676 | 0.1367 | 5.3911 | 4.2619 | 1.3245 | 4.07x |
| torch.float32 | 256,8,128,256,1 / uniform | 3.3781 | 1.8020 | 0.1377 | 4.6118 | 2.7707 | 1.3353 | 3.45x |
| torch.float32 | 256,8,128,256,2 / zipf | 4.6168 | 1.7494 | 0.2636 | 5.7017 | 2.8790 | 1.1433 | 4.99x |
| torch.float32 | 1024,8,256,512,2 / uniform | 4.4781 | 0.7451 | 1.1094 | 3.6244 | 4.3013 | 1.9817 | 1.83x |
| torch.float32 | 1024,8,256,512,2 / zipf | 4.3033 | 1.7123 | 1.0418 | 4.8164 | 4.4762 | 2.0862 | 2.31x |
| torch.float16 | 35,8,37,73,1 / sparse_experts | 3.6972 | 1.2121 | 0.2763 | 4.8511 | 3.4551 | 1.3862 | 3.50x |
| torch.float16 | 65,8,37,73,3 / zipf | 4.6326 | 0.8565 | 0.1201 | 5.2193 | 4.1071 | 1.4197 | 3.68x |
| torch.float16 | 256,8,128,256,1 / uniform | 4.6582 | 1.2120 | 0.2607 | 5.6258 | 2.8617 | 0.6652 | 8.46x |
| torch.float16 | 256,8,128,256,2 / zipf | 4.6034 | 1.5939 | 0.2703 | 5.9334 | 3.0956 | 1.4172 | 4.19x |
| torch.float16 | 1024,8,256,512,2 / uniform | 5.3176 | 1.5775 | 0.2911 | 6.0814 | 4.1976 | 1.3713 | 4.43x |
| torch.float16 | 1024,8,256,512,2 / zipf | 4.6376 | 1.6527 | 0.2733 | 4.7400 | 4.0091 | 1.3220 | 3.59x |

### Actual expert counts

- torch.float32 35,8,37,73,1 sparse_experts: [8, 0, 5, 3, 8, 6, 5, 0]
- torch.float32 65,8,37,73,3 zipf: [57, 42, 31, 21, 12, 13, 11, 8]
- torch.float32 256,8,128,256,1 uniform: [27, 32, 32, 32, 31, 40, 28, 34]
- torch.float32 256,8,128,256,2 zipf: [181, 105, 74, 40, 35, 33, 25, 19]
- torch.float32 1024,8,256,512,2 uniform: [251, 247, 275, 241, 237, 263, 280, 254]
- torch.float32 1024,8,256,512,2 zipf: [732, 409, 288, 175, 142, 117, 105, 80]
- torch.float16 35,8,37,73,1 sparse_experts: [8, 0, 5, 3, 8, 6, 5, 0]
- torch.float16 65,8,37,73,3 zipf: [57, 42, 31, 21, 12, 13, 11, 8]
- torch.float16 256,8,128,256,1 uniform: [27, 32, 32, 32, 31, 40, 28, 34]
- torch.float16 256,8,128,256,2 zipf: [181, 105, 74, 40, 35, 33, 25, 19]
- torch.float16 1024,8,256,512,2 uniform: [251, 247, 275, 241, 237, 263, 280, 254]
- torch.float16 1024,8,256,512,2 zipf: [733, 409, 288, 175, 142, 117, 104, 80]

## Reproduce (PowerShell from workspace root)

```powershell
$env:TRITON_CACHE_DIR='D:/Agentswork/Codex/AI_infra_MOE/.triton-cache'
& E:/Anaconda/envs/pytorch/python.exe moe_stage1/run_tests.py moe_stage1 -q --tb=short
& E:/Anaconda/envs/pytorch/python.exe moe_stage1/diagnose_cpu.py
& E:/Anaconda/envs/pytorch/python.exe moe_stage1/validate_gpu.py --warmup 10 --iters 30 --output moe_stage1/gpu_results.json
```

run_tests.py and diagnose_cpu.py reuse pure-Python pytest installed in project .venv; torch is taken from the selected Anaconda interpreter. Final full-suite rerun: 143 passed, 1 failed in 4.37 s; the known independent CPU failure remains, and all four GPU regressions pass. In Codex, Triton compiler execution requires outside-sandbox permissions because bundled tcc fails DLL loading inside sandbox.

## Findings

Grouped projection reduces Python launches and device-to-host offset synchronization. For FP16 T=1024,H=256,I=512,K=2, full layer improves 4.43x uniform and 3.59x Zipf over original Permute in this run. FP32 IEEE grouped compute can be slower than presegmented PyTorch (uniform 1024 case); the result does not establish universal GEMM superiority. Next prioritize removal of routing host synchronization (validation/bincount/nonzero) and layout overhead, then tune FP32 dot and scheduling using more stable profiling. Router fusion remains deferred.

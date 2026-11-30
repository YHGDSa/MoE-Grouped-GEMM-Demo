# 第二阶段实现与测试复核

日期：2026-11-29，Asia/Hong_Kong。

结论：接受为可运行且已验证有收益的首版 GPU 基线。当前检查未发现导致已覆盖合法输入输出错误的实现缺陷。完整验收矩阵与下一轮瓶颈归因仍未闭合；4.43x/3.59x 是原始一次运行的结果，不宜写成稳定性能保证。

## 实际执行

1. <BASE_PYTHON_ENV>/python.exe moe_stage1/run_tests.py moe_stage1 -q --tb=short：143 passed / 1 failed（5.85 秒）。失败仍是 CPU FP32 独立参考 T=65,E=10,H=24,I=40,K=2,norm=True,seed=0；4 个新增 GPU 测试通过。
2. 原始 validate_gpu.py，warmup=10、iters=30，独立输出到 original-validation-rerun.json：12 组 FP32/FP16 检查全部通过，未覆盖原始 gpu_results.json。
3. 新增 audit_stage2.py：独立 CPU FP64 oracle 不调用项目 routing/permute/grouped/expert/merge；12 组 FP32/FP16 的 grouped linear 与完整 MoE 均无超差，包含 T=0/1、单热专家、E=32、K=E、非 tile 整除和 norm=False。

独立整层最大绝对误差：FP32 1.0943e-6，FP16 1.9356e-3；最大 relative L2 分别为 2.4568e-7 和 6.8978e-4。FP16 的 FP64 oracle 不模拟各阶段低精度舍入，因此审计脚本预算为 atol=.008/rtol=.02（单独注明，原测试未改）；实测最大绝对误差也小于交付脚本原有的 .004 绝对误差预算。独立测试结果未计入原有 143 个 pytest 通过数。

## 独立计时复测

FP16，T=1024,E=8,H=256,I=512,K=2。每方法预热 10 次，30 样本，每轮循环移位改变方法顺序，使用 CUDA events 并补同步墙钟；保留逐次原始样本。下表为 event 中位数，单位 ms，注入 logits 的三条整层路径均不含 router matmul。

| 负载 | FFN 原路径 / Triton | 整层原路径 / 逐专家 / Triton | 相对原路径 / 逐专家 |
|---|---|---|---|
| uniform | 3.4564 / .2314 | 4.9638 / 2.5641 / .9717 | 5.11x / 2.64x |
| Zipf alpha=1.3 | 3.0228 / .2073 | 3.8760 / 2.5896 / .8161 | 4.75x / 3.17x |

同步墙钟的整层原路径 / 逐专家 / Triton：uniform 为 5.0050 / 2.5980 / 1.0081；Zipf 为 3.9057 / 2.6503 / .8479。计时包括事件记录/同步等少量测量开销。

另测真实 router 的整层原路径 / Triton：第一组 4.2391 / .9389，第二组 3.7597 / .7880。两组真实 router 权重和输入不同；负载不可沿用 uniform/Zipf 标签，不能把它们当受控分布对照。

原交付的 4.43x/3.59x 算术正确，GPU 确有加速；交错顺序复测及原脚本复跑的延迟均有明显变化，说明 WDDM 下运行顺序/环境噪声对精确倍数有实质影响。event 计时可包含 host 提交造成的 GPU 空闲，因此这些是实现路径延迟，不能解释成纯 GEMM 吞吐提升。

## 需要补齐的测试与报告问题

- validate_gpu.py 的 12 组检查以项目 torch_linear/permute_moe 为参考，expert_loop 又共享 expert_mlp，原本没有独立 GPU 整层 oracle。本轮独立审计补了抽查证据，建议将这类独立对拍纳入常规 GPU 回归，而不是仅保留项目内部对拍。
- tests/test_triton_gpu.py:19 对 FP16 与 BF16 共用 atol=.125、rtol=.02，明显宽于 validate_gpu.py 的 FP16 atol=.004、rtol=.01。二者输入尺度也不同，不能简单复制阈值；应分 dtype 记录实际误差并以量级及舍入预算解释标准，否则 pytest 绿灯可能掩盖 FP16 回归。
- 原报告计时只覆盖 E=8 和 Zipf alpha=1.3，真实 router 只做正确性检查；与首轮约定的 E=32、alpha=2.0 等性能矩阵仍有差距。补充审计仅增加 E=32 的正确性和代表性真实-router 计时，未补齐完整性能矩阵。BF16 仍只有 grouped linear 回归。
- 未做 router / layout / gather / merge 的独立阶段计时或时间线分析。整层延迟减去 FFN 延迟不是严格可加的瓶颈分解；“优先路由同步与排布”合理，但目前应写成待验证假设。现有 FP32 1024 uniform 下 Triton FFN 慢于预分段 PyTorch 的反例也应保留。

## 交付与复跑

不改原实现、原测试或原报告。新增审计脚本和两个 JSON：

```powershell
$env:TRITON_CACHE_DIR='./.triton-cache'
& <BASE_PYTHON_ENV>/python.exe supervisor_evidence/audit_stage2.py
& <BASE_PYTHON_ENV>/python.exe moe_stage1/validate_gpu.py --warmup 10 --iters 30 --output supervisor_evidence/original-validation-rerun.json
```

stage2-audit-results.json 包含独立误差、交错计时逐样本、同步墙钟、峰值 allocated memory 及运行时源码 SHA256。峰值仅为这组混合方法运行的总体值，不能用作各方法显存比较。

阶段判断：GPU 可运行基线通过复核；完整性能矩阵与瓶颈归因尚待补齐。下一步先做路由/排布/FFN/合并的时间线或分阶段测量，再确定融合优先级。
# 第二阶段实现与测试复核

日期：2026-11-29，Asia/Hong_Kong。

结论：接受为可运行且已验证有收益的首版 GPU 基线。当前检查未发现导致已覆盖合法输入输出错误的实现缺陷。完整验收矩阵与下一轮瓶颈归因仍未闭合；4.43x/3.59x 是原始一次运行的结果，不宜写成稳定性能保证。

## 实际执行

1. E:/Anaconda/envs/pytorch/python.exe moe_stage1/run_tests.py moe_stage1 -q --tb=short：143 passed / 1 failed（5.85 秒）。失败仍是 CPU FP32 独立参考 T=65,E=10,H=24,I=40,K=2,norm=True,seed=0；4 个新增 GPU 测试通过。
2. 原始 validate_gpu.py，warmup=10、iters=30，独立输出到 original-validation-rerun.json：12 组 FP32/FP16 检查全部通过，未覆盖原始 gpu_results.json。
3. 新增 audit_stage2.py：独立 CPU FP64 oracle 不调用项目 routing/permute/grouped/expert/merge；12 组 FP32/FP16 的 grouped linear 与完整 MoE 均无超差，包含 T=0/1、单热专家、E=32、K=E、非 tile 整除和 norm=False。

独立整层最大绝对误差：FP32 1.0943e-6，FP16 1.9356e-3；最大 relative L2 分别为 2.4568e-7 和 6.8978e-4。FP16 的 FP64 oracle 不模拟各阶段低精度舍入，因此审计脚本预算为 atol=.008/rtol=.02（单独注明，原测试未改）；实测最大绝对误差也小于交付脚本原有的 .004 绝对误差预算。独立测试结果未计入原有 143 个 pytest 通过数。

## 独立计时复测

FP16，T=1024,E=8,H=256,I=512,K=2。每方法预热 10 次，30 样本，每轮循环移位改变方法顺序，使用 CUDA events 并补同步墙钟；保留逐次原始样本。下表为 event 中位数，单位 ms，注入 logits 的三条整层路径均不含 router matmul。

| 负载 | FFN 原路径 / Triton | 整层原路径 / 逐专家 / Triton | 相对原路径 / 逐专家 |
|---|---|---|---|
| uniform | 3.4564 / .2314 | 4.9638 / 2.5641 / .9717 | 5.11x / 2.64x |
| Zipf alpha=1.3 | 3.0228 / .2073 | 3.8760 / 2.5896 / .8161 | 4.75x / 3.17x |

同步墙钟的整层原路径 / 逐专家 / Triton：uniform 为 5.0050 / 2.5980 / 1.0081；Zipf 为 3.9057 / 2.6503 / .8479。计时包括事件记录/同步等少量测量开销。

另测真实 router 的整层原路径 / Triton：第一组 4.2391 / .9389，第二组 3.7597 / .7880。两组真实 router 权重和输入不同；负载不可沿用 uniform/Zipf 标签，不能把它们当受控分布对照。

原交付的 4.43x/3.59x 算术正确，GPU 确有加速；交错顺序复测及原脚本复跑的延迟均有明显变化，说明 WDDM 下运行顺序/环境噪声对精确倍数有实质影响。event 计时可包含 host 提交造成的 GPU 空闲，因此这些是实现路径延迟，不能解释成纯 GEMM 吞吐提升。

## 需要补齐的测试与报告问题

- validate_gpu.py 的 12 组检查以项目 torch_linear/permute_moe 为参考，expert_loop 又共享 expert_mlp，原本没有独立 GPU 整层 oracle。本轮独立审计补了抽查证据，建议将这类独立对拍纳入常规 GPU 回归，而不是仅保留项目内部对拍。
- tests/test_triton_gpu.py:19 对 FP16 与 BF16 共用 atol=.125、rtol=.02，明显宽于 validate_gpu.py 的 FP16 atol=.004、rtol=.01。二者输入尺度也不同，不能简单复制阈值；应分 dtype 记录实际误差并以量级及舍入预算解释标准，否则 pytest 绿灯可能掩盖 FP16 回归。
- 原报告计时只覆盖 E=8 和 Zipf alpha=1.3，真实 router 只做正确性检查；与首轮约定的 E=32、alpha=2.0 等性能矩阵仍有差距。补充审计仅增加 E=32 的正确性和代表性真实-router 计时，未补齐完整性能矩阵。BF16 仍只有 grouped linear 回归。
- 未做 router / layout / gather / merge 的独立阶段计时或时间线分析。整层延迟减去 FFN 延迟不是严格可加的瓶颈分解；“优先路由同步与排布”合理，但目前应写成待验证假设。现有 FP32 1024 uniform 下 Triton FFN 慢于预分段 PyTorch 的反例也应保留。

## 交付与复跑

不改原实现、原测试或原报告。新增审计脚本和两个 JSON：

```powershell
$env:TRITON_CACHE_DIR='D:/Agentswork/Codex/AI_infra_MOE/.triton-cache'
& E:/Anaconda/envs/pytorch/python.exe supervisor_evidence/audit_stage2.py
& E:/Anaconda/envs/pytorch/python.exe moe_stage1/validate_gpu.py --warmup 10 --iters 30 --output supervisor_evidence/original-validation-rerun.json
```

stage2-audit-results.json 包含独立误差、交错计时逐样本、同步墙钟、峰值 allocated memory 及运行时源码 SHA256。峰值仅为这组混合方法运行的总体值，不能用作各方法显存比较。

阶段判断：GPU 可运行基线通过复核；完整性能矩阵与瓶颈归因尚待补齐。下一步先做路由/排布/FFN/合并的时间线或分阶段测量，再确定融合优先级。

# 第二轮：瓶颈定位与优化选型

本轮没有修改或实现融合 kernel。测量支持后续优先研究低精度路径的路由、layout 与 token 搬运；FP32 IEEE 路径则有不同瓶颈，不能沿用同一个优化结论。

## 独立 GPU 回归

最终完整回归：161 passed、1 failed（3.76 秒）。唯一失败仍是第一阶段已知 CPU FP32 独立参考测试，原有容差不变。GPU 共 22 项测试通过，其中新增 18 项独立整层参考：FP32/FP16/BF16 × K=1 归一化、K=3 归一化、K=2 不归一化 × 注入 logits/真实 router。覆盖 E=32、非整除 H=37/I=73，注入模式包含空专家。

`independent_gpu.py` 不引用项目 routing、permute、grouped 或 reference。路由用基础 PyTorch 算子按输入精度独立计算，FFN 用 CPU FP64 逐 token/slot 运算，加权求和也用 FP64。输入与权重先量化成被测 dtype，再转 FP64，避免把输入量化误差算作 kernel 错误。Top-K IDs 另作精确比较。

曾尝试 FP64 softmax 路由，BF16 出现概率舍入造成的 Top-K 平局顺序差异。已明确改为核验输入精度路由契约，不把高精度路由与低精度路由视为同一决策。该参考验证的是现有路由语义及 FP64 专家计算，不宣称验证了理想实数路由。

整层逐元素判据 `abs(actual-reference) <= atol + rtol*abs(reference)`：

| dtype | atol | rtol | 说明 |
|---|---:|---:|---|
| FP32 | 2e-5 | 2e-4 | IEEE dot、FP32 累加 |
| FP16 | 0.004 | 0.015 | 覆盖三次投影输出舍入、激活与合并 |
| BF16 | 0.03 | 0.06 | 尾数精度低于 FP16，单独设定误差预算 |

这组容差用于单位标准差输入、gate/up 按 H^-0.5、down 按 I^-0.5 缩放的回归分布，不是任意幅值与维度下的误差保证。保留绝对误差与相对 L2 实测，不以提高容差掩盖失败。原来的随机未缩放 grouped linear 测试也拆开：FP16 atol=.008/rtol=.01；BF16 atol=.08/rtol=.03。

## 测量范围与公平性

环境仍为 RTX 4060 8GB、Windows WDDM、PyTorch 2.11.0+cu130、Triton 3.6.0。T=1024/E=32/H=256/I=512/K=2，FP16、BF16、FP32 各测 uniform 与 Zipf α=2.0。注入 logits，所有计时均排除 router matmul 与 logits 生成。不同 dtype 的概率舍入会改变少量 uniform 分配，逐行实际 counts 存于 results.json。

每函数每轮预热 10 次、测量 40 次，共三轮并轮换实现次序。记录每次 CUDA events 原始样本、median/min/max/p90/std。逐专家整层基线只执行实际所需的 softmax/topk/归一化、mask/nonzero/gather、专家 FFN、加权 scatter；没有未使用的 counts/offsets/sort/inverse permutation。其 nonzero 动态输出同步属于真实成本，未人为剔除。原 PyTorch Permute 的 offsets.item 同步也保留。

分阶段在同一调用内记录相邻 CUDA events，最后统一同步，另存各阶段主机提交耗时。阶段划分为 routing softmax/topk；layout counts/offsets/sort/permute；三次投影与 SwiGLU；weighted merge。分阶段含事件与 record_function 插桩，阶段中位数之和不必等于未插桩整层中位数。events 包含主机造成的 GPU 空闲，不能当作纯 kernel 执行时长。

每种配置另捕获三次调用的 CPU/CUDA profiler trace 和文本表。layout 的 `compute_expert_counts` 对 min/max 做 Python 条件判断，出现标量读取；bincount 的动态输出也有同步。每三次调用捕获 9 次 aten::item/_local_scalar_dense、12 次 cudaStreamSynchronize。它们是嵌套事件，耗时不能相加。cudaDeviceSynchronize 包含测量末尾与 profiler 自身同步，不归因给生产路径。源码和时间线共同支持同步来源判断。

## 选型结论

低精度路径 layout 约 0.33–0.43 ms，为最大单阶段，routing 加 layout 明显超过 FFN（约 0.21–0.24 ms）。因此建议下一轮先评估移除路由合法性检查的主机标量同步、固定形状 counts/offsets、减少排序与中间布局/搬运；任何实现仍需单独确认具体方案。

FP32 IEEE FFN 约 1.17–1.53 ms，占主要阶段时间，适合另做 dot 精度与分块选型实验。这个证据并不能直接证明 FFN 融合是最优方案；FP16/BF16 的 FFN 融合也只有有限的整层上限。当前不进入融合实现。

WDDM 桌面 GPU 未隔离，三轮波动不可忽略；这里给出瓶颈方向与可复核证据，不将一次桌面测量推广为生产性能保证。

## 复跑

在项目根目录 PowerShell 执行（不需要新增安装）：

```powershell
$env:TRITON_CACHE_DIR='./.triton-cache'
<BASE_PYTHON_ENV>/python.exe moe_stage1/run_tests.py moe_stage1 -q --tb=short
<BASE_PYTHON_ENV>/python.exe moe_stage1/profile_round2.py
```

完整测试命令预期因已知 CPU 失败返回 1。`profile_round2.py` 成功返回 0；原始数据、六份 trace 和 profiler 表在 `round2_results`。独立参考在性能计时范围之外，完整大形状另与原 Permute/公平逐专家路径对拍。

## Measured tables (ms)

Median of three round medians; brackets show pooled sample p10–p90, not a confidence interval.

| dtype/load | Original | Per-expert | Triton |
|---|---:|---:|---:|
| torch.float16/uniform | 7.1384 [6.1587, 8.9301] | 6.7733 [5.9064, 8.9951] | 0.6380 [0.5949, 1.0086] |
| torch.float16/zipf | 8.8860 [7.6904, 10.5583] | 9.1861 [8.2209, 11.1874] | 0.7526 [0.6992, 1.1652] |
| torch.bfloat16/uniform | 8.7673 [7.4716, 11.9974] | 9.8998 [8.6287, 11.6105] | 0.8568 [0.7473, 1.3589] |
| torch.bfloat16/zipf | 8.9272 [7.2590, 10.5124] | 9.1853 [7.7476, 10.5273] | 0.7939 [0.7458, 1.1930] |
| torch.float32/uniform | 8.8256 [7.6835, 10.4823] | 9.2388 [8.3670, 11.2183] | 2.0184 [1.7333, 2.5925] |
| torch.float32/zipf | 8.5899 [7.5608, 10.5322] | 8.9750 [7.9135, 10.4390] | 1.9724 [1.8306, 2.5817] |

| dtype/load | routing | layout | FFN | weighted merge | independent max abs / relative L2 |
|---|---:|---:|---:|---:|---:|
| torch.float16/uniform | 0.1357 | 0.3335 | 0.2109 | 0.0527 | 0.0012685 / 0.00060097 |
| torch.float16/zipf | 0.1632 | 0.4304 | 0.2335 | 0.0822 | 0.0018537 / 0.00057526 |
| torch.bfloat16/uniform | 0.1594 | 0.4238 | 0.2369 | 0.0764 | 0.011695 / 0.0046725 |
| torch.bfloat16/zipf | 0.1635 | 0.4306 | 0.2323 | 0.0712 | 0.013113 / 0.004868 |
| torch.float32/uniform | 0.1762 | 0.4340 | 1.1684 | 0.0385 | 1.5584e-06 / 6.0998e-07 |
| torch.float32/zipf | 0.1892 | 0.4438 | 1.5276 | 0.0431 | 2.0398e-06 / 5.9984e-07 |

### Actual expert counts

- torch.float16/uniform: [67, 61, 73, 62, 70, 67, 91, 58, 70, 53, 59, 69, 55, 58, 55, 60, 66, 62, 77, 66, 68, 74, 60, 60, 68, 60, 56, 62, 59, 58, 70, 54]
- torch.float16/zipf: [916, 451, 199, 117, 78, 57, 56, 33, 26, 13, 16, 12, 6, 11, 2, 7, 6, 3, 4, 2, 2, 4, 2, 6, 3, 4, 1, 3, 2, 3, 2, 1]
- torch.bfloat16/uniform: [67, 61, 73, 62, 71, 67, 90, 59, 71, 53, 59, 69, 54, 58, 55, 60, 66, 62, 77, 66, 68, 74, 60, 60, 68, 60, 56, 62, 58, 58, 70, 54]
- torch.bfloat16/zipf: [916, 451, 199, 117, 78, 57, 56, 33, 26, 13, 16, 12, 6, 11, 2, 7, 6, 3, 4, 2, 2, 4, 2, 6, 3, 4, 1, 3, 2, 3, 2, 1]
- torch.float32/uniform: [67, 61, 73, 62, 70, 67, 91, 58, 70, 53, 59, 69, 55, 58, 55, 60, 66, 62, 76, 66, 67, 75, 60, 60, 68, 60, 56, 63, 59, 58, 70, 54]
- torch.float32/zipf: [916, 451, 199, 117, 78, 57, 56, 33, 26, 13, 16, 12, 6, 11, 2, 7, 6, 3, 4, 2, 2, 4, 2, 6, 3, 4, 1, 3, 2, 3, 2, 1]
# 第二轮：瓶颈定位与优化选型

本轮没有修改或实现融合 kernel。测量支持后续优先研究低精度路径的路由、layout 与 token 搬运；FP32 IEEE 路径则有不同瓶颈，不能沿用同一个优化结论。

## 独立 GPU 回归

最终完整回归：161 passed、1 failed（3.76 秒）。唯一失败仍是第一阶段已知 CPU FP32 独立参考测试，原有容差不变。GPU 共 22 项测试通过，其中新增 18 项独立整层参考：FP32/FP16/BF16 × K=1 归一化、K=3 归一化、K=2 不归一化 × 注入 logits/真实 router。覆盖 E=32、非整除 H=37/I=73，注入模式包含空专家。

`independent_gpu.py` 不引用项目 routing、permute、grouped 或 reference。路由用基础 PyTorch 算子按输入精度独立计算，FFN 用 CPU FP64 逐 token/slot 运算，加权求和也用 FP64。输入与权重先量化成被测 dtype，再转 FP64，避免把输入量化误差算作 kernel 错误。Top-K IDs 另作精确比较。

曾尝试 FP64 softmax 路由，BF16 出现概率舍入造成的 Top-K 平局顺序差异。已明确改为核验输入精度路由契约，不把高精度路由与低精度路由视为同一决策。该参考验证的是现有路由语义及 FP64 专家计算，不宣称验证了理想实数路由。

整层逐元素判据 `abs(actual-reference) <= atol + rtol*abs(reference)`：

| dtype | atol | rtol | 说明 |
|---|---:|---:|---|
| FP32 | 2e-5 | 2e-4 | IEEE dot、FP32 累加 |
| FP16 | 0.004 | 0.015 | 覆盖三次投影输出舍入、激活与合并 |
| BF16 | 0.03 | 0.06 | 尾数精度低于 FP16，单独设定误差预算 |

这组容差用于单位标准差输入、gate/up 按 H^-0.5、down 按 I^-0.5 缩放的回归分布，不是任意幅值与维度下的误差保证。保留绝对误差与相对 L2 实测，不以提高容差掩盖失败。原来的随机未缩放 grouped linear 测试也拆开：FP16 atol=.008/rtol=.01；BF16 atol=.08/rtol=.03。

## 测量范围与公平性

环境仍为 RTX 4060 8GB、Windows WDDM、PyTorch 2.11.0+cu130、Triton 3.6.0。T=1024/E=32/H=256/I=512/K=2，FP16、BF16、FP32 各测 uniform 与 Zipf α=2.0。注入 logits，所有计时均排除 router matmul 与 logits 生成。不同 dtype 的概率舍入会改变少量 uniform 分配，逐行实际 counts 存于 results.json。

每函数每轮预热 10 次、测量 40 次，共三轮并轮换实现次序。记录每次 CUDA events 原始样本、median/min/max/p90/std。逐专家整层基线只执行实际所需的 softmax/topk/归一化、mask/nonzero/gather、专家 FFN、加权 scatter；没有未使用的 counts/offsets/sort/inverse permutation。其 nonzero 动态输出同步属于真实成本，未人为剔除。原 PyTorch Permute 的 offsets.item 同步也保留。

分阶段在同一调用内记录相邻 CUDA events，最后统一同步，另存各阶段主机提交耗时。阶段划分为 routing softmax/topk；layout counts/offsets/sort/permute；三次投影与 SwiGLU；weighted merge。分阶段含事件与 record_function 插桩，阶段中位数之和不必等于未插桩整层中位数。events 包含主机造成的 GPU 空闲，不能当作纯 kernel 执行时长。

每种配置另捕获三次调用的 CPU/CUDA profiler trace 和文本表。layout 的 `compute_expert_counts` 对 min/max 做 Python 条件判断，出现标量读取；bincount 的动态输出也有同步。每三次调用捕获 9 次 aten::item/_local_scalar_dense、12 次 cudaStreamSynchronize。它们是嵌套事件，耗时不能相加。cudaDeviceSynchronize 包含测量末尾与 profiler 自身同步，不归因给生产路径。源码和时间线共同支持同步来源判断。

## 选型结论

低精度路径 layout 约 0.33–0.43 ms，为最大单阶段，routing 加 layout 明显超过 FFN（约 0.21–0.24 ms）。因此建议下一轮先评估移除路由合法性检查的主机标量同步、固定形状 counts/offsets、减少排序与中间布局/搬运；任何实现仍需单独确认具体方案。

FP32 IEEE FFN 约 1.17–1.53 ms，占主要阶段时间，适合另做 dot 精度与分块选型实验。这个证据并不能直接证明 FFN 融合是最优方案；FP16/BF16 的 FFN 融合也只有有限的整层上限。当前不进入融合实现。

WDDM 桌面 GPU 未隔离，三轮波动不可忽略；这里给出瓶颈方向与可复核证据，不将一次桌面测量推广为生产性能保证。

## 复跑

在项目根目录 PowerShell 执行（不需要新增安装）：

```powershell
$env:TRITON_CACHE_DIR='D:/Agentswork/Codex/AI_infra_MOE/.triton-cache'
E:/Anaconda/envs/pytorch/python.exe moe_stage1/run_tests.py moe_stage1 -q --tb=short
E:/Anaconda/envs/pytorch/python.exe moe_stage1/profile_round2.py
```

完整测试命令预期因已知 CPU 失败返回 1。`profile_round2.py` 成功返回 0；原始数据、六份 trace 和 profiler 表在 `round2_results`。独立参考在性能计时范围之外，完整大形状另与原 Permute/公平逐专家路径对拍。

## Measured tables (ms)

Median of three round medians; brackets show pooled sample p10–p90, not a confidence interval.

| dtype/load | Original | Per-expert | Triton |
|---|---:|---:|---:|
| torch.float16/uniform | 7.1384 [6.1587, 8.9301] | 6.7733 [5.9064, 8.9951] | 0.6380 [0.5949, 1.0086] |
| torch.float16/zipf | 8.8860 [7.6904, 10.5583] | 9.1861 [8.2209, 11.1874] | 0.7526 [0.6992, 1.1652] |
| torch.bfloat16/uniform | 8.7673 [7.4716, 11.9974] | 9.8998 [8.6287, 11.6105] | 0.8568 [0.7473, 1.3589] |
| torch.bfloat16/zipf | 8.9272 [7.2590, 10.5124] | 9.1853 [7.7476, 10.5273] | 0.7939 [0.7458, 1.1930] |
| torch.float32/uniform | 8.8256 [7.6835, 10.4823] | 9.2388 [8.3670, 11.2183] | 2.0184 [1.7333, 2.5925] |
| torch.float32/zipf | 8.5899 [7.5608, 10.5322] | 8.9750 [7.9135, 10.4390] | 1.9724 [1.8306, 2.5817] |

| dtype/load | routing | layout | FFN | weighted merge | independent max abs / relative L2 |
|---|---:|---:|---:|---:|---:|
| torch.float16/uniform | 0.1357 | 0.3335 | 0.2109 | 0.0527 | 0.0012685 / 0.00060097 |
| torch.float16/zipf | 0.1632 | 0.4304 | 0.2335 | 0.0822 | 0.0018537 / 0.00057526 |
| torch.bfloat16/uniform | 0.1594 | 0.4238 | 0.2369 | 0.0764 | 0.011695 / 0.0046725 |
| torch.bfloat16/zipf | 0.1635 | 0.4306 | 0.2323 | 0.0712 | 0.013113 / 0.004868 |
| torch.float32/uniform | 0.1762 | 0.4340 | 1.1684 | 0.0385 | 1.5584e-06 / 6.0998e-07 |
| torch.float32/zipf | 0.1892 | 0.4438 | 1.5276 | 0.0431 | 2.0398e-06 / 5.9984e-07 |

### Actual expert counts

- torch.float16/uniform: [67, 61, 73, 62, 70, 67, 91, 58, 70, 53, 59, 69, 55, 58, 55, 60, 66, 62, 77, 66, 68, 74, 60, 60, 68, 60, 56, 62, 59, 58, 70, 54]
- torch.float16/zipf: [916, 451, 199, 117, 78, 57, 56, 33, 26, 13, 16, 12, 6, 11, 2, 7, 6, 3, 4, 2, 2, 4, 2, 6, 3, 4, 1, 3, 2, 3, 2, 1]
- torch.bfloat16/uniform: [67, 61, 73, 62, 71, 67, 90, 59, 71, 53, 59, 69, 54, 58, 55, 60, 66, 62, 77, 66, 68, 74, 60, 60, 68, 60, 56, 62, 58, 58, 70, 54]
- torch.bfloat16/zipf: [916, 451, 199, 117, 78, 57, 56, 33, 26, 13, 16, 12, 6, 11, 2, 7, 6, 3, 4, 2, 2, 4, 2, 6, 3, 4, 1, 3, 2, 3, 2, 1]
- torch.float32/uniform: [67, 61, 73, 62, 70, 67, 91, 58, 70, 53, 59, 69, 55, 58, 55, 60, 66, 62, 76, 66, 67, 75, 60, 60, 68, 60, 56, 63, 59, 58, 70, 54]
- torch.float32/zipf: [916, 451, 199, 117, 78, 57, 56, 33, 26, 13, 16, 12, 6, 11, 2, 7, 6, 3, 4, 2, 2, 4, 2, 6, 3, 4, 1, 3, 2, 3, 2, 1]

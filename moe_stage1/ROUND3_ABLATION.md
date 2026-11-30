# Routing/layout 去同步受控消融

本轮完成 A/B/C 实现、回归、三轮计时与 trace 核验，没有融合改动，也没有替换默认生产入口。结论：B 移除两次范围检查标量读取；C 再移除 bincount 的动态输出同步。整层性能受桌面 WDDM 波动影响，不能据本次结果宣称四种配置都有稳定收益。建议保留 C 为后续候选，暂不据此进入融合。

## 变体及可回退性

- A：原 `_finalize_routing` 路径和既有 Triton FFN。`moe/triton_grouped.py` 与 `profile_round2.py` 未改动，SHA256 见原始结果；审计脚本复核一致。
- B：仅对内部 `topk` 直接产生的 IDs 调用私有可信 counts；仍使用原 bincount、原 offsets、原稳定排序及逆置换、原 permute、原 FFN 与 weighted merge。
- C：在 B 上，仅把 counts 替换为固定 E 长度的 int64 zeros + ones + scatter_add_；offsets 仍用原 cumsum/cat，天然固定 E+1 输出。不引入新 Triton kernel。

实验实现集中于 `moe/layout_ablation.py`，用 variant='A'/'B'/'C' 选择。原入口与 CPU 参考文件不变；A 的实验包装多一个 Python routing 函数调用，实际算子和输入已与原入口核对一致。没有把外部任意 IDs 传入可信接口的公共开关。外部 `compute_expert_counts` 仍严格检查负值/越界并抛 IndexError；注入 logits 的 (T,E) 形状仍严格检查。私有可信函数不是外部数据验证接口。

## 正确性

完整回归：**179 passed、1 failed，4.23 秒**。唯一失败仍是已知 CPU FP32 独立参考；原 22 项 GPU 回归保持通过，新增 18 项测试通过。

A/B/C 对所有 RoutingResult 字段（包括 counts、offsets、sort_idx、inverse、IDs、权重）逐项精确比较。新增空输入、单热、空专家、真实 router，覆盖 FP16/BF16/FP32 与非整除维度；各变体分别与独立 FP64 专家参考对拍。另测外部负 ID、ID=E、更大越界 ID 与各变体非法 logits 形状。

首次新增测试误用逐位相同检查 K=3 scatter 输出，发现 CUDA index_add_ 原子加法顺序差异；最终使用既有 TOLERANCES（FP32 2e-5/2e-4、FP16 .004/.015、BF16 .03/.06），未放宽。整数布局字段仍严格相等。大形状 K=2 的四组基准也实际通过了 A/B/C 输出逐位一致检查与公平逐专家对拍。

## 范围与测量

RTX 4060 8GB，PyTorch 2.11.0+cu130，Triton 3.6.0；seed=2028。T=1024/E=32/H=256/I=512/K=2，FP16/BF16，uniform 与 Zipf α=2.0。输入 logits，排除 router matmul 与 logits 生成；FFN 精度、权重与输入分布延续上一轮。FP32 IEEE 未改动，仅保留正确性回归，不参与本轮低精度性能选型。

每函数每轮预热10次、40次样本、三轮轮换顺序，保存实际测量顺序。每个样本同时记录 CUDA events 与同步墙钟：起点前 device synchronize 不计入墙钟，墙钟包含 event record、函数调用、末尾 event synchronize；events 包含主机导致的 GPU 空闲。每个函数单独测量，未计入编译和 profiler。layout 单独从预先生成的 flat IDs/tokens 起步，包含 counts/offsets/sort/inverse/permute；整层包含 softmax/topk、展平、layout、FFN 与 merge。独立测量的 layout 与整层不能机械相减来计算收益来源。

公平逐专家整层只执行实际使用的路由、mask/nonzero/gather、FFN、加权 index_add，不含未使用的排序、counts 或 offsets，其动态 nonzero 同步保留。原始 JSON 记录每组实际 counts、offsets、sort_idx，所有 A/B/C 共用相同路由。

## 同步证据

每配置每变体捕获3次生产整层和3次独立 layout，保存12份完整 CPU/CUDA trace。审计只计 CPU user_annotation 区间，剔除同名 GPU annotation，分别核对生产区间与 layout 区间：

| 每3次调用 | aten::item | cudaStreamSynchronize |
|---|---:|---:|
| A | 9 | 12 |
| B | 3 | 6 |
| C | 0 | 0 |

四配置结果一致。B 对 A 的差异来自 min/max Python 条件检查；C 对 B 的差异来自固定形状 scatter_add 替代 bincount。aten::_local_scalar_dense 与 item 嵌套，不能相加；测量/profiler 自带的 cudaDeviceSynchronize 不计入生产同步消除结论。layout 中排序、搬运、分配及算子执行仍有成本，未把全部 layout 耗时称作可消除同步成本。

## 收益判断及下一步边界

B 并未在所有配置三轮都获益；C 相对 A 在 FP16 uniform、BF16 uniform、BF16 Zipf 的三轮 event 与墙钟中位数均下降，但 FP16 Zipf 第三轮反而略慢。C 相对 B 在两种 uniform 的第三/第一轮、FP16 Zipf 第一/第三轮也有回退。单次采集中的三轮仍不是跨会话重复性证明，不能把中位数总体改善解读为对全部负载稳定加速。

因此验收结论是：正确性与同步消除证据通过，性能得到可解释但未全面可重复的结果。B/C 都能单独保留回退；默认 A 不变。后续先在更稳定的测量条件下复核 C 的 FP16 Zipf 回退，再用 C 重做剩余排序/搬运阶段归因。没有证据支持直接实施 FFN 或搬运融合；FP32 dot 精度选型继续单列。

## 复跑

```powershell
$env:TRITON_CACHE_DIR='./.triton-cache'
<BASE_PYTHON_ENV>/python.exe moe_stage1/run_tests.py moe_stage1 -q --tb=short
<BASE_PYTHON_ENV>/python.exe moe_stage1/ablate_layout.py
<BASE_PYTHON_ENV>/python.exe moe_stage1/audit_round3.py
```

完整回归因已知 CPU 失败返回1；消融与审计均返回0。审计检查冻结源文件哈希、3360对 event/wall 样本的数量与正值、counts/offsets/permutation、24个配置/变体/范围组合的 trace 同步计数。输出在 `round3_results/results.json`、`audit.json` 和12份 `*_trace.json`；未覆盖上一轮数据。

## 实测逐轮中位数（ms）

每个单元格依次为第1/2/3轮；波动原始样本完整保留。

| 配置 | 变体 | 整层 events | 整层同步墙钟 | layout events |
|---|---|---:|---:|---:|
| torch.float16/uniform | A | 0.7179 / 0.7224 / 0.6609 | 0.7352 / 0.7701 / 0.6899 | 0.3516 / 0.3595 / 0.2989 |
| torch.float16/uniform | B | 0.6476 / 0.6683 / 0.6684 | 0.6678 / 0.6933 / 0.7464 | 0.3307 / 0.2464 / 0.2185 |
| torch.float16/uniform | C | 0.5866 / 0.6128 / 0.6246 | 0.6098 / 0.6466 / 0.6504 | 0.4079 / 0.2018 / 0.1649 |
| torch.float16/uniform | per_expert | 8.9900 / 8.8340 / 7.5279 | 9.0166 / 8.8612 / 7.5523 | — |
| torch.float16/zipf | A | 1.5627 / 0.8408 / 0.7980 | 1.6042 / 0.8844 / 0.8410 | 0.4110 / 0.7153 / 0.3971 |
| torch.float16/zipf | B | 0.9015 / 0.6952 / 0.6899 | 0.9835 / 0.7207 / 0.7209 | 0.2793 / 0.2970 / 0.3291 |
| torch.float16/zipf | C | 1.0941 / 0.5855 / 0.8065 | 1.1337 / 0.6129 / 0.8845 | 0.2239 / 0.2263 / 0.2148 |
| torch.float16/zipf | per_expert | 10.0595 / 10.5539 / 9.7708 | 10.0871 / 10.5870 / 9.8049 | — |
| torch.bfloat16/uniform | A | 1.5682 / 0.7887 / 0.8054 | 1.6088 / 0.8229 / 0.8317 | 0.3657 / 0.3596 / 0.3941 |
| torch.bfloat16/uniform | B | 0.7296 / 0.6986 / 0.9881 | 0.8634 / 0.7384 / 1.0251 | 0.2668 / 0.5035 / 0.2665 |
| torch.bfloat16/uniform | C | 1.0656 / 0.6760 / 0.6232 | 1.1069 / 0.7114 / 0.6550 | 0.2160 / 0.2049 / 0.2121 |
| torch.bfloat16/uniform | per_expert | 9.4764 / 8.9599 / 10.4177 | 9.6850 / 8.9876 / 10.4541 | — |
| torch.bfloat16/zipf | A | 1.6003 / 0.8101 / 0.7730 | 1.6833 / 0.8661 / 0.8293 | 0.3783 / 0.3753 / 0.5898 |
| torch.bfloat16/zipf | B | 1.4055 / 0.8516 / 0.7584 | 1.4764 / 1.0754 / 0.7847 | 0.2896 / 0.2957 / 0.2818 |
| torch.bfloat16/zipf | C | 0.6753 / 0.6304 / 0.6370 | 0.7212 / 0.6727 / 0.6644 | 0.2379 / 0.2232 / 0.2197 |
| torch.bfloat16/zipf | per_expert | 9.9075 / 9.7140 / 9.6983 | 10.0412 / 9.7412 / 9.7362 | — |

## 三轮样本汇总与波动

按120个原始样本汇总；p10–p90是分位区间，不是置信区间。

| 配置 | 变体 | events median [p10,p90] | wall median [p10,p90] |
|---|---|---:|---:|
| torch.float16/uniform | A | 0.7045 [0.6320, 0.9144] | 0.7369 [0.6606, 1.0292] |
| torch.float16/uniform | B | 0.6558 [0.5681, 0.9950] | 0.6878 [0.6064, 1.0417] |
| torch.float16/uniform | C | 0.6054 [0.5304, 0.9585] | 0.6301 [0.5560, 0.9968] |
| torch.float16/uniform | per_expert | 8.3155 [6.9509, 10.5430] | 8.3426 [6.9749, 10.5682] |
| torch.float16/zipf | A | 0.9329 [0.7443, 1.8477] | 1.0089 [0.7737, 1.9333] |
| torch.float16/zipf | B | 0.7700 [0.6541, 1.3641] | 0.8082 [0.6796, 1.4022] |
| torch.float16/zipf | C | 0.7621 [0.5724, 1.5541] | 0.8026 [0.6044, 1.5961] |
| torch.float16/zipf | per_expert | 10.1494 [8.4502, 14.3792] | 10.1827 [8.5730, 14.5016] |
| torch.bfloat16/uniform | A | 0.8875 [0.7669, 1.8895] | 0.9198 [0.7969, 1.9446] |
| torch.bfloat16/uniform | B | 0.7535 [0.6636, 2.3433] | 0.8181 [0.6941, 2.3958] |
| torch.bfloat16/uniform | C | 0.7076 [0.5833, 1.1625] | 0.7991 [0.6173, 1.2666] |
| torch.bfloat16/uniform | per_expert | 9.3556 [7.9560, 15.0924] | 9.3844 [7.9843, 15.1212] |
| torch.bfloat16/zipf | A | 1.0694 [0.7460, 1.8041] | 1.1487 [0.7754, 1.9251] |
| torch.bfloat16/zipf | B | 1.1836 [0.6617, 1.8829] | 1.2830 [0.6959, 1.9675] |
| torch.bfloat16/zipf | C | 0.6419 [0.5749, 1.2754] | 0.6871 [0.6211, 1.4271] |
| torch.bfloat16/zipf | per_expert | 9.8080 [8.2106, 13.8840] | 9.8457 [8.2426, 14.0413] |

## 实际 expert counts

- torch.float16/uniform: [54, 69, 74, 70, 46, 64, 75, 66, 60, 66, 74, 66, 81, 63, 63, 59, 57, 64, 65, 69, 70, 76, 60, 68, 50, 64, 61, 54, 58, 51, 64, 67]
- torch.float16/zipf: [903, 464, 201, 106, 75, 53, 47, 36, 19, 14, 13, 13, 20, 13, 4, 10, 4, 10, 8, 6, 4, 4, 2, 4, 2, 3, 2, 1, 1, 3, 2, 1]
- torch.bfloat16/uniform: [54, 69, 74, 71, 46, 64, 75, 66, 60, 66, 74, 66, 81, 63, 63, 59, 57, 65, 65, 69, 70, 76, 60, 68, 49, 64, 60, 54, 58, 51, 64, 67]
- torch.bfloat16/zipf: [903, 465, 201, 105, 75, 53, 47, 36, 19, 14, 13, 13, 20, 13, 4, 10, 4, 10, 8, 6, 4, 4, 2, 4, 2, 3, 2, 1, 1, 3, 2, 1]
# Routing/layout 去同步受控消融

本轮完成 A/B/C 实现、回归、三轮计时与 trace 核验，没有融合改动，也没有替换默认生产入口。结论：B 移除两次范围检查标量读取；C 再移除 bincount 的动态输出同步。整层性能受桌面 WDDM 波动影响，不能据本次结果宣称四种配置都有稳定收益。建议保留 C 为后续候选，暂不据此进入融合。

## 变体及可回退性

- A：原 `_finalize_routing` 路径和既有 Triton FFN。`moe/triton_grouped.py` 与 `profile_round2.py` 未改动，SHA256 见原始结果；审计脚本复核一致。
- B：仅对内部 `topk` 直接产生的 IDs 调用私有可信 counts；仍使用原 bincount、原 offsets、原稳定排序及逆置换、原 permute、原 FFN 与 weighted merge。
- C：在 B 上，仅把 counts 替换为固定 E 长度的 int64 zeros + ones + scatter_add_；offsets 仍用原 cumsum/cat，天然固定 E+1 输出。不引入新 Triton kernel。

实验实现集中于 `moe/layout_ablation.py`，用 variant='A'/'B'/'C' 选择。原入口与 CPU 参考文件不变；A 的实验包装多一个 Python routing 函数调用，实际算子和输入已与原入口核对一致。没有把外部任意 IDs 传入可信接口的公共开关。外部 `compute_expert_counts` 仍严格检查负值/越界并抛 IndexError；注入 logits 的 (T,E) 形状仍严格检查。私有可信函数不是外部数据验证接口。

## 正确性

完整回归：**179 passed、1 failed，4.23 秒**。唯一失败仍是已知 CPU FP32 独立参考；原 22 项 GPU 回归保持通过，新增 18 项测试通过。

A/B/C 对所有 RoutingResult 字段（包括 counts、offsets、sort_idx、inverse、IDs、权重）逐项精确比较。新增空输入、单热、空专家、真实 router，覆盖 FP16/BF16/FP32 与非整除维度；各变体分别与独立 FP64 专家参考对拍。另测外部负 ID、ID=E、更大越界 ID 与各变体非法 logits 形状。

首次新增测试误用逐位相同检查 K=3 scatter 输出，发现 CUDA index_add_ 原子加法顺序差异；最终使用既有 TOLERANCES（FP32 2e-5/2e-4、FP16 .004/.015、BF16 .03/.06），未放宽。整数布局字段仍严格相等。大形状 K=2 的四组基准也实际通过了 A/B/C 输出逐位一致检查与公平逐专家对拍。

## 范围与测量

RTX 4060 8GB，PyTorch 2.11.0+cu130，Triton 3.6.0；seed=2028。T=1024/E=32/H=256/I=512/K=2，FP16/BF16，uniform 与 Zipf α=2.0。输入 logits，排除 router matmul 与 logits 生成；FFN 精度、权重与输入分布延续上一轮。FP32 IEEE 未改动，仅保留正确性回归，不参与本轮低精度性能选型。

每函数每轮预热10次、40次样本、三轮轮换顺序，保存实际测量顺序。每个样本同时记录 CUDA events 与同步墙钟：起点前 device synchronize 不计入墙钟，墙钟包含 event record、函数调用、末尾 event synchronize；events 包含主机导致的 GPU 空闲。每个函数单独测量，未计入编译和 profiler。layout 单独从预先生成的 flat IDs/tokens 起步，包含 counts/offsets/sort/inverse/permute；整层包含 softmax/topk、展平、layout、FFN 与 merge。独立测量的 layout 与整层不能机械相减来计算收益来源。

公平逐专家整层只执行实际使用的路由、mask/nonzero/gather、FFN、加权 index_add，不含未使用的排序、counts 或 offsets，其动态 nonzero 同步保留。原始 JSON 记录每组实际 counts、offsets、sort_idx，所有 A/B/C 共用相同路由。

## 同步证据

每配置每变体捕获3次生产整层和3次独立 layout，保存12份完整 CPU/CUDA trace。审计只计 CPU user_annotation 区间，剔除同名 GPU annotation，分别核对生产区间与 layout 区间：

| 每3次调用 | aten::item | cudaStreamSynchronize |
|---|---:|---:|
| A | 9 | 12 |
| B | 3 | 6 |
| C | 0 | 0 |

四配置结果一致。B 对 A 的差异来自 min/max Python 条件检查；C 对 B 的差异来自固定形状 scatter_add 替代 bincount。aten::_local_scalar_dense 与 item 嵌套，不能相加；测量/profiler 自带的 cudaDeviceSynchronize 不计入生产同步消除结论。layout 中排序、搬运、分配及算子执行仍有成本，未把全部 layout 耗时称作可消除同步成本。

## 收益判断及下一步边界

B 并未在所有配置三轮都获益；C 相对 A 在 FP16 uniform、BF16 uniform、BF16 Zipf 的三轮 event 与墙钟中位数均下降，但 FP16 Zipf 第三轮反而略慢。C 相对 B 在两种 uniform 的第三/第一轮、FP16 Zipf 第一/第三轮也有回退。单次采集中的三轮仍不是跨会话重复性证明，不能把中位数总体改善解读为对全部负载稳定加速。

因此验收结论是：正确性与同步消除证据通过，性能得到可解释但未全面可重复的结果。B/C 都能单独保留回退；默认 A 不变。后续先在更稳定的测量条件下复核 C 的 FP16 Zipf 回退，再用 C 重做剩余排序/搬运阶段归因。没有证据支持直接实施 FFN 或搬运融合；FP32 dot 精度选型继续单列。

## 复跑

```powershell
$env:TRITON_CACHE_DIR='D:/Agentswork/Codex/AI_infra_MOE/.triton-cache'
E:/Anaconda/envs/pytorch/python.exe moe_stage1/run_tests.py moe_stage1 -q --tb=short
E:/Anaconda/envs/pytorch/python.exe moe_stage1/ablate_layout.py
E:/Anaconda/envs/pytorch/python.exe moe_stage1/audit_round3.py
```

完整回归因已知 CPU 失败返回1；消融与审计均返回0。审计检查冻结源文件哈希、3360对 event/wall 样本的数量与正值、counts/offsets/permutation、24个配置/变体/范围组合的 trace 同步计数。输出在 `round3_results/results.json`、`audit.json` 和12份 `*_trace.json`；未覆盖上一轮数据。

## 实测逐轮中位数（ms）

每个单元格依次为第1/2/3轮；波动原始样本完整保留。

| 配置 | 变体 | 整层 events | 整层同步墙钟 | layout events |
|---|---|---:|---:|---:|
| torch.float16/uniform | A | 0.7179 / 0.7224 / 0.6609 | 0.7352 / 0.7701 / 0.6899 | 0.3516 / 0.3595 / 0.2989 |
| torch.float16/uniform | B | 0.6476 / 0.6683 / 0.6684 | 0.6678 / 0.6933 / 0.7464 | 0.3307 / 0.2464 / 0.2185 |
| torch.float16/uniform | C | 0.5866 / 0.6128 / 0.6246 | 0.6098 / 0.6466 / 0.6504 | 0.4079 / 0.2018 / 0.1649 |
| torch.float16/uniform | per_expert | 8.9900 / 8.8340 / 7.5279 | 9.0166 / 8.8612 / 7.5523 | — |
| torch.float16/zipf | A | 1.5627 / 0.8408 / 0.7980 | 1.6042 / 0.8844 / 0.8410 | 0.4110 / 0.7153 / 0.3971 |
| torch.float16/zipf | B | 0.9015 / 0.6952 / 0.6899 | 0.9835 / 0.7207 / 0.7209 | 0.2793 / 0.2970 / 0.3291 |
| torch.float16/zipf | C | 1.0941 / 0.5855 / 0.8065 | 1.1337 / 0.6129 / 0.8845 | 0.2239 / 0.2263 / 0.2148 |
| torch.float16/zipf | per_expert | 10.0595 / 10.5539 / 9.7708 | 10.0871 / 10.5870 / 9.8049 | — |
| torch.bfloat16/uniform | A | 1.5682 / 0.7887 / 0.8054 | 1.6088 / 0.8229 / 0.8317 | 0.3657 / 0.3596 / 0.3941 |
| torch.bfloat16/uniform | B | 0.7296 / 0.6986 / 0.9881 | 0.8634 / 0.7384 / 1.0251 | 0.2668 / 0.5035 / 0.2665 |
| torch.bfloat16/uniform | C | 1.0656 / 0.6760 / 0.6232 | 1.1069 / 0.7114 / 0.6550 | 0.2160 / 0.2049 / 0.2121 |
| torch.bfloat16/uniform | per_expert | 9.4764 / 8.9599 / 10.4177 | 9.6850 / 8.9876 / 10.4541 | — |
| torch.bfloat16/zipf | A | 1.6003 / 0.8101 / 0.7730 | 1.6833 / 0.8661 / 0.8293 | 0.3783 / 0.3753 / 0.5898 |
| torch.bfloat16/zipf | B | 1.4055 / 0.8516 / 0.7584 | 1.4764 / 1.0754 / 0.7847 | 0.2896 / 0.2957 / 0.2818 |
| torch.bfloat16/zipf | C | 0.6753 / 0.6304 / 0.6370 | 0.7212 / 0.6727 / 0.6644 | 0.2379 / 0.2232 / 0.2197 |
| torch.bfloat16/zipf | per_expert | 9.9075 / 9.7140 / 9.6983 | 10.0412 / 9.7412 / 9.7362 | — |

## 三轮样本汇总与波动

按120个原始样本汇总；p10–p90是分位区间，不是置信区间。

| 配置 | 变体 | events median [p10,p90] | wall median [p10,p90] |
|---|---|---:|---:|
| torch.float16/uniform | A | 0.7045 [0.6320, 0.9144] | 0.7369 [0.6606, 1.0292] |
| torch.float16/uniform | B | 0.6558 [0.5681, 0.9950] | 0.6878 [0.6064, 1.0417] |
| torch.float16/uniform | C | 0.6054 [0.5304, 0.9585] | 0.6301 [0.5560, 0.9968] |
| torch.float16/uniform | per_expert | 8.3155 [6.9509, 10.5430] | 8.3426 [6.9749, 10.5682] |
| torch.float16/zipf | A | 0.9329 [0.7443, 1.8477] | 1.0089 [0.7737, 1.9333] |
| torch.float16/zipf | B | 0.7700 [0.6541, 1.3641] | 0.8082 [0.6796, 1.4022] |
| torch.float16/zipf | C | 0.7621 [0.5724, 1.5541] | 0.8026 [0.6044, 1.5961] |
| torch.float16/zipf | per_expert | 10.1494 [8.4502, 14.3792] | 10.1827 [8.5730, 14.5016] |
| torch.bfloat16/uniform | A | 0.8875 [0.7669, 1.8895] | 0.9198 [0.7969, 1.9446] |
| torch.bfloat16/uniform | B | 0.7535 [0.6636, 2.3433] | 0.8181 [0.6941, 2.3958] |
| torch.bfloat16/uniform | C | 0.7076 [0.5833, 1.1625] | 0.7991 [0.6173, 1.2666] |
| torch.bfloat16/uniform | per_expert | 9.3556 [7.9560, 15.0924] | 9.3844 [7.9843, 15.1212] |
| torch.bfloat16/zipf | A | 1.0694 [0.7460, 1.8041] | 1.1487 [0.7754, 1.9251] |
| torch.bfloat16/zipf | B | 1.1836 [0.6617, 1.8829] | 1.2830 [0.6959, 1.9675] |
| torch.bfloat16/zipf | C | 0.6419 [0.5749, 1.2754] | 0.6871 [0.6211, 1.4271] |
| torch.bfloat16/zipf | per_expert | 9.8080 [8.2106, 13.8840] | 9.8457 [8.2426, 14.0413] |

## 实际 expert counts

- torch.float16/uniform: [54, 69, 74, 70, 46, 64, 75, 66, 60, 66, 74, 66, 81, 63, 63, 59, 57, 64, 65, 69, 70, 76, 60, 68, 50, 64, 61, 54, 58, 51, 64, 67]
- torch.float16/zipf: [903, 464, 201, 106, 75, 53, 47, 36, 19, 14, 13, 13, 20, 13, 4, 10, 4, 10, 8, 6, 4, 4, 2, 4, 2, 3, 2, 1, 1, 3, 2, 1]
- torch.bfloat16/uniform: [54, 69, 74, 71, 46, 64, 75, 66, 60, 66, 74, 66, 81, 63, 63, 59, 57, 65, 65, 69, 70, 76, 60, 68, 49, 64, 60, 54, 58, 51, 64, 67]
- torch.bfloat16/zipf: [903, 465, 201, 105, 75, 53, 47, 36, 19, 14, 13, 13, 20, 13, 4, 10, 4, 10, 8, 6, 4, 4, 2, 4, 2, 3, 2, 1, 1, 3, 2, 1]

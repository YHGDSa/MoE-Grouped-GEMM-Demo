# 第四轮 Supervisor 核验与下一阶段指示

日期：2026-11-29，Asia/Hong_Kong。

## 阶段判断

本轮通过。CPU已知失败关闭；D作为显式、可回退的实验候选保留，默认A继续保留。

可以进入下一阶段：一个最小token permute融合原型的设计与实验验证。允许实验实现，不升级默认、不扩大为整条路由融合，不改FP32 IEEE、FFN、排序或weighted merge。

理由：前期主机同步与不必要inverse工作已做隔离消融，现有阶段数据及源码表明token_positions和hidden_gather是相邻的两次索引操作，合并它们可以直接检验减少一次launch及一个中间索引张量的效果。该实验无需重写路由或排序，也不涉及浮点归约。它不是最大的单阶段热点，亦不预设有整层收益，但具有小改动、可独立验证与可回退的实验边界。counts/offsets更大的潜在成本保留为后续选项，不在本轮同时改动。

## 实际复核

- <BASE_PYTHON_ENV> 完整pytest复跑：193 passed in 4.51s，0失败。
- CPU修改仅位于多配置独立前向对拍：device=cpu且dtype=float32时使用2e-5/2e-4；其他情况仍取原ATOL/RTOL。其他前向契约、_grad_close、独立参考和GPU容差保留，历史诊断未覆盖。
- D的RoutingView明确没有inverse_perm，materialize_inverse()返回由sort_idx构造的有效张量，无隐式缓存/占位。旧A/C的RoutingResult保持原契约。
- 与前轮Supervisor保存的SHA256对比，moe/triton_grouped.py、reference.py、routing.py、permute.py、grouped.py一致。
- 独立检查八组原始数据：7680对有效event/wall样本，320组十阶段向量；四实现四轮位置与有向相邻对完全平衡；counts和输入规模吻合。
- 重算D相对C整层中位数改善4.56%–11.03%，局部节省与报告一致。恰好3/8配置同时满足event与wall四轮中位数范围分离，原报告没有把它描述成显著性检验。
- 独立解析八份trace，按CPU user_annotation、同pid/tid和完整时间包含关系筛选：每三次整层index_put_为A/C/D=3/3/0；item为9/0/0；cudaStreamSynchronize为12/0/0。D省略inverse的操作证据成立。
- 本轮没有重新采集全部性能数据；实际执行的是全套回归和原始数据/trace审计。审计脚本及汇总为audit_round4_artifacts.py、round4-artifact-audit.json，未覆盖用户数据。

## 需补改项

没有阻塞性修改。保留“D具有不同诊断接口”“按需inverse不计入无诊断前向计时”“部分负载仍不能排除波动”等说明。无需为了让8/8描述性范围规则通过而重复采集相同矩阵；该规则不是继续实验的必要条件。

## 下一轮唯一实现：E = D + fused permute

### 实现边界

- 在独立实验入口E中，仅把 `flat_token.index_select(0, sort_idx)` 和后续 `hidden.index_select(0, token_positions)` 合为一个Triton gather kernel。
- 精确语义：`x_perm[p,h] = hidden[flat_token[sort_idx[p]], h]`。保持sort_idx及expert内顺序；本轮不利用隐含的 `slot // K` 替代flat_token，以免改变输入契约。
- 不生成中间token_positions张量；继续输出原形状和dtype的x_perm。
- 保留D的全部共同路由字段及按需inverse诊断契约；counts/offsets、stable argsort、FFN、权重对齐、merge全部保持。
- A/C/D与CPU参考保留。空输入不launch；非tile整除维度必须mask。支持范围及inference-only限制明确写出。

### 正确性与计时

1. 单独对拍permute输出，要求与现有PyTorch结果逐位一致，包括T=0/1、K=1/K>1、重复token行、空专家、非整除H，及既有支持dtype。
2. 整层E与D用相同输入/权重对拍；保留独立参考、真实router/注入logits、norm开关和既有误差标准。全部回归无新增失败。
3. 沿用本轮八配置，主要报告D→E增量，不把A→E累计收益当作本轮融合收益。公平逐专家与原始A作为参考保留。
4. 单独测PyTorch两次gather对比fused permute，再测未插桩整层。完整平衡执行顺序，保存event/同步墙钟原始样本与波动；编译及profiler排除于普通计时。
5. 用trace确认permute阶段实际launch及临时索引分配减少；不能仅用源码推断性能提升。

### 下一轮出口

- 正确且整层收益可重复：E可作为后续实验基线候选，仍不自动替换默认A。
- 局部更快但整层收益处于噪声内：如实结案为局部优化，保留或放弃E均需说明依据。
- 回退或没有局部收益：回到D，下一方向评估counts/offsets，而不是在同一轮叠加其他改动。

交付代码、诊断契约说明、复跑命令、独立误差、局部/整层原始计时和trace证据；最后明确建议保留或放弃E。
# 第四轮 Supervisor 核验与下一阶段指示

日期：2026-11-29，Asia/Hong_Kong。

## 阶段判断

本轮通过。CPU已知失败关闭；D作为显式、可回退的实验候选保留，默认A继续保留。

可以进入下一阶段：一个最小token permute融合原型的设计与实验验证。允许实验实现，不升级默认、不扩大为整条路由融合，不改FP32 IEEE、FFN、排序或weighted merge。

理由：前期主机同步与不必要inverse工作已做隔离消融，现有阶段数据及源码表明token_positions和hidden_gather是相邻的两次索引操作，合并它们可以直接检验减少一次launch及一个中间索引张量的效果。该实验无需重写路由或排序，也不涉及浮点归约。它不是最大的单阶段热点，亦不预设有整层收益，但具有小改动、可独立验证与可回退的实验边界。counts/offsets更大的潜在成本保留为后续选项，不在本轮同时改动。

## 实际复核

- E:/Anaconda/envs/pytorch 完整pytest复跑：193 passed in 4.51s，0失败。
- CPU修改仅位于多配置独立前向对拍：device=cpu且dtype=float32时使用2e-5/2e-4；其他情况仍取原ATOL/RTOL。其他前向契约、_grad_close、独立参考和GPU容差保留，历史诊断未覆盖。
- D的RoutingView明确没有inverse_perm，materialize_inverse()返回由sort_idx构造的有效张量，无隐式缓存/占位。旧A/C的RoutingResult保持原契约。
- 与前轮Supervisor保存的SHA256对比，moe/triton_grouped.py、reference.py、routing.py、permute.py、grouped.py一致。
- 独立检查八组原始数据：7680对有效event/wall样本，320组十阶段向量；四实现四轮位置与有向相邻对完全平衡；counts和输入规模吻合。
- 重算D相对C整层中位数改善4.56%–11.03%，局部节省与报告一致。恰好3/8配置同时满足event与wall四轮中位数范围分离，原报告没有把它描述成显著性检验。
- 独立解析八份trace，按CPU user_annotation、同pid/tid和完整时间包含关系筛选：每三次整层index_put_为A/C/D=3/3/0；item为9/0/0；cudaStreamSynchronize为12/0/0。D省略inverse的操作证据成立。
- 本轮没有重新采集全部性能数据；实际执行的是全套回归和原始数据/trace审计。审计脚本及汇总为audit_round4_artifacts.py、round4-artifact-audit.json，未覆盖用户数据。

## 需补改项

没有阻塞性修改。保留“D具有不同诊断接口”“按需inverse不计入无诊断前向计时”“部分负载仍不能排除波动”等说明。无需为了让8/8描述性范围规则通过而重复采集相同矩阵；该规则不是继续实验的必要条件。

## 下一轮唯一实现：E = D + fused permute

### 实现边界

- 在独立实验入口E中，仅把 `flat_token.index_select(0, sort_idx)` 和后续 `hidden.index_select(0, token_positions)` 合为一个Triton gather kernel。
- 精确语义：`x_perm[p,h] = hidden[flat_token[sort_idx[p]], h]`。保持sort_idx及expert内顺序；本轮不利用隐含的 `slot // K` 替代flat_token，以免改变输入契约。
- 不生成中间token_positions张量；继续输出原形状和dtype的x_perm。
- 保留D的全部共同路由字段及按需inverse诊断契约；counts/offsets、stable argsort、FFN、权重对齐、merge全部保持。
- A/C/D与CPU参考保留。空输入不launch；非tile整除维度必须mask。支持范围及inference-only限制明确写出。

### 正确性与计时

1. 单独对拍permute输出，要求与现有PyTorch结果逐位一致，包括T=0/1、K=1/K>1、重复token行、空专家、非整除H，及既有支持dtype。
2. 整层E与D用相同输入/权重对拍；保留独立参考、真实router/注入logits、norm开关和既有误差标准。全部回归无新增失败。
3. 沿用本轮八配置，主要报告D→E增量，不把A→E累计收益当作本轮融合收益。公平逐专家与原始A作为参考保留。
4. 单独测PyTorch两次gather对比fused permute，再测未插桩整层。完整平衡执行顺序，保存event/同步墙钟原始样本与波动；编译及profiler排除于普通计时。
5. 用trace确认permute阶段实际launch及临时索引分配减少；不能仅用源码推断性能提升。

### 下一轮出口

- 正确且整层收益可重复：E可作为后续实验基线候选，仍不自动替换默认A。
- 局部更快但整层收益处于噪声内：如实结案为局部优化，保留或放弃E均需说明依据。
- 回退或没有局部收益：回到D，下一方向评估counts/offsets，而不是在同一轮叠加其他改动。

交付代码、诊断契约说明、复跑命令、独立误差、局部/整层原始计时和trace证据；最后明确建议保留或放弃E。

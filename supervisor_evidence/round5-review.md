# E 原型复核、结案与下一阶段指示

日期：2026-11-29，Asia/Hong_Kong。

## 判断

本轮验收通过，E按“正确、操作确有减少、未证明可靠整层收益”结案。不采用E作为后续实验基线，不继续调参或叠加优化；保留原型、测试及全部数据。回到D候选，默认生产路径仍为A。

允许进入下一阶段：仅针对counts/offsets构建的F原型实验。F基于D，不包含E；FP32 IEEE、排序、permute、FFN、权重对齐、merge及按需inverse契约保持。

## 实际核验

- 在已安装的<BASE_PYTHON_ENV>环境复跑全部测试：253 passed in 4.96s，0失败。
- 检查fused_permute.py及整层接入：精确执行hidden[flat_token[sort_idx[p]],h]，没有slot//K捷径；按stride寻址、行列尾部mask、空输入不launch。E通过keyword-only的permute_impl调用点接回D，默认仍调用原PyTorch permute。额外参数检查及Python包装属于E真实成本，没有扣除。
- 24项permute逐位回归及扩展整层测试通过，涵盖三dtype、空/单token、K>1、非整除维度、strided输入；真实router、注入logits及norm开关通过整层独立参考。
- 与历史Supervisor保存SHA256相比，moe/triton_grouped.py、reference.py、routing.py、permute.py、grouped.py保持不变。
- 独立检查八配置7680对event/wall样本、有限正值、四轮位置与有向相邻实现对完全平衡；counts与输入规模吻合；保存的D/E及独立参考误差均无超差。
- 重算D→E整层event中位数改善区间为-2.283%至7.252%，四配置回退；八配置event和wall均未达到轮间中位数范围分离。该规则是描述性判据，不是显著性检验；结案依据同时包括收益小、方向混合与噪声重叠。
- 独立读取八份trace，限定CPU user_annotation、同pid/tid和完整包含关系，同时统计runtime/driver launch API。局部及整层每三次D→E均减少3次launch、3个正GPU allocator分配事件与3*(T*K)*8字节。局部D/E共6/3次launch。没有将allocator分配等同cudaMalloc，也没有由源码推定节省。
- 本轮实际执行全套回归及原始数据/trace审计，没有重新采集完整性能矩阵。原始results.json及audit.json保持不变；独立汇总为round5-artifact-audit.json。

## 需补改项与结论边界

无阻塞性修改。不要求重复采样直到某个统计门槛通过。保留E的可信合法索引输入、inference-only和诊断契约说明。

负结果只针对当前E实现、已测形状和WDDM测量条件。不能外推为所有permute融合都无价值，也不能把一次launch减少直接解释为整层必然更快。

## 下一阶段唯一实现：F = D + counts/offsets专用构建

1. 替换D当前固定长度zeros/ones/scatter_add计数及cumsum/cat输出的组合，实验性地生成同样的counts[E]和offsets[E+1]。目标是减少该组合的launch、临时张量及主机提交开销，不改变路由分布或专家排序。
2. 使用可信Top-K expert IDs；外部严格输入检查保持。counts与offsets保持int64、同设备、连续布局；offsets[0]=0、offsets[-1]=N，空专家与全空输入语义不变，无host标量读取。
3. 首版可以选择单kernel或必要的两阶段实现，但必须只改counts/offsets这一因素。支持范围明确；小规模专用实现遇到超范围输入时按张量形状元数据回退D或显式拒绝，不能静默产生错误结果。不要为追求一次launch引入错误的跨program同步。
4. 保留A/D/E全部入口；F与D共用相同InferenceOutput/RoutingView及materialize_inverse()契约。F不得调用fused_permute，不同时改flat_token、sort、FFN或merge。

## 验收与交付

- counts/offsets对独立CPU整数参考逐项精确相等，覆盖N=0/1、非块整除N、单热/全部指向同一专家、空专家、实际Top-K分布；支持范围内覆盖int32/int64 IDs与不同E。原外部非法ID检查保留。
- F/D路由共同字段精确一致，独立整层对拍及全套回归无新增失败，不放宽误差标准。
- 沿用FP16/BF16、T=128/1024、E=32、uniform/Zipf alpha=2.0八配置；主要报告D→F增量，不混入E收益。公平逐专家基线保留。
- 分别测counts+offsets局部与未插桩整层；完整平衡执行顺序，保存event/同步墙钟全部样本与计时范围。独立参考、编译及profiler不进入普通计时。
- trace核对实际launch与临时分配变化，以及是否新增同步。局部改善不能替代整层证据。
- 交付代码、支持范围/回退行为、复跑命令、原始误差/计时/trace，并明确建议保留或放弃F。若整层收益仍不明确，以负结果结案，不继续堆叠优化。

下一轮评审后再决定是否将F作为候选基线，或转向其他瓶颈；默认A不自动替换。
# E 原型复核、结案与下一阶段指示

日期：2026-11-29，Asia/Hong_Kong。

## 判断

本轮验收通过，E按“正确、操作确有减少、未证明可靠整层收益”结案。不采用E作为后续实验基线，不继续调参或叠加优化；保留原型、测试及全部数据。回到D候选，默认生产路径仍为A。

允许进入下一阶段：仅针对counts/offsets构建的F原型实验。F基于D，不包含E；FP32 IEEE、排序、permute、FFN、权重对齐、merge及按需inverse契约保持。

## 实际核验

- 在已安装的E:/Anaconda/envs/pytorch环境复跑全部测试：253 passed in 4.96s，0失败。
- 检查fused_permute.py及整层接入：精确执行hidden[flat_token[sort_idx[p]],h]，没有slot//K捷径；按stride寻址、行列尾部mask、空输入不launch。E通过keyword-only的permute_impl调用点接回D，默认仍调用原PyTorch permute。额外参数检查及Python包装属于E真实成本，没有扣除。
- 24项permute逐位回归及扩展整层测试通过，涵盖三dtype、空/单token、K>1、非整除维度、strided输入；真实router、注入logits及norm开关通过整层独立参考。
- 与历史Supervisor保存SHA256相比，moe/triton_grouped.py、reference.py、routing.py、permute.py、grouped.py保持不变。
- 独立检查八配置7680对event/wall样本、有限正值、四轮位置与有向相邻实现对完全平衡；counts与输入规模吻合；保存的D/E及独立参考误差均无超差。
- 重算D→E整层event中位数改善区间为-2.283%至7.252%，四配置回退；八配置event和wall均未达到轮间中位数范围分离。该规则是描述性判据，不是显著性检验；结案依据同时包括收益小、方向混合与噪声重叠。
- 独立读取八份trace，限定CPU user_annotation、同pid/tid和完整包含关系，同时统计runtime/driver launch API。局部及整层每三次D→E均减少3次launch、3个正GPU allocator分配事件与3*(T*K)*8字节。局部D/E共6/3次launch。没有将allocator分配等同cudaMalloc，也没有由源码推定节省。
- 本轮实际执行全套回归及原始数据/trace审计，没有重新采集完整性能矩阵。原始results.json及audit.json保持不变；独立汇总为round5-artifact-audit.json。

## 需补改项与结论边界

无阻塞性修改。不要求重复采样直到某个统计门槛通过。保留E的可信合法索引输入、inference-only和诊断契约说明。

负结果只针对当前E实现、已测形状和WDDM测量条件。不能外推为所有permute融合都无价值，也不能把一次launch减少直接解释为整层必然更快。

## 下一阶段唯一实现：F = D + counts/offsets专用构建

1. 替换D当前固定长度zeros/ones/scatter_add计数及cumsum/cat输出的组合，实验性地生成同样的counts[E]和offsets[E+1]。目标是减少该组合的launch、临时张量及主机提交开销，不改变路由分布或专家排序。
2. 使用可信Top-K expert IDs；外部严格输入检查保持。counts与offsets保持int64、同设备、连续布局；offsets[0]=0、offsets[-1]=N，空专家与全空输入语义不变，无host标量读取。
3. 首版可以选择单kernel或必要的两阶段实现，但必须只改counts/offsets这一因素。支持范围明确；小规模专用实现遇到超范围输入时按张量形状元数据回退D或显式拒绝，不能静默产生错误结果。不要为追求一次launch引入错误的跨program同步。
4. 保留A/D/E全部入口；F与D共用相同InferenceOutput/RoutingView及materialize_inverse()契约。F不得调用fused_permute，不同时改flat_token、sort、FFN或merge。

## 验收与交付

- counts/offsets对独立CPU整数参考逐项精确相等，覆盖N=0/1、非块整除N、单热/全部指向同一专家、空专家、实际Top-K分布；支持范围内覆盖int32/int64 IDs与不同E。原外部非法ID检查保留。
- F/D路由共同字段精确一致，独立整层对拍及全套回归无新增失败，不放宽误差标准。
- 沿用FP16/BF16、T=128/1024、E=32、uniform/Zipf alpha=2.0八配置；主要报告D→F增量，不混入E收益。公平逐专家基线保留。
- 分别测counts+offsets局部与未插桩整层；完整平衡执行顺序，保存event/同步墙钟全部样本与计时范围。独立参考、编译及profiler不进入普通计时。
- trace核对实际launch与临时分配变化，以及是否新增同步。局部改善不能替代整层证据。
- 交付代码、支持范围/回退行为、复跑命令、原始误差/计时/trace，并明确建议保留或放弃F。若整层收益仍不明确，以负结果结案，不继续堆叠优化。

下一轮评审后再决定是否将F作为候选基线，或转向其他瓶颈；默认A不自动替换。

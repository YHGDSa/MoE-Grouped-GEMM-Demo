# 第二轮 Supervisor 核验与阶段决策

日期：2026-11-29（Asia/Hong_Kong）。

## 判断

瓶颈定位阶段通过。允许进入下一阶段：routing/layout 去主机同步的受控实现与消融。当前不批准把 FFN 融合或 token 搬运融合确定为实施方案。

## 本轮实际核验

- 在 <BASE_PYTHON_ENV> 中复跑完整 pytest：161 passed / 1 failed，4.40 秒。唯一失败仍为已知 CPU FP32 独立参考用例。22 个 GPU 测试通过，其中18个为新增独立整层对拍。
- 检查 independent_gpu.py：未引用项目 routing/permute/grouped/reference；按输入 dtype 独立计算路由与权重，然后使用 CPU FP64 逐 token/slot 专家计算和合并。实际 Top-K IDs 单独精确比较。FP16/BF16 容差已分开说明，原 CPU 容差未改。
- 检查公平逐专家基线：不执行不使用的 counts/offsets/argsort/inverse；其 nonzero 动态形状同步属于实际执行成本。
- 从原始 results.json 重算六组配置的阶段中位数和三轮实现中位数，与报告表一致；每配置 counts 长度32、和2048；每实现三轮、每轮40个有效正值样本。共2160个未插桩整层 event 样本，另有每配置40组阶段 event 与 host submission 样本。
- 解析六份 Chrome trace：每组的9次 aten::item、9次 aten::_local_scalar_dense、12次 cudaStreamSynchronize 全部落在 layout_counts_sort_permute 区间。嵌套事件不能重复相加；没有将测量末尾/profiler 的 cudaDeviceSynchronize 归因给生产路径。
- 检查 profile_round2.py：性能计时在独立参考以外进行，先验证分阶段重构输出，再预热测量。计时注入 logits，排除 router matmul；大形状与项目原路径及公平逐专家基线对拍，独立FP64专家参考只覆盖其前19个token，报告对此有披露。
- 本轮未重新采集全部性能/trace，核验的是已提交的原始数据与源程序，并实际重跑完整回归。审计汇总另存 round2-artifact-audit.json；未覆盖原始结果。

## 需补改项

没有阻塞阶段推进的修改。继续保留已知 CPU 失败与测量范围说明。无需为本轮重复增加相同测量。

注意结论边界：低精度应优先研究 layout，同步是已定位的可干预来源，但尚不能把 layout 全部耗时归因于同步，也不能把任何一个统计阶段的全部耗时当成可消除收益。独立参考的路由仍使用GPU输入精度基础算子，不是理想实数路由证明；BF16能力和误差保证只覆盖已声明分布。

## 下一阶段任务

主线：低精度 routing/layout 去同步消融，FP32 继续作为IEEE正确性和性能对照，暂不改变 dot 精度。

按顺序交付最小变体，每步可单独回退：

1. A：冻结当前 Triton 实现与测量脚本，作为对照。
2. B：仅对内部 Top-K 生成且保证合法的 expert IDs 使用可信路径，避免 min/max 的 Python 标量判断；保留外部输入的严格校验路径和错误语义。排序、搬运、FFN、merge 均保留，以隔离检查同步的影响。
3. C：在 B 上单独评估固定 E 大小的 counts/offsets 构建，例如固定输出 histogram/scatter-add 加前缀和，消除动态输出相关同步。先验证 PyTorch 原语方案是否足够；本轮无需引入融合kernel。保持专家内排序与权重合并契约。

验收：

- 22项GPU回归及全套回归无新增失败；保持独立参考、每dtype容差与Top-K一致性检查。
- 补A/B/C的counts、offsets、sort_idx与输出一致性；覆盖空输入、空专家、单热专家和外部非法ID校验行为。
- 同一FP16/BF16的E=32、uniform/Zipf alpha=2.0输入，保留公平逐专家基线；三轮轮换计时和完整原始样本，同时记录CUDA events与同步墙钟。
- 对比layout及整层延迟，并用trace核对生产路径标量读取/同步是否实际减少。编译和profiler开销排除于未插桩计时。
- 精确说明收益来自B还是C。若只减少同步但整层收益未超过测量波动，如实记录；不据此宣称加速。

进入再下一阶段的条件：至少完成上述隔离消融，获得可重复的整层收益或可解释的无收益结论，再根据剩余瓶颈决定排序/搬运优化、融合方案或FP32计算选型。不把当前定位证据直接当作融合收益证据。
# 第二轮 Supervisor 核验与阶段决策

日期：2026-11-29（Asia/Hong_Kong）。

## 判断

瓶颈定位阶段通过。允许进入下一阶段：routing/layout 去主机同步的受控实现与消融。当前不批准把 FFN 融合或 token 搬运融合确定为实施方案。

## 本轮实际核验

- 在 E:/Anaconda/envs/pytorch 中复跑完整 pytest：161 passed / 1 failed，4.40 秒。唯一失败仍为已知 CPU FP32 独立参考用例。22 个 GPU 测试通过，其中18个为新增独立整层对拍。
- 检查 independent_gpu.py：未引用项目 routing/permute/grouped/reference；按输入 dtype 独立计算路由与权重，然后使用 CPU FP64 逐 token/slot 专家计算和合并。实际 Top-K IDs 单独精确比较。FP16/BF16 容差已分开说明，原 CPU 容差未改。
- 检查公平逐专家基线：不执行不使用的 counts/offsets/argsort/inverse；其 nonzero 动态形状同步属于实际执行成本。
- 从原始 results.json 重算六组配置的阶段中位数和三轮实现中位数，与报告表一致；每配置 counts 长度32、和2048；每实现三轮、每轮40个有效正值样本。共2160个未插桩整层 event 样本，另有每配置40组阶段 event 与 host submission 样本。
- 解析六份 Chrome trace：每组的9次 aten::item、9次 aten::_local_scalar_dense、12次 cudaStreamSynchronize 全部落在 layout_counts_sort_permute 区间。嵌套事件不能重复相加；没有将测量末尾/profiler 的 cudaDeviceSynchronize 归因给生产路径。
- 检查 profile_round2.py：性能计时在独立参考以外进行，先验证分阶段重构输出，再预热测量。计时注入 logits，排除 router matmul；大形状与项目原路径及公平逐专家基线对拍，独立FP64专家参考只覆盖其前19个token，报告对此有披露。
- 本轮未重新采集全部性能/trace，核验的是已提交的原始数据与源程序，并实际重跑完整回归。审计汇总另存 round2-artifact-audit.json；未覆盖原始结果。

## 需补改项

没有阻塞阶段推进的修改。继续保留已知 CPU 失败与测量范围说明。无需为本轮重复增加相同测量。

注意结论边界：低精度应优先研究 layout，同步是已定位的可干预来源，但尚不能把 layout 全部耗时归因于同步，也不能把任何一个统计阶段的全部耗时当成可消除收益。独立参考的路由仍使用GPU输入精度基础算子，不是理想实数路由证明；BF16能力和误差保证只覆盖已声明分布。

## 下一阶段任务

主线：低精度 routing/layout 去同步消融，FP32 继续作为IEEE正确性和性能对照，暂不改变 dot 精度。

按顺序交付最小变体，每步可单独回退：

1. A：冻结当前 Triton 实现与测量脚本，作为对照。
2. B：仅对内部 Top-K 生成且保证合法的 expert IDs 使用可信路径，避免 min/max 的 Python 标量判断；保留外部输入的严格校验路径和错误语义。排序、搬运、FFN、merge 均保留，以隔离检查同步的影响。
3. C：在 B 上单独评估固定 E 大小的 counts/offsets 构建，例如固定输出 histogram/scatter-add 加前缀和，消除动态输出相关同步。先验证 PyTorch 原语方案是否足够；本轮无需引入融合kernel。保持专家内排序与权重合并契约。

验收：

- 22项GPU回归及全套回归无新增失败；保持独立参考、每dtype容差与Top-K一致性检查。
- 补A/B/C的counts、offsets、sort_idx与输出一致性；覆盖空输入、空专家、单热专家和外部非法ID校验行为。
- 同一FP16/BF16的E=32、uniform/Zipf alpha=2.0输入，保留公平逐专家基线；三轮轮换计时和完整原始样本，同时记录CUDA events与同步墙钟。
- 对比layout及整层延迟，并用trace核对生产路径标量读取/同步是否实际减少。编译和profiler开销排除于未插桩计时。
- 精确说明收益来自B还是C。若只减少同步但整层收益未超过测量波动，如实记录；不据此宣称加速。

进入再下一阶段的条件：至少完成上述隔离消融，获得可重复的整层收益或可解释的无收益结论，再根据剩余瓶颈决定排序/搬运优化、融合方案或FP32计算选型。不把当前定位证据直接当作融合收益证据。

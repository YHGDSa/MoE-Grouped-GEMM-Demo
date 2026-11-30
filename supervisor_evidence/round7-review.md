# 显式候选入口：Supervisor 阶段验收

日期：2026-11-29，Asia/Hong_Kong。

## 正式判断

接受moe.candidate.moe_candidate作为显式opt-in阶段交付。第二阶段首个可运行、可验证、可测量GPU组件的交付闭环完成；不再为这次交付追加相同矩阵的微基准门槛。

既有默认入口不变。F为支持范围内的候选后端，D用于FP32及超范围回退，E负结果保留且不叠加。不承诺固定加速比或支持范围内每个形状都更快。

可以进入下一阶段：版本整理与真实模型单层接入设计。下一阶段不自动批准新kernel或默认路径替换。

## 实际核验

- <BASE_PYTHON_ENV>复跑完整回归：353 passed in 6.05s，0失败。
- candidate_backend仅读取ndim/device/dtype/shape与config元数据，N=T*K；CUDA FP16/BF16、N<=4096、E=1..128选择F，其他输入选择D并保留其校验。没有GPU标量读取或捕获CUDA异常的隐式回退。
- 检查边界与回归测试：支持内外、FP32策略、K倍增边界、非法logits、显式inverse、独立参考及inference-only错误测试通过。原始F拒绝行为仍在。
- D/F/candidate返回相同InferenceOutput/RoutingView，inverse仅显式materialize，无无效占位或热路径eager生成。旧入口的RoutingResult契约保持。
- run_round7使用三个顺序执行的独立子进程，worker记录真实PID并使用同seed，避免它们彼此争用GPU；全部真实router计时logits=None，包含router matmul。附加Zipf行注入logits并正确排除router matmul。
- 独立解析三个process JSON，PID不同、seed一致、每进程5配置，counts精确一致；9600对event/墙钟样本数量及有限正值、四轮位置及有向相邻对平衡均通过，全部保存误差无超限。
- 重算四个真实router配置在三个进程的候选/D中位数：event、墙钟均改善；附加Zipf行同样通过。1024/BF16的一个进程D显著变慢，造成约36%event改善；保留该原始样本，但不将其当作固定收益宣传。最低真实router进程级event改善约3.62%，最低wall约2.08%，不等同逐轮或逐样本都更快。
- 与历史Supervisor源哈希比较，moe/triton_grouped.py、reference.py、routing.py、permute.py、grouped.py保持不变。候选只分发已有实现，没有新增kernel。
- 本轮实际执行全套回归和既有三进程数据审计，未重复采集完整性能矩阵。原始audit/results未覆盖。

## 接受的边界

- 独立进程仍共享同一RTX4060和WDDM桌面会话，不是跨日期或跨设备复现。
- 正确性支持范围不等于性能保证范围；FP32和超范围回退D不承诺加速。
- 原始默认MoELayer的dispatch及显式候选接口不同，使用文档应直接写明入口和返回类型，不仅使用A/D/F缩写。
- CPU参考和训练保持原路径；候选是CUDA推理功能，不是完整训练或完整大模型引擎交付。

## 审计交付

- audit_round7_artifacts.py：独立只读审计工具。
- round7-artifact-audit.json：重算三进程中位数、收益及样本核对结果。
- round7-accepted-manifest.json：已审查的项目Python源码、ROUND7报告、三进程结果及审计文件的SHA256快照。后续修改不要覆盖这份历史验收快照。

## 需补改项

没有阻塞本阶段交付的问题。不要求为了追求更整齐的加速比而删除异常样本、扩大容差或重采同一矩阵。

## 下一阶段指示

1. 汇总一个主README：数学语义、CPU/原Triton/候选入口、返回类型、支持范围、回退、inference-only、已验证环境，以及demo/测试/benchmark命令。保留完整消融链，尤其E的负结果。沿用本次源码哈希快照，不覆盖历史结果。
2. 提交一份真实模型单层适配方案：选一个数学形式能对齐的MoE层，核对SwiGLU、权重方向、路由softmax精度与Top-K重归一、共享专家和输出合并语义；列出哪些可直接复用、哪些需要适配。先明确这些契约，再确定接入代码范围。
3. 按实际层参数估算权重、激活和工作区显存，说明RTX4060 8GB可行性、候选所选后端及N/E边界。不要把随机权重的同结构实验称作真实模型权重验证。
4. 下一阶段的实际接入验收目标是：原模型单层与适配层共享真实权重/输入，比较路由IDs、输出误差、实际后端及完整单层延迟；保留原router/共享专家的数学语义，不为适配现有kernel而改变模型。

当前阶段已完成；下一轮先评审上述真实层适配方案与显存预算，不继续盲目叠加kernel。
# 显式候选入口：Supervisor 阶段验收

日期：2026-11-29，Asia/Hong_Kong。

## 正式判断

接受moe.candidate.moe_candidate作为显式opt-in阶段交付。第二阶段首个可运行、可验证、可测量GPU组件的交付闭环完成；不再为这次交付追加相同矩阵的微基准门槛。

既有默认入口不变。F为支持范围内的候选后端，D用于FP32及超范围回退，E负结果保留且不叠加。不承诺固定加速比或支持范围内每个形状都更快。

可以进入下一阶段：版本整理与真实模型单层接入设计。下一阶段不自动批准新kernel或默认路径替换。

## 实际核验

- E:/Anaconda/envs/pytorch复跑完整回归：353 passed in 6.05s，0失败。
- candidate_backend仅读取ndim/device/dtype/shape与config元数据，N=T*K；CUDA FP16/BF16、N<=4096、E=1..128选择F，其他输入选择D并保留其校验。没有GPU标量读取或捕获CUDA异常的隐式回退。
- 检查边界与回归测试：支持内外、FP32策略、K倍增边界、非法logits、显式inverse、独立参考及inference-only错误测试通过。原始F拒绝行为仍在。
- D/F/candidate返回相同InferenceOutput/RoutingView，inverse仅显式materialize，无无效占位或热路径eager生成。旧入口的RoutingResult契约保持。
- run_round7使用三个顺序执行的独立子进程，worker记录真实PID并使用同seed，避免它们彼此争用GPU；全部真实router计时logits=None，包含router matmul。附加Zipf行注入logits并正确排除router matmul。
- 独立解析三个process JSON，PID不同、seed一致、每进程5配置，counts精确一致；9600对event/墙钟样本数量及有限正值、四轮位置及有向相邻对平衡均通过，全部保存误差无超限。
- 重算四个真实router配置在三个进程的候选/D中位数：event、墙钟均改善；附加Zipf行同样通过。1024/BF16的一个进程D显著变慢，造成约36%event改善；保留该原始样本，但不将其当作固定收益宣传。最低真实router进程级event改善约3.62%，最低wall约2.08%，不等同逐轮或逐样本都更快。
- 与历史Supervisor源哈希比较，moe/triton_grouped.py、reference.py、routing.py、permute.py、grouped.py保持不变。候选只分发已有实现，没有新增kernel。
- 本轮实际执行全套回归和既有三进程数据审计，未重复采集完整性能矩阵。原始audit/results未覆盖。

## 接受的边界

- 独立进程仍共享同一RTX4060和WDDM桌面会话，不是跨日期或跨设备复现。
- 正确性支持范围不等于性能保证范围；FP32和超范围回退D不承诺加速。
- 原始默认MoELayer的dispatch及显式候选接口不同，使用文档应直接写明入口和返回类型，不仅使用A/D/F缩写。
- CPU参考和训练保持原路径；候选是CUDA推理功能，不是完整训练或完整大模型引擎交付。

## 审计交付

- audit_round7_artifacts.py：独立只读审计工具。
- round7-artifact-audit.json：重算三进程中位数、收益及样本核对结果。
- round7-accepted-manifest.json：已审查的项目Python源码、ROUND7报告、三进程结果及审计文件的SHA256快照。后续修改不要覆盖这份历史验收快照。

## 需补改项

没有阻塞本阶段交付的问题。不要求为了追求更整齐的加速比而删除异常样本、扩大容差或重采同一矩阵。

## 下一阶段指示

1. 汇总一个主README：数学语义、CPU/原Triton/候选入口、返回类型、支持范围、回退、inference-only、已验证环境，以及demo/测试/benchmark命令。保留完整消融链，尤其E的负结果。沿用本次源码哈希快照，不覆盖历史结果。
2. 提交一份真实模型单层适配方案：选一个数学形式能对齐的MoE层，核对SwiGLU、权重方向、路由softmax精度与Top-K重归一、共享专家和输出合并语义；列出哪些可直接复用、哪些需要适配。先明确这些契约，再确定接入代码范围。
3. 按实际层参数估算权重、激活和工作区显存，说明RTX4060 8GB可行性、候选所选后端及N/E边界。不要把随机权重的同结构实验称作真实模型权重验证。
4. 下一阶段的实际接入验收目标是：原模型单层与适配层共享真实权重/输入，比较路由IDs、输出误差、实际后端及完整单层延迟；保留原router/共享专家的数学语义，不为适配现有kernel而改变模型。

当前阶段已完成；下一轮先评审上述真实层适配方案与显存预算，不继续盲目叠加kernel。

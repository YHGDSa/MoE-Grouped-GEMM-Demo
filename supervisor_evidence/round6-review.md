# F 专用 counts/offsets 构建核验与阶段决策

日期：2026-11-29，Asia/Hong_Kong。

## 判断

本轮通过。F可作为已测低精度配置的后续实验基线；D保留作对照/回退，E负结果保留，默认A继续不变。

进入下一阶段：候选收敛、显式集成与真实router验收。暂不增加新kernel、扩大融合或修改FP32 IEEE。当前收益证据已经足以推进，不要求继续采样追求8/8范围分离。

## 实际复核

- <BASE_PYTHON_ENV>完整测试：320 passed in 8.66s，0失败。
- 检查kernel：单program/CTA内完成masked histogram和prefix，无跨program同步。padding由mask排除；先将合法ID转int32，最大计数4096，不发生计数溢出；输出counts[E]、exclusive offsets[E+1]均为int64，末尾写N。E非2幂只写有效项。
- 入口检查CUDA一维int32/int64、E=1..128、N<=4096，超范围在launch前抛ValueError；索引值由内部Top-K保证合法。原外部严格校验保留。
- 42项独立Python整数参考及边界拒绝测试通过；新增24项整层测试保留norm开关、三dtype、真实router/注入logits、空输入、单热、稀疏与非整除维度。
- D默认counts_offsets_impl=None，仍调用旧算法；F只替换counts/offsets构建且继续使用原PyTorch permute，没有包含E。原始MoE生产核心文件与前轮Supervisor保存SHA256一致。
- 独立审计八配置7680对event/墙钟样本、有限正值、counts/offsets整数prefix、零误差超限、四轮位置与有向相邻对平衡。
- 重算八组D→F整层event改善8.018%–15.082%；全部配置四轮event及墙钟均同向改善。7/8同时满足四轮中位数范围分离，1024/FP16/Zipf只满足event、不满足墙钟范围分离。描述性判据没有被当作显著性检验。
- 独立解析八份trace，限定CPU user_annotation、同pid/tid及完整时间包含关系，统计runtime/driver launch及GPU allocator正分配：局部每三次D/F为21/3次launch、18/6个分配；整层差值与局部一致。每次减少6次launch和4个分配，字节减少符合报告。D/F均无aten::item或cudaStreamSynchronize，不能称为继续消除已经不存在的主机同步。
- 本轮实际执行的是完整回归和既有原始数据/trace审计，未重新采集全部性能矩阵。独立工具/结果为audit_round6_artifacts.py、round6-artifact-audit.json，原始数据不覆盖。

## 需补改项

无阻塞性修改。保留N<=4096、E<=128与可信合法ID前提；性能改善只针对实际测过的八组配置，不能从正确性支持范围推断整个范围都更快。现有计时注入logits，尚不包含router matmul；四轮均来自一次运行，尚非跨会话性能证明。

## 下一阶段指示：候选收敛，不新增算子

### 1. 增加显式候选入口

- 在独立、显式选择的推理入口中使用F；原始默认A不改。保持D/F共有的InferenceOutput/RoutingView和materialize_inverse()契约，不在热路径生成inverse。
- F原始构建函数继续保留超范围ValueError；候选入口依据张量形状元数据判断，满足边界时选F，否则回退D。不要读取GPU标量来选择路径。
- 回退策略与实际选中路径可诊断，明确只因支持范围回退；不要通过捕获任意CUDA错误来隐式回退。
- CUDA/inference-only及既有dtype支持规则保持。CPU参考与训练行为不变，不隐式关闭autograd。

### 2. 验证实际前向与复现

- 增加真实router性能行，计入router matmul及全部路由/layout/FFN/merge；实际expert counts随权重和输入决定，标为real-router/uncontrolled，不沿用uniform/Zipf标签。
- 最低实测范围：FP16/BF16、T=128/1024、E=32、H=256、I=512、K=2四个真实router配置；比较A、D和候选入口。
- 用三个独立Python进程重复，保持输入seed可复现、次序平衡、编译/预热排除、event/同步墙钟原始样本完整。它们仍在同一WDDM桌面会话内，不能描述成跨设备或跨日期验证。
- 当前注入logits矩阵继续保留；另对1024/FP16/Zipf做同样独立进程复核即可，不要求为追求8/8重采整个八配置矩阵。

### 3. 支持范围、接口和回退验收

- 在小H/I下覆盖N=4096与刚超上限、E=128与129，确认支持区间内F精确正确，区间外候选入口选择D且输出正确；原始F仍按约定拒绝。
- 真实router及注入logits、norm开关、空输入、K=1/K>1、外部非法输入校验和按需inverse诊断保持正确，独立参考与全套回归无新增失败。
- 输出一张支持范围/所选后端/诊断契约表及可直接运行的使用命令。只针对已验证的性能范围给出加速结论，回退D不承诺性能收益。

## 下一轮出口

通过后，可将该入口作为明确opt-in的阶段交付推荐使用；默认A是否更换另作决定。若真实router收益不稳定，只收敛为有明确适用范围的实验功能，并据数据缩小性能声明。下一轮不再叠加新kernel，先完成可用组件和验收闭环。
# F 专用 counts/offsets 构建核验与阶段决策

日期：2026-11-29，Asia/Hong_Kong。

## 判断

本轮通过。F可作为已测低精度配置的后续实验基线；D保留作对照/回退，E负结果保留，默认A继续不变。

进入下一阶段：候选收敛、显式集成与真实router验收。暂不增加新kernel、扩大融合或修改FP32 IEEE。当前收益证据已经足以推进，不要求继续采样追求8/8范围分离。

## 实际复核

- E:/Anaconda/envs/pytorch完整测试：320 passed in 8.66s，0失败。
- 检查kernel：单program/CTA内完成masked histogram和prefix，无跨program同步。padding由mask排除；先将合法ID转int32，最大计数4096，不发生计数溢出；输出counts[E]、exclusive offsets[E+1]均为int64，末尾写N。E非2幂只写有效项。
- 入口检查CUDA一维int32/int64、E=1..128、N<=4096，超范围在launch前抛ValueError；索引值由内部Top-K保证合法。原外部严格校验保留。
- 42项独立Python整数参考及边界拒绝测试通过；新增24项整层测试保留norm开关、三dtype、真实router/注入logits、空输入、单热、稀疏与非整除维度。
- D默认counts_offsets_impl=None，仍调用旧算法；F只替换counts/offsets构建且继续使用原PyTorch permute，没有包含E。原始MoE生产核心文件与前轮Supervisor保存SHA256一致。
- 独立审计八配置7680对event/墙钟样本、有限正值、counts/offsets整数prefix、零误差超限、四轮位置与有向相邻对平衡。
- 重算八组D→F整层event改善8.018%–15.082%；全部配置四轮event及墙钟均同向改善。7/8同时满足四轮中位数范围分离，1024/FP16/Zipf只满足event、不满足墙钟范围分离。描述性判据没有被当作显著性检验。
- 独立解析八份trace，限定CPU user_annotation、同pid/tid及完整时间包含关系，统计runtime/driver launch及GPU allocator正分配：局部每三次D/F为21/3次launch、18/6个分配；整层差值与局部一致。每次减少6次launch和4个分配，字节减少符合报告。D/F均无aten::item或cudaStreamSynchronize，不能称为继续消除已经不存在的主机同步。
- 本轮实际执行的是完整回归和既有原始数据/trace审计，未重新采集全部性能矩阵。独立工具/结果为audit_round6_artifacts.py、round6-artifact-audit.json，原始数据不覆盖。

## 需补改项

无阻塞性修改。保留N<=4096、E<=128与可信合法ID前提；性能改善只针对实际测过的八组配置，不能从正确性支持范围推断整个范围都更快。现有计时注入logits，尚不包含router matmul；四轮均来自一次运行，尚非跨会话性能证明。

## 下一阶段指示：候选收敛，不新增算子

### 1. 增加显式候选入口

- 在独立、显式选择的推理入口中使用F；原始默认A不改。保持D/F共有的InferenceOutput/RoutingView和materialize_inverse()契约，不在热路径生成inverse。
- F原始构建函数继续保留超范围ValueError；候选入口依据张量形状元数据判断，满足边界时选F，否则回退D。不要读取GPU标量来选择路径。
- 回退策略与实际选中路径可诊断，明确只因支持范围回退；不要通过捕获任意CUDA错误来隐式回退。
- CUDA/inference-only及既有dtype支持规则保持。CPU参考与训练行为不变，不隐式关闭autograd。

### 2. 验证实际前向与复现

- 增加真实router性能行，计入router matmul及全部路由/layout/FFN/merge；实际expert counts随权重和输入决定，标为real-router/uncontrolled，不沿用uniform/Zipf标签。
- 最低实测范围：FP16/BF16、T=128/1024、E=32、H=256、I=512、K=2四个真实router配置；比较A、D和候选入口。
- 用三个独立Python进程重复，保持输入seed可复现、次序平衡、编译/预热排除、event/同步墙钟原始样本完整。它们仍在同一WDDM桌面会话内，不能描述成跨设备或跨日期验证。
- 当前注入logits矩阵继续保留；另对1024/FP16/Zipf做同样独立进程复核即可，不要求为追求8/8重采整个八配置矩阵。

### 3. 支持范围、接口和回退验收

- 在小H/I下覆盖N=4096与刚超上限、E=128与129，确认支持区间内F精确正确，区间外候选入口选择D且输出正确；原始F仍按约定拒绝。
- 真实router及注入logits、norm开关、空输入、K=1/K>1、外部非法输入校验和按需inverse诊断保持正确，独立参考与全套回归无新增失败。
- 输出一张支持范围/所选后端/诊断契约表及可直接运行的使用命令。只针对已验证的性能范围给出加速结论，回退D不承诺性能收益。

## 下一轮出口

通过后，可将该入口作为明确opt-in的阶段交付推荐使用；默认A是否更换另作决定。若真实router收益不稳定，只收敛为有明确适用范围的实验功能，并据数据缩小性能声明。下一轮不再叠加新kernel，先完成可用组件和验收闭环。

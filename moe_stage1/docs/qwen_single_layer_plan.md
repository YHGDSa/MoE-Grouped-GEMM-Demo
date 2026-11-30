# 真实 MoE 单层接入设计：Qwen1.5-MoE-A2.7B

状态：本方案已通过Round8评审，实施和实测结果见[Qwen单层报告](../QWEN_LAYER_RESULTS.md)。下列预算仍为历史规划值，未用实测覆盖；不改变默认PyTorch参考（与Triton消融A不同）。其余“未获取/待实施”状态描述保留为设计时记录，以实施报告为当前状态。

## 1. 目标与可核对来源

选择 `Qwen/Qwen1.5-MoE-A2.7B` 的第0层 `model.layers.0.mlp`，目标对象为 `Qwen2MoeSparseMoeBlock`，只包含路由专家和共享专家，不包含attention、两侧RMSNorm、residual或KV cache。输入是该MLP真实收到的post-attention RMSNorm输出；输出是MLP返回值，不是整个decoder输出。

固定模型revision：`9f55e3d9d56a29aeac19d3d38329e58e63d38f61`。已读取[官方固定revision配置](https://huggingface.co/Qwen/Qwen1.5-MoE-A2.7B/raw/9f55e3d9d56a29aeac19d3d38329e58e63d38f61/config.json)：H2048、路由E60/I1408、Top-K4、共享I5632、silu、norm_topk_prob=false、原权重标记BF16。不要把普通intermediate_size=5632误作路由专家I。

参考实现固定为[Transformers v4.40.2 源码](https://github.com/huggingface/transformers/blob/v4.40.2/src/transformers/models/qwen2_moe/modeling_qwen2_moe.py#L706)，MLP权重形式见[同版本MLP定义](https://github.com/huggingface/transformers/blob/v4.40.2/src/transformers/models/qwen2_moe/modeling_qwen2_moe.py#L214)。这是明确选择的可审计参考版本，不声称最新Transformers与其内部布局相同。正式实现前还需记录下载文件SHA256及实际依赖锁定。原config含旧expert_interval字段；单block构造直接用E/I/K等字段，不依赖稀疏层间隔默认值，不能未经核对直接用新版本加载全模型。

本轮官方配置与参考代码已读；checkpoint index/真实张量header和数据尚未获取，以下checkpoint键及shape是由参考模块结构推导，实施时必须再核对真实文件。没有将文件名、权重checksum或真实激活来源标为已验证。

## 2. 语义契约与差距

官方参考的关键行为可概括为：无bias线性权重；SiLU乘up再down；router在线性输出后以FP32做softmax/Top-K，随后将选中权重转回输入dtype；共享MLP乘sigmoid门再加到路由输出。默认不做Top-K重归一，返回恢复的三维输出及router logits。[参考block](https://github.com/huggingface/transformers/blob/v4.40.2/src/transformers/models/qwen2_moe/modeling_qwen2_moe.py#L720)

| 项目 | 目标层与现有组件的关系 | 计划处理 |
|---|---|---|
| 输入/输出 | 原块[B,S,H]，现有核心[T,H] | flatten T=B*S，最后恢复；保留原tuple返回 |
| 权重方向 | 原F.linear约定，与现有gate/up/down一致 | 仅stack到[E,I,H]/[E,H,I]，不转置 |
| 激活 | 同为SwiGLU | 复用现有grouped_expert_ffn |
| router matmul | 原gate，非FP32强制matmul | 保留原module和dtype/autocast策略；先以eval/no_grad、关闭autocast验收 |
| softmax/Top-K | 模型FP32概率；项目通用路径用logits dtype | 使用原模型路由顺序，不能直接套通用候选forward |
| norm | 真实config=false | 保留false；若支持true，仅在FP32选中概率上归一后再cast |
| 选中权重 | 模型先转为hidden dtype | 必须保持cast位置；不能把FP32权重直接乘低精度FFN |
| counts/offsets | IDs来自可信Top-K，满足现有前提 | 复用F或D元数据选择策略 |
| 稳定排序/搬运 | 原模型逐专家gather，可等价组织为稳定permute | 使用既有排序/permute，不引入E |
| 共享专家 | 当前通用MoE没有此分支 | 原shared_expert与shared_expert_gate完整保留，以PyTorch执行 |
| 合并 | 路由加权累加再加共享分支 | 保留原dtype；K4的原子加法归约顺序不要求逐位相同 |
| 辅助输出 | 原block同时返回router_logits | 正常forward维持tuple；诊断单独暴露RoutingView和后端 |

**关键禁止项**：不能把logits.float()传给现有注入入口就声称完成适配。虽然这样得到FP32 softmax，现有路径会保留FP32路由权重并造成乘法/合并dtype变化；模型则在专家计算前将权重cast回hidden dtype。也不能直接调用低精度通用候选而接受Top-K概率舍入改变。需要模型专用的预计算IDs/权重接入逻辑。

## 3. 最小适配架构（待实现）

拟新增 `adapters/qwen2_moe_layer.py`，不修改通用MoE默认行为：

1. 接收已加载、eval的参考单block，核对activation、bias、dtype、shape、K和norm字段；拒绝量化/不同模型结构。
2. 原gate生成router_logits；按固定参考实现精度顺序得到IDs和低精度weights。保留原router/shared模块与其权重。
3. 用已有 `candidate_backend(hidden,moe_cfg)` 策略选择counts后端；F用现有build_counts_offsets，D用现有trusted scatter+prefix。不得重算一遍通用router。当前候选只接受内部生成IDs；不扩展外部任意IDs可信入口。
4. 继续原稳定sort、flat_token、PyTorch permute、现有grouped FFN、低精度weighted merge；不生成eager inverse。
5. 原shared模块计算并相加，恢复[B,S,H]；forward返回原tuple。另设显式diagnose接口返回后端与RoutingView，需要时再materialize_inverse，不改变正常模型输出类型。

以上需要一个模型适配器和少量非kernel组合代码，而不是把现有 `moe_candidate` 原封不动接入。F只是counts/offsets后端，不能把某张量形状满足F条件当成模型数学语义已经兼容。

初始实现范围建议：固定该revision、单block、BF16优先；同一真实权重cast得到的FP16仅作次级变体并明确来源。B*S取1/128/1024，后端F（N=4/512/4096）；T1025时N4100回退D，仅作正确性边界。E60始终在F的E上限内。H2048/I1408为**尚未做性能验收的新形状**，不套用旧H256/I512加速比。仅eval/no_grad，不做训练、全模型、attention、量化、共享专家kernel或新融合。

## 4. 权重与真实输入来源

预计键前缀：`model.layers.0.mlp.gate.weight`、`experts.{e}.gate_proj/up_proj/down_proj.weight`、`shared_expert.*_proj.weight`、`shared_expert_gate.weight`。实施前先取checkpoint index与safetensors headers确认，记录revision、文件与张量checksum，缺键/多bias/shape变化即停止加载，不能用随机初始化补齐。

只取一个block：不在GPU上加载完整模型。可按索引下载包含该层的必要shard并CPU提取，或在服务确实支持HTTP Range且校验offset/响应状态后逐张量提取；不能预先承诺只需1GB网络下载。实际shard大小与磁盘需求待获取index确认。大权重下载和依赖安装不属于本轮已执行内容。

优先CPU stack成三个连续专家张量，再传GPU。给参考ModuleList的每个专家绑定对应packed张量slice的只读view，复用相同底层存储；shared/router模块也共享，不复制两份GPU权重。绑定后逐张量验证值、stride和data_ptr/storage关系，禁用训练。若此绑定影响参考可比性，退回两套独立但逐位一致的权重，并按下面更高峰值预算运行，不能隐去复制成本。

输入分两级明确标注：

- 真实权重+合成hidden：可测试单层数学正确性，**不是**真实模型激活验证。
- 真实权重+真实hidden：第0层无需完整模型。依据固定官方调用链，可仅执行embedding → input_layernorm → 第0层self_attn → 加embedding residual → post_attention_layernorm。保留causal mask、RoPE、position IDs、dtype、attention后端和eval设置，记录文本/tokenizer revision、token IDs和hidden哈希。这是官方前缀依赖链的执行，不声称已与完整24层运行对照；外部hook工件可选，不是必要条件。

不在本轮默认为取得真实激活而部署全模型或安装依赖。用户评审实现范围时，需要同时确定真实权重和激活的获取渠道。

## 5. RTX4060 8GB预算

以下是**按参数与张量shape计算的规划值，不是已测峰值**，BF16/FP16均按2字节。可复跑 `<BASE_PYTHON_ENV>/python.exe moe_stage1/docs/estimate_qwen_layer.py`，输出[qwen_single_layer_budget.json](qwen_single_layer_budget.json)。

| 常驻权重 | 参数数量 | MiB |
|---|---:|---:|
| 路由专家：3*60*2048*1408 | 519,045,120 | 990.000 |
| 共享专家：3*2048*5632 | 34,603,008 | 66.000 |
| router：60*2048 | 122,880 | 0.234 |
| shared gate：2048 | 2,048 | 0.004 |
| 合计 | 553,773,056 | **1056.238** |

激活规划包含input、permuted输入、gate/up/SiLU临时/激活四个NI张量、专家输出与加权输出、路由输出、共享分支四个T*shared_I张量、多个TH输出、router概率与布局工作区。为保守同时计入一些实际生命周期不重叠的张量；这不是由allocator证明的上界，workspace分配仍需实测。

| 形状 | N | 路由后端 | 单前向激活规划MiB | 同权重双路径验收规划MiB | 两份路由权重验收规划MiB |
|---|---:|---|---:|---:|---:|
| T128 | 512 | F | 28.088 | 3160.414 | 4150.414 |
| T1024 | 4096 | F | 168.703 | 3441.645 | 4431.645 |
| T1025 | 4100 | D | 168.860 | 3441.958 | 4431.958 |

双路径规划=一份全部权重+两份激活规划+1024MiB CUDA/JIT/cuBLAS工作区预留+1024MiB allocator/碎片安全余量。独立复制路由专家再加990MiB。CPU pack/权重读取和磁盘缓存不算GPU显存，需另检查主机RAM/磁盘；不在GPU上stack整层产生额外拷贝。

本轮nvidia-smi一次快照：total8188MiB、used2418MiB、free5539MiB。WDDM字段不一定直接相加，不能据此锁定可用量。按独立报告free看，单层低精度设计有望可行，不能把8GB标称容量当成全部可用，也不能由此判断完整模型可放入。建议共享权重方案启动前free≥4096MiB，独立复制方案≥5120MiB；只是准入保护，实施时仍记录torch.cuda.mem_get_info、max_memory_allocated/reserved、nvidia-smi增量与OOM情况。逐个运行BF16/FP16和参考/适配，不同时保留所有激活。

## 6. 下一轮实施验收草案

评审通过后才创建适配器、加载器和模型测试；本轮不自动执行：

1. 锁定模型/代码/依赖版本，获取真实tensor headers与权重checksum。当前<BASE_PYTHON_ENV>没有transformers、safetensors、huggingface_hub；安装位置/兼容性先落实，不能假称已可导入。v4.40.2是参考语义版本，和现PyTorch2.11的运行兼容性尚未测试。
2. 同一份真实权重、同一份hidden分别跑原block和适配block。router logits、Top-K IDs需精确核对（包括平局）；FP32概率、cast后的路由权重、counts/offsets/sort和按需inverse单独核对。共享输出与路由输出分别比较，再比较最终输出。
3. 最大绝对误差、relative L2和逐元素超限数完整记录。先沿用现有FP16/BF16测试标准作预设门槛；它们只在旧分布验证，真实权重/更宽维度的误差预算须在实现前固定。若失败，定位路由、projection或归约误差，不能测完后自动放宽容差或只看最终输出掩盖分支错误。
4. 专用参考与适配正常forward均计入router matmul、FP32 softmax、路由FFN、共享专家/门控、恢复shape和加法。权重加载/stack、诊断inverse、独立校验、编译不计普通延迟。标real-router/uncontrolled，报告实际counts和F/D；另可拆共享与路由分支，但不将其独立中位数相加冒充整层。
5. 维持完整平衡顺序、event/同步墙钟、独立进程及显存峰值记录。若模型输入工件未到位，明确真实激活项未验收；随机同结构实验只能是预检。

本设计的出口是明确单层适配范围与显存可行性依据，**不是已经授权实现或已完成真实层性能结论**。下一次评审决定是否实施上述固定模型单层方案，以及真实输入的获取路径。
# 真实 MoE 单层接入设计：Qwen1.5-MoE-A2.7B

状态：本方案已通过Round8评审，实施和实测结果见[Qwen单层报告](../QWEN_LAYER_RESULTS.md)。下列预算仍为历史规划值，未用实测覆盖；不改变默认PyTorch参考（与Triton消融A不同）。其余“未获取/待实施”状态描述保留为设计时记录，以实施报告为当前状态。

## 1. 目标与可核对来源

选择 `Qwen/Qwen1.5-MoE-A2.7B` 的第0层 `model.layers.0.mlp`，目标对象为 `Qwen2MoeSparseMoeBlock`，只包含路由专家和共享专家，不包含attention、两侧RMSNorm、residual或KV cache。输入是该MLP真实收到的post-attention RMSNorm输出；输出是MLP返回值，不是整个decoder输出。

固定模型revision：`9f55e3d9d56a29aeac19d3d38329e58e63d38f61`。已读取[官方固定revision配置](https://huggingface.co/Qwen/Qwen1.5-MoE-A2.7B/raw/9f55e3d9d56a29aeac19d3d38329e58e63d38f61/config.json)：H2048、路由E60/I1408、Top-K4、共享I5632、silu、norm_topk_prob=false、原权重标记BF16。不要把普通intermediate_size=5632误作路由专家I。

参考实现固定为[Transformers v4.40.2 源码](https://github.com/huggingface/transformers/blob/v4.40.2/src/transformers/models/qwen2_moe/modeling_qwen2_moe.py#L706)，MLP权重形式见[同版本MLP定义](https://github.com/huggingface/transformers/blob/v4.40.2/src/transformers/models/qwen2_moe/modeling_qwen2_moe.py#L214)。这是明确选择的可审计参考版本，不声称最新Transformers与其内部布局相同。正式实现前还需记录下载文件SHA256及实际依赖锁定。原config含旧expert_interval字段；单block构造直接用E/I/K等字段，不依赖稀疏层间隔默认值，不能未经核对直接用新版本加载全模型。

本轮官方配置与参考代码已读；checkpoint index/真实张量header和数据尚未获取，以下checkpoint键及shape是由参考模块结构推导，实施时必须再核对真实文件。没有将文件名、权重checksum或真实激活来源标为已验证。

## 2. 语义契约与差距

官方参考的关键行为可概括为：无bias线性权重；SiLU乘up再down；router在线性输出后以FP32做softmax/Top-K，随后将选中权重转回输入dtype；共享MLP乘sigmoid门再加到路由输出。默认不做Top-K重归一，返回恢复的三维输出及router logits。[参考block](https://github.com/huggingface/transformers/blob/v4.40.2/src/transformers/models/qwen2_moe/modeling_qwen2_moe.py#L720)

| 项目 | 目标层与现有组件的关系 | 计划处理 |
|---|---|---|
| 输入/输出 | 原块[B,S,H]，现有核心[T,H] | flatten T=B*S，最后恢复；保留原tuple返回 |
| 权重方向 | 原F.linear约定，与现有gate/up/down一致 | 仅stack到[E,I,H]/[E,H,I]，不转置 |
| 激活 | 同为SwiGLU | 复用现有grouped_expert_ffn |
| router matmul | 原gate，非FP32强制matmul | 保留原module和dtype/autocast策略；先以eval/no_grad、关闭autocast验收 |
| softmax/Top-K | 模型FP32概率；项目通用路径用logits dtype | 使用原模型路由顺序，不能直接套通用候选forward |
| norm | 真实config=false | 保留false；若支持true，仅在FP32选中概率上归一后再cast |
| 选中权重 | 模型先转为hidden dtype | 必须保持cast位置；不能把FP32权重直接乘低精度FFN |
| counts/offsets | IDs来自可信Top-K，满足现有前提 | 复用F或D元数据选择策略 |
| 稳定排序/搬运 | 原模型逐专家gather，可等价组织为稳定permute | 使用既有排序/permute，不引入E |
| 共享专家 | 当前通用MoE没有此分支 | 原shared_expert与shared_expert_gate完整保留，以PyTorch执行 |
| 合并 | 路由加权累加再加共享分支 | 保留原dtype；K4的原子加法归约顺序不要求逐位相同 |
| 辅助输出 | 原block同时返回router_logits | 正常forward维持tuple；诊断单独暴露RoutingView和后端 |

**关键禁止项**：不能把logits.float()传给现有注入入口就声称完成适配。虽然这样得到FP32 softmax，现有路径会保留FP32路由权重并造成乘法/合并dtype变化；模型则在专家计算前将权重cast回hidden dtype。也不能直接调用低精度通用候选而接受Top-K概率舍入改变。需要模型专用的预计算IDs/权重接入逻辑。

## 3. 最小适配架构（待实现）

拟新增 `adapters/qwen2_moe_layer.py`，不修改通用MoE默认行为：

1. 接收已加载、eval的参考单block，核对activation、bias、dtype、shape、K和norm字段；拒绝量化/不同模型结构。
2. 原gate生成router_logits；按固定参考实现精度顺序得到IDs和低精度weights。保留原router/shared模块与其权重。
3. 用已有 `candidate_backend(hidden,moe_cfg)` 策略选择counts后端；F用现有build_counts_offsets，D用现有trusted scatter+prefix。不得重算一遍通用router。当前候选只接受内部生成IDs；不扩展外部任意IDs可信入口。
4. 继续原稳定sort、flat_token、PyTorch permute、现有grouped FFN、低精度weighted merge；不生成eager inverse。
5. 原shared模块计算并相加，恢复[B,S,H]；forward返回原tuple。另设显式diagnose接口返回后端与RoutingView，需要时再materialize_inverse，不改变正常模型输出类型。

以上需要一个模型适配器和少量非kernel组合代码，而不是把现有 `moe_candidate` 原封不动接入。F只是counts/offsets后端，不能把某张量形状满足F条件当成模型数学语义已经兼容。

初始实现范围建议：固定该revision、单block、BF16优先；同一真实权重cast得到的FP16仅作次级变体并明确来源。B*S取1/128/1024，后端F（N=4/512/4096）；T1025时N4100回退D，仅作正确性边界。E60始终在F的E上限内。H2048/I1408为**尚未做性能验收的新形状**，不套用旧H256/I512加速比。仅eval/no_grad，不做训练、全模型、attention、量化、共享专家kernel或新融合。

## 4. 权重与真实输入来源

预计键前缀：`model.layers.0.mlp.gate.weight`、`experts.{e}.gate_proj/up_proj/down_proj.weight`、`shared_expert.*_proj.weight`、`shared_expert_gate.weight`。实施前先取checkpoint index与safetensors headers确认，记录revision、文件与张量checksum，缺键/多bias/shape变化即停止加载，不能用随机初始化补齐。

只取一个block：不在GPU上加载完整模型。可按索引下载包含该层的必要shard并CPU提取，或在服务确实支持HTTP Range且校验offset/响应状态后逐张量提取；不能预先承诺只需1GB网络下载。实际shard大小与磁盘需求待获取index确认。大权重下载和依赖安装不属于本轮已执行内容。

优先CPU stack成三个连续专家张量，再传GPU。给参考ModuleList的每个专家绑定对应packed张量slice的只读view，复用相同底层存储；shared/router模块也共享，不复制两份GPU权重。绑定后逐张量验证值、stride和data_ptr/storage关系，禁用训练。若此绑定影响参考可比性，退回两套独立但逐位一致的权重，并按下面更高峰值预算运行，不能隐去复制成本。

输入分两级明确标注：

- 真实权重+合成hidden：可测试单层数学正确性，**不是**真实模型激活验证。
- 真实权重+真实hidden：第0层无需完整模型。依据固定官方调用链，可仅执行embedding → input_layernorm → 第0层self_attn → 加embedding residual → post_attention_layernorm。保留causal mask、RoPE、position IDs、dtype、attention后端和eval设置，记录文本/tokenizer revision、token IDs和hidden哈希。这是官方前缀依赖链的执行，不声称已与完整24层运行对照；外部hook工件可选，不是必要条件。

不在本轮默认为取得真实激活而部署全模型或安装依赖。用户评审实现范围时，需要同时确定真实权重和激活的获取渠道。

## 5. RTX4060 8GB预算

以下是**按参数与张量shape计算的规划值，不是已测峰值**，BF16/FP16均按2字节。可复跑 `E:/Anaconda/envs/pytorch/python.exe moe_stage1/docs/estimate_qwen_layer.py`，输出[qwen_single_layer_budget.json](qwen_single_layer_budget.json)。

| 常驻权重 | 参数数量 | MiB |
|---|---:|---:|
| 路由专家：3*60*2048*1408 | 519,045,120 | 990.000 |
| 共享专家：3*2048*5632 | 34,603,008 | 66.000 |
| router：60*2048 | 122,880 | 0.234 |
| shared gate：2048 | 2,048 | 0.004 |
| 合计 | 553,773,056 | **1056.238** |

激活规划包含input、permuted输入、gate/up/SiLU临时/激活四个NI张量、专家输出与加权输出、路由输出、共享分支四个T*shared_I张量、多个TH输出、router概率与布局工作区。为保守同时计入一些实际生命周期不重叠的张量；这不是由allocator证明的上界，workspace分配仍需实测。

| 形状 | N | 路由后端 | 单前向激活规划MiB | 同权重双路径验收规划MiB | 两份路由权重验收规划MiB |
|---|---:|---|---:|---:|---:|
| T128 | 512 | F | 28.088 | 3160.414 | 4150.414 |
| T1024 | 4096 | F | 168.703 | 3441.645 | 4431.645 |
| T1025 | 4100 | D | 168.860 | 3441.958 | 4431.958 |

双路径规划=一份全部权重+两份激活规划+1024MiB CUDA/JIT/cuBLAS工作区预留+1024MiB allocator/碎片安全余量。独立复制路由专家再加990MiB。CPU pack/权重读取和磁盘缓存不算GPU显存，需另检查主机RAM/磁盘；不在GPU上stack整层产生额外拷贝。

本轮nvidia-smi一次快照：total8188MiB、used2418MiB、free5539MiB。WDDM字段不一定直接相加，不能据此锁定可用量。按独立报告free看，单层低精度设计有望可行，不能把8GB标称容量当成全部可用，也不能由此判断完整模型可放入。建议共享权重方案启动前free≥4096MiB，独立复制方案≥5120MiB；只是准入保护，实施时仍记录torch.cuda.mem_get_info、max_memory_allocated/reserved、nvidia-smi增量与OOM情况。逐个运行BF16/FP16和参考/适配，不同时保留所有激活。

## 6. 下一轮实施验收草案

评审通过后才创建适配器、加载器和模型测试；本轮不自动执行：

1. 锁定模型/代码/依赖版本，获取真实tensor headers与权重checksum。当前E:/Anaconda/envs/pytorch没有transformers、safetensors、huggingface_hub；安装位置/兼容性先落实，不能假称已可导入。v4.40.2是参考语义版本，和现PyTorch2.11的运行兼容性尚未测试。
2. 同一份真实权重、同一份hidden分别跑原block和适配block。router logits、Top-K IDs需精确核对（包括平局）；FP32概率、cast后的路由权重、counts/offsets/sort和按需inverse单独核对。共享输出与路由输出分别比较，再比较最终输出。
3. 最大绝对误差、relative L2和逐元素超限数完整记录。先沿用现有FP16/BF16测试标准作预设门槛；它们只在旧分布验证，真实权重/更宽维度的误差预算须在实现前固定。若失败，定位路由、projection或归约误差，不能测完后自动放宽容差或只看最终输出掩盖分支错误。
4. 专用参考与适配正常forward均计入router matmul、FP32 softmax、路由FFN、共享专家/门控、恢复shape和加法。权重加载/stack、诊断inverse、独立校验、编译不计普通延迟。标real-router/uncontrolled，报告实际counts和F/D；另可拆共享与路由分支，但不将其独立中位数相加冒充整层。
5. 维持完整平衡顺序、event/同步墙钟、独立进程及显存峰值记录。若模型输入工件未到位，明确真实激活项未验收；随机同结构实验只能是预检。

本设计的出口是明确单层适配范围与显存可行性依据，**不是已经授权实现或已完成真实层性能结论**。下一次评审决定是否实施上述固定模型单层方案，以及真实输入的获取路径。

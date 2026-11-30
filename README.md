# MoE Stage 2 — 代码与验证数据公开导出

第二阶段已交付：366项回归通过、8组真实权重正确性通过。默认PyTorch参考保持不变；通用候选F/D显式选择，Qwen BF16单层默认BM32，BM16为混合结果实验，E负结果保留。

## 仓库内容与快速开始

- `moe_stage1/`：源码、测试、报告、原始计时、trace及12份输入工件（不含模型权重）。
- `supervisor_evidence/`：复核记录、审计和模型来源元数据。
- `PUBLIC_MANIFEST.json`：本公开导出的权威文件清单；`EXPORT_CHANGES.json`保留源hash与导出hash。
- `stage2_delivery/`与历史manifest保留作来源证据，旧hash针对原始冻结版本，不能当作脱敏后文件hash。原始本机冻结交付未被修改。

先准备CUDA PyTorch环境；验证环境为Windows/RTX4060、Python3.10、PyTorch2.11.0+cu130。随后：

```powershell
python -m pip install -r requirements-public.txt
python -m pytest moe_stage1 -q --tb=short -p no:cacheprovider
python moe_stage1/offline_selfcheck.py --manifest-only
```

模型验证额外需要约3.725GiB第一shard，未包含在GitHub包中。获取脚本仅下载固定revision第一shard和必要小文件并校验SHA256：

```powershell
python moe_stage1/fetch_qwen.py
python moe_stage1/offline_selfcheck.py --output selfcheck-new.json
```

后一命令离线核对公开清单、回归与真实层；需要已经准备好的权重缓存，缺少时失败，不自动联网。`--output`只新建文件，避免覆盖已有证据。Linux未做本项目验收；requirements使用平台标记选择Triton包，不代表Linux已验证。

性能复跑不是自检的一部分。请在工作副本中运行，先归档旧结果；不要覆盖本包的原始数据。代码中的形状/精度、F/D及BM边界与原交付一致，仅路径适配和隐私元数据做了公开导出处理。

本包不包含4GB模型分片、虚拟环境、HF/Triton缓存或历史zip。不要把导出包当作新的性能实验，也不要将不同阶段加速比相乘。第三方来源见THIRD_PARTY_NOTICES.md；发布者需自行确定仓库许可证。

---

## 原交付说明（本机路径已脱敏，历史命令以环境占位符展示）

# MoE：PyTorch 参考与显式 Triton 推理候选

阶段状态：**第二阶段交付完成（2026-11-30）**。最终算法回归 **366 passed / 0 failed**。默认入口仍为 **PyTorch Permute参考**；Qwen单层默认BM32。BM16仅为显式实验选择，不按T或投影自动分派。历史**消融A是原routing + Triton FFN基线**，不是默认PyTorch参考。本项目交付CUDA推理单层组件，不是完整大模型引擎或训练后端；本阶段停止调参。

## 数学语义

输入 hidden `[T,H]`；router 权重 `[E,H]`；gate/up `[E,I,H]`；down `[E,H,I]`，均按 `torch.nn.functional.linear` 的 `[out,in]` 方向。router 对全部专家 softmax 后 Top-K；`norm_topk_prob` 决定是否对选中的权重再次归一化。每专家执行 `down(silu(gate(x))*up(x))`；按专家稳定排序、permute，计算后乘路由权重并 scatter-add 回原 token。N=T*K，空专家和非整除 tile 已覆盖。

当前通用 router 的 softmax 使用输入 logits 精度。真实模型的 FP32 softmax、概率转换顺序、共享专家等不能仅凭形状相同直接套用，见[真实模型单层设计](moe_stage1/docs/qwen_single_layer_plan.md)。随机权重的同结构对拍不等于真实模型权重验证。

## 入口与返回值

| 用途 | 显式 Python 入口 | 返回/诊断契约 |
|---|---|---|
| CPU/可微 PyTorch 参考，默认PyTorch Permute | `moe.reference.MoELayer(config)`，`dispatch="permute"`；另有 `dispatch="naive"` | Module 返回 Tensor；函数 `permute_moe`/`naive_moe` 返回 MoEOutput，含完整 RoutingResult（有效 inverse_perm） |
| 原 Triton grouped FFN | `moe.triton_grouped.triton_moe`；或 `MoELayer(...,dispatch="triton")` | 函数返回 MoEOutput/完整 RoutingResult；保留原 layout 同步行为 |
| 历史消融A（Triton FFN） | `moe.layout_ablation.moe(...,variant="A")` | 原routing + Triton FFN，MoEOutput/完整RoutingResult；历史A→候选计时使用此基线 |
| D：可信固定形状 counts、无 eager inverse | `moe.inverse_ablation.moe_no_inverse` | InferenceOutput/RoutingView，无 inverse_perm 字段 |
| 原始 F：D + 专用 counts/offsets | `moe.counts_offsets.moe_counts_offsets` | 同 D；超 N/E 边界显式 ValueError |
| **正式 opt-in 候选** | `moe.candidate.moe_candidate` | 同 D/F；按元数据选择 F 或回退 D |
| 查询候选策略 | `moe.candidate.candidate_backend(x,config)` | 返回字符串 F/D，无 GPU 标量读取 |
| 按需 inverse | `result.routing.materialize_inverse()`（D/F/候选） | 返回有效张量，无隐式缓存；仅诊断时调用 |
| 固定Qwen BF16单层组件 | `adapters.qwen2_moe_layer.pack_and_share(reference)`得到适配器；正常构造不注入expert_ffn | 默认BM32；forward返回(output[B,S,H], router_logits[T,E])；diagnose显式返回分支/RoutingView |
| BM16显式实验 | `QwenLayerAdapter(...,expert_ffn=partial(moe.bm_experiment.ffn,bm=16))` | 与Qwen接口一致；混合结果，不统一采用，不按T分派 |

模块根 `moe.__init__` 仍仅导出原 CPU API；候选请从明确模块导入。CPU 参考的 autograd 保持；Triton 路径用于 CUDA 推理，需要 `torch.no_grad()`，不隐式关闭梯度。共同张量必须在同一 CUDA 设备，专家 GEMM 输入/权重需连续且 dtype 匹配。输入是可信内部路由 IDs；外部 `compute_expert_counts` 的严格范围检查保留。

## 候选支持与回退

| 输入/调用 | 所选路径或行为 |
|---|---|
| CUDA FP16/BF16，0≤N≤4096、1≤E≤128 | F |
| CUDA FP16/BF16，N>4096 或 E>128 | D；只按 shape 元数据回退，不捕获 CUDA 错误 |
| CUDA FP32 | D，保持 IEEE FP32 dot |
| 直接原始 F，N/E 超范围 | 拒绝；不会自动回退 |
| CPU、其他 dtype、训练 | 不属于候选支持范围；CPU/训练使用原 PyTorch 入口 |

F 整数构建支持一维 CUDA int32/int64 可信合法 IDs 和正 stride；输出连续 int64 counts[E]/offsets[E+1]。Grouped GEMM 仍受 32 位可寻址大小限制。E 的 fused permute **不叠加**。上述是正确性/选择范围，不是该范围内所有形状的加速保证。

## 已验证环境与使用

RTX 4060 8GB，Windows WDDM，驱动验收版本 617.42；Python 3.10.20 / `<BASE_PYTHON_ENV>/python.exe`；PyTorch 2.11.0+cu130；triton-windows 3.6.0.post26（导入版本3.6.0）。使用现有环境，无需为文档整理重新安装。测试脚本复用项目 `.venv` 中的纯 Python pytest；不把其中 torch 用作 GPU 环境。

以下命令从项目根目录执行：

```powershell
$env:TRITON_CACHE_DIR='./.triton-cache'
<BASE_PYTHON_ENV>/python.exe moe_stage1/candidate_demo.py
<BASE_PYTHON_ENV>/python.exe moe_stage1/run_tests.py moe_stage1 -q --tb=short
```

demo 演示 opt-in 调用及诊断，不改变 `MoELayer` 默认 dispatch。`run_round7.py` 顺序启动三个独立进程，生成真实 router/uncontrolled 和指定注入 Zipf 行；重跑会写 round7_results，验收历史证据应先另存，不能覆盖 Supervisor SHA256 快照。Triton 首次编译需要正常本机编译器执行权限，Codex 沙箱内可能触发 DLL 加载限制。

```python
from moe.candidate import moe_candidate, candidate_backend
with torch.no_grad():
    result = moe_candidate(x, router, gate, up, down, config)
    y = result.output
    selected_backend = candidate_backend(x, config)
    inverse = result.routing.materialize_inverse()  # 可选诊断，不计入无诊断前向计时
```

## 结果与完整消融链

| 阶段 | 内容和结论 | 报告 |
|---|---|---|
| 初始 Triton | 每投影一次 grouped launch；CPU FP32 历史失败单独诊断 | [Stage 2](moe_stage1/STAGE2_REPORT.md) |
| 成本定位 | 独立 GPU 参考、E32/Zipf2、routing/layout/FFN/merge | [Round 2](moe_stage1/ROUND2_FINDINGS.md) |
| B/C | 去检查同步，再固定形状 counts；不升级默认 | [Round 3](moe_stage1/ROUND3_ABLATION.md) |
| D | 省略 eager inverse；CPU 指定对拍容差修复，193 项通过 | [Round 4](moe_stage1/ROUND4_RESULTS.md) |
| E（负结果） | fused permute 确实减少一次 launch/分配，未证明可靠整层收益；不采用、不叠加 | [Round 5](moe_stage1/ROUND5_RESULTS.md) |
| F | counts/offsets 专用构建，已测八配置 D→F 改善8.02%–15.08% | [Round 6](moe_stage1/ROUND6_RESULTS.md) |
| 正式候选 | 353 项通过，三独立进程真实 router 验收，默认不变 | [Round 7](moe_stage1/ROUND7_OPT_IN.md) |
| Qwen BF16真实层 | 固定revision、共享权重、真实前缀，八组正确性通过；非完整模型 | [真实层](moe_stage1/QWEN_LAYER_RESULTS.md) |
| 真实形状定位 | 三进程正常层与预分段FFN；后者缓存host分段，不是在线层基线 | [定位](moe_stage1/QWEN_PERFORMANCE_PROFILE.md) |
| BM16混合结果 | T1024三进程获益，T128/T1不稳定；保留BM32默认，不自动分派 | [BM实验](moe_stage1/BM16_EXPERIMENT.md) |

验收性能限于 RTX4060/WDDM 的已测配置：T128/1024、E32/H256/I512/K2、FP16/BF16。正确性范围不等于性能范围；三个独立进程也不是跨设备/跨日期证明。完整原始样本、counts、误差、trace、event/同步墙钟均保留。真实 router 行包含 matmul 并标 uncontrolled，注入 logits 行明确排除 router matmul；不承诺固定加速比。

历史 CPU FP32 已在指定多配置独立前向测试内修复为 atol2e-5/rtol2e-4，其他契约及梯度判据不变；旧诊断保留，不应把旧报告失败数当作当前状态。

## 版本证据与下一步

历史[Supervisor验收快照](supervisor_evidence/round7-accepted-manifest.json)为只读证据，不覆盖、不用新文件替代。Round8文档整理时核对51项无差异，见 `moe_stage1/docs/round8_document_check.json`。当前新增Qwen模型适配器/加载器/测试，旧MoE核心及其历史证据保持。阶段标识是“Round7 opt-in accepted + Qwen单层实验”，不是声称已打包发布的Git tag。

Qwen方案已通过评审并新增模型专用适配器；固定revision的第一shard已校验，真实输入由embedding与第0层attention/归一化前缀生成，无需完整模型。隔离依赖在`.venv-qwen`，不修改Anaconda；实测、限制和复跑命令见[Qwen单层报告](moe_stage1/QWEN_LAYER_RESULTS.md)。原[设计与预算](moe_stage1/docs/qwen_single_layer_plan.md)保留作对照，不能把3442MiB规划当实测峰值。

## 最终冻结与正确性自检（离线，不做性能测量）

最终源码、环境版本、报告/原始证据SHA256位于 `stage2_delivery/manifest.json`；`environment.json`固定Python及包版本。历史Supervisor快照和旧轮数据原样保留，合法README与adapter依赖注入变化由新清单记录，不覆盖旧hash假装一致。`stage2_source.zip`只包含代码/文档/环境和清单，不打包4GB权重、虚拟环境、编译缓存或大输入工件。证据与输入均通过相对路径/大小/SHA256引用，代码zip本身不是带权重的完整离线运行包。

使用已有`.venv-qwen`、已经校验的`.models`和`qwen_results`输入工件：

```powershell
# 只核对最终清单及工件hash；不启动GPU测试
.venv-qwen/Scripts/python.exe moe_stage1/offline_selfcheck.py --manifest-only
# 默认：清单、完整回归、两种BM的8组真实权重正确性重放；无网络/无计时
.venv-qwen/Scripts/python.exe moe_stage1/offline_selfcheck.py --output stage2_delivery/selfcheck-local.json
```

默认只写stdout；指定output时采用独占新建，文件存在即拒绝覆盖。自检不调用任何benchmark或旧audit写入函数，不下载文件，不修改验收数据。只允许正常的CUDA编译缓存写入；pytest cache禁用。首次编译可能仍需本机编译器执行权限。缺少缓存/输入时明确失败，不自动联网补齐；权重获取另用已有fetch_qwen.py，其revision、文件名与SHA256已记录。

自检会检查全部被引用的旧证据，约需读取4GB分片；这不是性能复跑。真实重放用官方正常forward、BM32/BM16输出和布局/inverse，容差不变；大模型真实分支的逐项历史验收/投影误差仍保留在原始结果和最终清单中。

## 性能复跑（独立于自检，不在冻结工作区执行）

各历史测量脚本使用固定输出目录，直接执行会覆盖该轮文件。**只在独立工作副本执行，或先完整归档对应输出目录并核对其SHA256；不要在冻结原件上默默复跑。** 副本需要已有权重缓存和输入工件；解释器可使用原隔离环境的绝对路径，无需把虚拟环境打包。

| 目的 | 性能命令 | 写入目录 |
|---|---|---|
| 通用候选三进程 | `python moe_stage1/run_round7.py` | round7_results |
| Qwen真实层原验收矩阵 | `python moe_stage1/run_qwen_layer.py` | qwen_results |
| 真实形状定位/预分段FFN | `python moe_stage1/profile_qwen_real.py` | qwen_profile_results |
| BM32/16单项实验三进程 | `python moe_stage1/run_bm_experiment.py` | bm_results |

表中python指`.venv-qwen/Scripts/python.exe`；设置HF_HOME和TRITON_CACHE_DIR与上文一致，性能测量不与测试并行。旧审计脚本可能检查旧源码/README哈希且写旧audit文件，只在对应历史副本使用；当前冻结核验使用新的offline_selfcheck，不重写历史audit。新性能运行应形成新的清单，不覆盖最终manifest。

## 最终结论边界

1. 默认PyTorch参考、原Triton基线/消融A是不同入口；不能混淆基线。
2. F相对D的8.02%–15.08%仅针对旧八组低精度形状，属于counts/offsets单项增量。
3. 官方Qwen单SparseMoeBlock相对适配器的实测包含多个既有路径变化；只对固定revision、BF16、共享存储和已测输入成立，不能全部归因于F/GEMM，T1不代表完整模型decode。
4. BM16相对BM32：T1024 event改善3.12%–6.38%，但T128/T1混合；默认BM32，不统一采用，不按T自动分派。E负结果保留且不叠加。

不同阶段、输入、运行和范围的加速比不能相乘或拼成同一次实测。双路径诊断峰值1241.98MiB allocated/1286MiB reserved只对应已测共享权重口径，不代表整个设备占用或复制方案。本阶段交付结束；进一步优化属于新目标，不再追加同类微基准门槛。

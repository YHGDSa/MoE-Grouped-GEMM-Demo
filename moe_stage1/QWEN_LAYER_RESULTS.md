# Qwen第0层SparseMoeBlock：真实权重与真实前缀验收

## 结果与范围

已实现固定revision的模型专用适配器，BF16真实权重在T=1/128/1024与T1025回退上，两类输入共八组对拍全部通过。全套回归 **357 passed / 0 failed**；其中4项是小规模合成模型预检，真实权重验收八组另外记录，不混算成pytest数量。

默认入口仍为PyTorch Permute参考。历史消融A使用Triton FFN，README已纠正二者命名；本报告的性能基线是**官方Qwen2MoeSparseMoeBlock.forward**，不是默认参考或消融A。没有新增kernel，没有叠加E，没有更改FP32 IEEE。

当前只验证单个SparseMoeBlock，计入router和共享专家，不包括attention、RMSNorm、embedding、residual、KV cache或完整模型。真实前缀生成另外执行和记账，没有与完整24层模型运行做对照。BF16是本轮真实权重dtype；FP16只做了小规模合成预检，没有把它称作真实权重验收。

## 权重与隔离环境

模型 `Qwen/Qwen1.5-MoE-A2.7B`，revision `9f55e3d9d56a29aeac19d3d38329e58e63d38f61`。只下载第一shard与5个必要config/tokenizer文件。第一shard大小 **3,999,614,664 bytes**，SHA256 **44f12f5b3d4e8eebeb55fa733e9dbbd7e119c9bf1502251638223e0dc2a926f0**，与Supervisor官方LFS元数据一致；其余七份没有下载。小文件也核对官方git-blob SHA1，并记录SHA256。

195个目标张量均实际读取并核对BF16、shape及逐张量SHA256：185个MLP张量共 **1056.23828125 MiB**，10个真实前缀张量共 **625.51953125 MiB**。三个packed专家权重hash独立复算一致。完整记录为 `qwen_results/weight_manifest.json`；下载文件在项目`.models/qwen-<revision>`，`verified_manifest.json`含大小与hash。

依赖安装在项目`.venv-qwen`，以`--system-site-packages`复用<BASE_PYTHON_ENV>的PyTorch/Triton；新依赖不写入Anaconda。固定Transformers4.40.2、safetensors0.8.0、tokenizers0.19.1；完整本地依赖锁定见 `qwen_results/isolated_requirements.txt`。`environment.json`记录解释器路径、torch实际来源及官方模型源码SHA256，固定参考源码hash为 `b4eadaf6026de8ea0dd17f86b4c83e5024663fcba676e276f643c5547c85db6d`。

## 专用适配与诊断

`adapters/qwen2_moe_layer.py`：

- 保留原gate的matmul/dtype，softmax显式FP32，FP32 Top-K和可选归一，然后把选中权重cast回hidden dtype。没有直接复用通用候选的低精度softmax路径。
- 只复用现有F/D counts策略、稳定排序、原PyTorch permute、grouped FFN及weighted merge。H2048/I1408/E60/K4，T≤1024选F；T1025的N4100按元数据选D。
- 原shared_expert和shared_expert_gate完整保留：SiLU门控MLP输出乘sigmoid门，再与路由分支相加。
- 正常forward严格返回`(output[B,S,H],router_logits[T,E])`；显式diagnose另返回FP32概率/权重、RoutingView及分支张量，inverse仅按需materialize。
- CPU pack后传GPU，原参考ModuleList的180个专家projection Parameters绑定packed张量slice，只读使用；180项storage/data_ptr/值检查全通过。router/shared模块也直接复用，没有两份GPU路由权重。这里只实测了共享存储方案，没有冒称复制方案峰值已测。

## 真实输入来源

真实输入无需完整模型：固定官方v4.40.2模块执行

`embedding → input_layernorm → layer0 eager self_attn → 加embedding residual → post_attention_layernorm`。

固定英文文本与同revision本地tokenizer产生token IDs；position IDs从0开始，无padding，官方causal mask helper，无sliding window，RoPE使用config值，BF16/eval/no_grad/autocast关闭/use_cache=False。使用的attention是官方Qwen2MoeAttention eager，预先生成hidden到CPU/磁盘，释放前缀GPU模块再验收MLP。

`prefix_manifest.json`记录全文、IDs、位置、mask/hidden/artifact hash、后端和源码/权重revision。四个`prefix_T*.safetensors`保存hidden、token IDs、position IDs与非空causal mask；审计重新tokenize、核对位置、逐项causal mask及hash。

两类输入严格区分：`real_weights/synthetic_hidden`为真实权重+seed2034随机hidden；`real_weights/real_prefix_hidden`为真实权重+上述真实前缀hidden。所有性能负载标为real-router/uncontrolled，不称uniform或Zipf。

## 正确性口径

原官方block正常forward作为基准；另用保持官方逐专家顺序的诊断重构取得原路由专家输出、加权路由分支和共享分支，并再次检查诊断最终输出对官方正常输出。该诊断重构不是独立数学证明，官方正常forward比较没有省略。

logits、FP32 probabilities、FP32选中权重、cast后权重、Top-K IDs、counts/offsets、stable sort与inverse均精确核对，八组全部一致。专家输出按flat slot标识对齐到相同排序后比较，避免将不同专家内行序直接对比。

分支和最终输出沿用既定BF16逐元素门槛：abs_error≤.03+.06*abs(reference)，报告max_abs/relative_L2/超限数。没有放宽；某些专家max_abs为.03125，但仍满足含相对项的逐元素门槛，不能把单一abs阈值误作完整判据。shared_raw/shared_gate/shared分别比较，最终normal forward也单独比较。全部超限数为0。既有外部非法ID与诊断契约回归保持通过。

## 计时与实测显存

八组按T1→128→1024→1025顺序执行；各先完成正确性与实际显存检查再计时。每个函数每轮预热10次、测20次，四轮顺序AB/BA/BA/AB，位置和有向相邻对平衡，共1280对event/同步墙钟样本。完整正常单层包括router matmul、FP32 softmax/Top-K、路由FFN、shared FFN与sigmoid门、最终加法和shape恢复；不包含下载/加载、pack、编译、诊断、前缀生成。普通计时不做分支插桩，也不计算inverse。

第一轮最后一个边界计时曾与回归执行重叠，完整保存为`results_initial_last_case_overlapped_regression.json`，**不用于最终表**。最终`results.json`由回归结束后独立重跑生成，期间没有本任务其他GPU测试并行；仍是共享WDDM桌面环境，非独占设备。clean_run.log保留实际输出，未删除首轮样本或挑选最优轮次。

前缀单独实测peak allocated **829.50 MiB**、reserved **1026 MiB**。正常MLP前向（包含常驻权重）最大allocated **1157.89 MiB**、reserved **1168 MiB**。另一个只测显存、不重复性能采样的进程同时保留官方输出、双方诊断张量和适配输出，八组最大allocated **1241.98 MiB**、reserved **1286 MiB**。后者是双路径诊断验收口径，数据在`validation_memory.json`，不是把3442MiB规划改称实测。

mem_get_info和逐次nvidia-smi快照/增量完整保存；torch峰值不包含所有驱动/context/其他进程占用，nvidia快照也不是连续采样的真实全设备峰值，二者不可混称。共享与复制权重方案没有混用预算：本次只测共享方案。全程没有OOM。

延迟结果只对本轮真实BF16层、输入和官方v4.40.2 eager参考成立；原实现逐专家循环和动态索引有明显提交/同步成本，不能将全部收益归因于GEMM或F构建。未重复三个独立进程的模型性能矩阵，不外推固定加速比或完整模型吞吐。

## 修改与复跑

新增模型适配器、固定shard获取/校验、真实前缀/参考诊断、真实层验证、显存补测和CPU审计脚本；新增4项合成适配器回归。README区分默认PyTorch与Triton消融A，设计文档纠正真实输入获取路径。已有51项历史验收快照无差异，原始manifest未覆盖；未新增kernel或修改默认入口。

从项目根目录PowerShell执行：

```powershell
# 如需重建隔离环境；不升级原Anaconda的PyTorch/Triton
<BASE_PYTHON_ENV>/python.exe -m venv --system-site-packages .venv-qwen
.venv-qwen/Scripts/python.exe -m pip install -r moe_stage1/qwen_results/isolated_requirements.txt
$env:HF_HOME='./.hf-cache'
$env:TRITON_CACHE_DIR='./.triton-cache'
.venv-qwen/Scripts/python.exe moe_stage1/fetch_qwen.py
.venv-qwen/Scripts/python.exe -m pytest moe_stage1 -q --tb=short | Tee-Object -FilePath moe_stage1/qwen_results/regression.log
# 不与回归或其他本任务GPU工作并行运行
.venv-qwen/Scripts/python.exe moe_stage1/run_qwen_layer.py
.venv-qwen/Scripts/python.exe moe_stage1/measure_qwen_validation_memory.py
.venv-qwen/Scripts/python.exe moe_stage1/audit_qwen_artifacts.py
```

审计会核对pytest实际stdout的`regression.log`。重跑会覆盖qwen_results中的当前结果；应先归档本次证据，不覆盖历史Supervisor快照。`rerun_qwen_clean.py`仅用于本次纠正初轮并行污染，正常复跑不需要调用。

## 当前限制与结案建议

可提交为**固定revision、共享GPU权重、BF16、单个SparseMoeBlock的适配验证**。真实前缀已经本地生成，但没有声称与完整24层运行对照；没有验证FP16真实权重cast、量化、训练、完整decoder、KV或其他attention后端。复制权重方案只保留历史预算，未实测。

建议保留专用适配器为显式实验入口，默认PyTorch及已验收通用候选不替换。是否提升为真实模型可选组件交由下一轮核验决定，不在本轮追加kernel或扩大融合。

## 最终实测表（ms）

中位数为四轮中位数再取中位数；均为完整正常SparseMoeBlock，不含前缀生成。

| T/输入 | 后端 | 官方event | 适配event | 官方wall | 适配wall |
|---|---|---:|---:|---:|---:|
| 1/real_weights/synthetic_hidden | F | 9.7717 | 1.0101 | 9.7945 | 1.0770 |
| 1/real_weights/real_prefix_hidden | F | 9.7764 | 0.9694 | 9.7989 | 1.0055 |
| 128/real_weights/synthetic_hidden | F | 15.2708 | 7.0324 | 15.2921 | 7.3291 |
| 128/real_weights/real_prefix_hidden | F | 13.8762 | 5.7572 | 13.8979 | 5.9399 |
| 1024/real_weights/synthetic_hidden | F | 18.3012 | 14.2676 | 18.4376 | 14.6115 |
| 1024/real_weights/real_prefix_hidden | F | 17.4615 | 11.5840 | 17.5640 | 11.9387 |
| 1025/real_weights/synthetic_hidden | D | 17.9817 | 15.0508 | 18.1203 | 15.2979 |
| 1025/real_weights/real_prefix_hidden | D | 17.8107 | 12.2670 | 17.9913 | 12.4590 |

## 分支误差（BF16）

全部逐元素超限数为0；max_abs与relative L2是不同口径。

| T/输入 | 专家max_abs | routed max_abs | shared max_abs | normal最终max_abs | normal最终relative L2 |
|---|---:|---:|---:|---:|---:|
| 1/real_weights/synthetic_hidden | 0.00195312 | 0.000244141 | 0 | 0.000488281 | 4.52276e-05 |
| 1/real_weights/real_prefix_hidden | 0.00390625 | 0.000244141 | 0 | 0.000244141 | 0.000229297 |
| 128/real_weights/synthetic_hidden | 0.000488281 | 0.000976562 | 0 | 0.00390625 | 0.000263939 |
| 128/real_weights/real_prefix_hidden | 0 | 0.000488281 | 0 | 0.000976562 | 0.000624875 |
| 1024/real_weights/synthetic_hidden | 0.0078125 | 0.00195312 | 0 | 0.015625 | 0.000855276 |
| 1024/real_weights/real_prefix_hidden | 0.03125 | 0.00390625 | 0 | 0.0078125 | 0.00239997 |
| 1025/real_weights/synthetic_hidden | 0.015625 | 0.00390625 | 0 | 0.015625 | 0.000853457 |
| 1025/real_weights/real_prefix_hidden | 0.03125 | 0.00390625 | 0 | 0.00390625 | 0.00239737 |

## 显存实测（MiB）

所有峰值含常驻权重，reserved不是其他进程占用；诊断列来自单独memory-only进程。

| T/输入 | 官方allocated/reserved | 适配allocated/reserved | 双方诊断同时保留allocated/reserved |
|---|---:|---:|---:|
| 1/real_weights/synthetic_hidden | 1065.41 / 1078.00 | 1065.45 / 1078.00 | 1064.54 / 1078.00 |
| 1/real_weights/real_prefix_hidden | 1065.41 / 1078.00 | 1065.45 / 1078.00 | 1064.54 / 1078.00 |
| 128/real_weights/synthetic_hidden | 1070.83 / 1080.00 | 1078.30 / 1080.00 | 1086.92 / 1104.00 |
| 128/real_weights/real_prefix_hidden | 1070.84 / 1080.00 | 1078.30 / 1080.00 | 1086.92 / 1104.00 |
| 1024/real_weights/synthetic_hidden | 1112.27 / 1116.00 | 1157.83 / 1162.00 | 1241.83 / 1248.00 |
| 1024/real_weights/real_prefix_hidden | 1112.15 / 1118.00 | 1157.83 / 1162.00 | 1241.83 / 1250.00 |
| 1025/real_weights/synthetic_hidden | 1112.27 / 1116.00 | 1157.89 / 1168.00 | 1241.98 / 1284.00 |
| 1025/real_weights/real_prefix_hidden | 1112.17 / 1118.00 | 1157.89 / 1168.00 | 1241.98 / 1286.00 |

## 四轮延迟与分位（ms）

p10–p90来自每实现80个原始样本，不是置信区间。

| T/输入 | 实现 | 四轮event中位数 | 四轮wall中位数 | event p10–p90 | wall p10–p90 |
|---|---|---:|---:|---:|---:|
| 1/real_weights/synthetic_hidden | official | 9.4776 / 9.8289 / 9.7145 / 9.8903 | 9.5417 / 9.8522 / 9.7369 / 10.0003 | 8.7755–10.7702 | 8.7953–10.7912 |
| 1/real_weights/synthetic_hidden | adapter | 1.0255 / 1.0245 / 0.9789 / 0.9958 | 1.1851 / 1.1005 / 1.0011 / 1.0535 | 0.8315–1.3117 | 0.9925–1.4255 |
| 1/real_weights/real_prefix_hidden | official | 9.8201 / 10.0301 / 9.7326 / 9.6015 | 9.8430 / 10.0501 / 9.7547 / 9.6888 | 9.0102–11.1063 | 9.0307–11.1280 |
| 1/real_weights/real_prefix_hidden | adapter | 0.9866 / 0.9784 / 0.9603 / 0.9601 | 1.0299 / 1.0033 / 0.9930 / 1.0077 | 0.8100–1.1387 | 0.9726–1.2255 |
| 128/real_weights/synthetic_hidden | official | 15.5008 / 15.1053 / 15.0400 / 15.4363 | 15.5216 / 15.1262 / 15.0610 / 15.4581 | 13.8589–16.9062 | 13.9782–16.9465 |
| 128/real_weights/synthetic_hidden | adapter | 6.7487 / 7.1823 / 6.8824 / 7.5971 | 6.8886 / 7.4579 / 7.2003 / 7.8334 | 6.6035–7.9145 | 6.6982–7.9944 |
| 128/real_weights/real_prefix_hidden | official | 13.4820 / 14.4267 / 13.7604 / 13.9919 | 13.5111 / 14.4548 / 13.7815 / 14.0144 | 12.9720–16.2714 | 13.0036–16.3390 |
| 128/real_weights/real_prefix_hidden | adapter | 5.7677 / 5.5675 / 5.8782 / 5.7467 | 5.9381 / 5.7851 / 5.9852 / 5.9417 | 5.3893–6.3757 | 5.4534–6.5446 |
| 1024/real_weights/synthetic_hidden | official | 18.9440 / 18.4376 / 18.0377 / 18.1647 | 18.9790 / 18.4912 / 18.3255 / 18.3840 | 17.0004–19.9988 | 17.0680–20.0415 |
| 1024/real_weights/synthetic_hidden | adapter | 14.2603 / 14.2607 / 14.3032 / 14.2745 | 14.4460 / 14.7651 / 14.6269 / 14.5961 | 13.5209–15.2023 | 13.9281–15.5167 |
| 1024/real_weights/real_prefix_hidden | official | 17.5406 / 17.6010 / 17.3824 / 17.1556 | 17.6470 / 17.9467 / 17.4809 / 17.2535 | 16.1167–19.1017 | 16.2278–19.2881 |
| 1024/real_weights/real_prefix_hidden | adapter | 11.5779 / 11.5731 / 11.5901 / 12.0724 | 11.7395 / 11.9512 / 11.9263 / 12.4201 | 10.8943–12.5235 | 11.3146–12.7537 |
| 1025/real_weights/synthetic_hidden | official | 18.3465 / 17.8007 / 18.0705 / 17.8929 | 18.6175 / 17.9242 / 18.1041 / 18.1366 | 17.0086–19.7387 | 17.1301–19.8667 |
| 1025/real_weights/synthetic_hidden | adapter | 15.0807 / 15.0210 / 14.7348 / 15.2346 | 15.3394 / 15.2565 / 15.0213 / 15.3721 | 14.2746–15.5965 | 14.3908–15.9192 |
| 1025/real_weights/real_prefix_hidden | official | 17.6993 / 17.7049 / 17.9830 / 17.9165 | 17.8221 / 17.8087 / 18.1604 / 18.2334 | 16.4884–20.5967 | 16.5258–20.6382 |
| 1025/real_weights/real_prefix_hidden | adapter | 12.2035 / 12.3305 / 12.1139 / 12.3897 | 12.3847 / 12.5656 / 12.3789 / 12.5332 | 11.3766–13.0967 | 11.4791–13.2802 |

## 实际路由counts

- 1/real_weights/synthetic_hidden (F): [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0]
- 1/real_weights/real_prefix_hidden (F): [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
- 128/real_weights/synthetic_hidden (F): [8, 5, 4, 9, 9, 0, 6, 5, 10, 2, 8, 7, 10, 8, 14, 16, 7, 10, 6, 11, 7, 10, 11, 6, 4, 8, 11, 11, 12, 9, 9, 10, 9, 0, 15, 6, 13, 1, 5, 12, 6, 12, 14, 10, 7, 0, 14, 8, 5, 9, 6, 10, 6, 14, 3, 16, 8, 8, 21, 11]
- 128/real_weights/real_prefix_hidden (F): [0, 12, 0, 6, 20, 8, 0, 0, 0, 13, 6, 14, 5, 6, 10, 0, 17, 9, 18, 8, 6, 14, 0, 6, 6, 20, 6, 6, 11, 12, 8, 6, 6, 2, 6, 18, 0, 18, 16, 19, 0, 18, 0, 18, 13, 0, 0, 12, 19, 0, 12, 11, 10, 3, 12, 28, 0, 0, 6, 12]
- 1024/real_weights/synthetic_hidden (F): [80, 56, 63, 65, 75, 4, 21, 81, 53, 63, 70, 79, 80, 70, 59, 83, 59, 74, 59, 106, 83, 72, 71, 68, 70, 71, 64, 76, 93, 95, 74, 25, 74, 13, 87, 71, 98, 6, 61, 93, 55, 78, 97, 79, 42, 4, 85, 70, 62, 98, 62, 54, 65, 78, 74, 78, 81, 74, 83, 112]
- 1024/real_weights/real_prefix_hidden (F): [0, 97, 0, 29, 191, 50, 0, 0, 0, 105, 49, 138, 4, 49, 96, 10, 151, 51, 146, 50, 49, 99, 0, 50, 48, 150, 49, 49, 83, 109, 58, 30, 49, 77, 49, 150, 0, 146, 73, 167, 0, 145, 0, 147, 99, 0, 0, 96, 147, 0, 98, 96, 92, 2, 85, 242, 0, 0, 49, 97]
- 1025/real_weights/synthetic_hidden (D): [66, 53, 71, 90, 70, 4, 29, 70, 69, 61, 67, 67, 82, 77, 77, 71, 59, 90, 71, 86, 61, 60, 82, 78, 62, 73, 77, 71, 98, 67, 69, 42, 63, 7, 69, 71, 88, 6, 58, 103, 59, 84, 92, 112, 62, 4, 97, 54, 73, 71, 74, 51, 63, 71, 58, 82, 66, 63, 119, 110]
- 1025/real_weights/real_prefix_hidden (D): [0, 97, 0, 32, 191, 50, 0, 1, 0, 108, 49, 139, 3, 49, 96, 19, 147, 51, 146, 50, 49, 99, 0, 50, 48, 153, 49, 49, 85, 112, 49, 32, 49, 66, 49, 159, 0, 146, 78, 160, 0, 145, 0, 147, 98, 0, 0, 94, 147, 0, 98, 96, 92, 1, 85, 241, 0, 0, 49, 97]
# Qwen第0层SparseMoeBlock：真实权重与真实前缀验收

## 结果与范围

已实现固定revision的模型专用适配器，BF16真实权重在T=1/128/1024与T1025回退上，两类输入共八组对拍全部通过。全套回归 **357 passed / 0 failed**；其中4项是小规模合成模型预检，真实权重验收八组另外记录，不混算成pytest数量。

默认入口仍为PyTorch Permute参考。历史消融A使用Triton FFN，README已纠正二者命名；本报告的性能基线是**官方Qwen2MoeSparseMoeBlock.forward**，不是默认参考或消融A。没有新增kernel，没有叠加E，没有更改FP32 IEEE。

当前只验证单个SparseMoeBlock，计入router和共享专家，不包括attention、RMSNorm、embedding、residual、KV cache或完整模型。真实前缀生成另外执行和记账，没有与完整24层模型运行做对照。BF16是本轮真实权重dtype；FP16只做了小规模合成预检，没有把它称作真实权重验收。

## 权重与隔离环境

模型 `Qwen/Qwen1.5-MoE-A2.7B`，revision `9f55e3d9d56a29aeac19d3d38329e58e63d38f61`。只下载第一shard与5个必要config/tokenizer文件。第一shard大小 **3,999,614,664 bytes**，SHA256 **44f12f5b3d4e8eebeb55fa733e9dbbd7e119c9bf1502251638223e0dc2a926f0**，与Supervisor官方LFS元数据一致；其余七份没有下载。小文件也核对官方git-blob SHA1，并记录SHA256。

195个目标张量均实际读取并核对BF16、shape及逐张量SHA256：185个MLP张量共 **1056.23828125 MiB**，10个真实前缀张量共 **625.51953125 MiB**。三个packed专家权重hash独立复算一致。完整记录为 `qwen_results/weight_manifest.json`；下载文件在项目`.models/qwen-<revision>`，`verified_manifest.json`含大小与hash。

依赖安装在项目`.venv-qwen`，以`--system-site-packages`复用E:/Anaconda/envs/pytorch的PyTorch/Triton；新依赖不写入Anaconda。固定Transformers4.40.2、safetensors0.8.0、tokenizers0.19.1；完整本地依赖锁定见 `qwen_results/isolated_requirements.txt`。`environment.json`记录解释器路径、torch实际来源及官方模型源码SHA256，固定参考源码hash为 `b4eadaf6026de8ea0dd17f86b4c83e5024663fcba676e276f643c5547c85db6d`。

## 专用适配与诊断

`adapters/qwen2_moe_layer.py`：

- 保留原gate的matmul/dtype，softmax显式FP32，FP32 Top-K和可选归一，然后把选中权重cast回hidden dtype。没有直接复用通用候选的低精度softmax路径。
- 只复用现有F/D counts策略、稳定排序、原PyTorch permute、grouped FFN及weighted merge。H2048/I1408/E60/K4，T≤1024选F；T1025的N4100按元数据选D。
- 原shared_expert和shared_expert_gate完整保留：SiLU门控MLP输出乘sigmoid门，再与路由分支相加。
- 正常forward严格返回`(output[B,S,H],router_logits[T,E])`；显式diagnose另返回FP32概率/权重、RoutingView及分支张量，inverse仅按需materialize。
- CPU pack后传GPU，原参考ModuleList的180个专家projection Parameters绑定packed张量slice，只读使用；180项storage/data_ptr/值检查全通过。router/shared模块也直接复用，没有两份GPU路由权重。这里只实测了共享存储方案，没有冒称复制方案峰值已测。

## 真实输入来源

真实输入无需完整模型：固定官方v4.40.2模块执行

`embedding → input_layernorm → layer0 eager self_attn → 加embedding residual → post_attention_layernorm`。

固定英文文本与同revision本地tokenizer产生token IDs；position IDs从0开始，无padding，官方causal mask helper，无sliding window，RoPE使用config值，BF16/eval/no_grad/autocast关闭/use_cache=False。使用的attention是官方Qwen2MoeAttention eager，预先生成hidden到CPU/磁盘，释放前缀GPU模块再验收MLP。

`prefix_manifest.json`记录全文、IDs、位置、mask/hidden/artifact hash、后端和源码/权重revision。四个`prefix_T*.safetensors`保存hidden、token IDs、position IDs与非空causal mask；审计重新tokenize、核对位置、逐项causal mask及hash。

两类输入严格区分：`real_weights/synthetic_hidden`为真实权重+seed2034随机hidden；`real_weights/real_prefix_hidden`为真实权重+上述真实前缀hidden。所有性能负载标为real-router/uncontrolled，不称uniform或Zipf。

## 正确性口径

原官方block正常forward作为基准；另用保持官方逐专家顺序的诊断重构取得原路由专家输出、加权路由分支和共享分支，并再次检查诊断最终输出对官方正常输出。该诊断重构不是独立数学证明，官方正常forward比较没有省略。

logits、FP32 probabilities、FP32选中权重、cast后权重、Top-K IDs、counts/offsets、stable sort与inverse均精确核对，八组全部一致。专家输出按flat slot标识对齐到相同排序后比较，避免将不同专家内行序直接对比。

分支和最终输出沿用既定BF16逐元素门槛：abs_error≤.03+.06*abs(reference)，报告max_abs/relative_L2/超限数。没有放宽；某些专家max_abs为.03125，但仍满足含相对项的逐元素门槛，不能把单一abs阈值误作完整判据。shared_raw/shared_gate/shared分别比较，最终normal forward也单独比较。全部超限数为0。既有外部非法ID与诊断契约回归保持通过。

## 计时与实测显存

八组按T1→128→1024→1025顺序执行；各先完成正确性与实际显存检查再计时。每个函数每轮预热10次、测20次，四轮顺序AB/BA/BA/AB，位置和有向相邻对平衡，共1280对event/同步墙钟样本。完整正常单层包括router matmul、FP32 softmax/Top-K、路由FFN、shared FFN与sigmoid门、最终加法和shape恢复；不包含下载/加载、pack、编译、诊断、前缀生成。普通计时不做分支插桩，也不计算inverse。

第一轮最后一个边界计时曾与回归执行重叠，完整保存为`results_initial_last_case_overlapped_regression.json`，**不用于最终表**。最终`results.json`由回归结束后独立重跑生成，期间没有本任务其他GPU测试并行；仍是共享WDDM桌面环境，非独占设备。clean_run.log保留实际输出，未删除首轮样本或挑选最优轮次。

前缀单独实测peak allocated **829.50 MiB**、reserved **1026 MiB**。正常MLP前向（包含常驻权重）最大allocated **1157.89 MiB**、reserved **1168 MiB**。另一个只测显存、不重复性能采样的进程同时保留官方输出、双方诊断张量和适配输出，八组最大allocated **1241.98 MiB**、reserved **1286 MiB**。后者是双路径诊断验收口径，数据在`validation_memory.json`，不是把3442MiB规划改称实测。

mem_get_info和逐次nvidia-smi快照/增量完整保存；torch峰值不包含所有驱动/context/其他进程占用，nvidia快照也不是连续采样的真实全设备峰值，二者不可混称。共享与复制权重方案没有混用预算：本次只测共享方案。全程没有OOM。

延迟结果只对本轮真实BF16层、输入和官方v4.40.2 eager参考成立；原实现逐专家循环和动态索引有明显提交/同步成本，不能将全部收益归因于GEMM或F构建。未重复三个独立进程的模型性能矩阵，不外推固定加速比或完整模型吞吐。

## 修改与复跑

新增模型适配器、固定shard获取/校验、真实前缀/参考诊断、真实层验证、显存补测和CPU审计脚本；新增4项合成适配器回归。README区分默认PyTorch与Triton消融A，设计文档纠正真实输入获取路径。已有51项历史验收快照无差异，原始manifest未覆盖；未新增kernel或修改默认入口。

从项目根目录PowerShell执行：

```powershell
# 如需重建隔离环境；不升级原Anaconda的PyTorch/Triton
E:/Anaconda/envs/pytorch/python.exe -m venv --system-site-packages .venv-qwen
.venv-qwen/Scripts/python.exe -m pip install -r moe_stage1/qwen_results/isolated_requirements.txt
$env:HF_HOME='D:/Agentswork/Codex/AI_infra_MOE/.hf-cache'
$env:TRITON_CACHE_DIR='D:/Agentswork/Codex/AI_infra_MOE/.triton-cache'
.venv-qwen/Scripts/python.exe moe_stage1/fetch_qwen.py
.venv-qwen/Scripts/python.exe -m pytest moe_stage1 -q --tb=short | Tee-Object -FilePath moe_stage1/qwen_results/regression.log
# 不与回归或其他本任务GPU工作并行运行
.venv-qwen/Scripts/python.exe moe_stage1/run_qwen_layer.py
.venv-qwen/Scripts/python.exe moe_stage1/measure_qwen_validation_memory.py
.venv-qwen/Scripts/python.exe moe_stage1/audit_qwen_artifacts.py
```

审计会核对pytest实际stdout的`regression.log`。重跑会覆盖qwen_results中的当前结果；应先归档本次证据，不覆盖历史Supervisor快照。`rerun_qwen_clean.py`仅用于本次纠正初轮并行污染，正常复跑不需要调用。

## 当前限制与结案建议

可提交为**固定revision、共享GPU权重、BF16、单个SparseMoeBlock的适配验证**。真实前缀已经本地生成，但没有声称与完整24层运行对照；没有验证FP16真实权重cast、量化、训练、完整decoder、KV或其他attention后端。复制权重方案只保留历史预算，未实测。

建议保留专用适配器为显式实验入口，默认PyTorch及已验收通用候选不替换。是否提升为真实模型可选组件交由下一轮核验决定，不在本轮追加kernel或扩大融合。

## 最终实测表（ms）

中位数为四轮中位数再取中位数；均为完整正常SparseMoeBlock，不含前缀生成。

| T/输入 | 后端 | 官方event | 适配event | 官方wall | 适配wall |
|---|---|---:|---:|---:|---:|
| 1/real_weights/synthetic_hidden | F | 9.7717 | 1.0101 | 9.7945 | 1.0770 |
| 1/real_weights/real_prefix_hidden | F | 9.7764 | 0.9694 | 9.7989 | 1.0055 |
| 128/real_weights/synthetic_hidden | F | 15.2708 | 7.0324 | 15.2921 | 7.3291 |
| 128/real_weights/real_prefix_hidden | F | 13.8762 | 5.7572 | 13.8979 | 5.9399 |
| 1024/real_weights/synthetic_hidden | F | 18.3012 | 14.2676 | 18.4376 | 14.6115 |
| 1024/real_weights/real_prefix_hidden | F | 17.4615 | 11.5840 | 17.5640 | 11.9387 |
| 1025/real_weights/synthetic_hidden | D | 17.9817 | 15.0508 | 18.1203 | 15.2979 |
| 1025/real_weights/real_prefix_hidden | D | 17.8107 | 12.2670 | 17.9913 | 12.4590 |

## 分支误差（BF16）

全部逐元素超限数为0；max_abs与relative L2是不同口径。

| T/输入 | 专家max_abs | routed max_abs | shared max_abs | normal最终max_abs | normal最终relative L2 |
|---|---:|---:|---:|---:|---:|
| 1/real_weights/synthetic_hidden | 0.00195312 | 0.000244141 | 0 | 0.000488281 | 4.52276e-05 |
| 1/real_weights/real_prefix_hidden | 0.00390625 | 0.000244141 | 0 | 0.000244141 | 0.000229297 |
| 128/real_weights/synthetic_hidden | 0.000488281 | 0.000976562 | 0 | 0.00390625 | 0.000263939 |
| 128/real_weights/real_prefix_hidden | 0 | 0.000488281 | 0 | 0.000976562 | 0.000624875 |
| 1024/real_weights/synthetic_hidden | 0.0078125 | 0.00195312 | 0 | 0.015625 | 0.000855276 |
| 1024/real_weights/real_prefix_hidden | 0.03125 | 0.00390625 | 0 | 0.0078125 | 0.00239997 |
| 1025/real_weights/synthetic_hidden | 0.015625 | 0.00390625 | 0 | 0.015625 | 0.000853457 |
| 1025/real_weights/real_prefix_hidden | 0.03125 | 0.00390625 | 0 | 0.00390625 | 0.00239737 |

## 显存实测（MiB）

所有峰值含常驻权重，reserved不是其他进程占用；诊断列来自单独memory-only进程。

| T/输入 | 官方allocated/reserved | 适配allocated/reserved | 双方诊断同时保留allocated/reserved |
|---|---:|---:|---:|
| 1/real_weights/synthetic_hidden | 1065.41 / 1078.00 | 1065.45 / 1078.00 | 1064.54 / 1078.00 |
| 1/real_weights/real_prefix_hidden | 1065.41 / 1078.00 | 1065.45 / 1078.00 | 1064.54 / 1078.00 |
| 128/real_weights/synthetic_hidden | 1070.83 / 1080.00 | 1078.30 / 1080.00 | 1086.92 / 1104.00 |
| 128/real_weights/real_prefix_hidden | 1070.84 / 1080.00 | 1078.30 / 1080.00 | 1086.92 / 1104.00 |
| 1024/real_weights/synthetic_hidden | 1112.27 / 1116.00 | 1157.83 / 1162.00 | 1241.83 / 1248.00 |
| 1024/real_weights/real_prefix_hidden | 1112.15 / 1118.00 | 1157.83 / 1162.00 | 1241.83 / 1250.00 |
| 1025/real_weights/synthetic_hidden | 1112.27 / 1116.00 | 1157.89 / 1168.00 | 1241.98 / 1284.00 |
| 1025/real_weights/real_prefix_hidden | 1112.17 / 1118.00 | 1157.89 / 1168.00 | 1241.98 / 1286.00 |

## 四轮延迟与分位（ms）

p10–p90来自每实现80个原始样本，不是置信区间。

| T/输入 | 实现 | 四轮event中位数 | 四轮wall中位数 | event p10–p90 | wall p10–p90 |
|---|---|---:|---:|---:|---:|
| 1/real_weights/synthetic_hidden | official | 9.4776 / 9.8289 / 9.7145 / 9.8903 | 9.5417 / 9.8522 / 9.7369 / 10.0003 | 8.7755–10.7702 | 8.7953–10.7912 |
| 1/real_weights/synthetic_hidden | adapter | 1.0255 / 1.0245 / 0.9789 / 0.9958 | 1.1851 / 1.1005 / 1.0011 / 1.0535 | 0.8315–1.3117 | 0.9925–1.4255 |
| 1/real_weights/real_prefix_hidden | official | 9.8201 / 10.0301 / 9.7326 / 9.6015 | 9.8430 / 10.0501 / 9.7547 / 9.6888 | 9.0102–11.1063 | 9.0307–11.1280 |
| 1/real_weights/real_prefix_hidden | adapter | 0.9866 / 0.9784 / 0.9603 / 0.9601 | 1.0299 / 1.0033 / 0.9930 / 1.0077 | 0.8100–1.1387 | 0.9726–1.2255 |
| 128/real_weights/synthetic_hidden | official | 15.5008 / 15.1053 / 15.0400 / 15.4363 | 15.5216 / 15.1262 / 15.0610 / 15.4581 | 13.8589–16.9062 | 13.9782–16.9465 |
| 128/real_weights/synthetic_hidden | adapter | 6.7487 / 7.1823 / 6.8824 / 7.5971 | 6.8886 / 7.4579 / 7.2003 / 7.8334 | 6.6035–7.9145 | 6.6982–7.9944 |
| 128/real_weights/real_prefix_hidden | official | 13.4820 / 14.4267 / 13.7604 / 13.9919 | 13.5111 / 14.4548 / 13.7815 / 14.0144 | 12.9720–16.2714 | 13.0036–16.3390 |
| 128/real_weights/real_prefix_hidden | adapter | 5.7677 / 5.5675 / 5.8782 / 5.7467 | 5.9381 / 5.7851 / 5.9852 / 5.9417 | 5.3893–6.3757 | 5.4534–6.5446 |
| 1024/real_weights/synthetic_hidden | official | 18.9440 / 18.4376 / 18.0377 / 18.1647 | 18.9790 / 18.4912 / 18.3255 / 18.3840 | 17.0004–19.9988 | 17.0680–20.0415 |
| 1024/real_weights/synthetic_hidden | adapter | 14.2603 / 14.2607 / 14.3032 / 14.2745 | 14.4460 / 14.7651 / 14.6269 / 14.5961 | 13.5209–15.2023 | 13.9281–15.5167 |
| 1024/real_weights/real_prefix_hidden | official | 17.5406 / 17.6010 / 17.3824 / 17.1556 | 17.6470 / 17.9467 / 17.4809 / 17.2535 | 16.1167–19.1017 | 16.2278–19.2881 |
| 1024/real_weights/real_prefix_hidden | adapter | 11.5779 / 11.5731 / 11.5901 / 12.0724 | 11.7395 / 11.9512 / 11.9263 / 12.4201 | 10.8943–12.5235 | 11.3146–12.7537 |
| 1025/real_weights/synthetic_hidden | official | 18.3465 / 17.8007 / 18.0705 / 17.8929 | 18.6175 / 17.9242 / 18.1041 / 18.1366 | 17.0086–19.7387 | 17.1301–19.8667 |
| 1025/real_weights/synthetic_hidden | adapter | 15.0807 / 15.0210 / 14.7348 / 15.2346 | 15.3394 / 15.2565 / 15.0213 / 15.3721 | 14.2746–15.5965 | 14.3908–15.9192 |
| 1025/real_weights/real_prefix_hidden | official | 17.6993 / 17.7049 / 17.9830 / 17.9165 | 17.8221 / 17.8087 / 18.1604 / 18.2334 | 16.4884–20.5967 | 16.5258–20.6382 |
| 1025/real_weights/real_prefix_hidden | adapter | 12.2035 / 12.3305 / 12.1139 / 12.3897 | 12.3847 / 12.5656 / 12.3789 / 12.5332 | 11.3766–13.0967 | 11.4791–13.2802 |

## 实际路由counts

- 1/real_weights/synthetic_hidden (F): [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0]
- 1/real_weights/real_prefix_hidden (F): [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
- 128/real_weights/synthetic_hidden (F): [8, 5, 4, 9, 9, 0, 6, 5, 10, 2, 8, 7, 10, 8, 14, 16, 7, 10, 6, 11, 7, 10, 11, 6, 4, 8, 11, 11, 12, 9, 9, 10, 9, 0, 15, 6, 13, 1, 5, 12, 6, 12, 14, 10, 7, 0, 14, 8, 5, 9, 6, 10, 6, 14, 3, 16, 8, 8, 21, 11]
- 128/real_weights/real_prefix_hidden (F): [0, 12, 0, 6, 20, 8, 0, 0, 0, 13, 6, 14, 5, 6, 10, 0, 17, 9, 18, 8, 6, 14, 0, 6, 6, 20, 6, 6, 11, 12, 8, 6, 6, 2, 6, 18, 0, 18, 16, 19, 0, 18, 0, 18, 13, 0, 0, 12, 19, 0, 12, 11, 10, 3, 12, 28, 0, 0, 6, 12]
- 1024/real_weights/synthetic_hidden (F): [80, 56, 63, 65, 75, 4, 21, 81, 53, 63, 70, 79, 80, 70, 59, 83, 59, 74, 59, 106, 83, 72, 71, 68, 70, 71, 64, 76, 93, 95, 74, 25, 74, 13, 87, 71, 98, 6, 61, 93, 55, 78, 97, 79, 42, 4, 85, 70, 62, 98, 62, 54, 65, 78, 74, 78, 81, 74, 83, 112]
- 1024/real_weights/real_prefix_hidden (F): [0, 97, 0, 29, 191, 50, 0, 0, 0, 105, 49, 138, 4, 49, 96, 10, 151, 51, 146, 50, 49, 99, 0, 50, 48, 150, 49, 49, 83, 109, 58, 30, 49, 77, 49, 150, 0, 146, 73, 167, 0, 145, 0, 147, 99, 0, 0, 96, 147, 0, 98, 96, 92, 2, 85, 242, 0, 0, 49, 97]
- 1025/real_weights/synthetic_hidden (D): [66, 53, 71, 90, 70, 4, 29, 70, 69, 61, 67, 67, 82, 77, 77, 71, 59, 90, 71, 86, 61, 60, 82, 78, 62, 73, 77, 71, 98, 67, 69, 42, 63, 7, 69, 71, 88, 6, 58, 103, 59, 84, 92, 112, 62, 4, 97, 54, 73, 71, 74, 51, 63, 71, 58, 82, 66, 63, 119, 110]
- 1025/real_weights/real_prefix_hidden (D): [0, 97, 0, 32, 191, 50, 0, 1, 0, 108, 49, 139, 3, 49, 96, 19, 147, 51, 146, 50, 49, 99, 0, 50, 48, 153, 49, 49, 85, 112, 49, 32, 49, 66, 49, 159, 0, 146, 78, 160, 0, 145, 0, 147, 98, 0, 0, 94, 147, 0, 98, 96, 92, 1, 85, 241, 0, 0, 49, 97]

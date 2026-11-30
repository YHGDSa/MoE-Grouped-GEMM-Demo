# BM32→16：真实Qwen单因素实验

## 判断

**结果混合，保留BM32默认及基线，不自动增加按T分派。** BM16仅保留为显式实验选择和可核验数据，不升级已交付入口。

- T1024：三个进程正常整层event改善3.12%/6.38%/4.56%，同步墙钟改善2.44%/5.87%/4.42%，方向一致。
- T128：整层event改善-0.15%/-1.29%/+8.84%，两个进程回退；墙钟也是混合方向。
- T1：event约-1.36%/+0.92%/+0.07%，墙钟方向不一致，没有可靠收益。

这不构成整个BF16层范围采用BM16的证据。T1024可作为候选范围线索提交评审，本轮不据此实现形状heuristic，也不叠加其他tile、融合或调度优化。三进程仍在同一RTX4060/WDDM桌面会话，非跨设备或跨日期结论。

## 唯一变更和默认行为

新增 `moe/bm_experiment.py` 复用**完全未修改**的 `_linear` JIT主体。显式projection/ffn选择bm=32或16；gate/up/down统一使用同一BM；row grid由同一个BM算 `N//BM+E`。BN64、BK32、warps4、stages3、IEEE输入精度/FP32累加固定，没有autotune。每次真实投影都取得编译元数据；还用旧式无显式options的原kernel调用验证实际隐式值也是4/3。

模型适配器只扩展keyword-only `expert_ffn`依赖注入，默认仍为旧grouped_expert_ffn；正常forward算法只将原调用换为该函数引用。实验两侧都注入同一新wrapper的bm32/bm16 partial，避免wrapper与参数检查的差异混入BM增量；并额外对拍显式32与原默认forward。没有global monkeypatch。

历史适配器源码在 `bm_results/accepted_adapter_source.py.txt` 单独保存，其SHA256与旧交付快照一致；原manifest及旧数据未覆盖。旧交付39项中只有已声明的适配器注入接口文件发生变化，kernel/F/其他组件不变。默认PyTorch参考、Triton消融A、通用候选及Qwen默认BM32都未切换到16。

## 正确性

完整回归 **366 passed in 24.41s，0失败**（bm_regression.log）；新增9项覆盖FP32/FP16/BF16、N0/1/35、空专家、非整除H37/I73，投影与FFN对PyTorch参考。误差标准不变。

真实BF16权重和两类冻结输入：T1/128/1024/1025 × 合成hidden/真实前缀hidden，共8组，在worker0逐项核对gate/up/down投影、FFN、正常模型层。每投影16对32、16对预分段PyTorch；完整FFN16对32与PyTorch；完整层16对32与官方正常forward；显式32另对原默认32。所有现有BF16门槛(.03/.06)下超限数为0，没有放宽。三进程普通层再次对拍。布局共同字段和显式inverse精确相同。

T1025 N4100实际选择D；T≤1024选择F，BM选择与F/D策略独立。counts、排序、permute、共享分支、cast顺序及weighted merge完全不变。E未叠加。正常forward仍返回原(output,router_logits)，诊断类型与按需inverse不变。

## 样本与范围

三个独立worker依次加载同一固定revision/真实共享权重，使用已有真实前缀T1/128/1024。各配置比较layer32/layer16/ffn32/ffn16四函数，四轮Williams完整平衡位置与有向相邻对；每函数每轮10次预热、20个event/同步墙钟样本，共2880对，全部原始样本保留。正确性、编译、profile、资源查询与显存查询不进入普通计时，回归完成后才运行测量。

完整层包含router matmul、FP32 softmax/Top-K、F、布局、专家FFN、shared MLP和门控、最终加法/shape恢复；均为real-router/uncontrolled。FFN分支从相同现成x_perm/offsets起步，包含三次投影/激活/分配，排除路由和共享分支。FFN预备输入会在整层测量时保留，不在每轮重建；两侧相同。峰值表含这份额外预备输入与常驻共享权重，不能直接当作上一阶段不同口径峰值的增量。

每次计时前device同步不计墙钟，墙钟包含event记录、函数及末尾event同步；event包含CPU提交空隙。三个PID、输入hash、counts、精度与计时顺序独立核对。局部分支差不能机械从普通层延迟扣除，不由逻辑行tile有效率推定提速。

## grid、编译资源与时间线

T128行grid上界76→92；T1024为188→316，增加约68.1%。有用row tiles和逻辑有效率根据实际counts记录，后者不是硬件occupancy。三次投影的BN/BK相同，但列grid随输出维度（I1408或H2048）本来不同，未在BM实验中改变。

每种真实输入/T都保存每投影的actual num_warps/num_stages、registers/thread和shared bytes。空输入回归不会launch，真实输入均有编译资源。资源只能说明编译结果，不单独证明SM occupancy或吞吐。

T128/1024额外三次投影profile，CPU user_annotation→runtime/driver correlation→实际GPU kernel一一对应，分别报告gate/up/down GPU时长。构造down激活在标注外，不将gate/up重复计算算作down成本。profile不进入普通延迟，不能将其均值和普通独立中位数机械相加。

## 保留/放弃建议

不采用BM16作为统一默认；保留实验入口与数据供核验，不继续调参追求全范围正结果。T1024具有三进程同向整层收益，T128/T1不稳定，因此先按混合结果提交，不自动为各投影择优，不自动按T分派。是否保留某个适用范围候选或收尾，由下一次评审决定。

## 复跑

```powershell
$env:HF_HOME='D:/Agentswork/Codex/AI_infra_MOE/.hf-cache'
$env:TRITON_CACHE_DIR='D:/Agentswork/Codex/AI_infra_MOE/.triton-cache'
.venv-qwen/Scripts/python.exe -m pytest moe_stage1 -q --tb=short | Tee-Object -FilePath moe_stage1/bm_regression.log
# 不与测试或其他GPU任务并行
.venv-qwen/Scripts/python.exe moe_stage1/run_bm_experiment.py
.venv-qwen/Scripts/python.exe moe_stage1/audit_bm_experiment.py
.venv-qwen/Scripts/python.exe moe_stage1/bm_report_tables.py
```

显式模型选择示例：

```python
from functools import partial
from adapters.qwen2_moe_layer import QwenLayerAdapter
from moe.bm_experiment import ffn
# reference与packed权重使用原pack_and_share获取，保持共享，不重新复制
experimental = QwenLayerAdapter(reference, gate, up, down,
    expert_ffn=partial(ffn, bm=16)).eval()
with torch.no_grad():
    output, logits = experimental(hidden)
```

原始默认构造不传expert_ffn，仍用原BM32。benchmark只改bm显式值，不在入口中检查T来择优。结果在bm_results，历史qwen_results/qwen_profile_results未覆盖。重跑本轮会覆盖bm_results，应先归档。审计核对3 PID、2880对样本、真实误差、grid/编译固定项、trace关联与源码差异。

## 三进程增量结果（ms）

每个值为四轮中位数再取中位数；正百分比表示BM16改善。

| T/PID | FFN BM32→16 event | layer BM32→16 event | layer BM32→16 wall | layer event改善 |
|---|---:|---:|---:|---:|
| 1/41308 | 0.3642→0.3450 | 0.9574→0.9704 | 0.9946→1.0178 | -1.36% |
| 128/41308 | 4.9774→5.1615 | 5.9346→5.9434 | 5.9920→6.0073 | -0.15% |
| 1024/41308 | 8.2059→7.5293 | 12.3783→11.9926 | 12.4744→12.1704 | 3.12% |
| 1/38228 | 0.3637→0.3452 | 0.9670→0.9581 | 1.0027→0.9920 | 0.92% |
| 128/38228 | 5.0276→4.7716 | 5.9254→6.0015 | 6.0313→6.0640 | -1.29% |
| 1024/38228 | 8.1996→8.1545 | 12.2073→11.4283 | 12.2830→11.5623 | 6.38% |
| 1/41184 | 0.3684→0.3479 | 0.9893→0.9886 | 1.0343→1.0394 | 0.07% |
| 128/41184 | 4.9571→4.8957 | 6.3951→5.8300 | 6.4579→5.9051 | 8.84% |
| 1024/41184 | 7.8002→7.7429 | 11.9521→11.4067 | 12.0282→11.4967 | 4.56% |

## 真实GPU投影时长（ms，三次trace均值）

| T | BM | gate | up | down |
|---|---:|---:|---:|---:|
| 128 | 32 | 1.6976 | 1.7400 | 1.7587 |
| 128 | 16 | 1.6849 | 1.7459 | 2.3195 |
| 1024 | 32 | 2.7464 | 2.9291 | 2.0582 |
| 1024 | 16 | 2.3262 | 2.8194 | 2.4194 |

## 编译资源（真实前缀，gate/up同shape）

| T | 投影 | BM | grid | warps/stages | registers/thread | shared bytes |
|---|---|---:|---|---|---:|---:|
| 1 | gate | 32 | [60, 22] | 4/3 | 56 | 12288 |
| 1 | gate | 16 | [60, 22] | 4/3 | 56 | 10240 |
| 1 | up | 32 | [60, 22] | 4/3 | 56 | 12288 |
| 1 | up | 16 | [60, 22] | 4/3 | 56 | 10240 |
| 1 | down | 32 | [60, 32] | 4/3 | 64 | 12288 |
| 1 | down | 16 | [60, 32] | 4/3 | 60 | 10240 |
| 128 | gate | 32 | [76, 22] | 4/3 | 56 | 12288 |
| 128 | gate | 16 | [92, 22] | 4/3 | 56 | 10240 |
| 128 | up | 32 | [76, 22] | 4/3 | 56 | 12288 |
| 128 | up | 16 | [92, 22] | 4/3 | 56 | 10240 |
| 128 | down | 32 | [76, 32] | 4/3 | 64 | 12288 |
| 128 | down | 16 | [92, 32] | 4/3 | 60 | 10240 |
| 1024 | gate | 32 | [188, 22] | 4/3 | 56 | 12288 |
| 1024 | gate | 16 | [316, 22] | 4/3 | 56 | 10240 |
| 1024 | up | 32 | [188, 22] | 4/3 | 56 | 12288 |
| 1024 | up | 16 | [316, 22] | 4/3 | 56 | 10240 |
| 1024 | down | 32 | [188, 32] | 4/3 | 64 | 12288 |
| 1024 | down | 16 | [316, 32] | 4/3 | 60 | 10240 |
| 1025 | gate | 32 | [188, 22] | 4/3 | 56 | 12288 |
| 1025 | gate | 16 | [316, 22] | 4/3 | 56 | 10240 |
| 1025 | up | 32 | [188, 22] | 4/3 | 56 | 12288 |
| 1025 | up | 16 | [316, 22] | 4/3 | 56 | 10240 |
| 1025 | down | 32 | [188, 32] | 4/3 | 64 | 12288 |
| 1025 | down | 16 | [316, 32] | 4/3 | 60 | 10240 |

## 普通整层峰值allocated/reserved（MiB，含常驻权重及预备FFN输入）

| T/PID | BM32 | BM16 |
|---|---:|---:|
| 1/41308 | 1064.47 / 1078.00 | 1064.47 / 1078.00 |
| 128/41308 | 1078.68 / 1100.00 | 1078.68 / 1100.00 |
| 1024/41308 | 1172.90 / 1190.00 | 1172.90 / 1190.00 |
| 1/38228 | 1064.47 / 1078.00 | 1064.47 / 1078.00 |
| 128/38228 | 1078.68 / 1100.00 | 1078.68 / 1100.00 |
| 1024/38228 | 1172.90 / 1190.00 | 1172.90 / 1190.00 |
| 1/41184 | 1064.47 / 1078.00 | 1064.47 / 1078.00 |
| 128/41184 | 1078.68 / 1100.00 | 1078.68 / 1100.00 |
| 1024/41184 | 1172.90 / 1190.00 | 1172.90 / 1190.00 |

## 四轮中位数与原始分位（ms）

| T/PID | 范围 | 四轮event | 四轮wall | event p10–p90 | wall p10–p90 |
|---|---|---:|---:|---:|---:|
| 1/41308 | layer32 | 0.9748 / 0.9557 / 0.9444 / 0.9590 | 1.0056 / 0.9855 / 0.9935 / 0.9957 | 0.9247–1.2376 | 0.9554–1.3786 |
| 1/41308 | layer16 | 0.9488 / 1.1061 / 0.9824 / 0.9584 | 1.0145 / 1.1427 / 1.0210 / 0.9898 | 0.9103–1.4643 | 0.9497–1.5603 |
| 1/41308 | ffn32 | 0.3644 / 0.3758 / 0.3640 / 0.3594 | 0.4030 / 0.4298 / 0.3920 / 0.3838 | 0.3550–0.4014 | 0.3813–0.6080 |
| 1/41308 | ffn16 | 0.3455 / 0.3445 / 0.3751 / 0.3434 | 0.3804 / 0.3734 / 0.4962 / 0.3719 | 0.3308–0.4589 | 0.3643–0.7071 |
| 128/41308 | layer32 | 6.0775 / 6.3624 / 5.7917 / 5.7344 | 6.1403 / 6.4505 / 5.8437 / 5.7813 | 5.5060–7.7463 | 5.5591–7.7899 |
| 128/41308 | layer16 | 5.8817 / 6.0050 / 6.1536 / 5.7055 | 5.9444 / 6.0701 / 6.2760 / 5.7553 | 5.3811–7.5448 | 5.4535–7.6234 |
| 128/41308 | ffn32 | 5.0458 / 4.9090 / 5.7431 / 4.8896 | 5.1004 / 4.9657 / 5.8841 / 4.9535 | 4.6592–6.0976 | 4.7059–6.3820 |
| 128/41308 | ffn16 | 4.8825 / 5.4405 / 5.4815 / 4.7083 | 5.0192 / 5.5234 / 5.5996 / 4.7669 | 4.5393–6.5577 | 4.5865–6.6350 |
| 1024/41308 | layer32 | 12.1056 / 12.0993 / 12.6510 / 12.7955 | 12.1781 / 12.2195 / 12.7293 / 12.8794 | 11.0096–14.1620 | 11.0748–14.2543 |
| 1024/41308 | layer16 | 11.7753 / 12.9400 / 12.2099 / 11.2221 | 11.8713 / 13.0432 / 12.4694 / 11.2950 | 10.7650–13.3299 | 10.8499–13.3998 |
| 1024/41308 | ffn32 | 8.2108 / 8.2009 / 8.1566 / 9.4069 | 8.2903 / 8.3957 / 8.2246 / 9.5199 | 7.4519–9.9441 | 7.5163–10.0974 |
| 1024/41308 | ffn16 | 7.7542 / 7.5217 / 7.5185 / 7.5370 | 7.8574 / 7.6483 / 7.6000 / 7.6156 | 6.8638–9.2782 | 6.9143–9.3491 |
| 1/38228 | layer32 | 0.9580 / 0.9602 / 0.9754 / 0.9737 | 0.9947 / 0.9981 / 1.0072 / 1.0260 | 0.9259–1.4459 | 0.9659–1.4916 |
| 1/38228 | layer16 | 1.0729 / 0.9503 / 0.9569 / 0.9593 | 1.2075 / 0.9784 / 0.9931 / 0.9909 | 0.9215–1.2790 | 0.9519–1.3165 |
| 1/38228 | ffn32 | 0.3614 / 0.3743 / 0.3649 / 0.3625 | 0.3897 / 0.4852 / 0.3895 / 0.3884 | 0.3560–0.4332 | 0.3817–0.5657 |
| 1/38228 | ffn16 | 0.3441 / 0.3449 / 0.3480 / 0.3456 | 0.3732 / 0.4152 / 0.3736 / 0.3696 | 0.3357–0.3840 | 0.3637–0.5081 |
| 128/38228 | layer32 | 5.8163 / 6.4108 / 5.7701 / 6.0344 | 5.9122 / 6.5063 / 5.8321 / 6.1503 | 5.4036–7.5899 | 5.4879–7.6528 |
| 128/38228 | layer16 | 5.6145 / 6.3001 / 5.9221 / 6.0809 | 5.6689 / 6.3889 / 5.9778 / 6.1503 | 5.3719–7.4711 | 5.4459–7.5278 |
| 128/38228 | ffn32 | 4.8927 / 5.3990 / 4.8854 / 5.1625 | 4.9644 / 5.4734 / 5.0135 / 5.2128 | 4.6455–6.3960 | 4.7005–6.4543 |
| 128/38228 | ffn16 | 4.6759 / 4.7326 / 4.8105 / 4.9839 | 4.7574 / 4.7801 / 4.8758 / 5.0309 | 4.5021–6.4287 | 4.5722–6.6978 |
| 1024/38228 | layer32 | 12.3120 / 12.1027 / 12.0509 / 12.8482 | 12.3852 / 12.1809 / 12.1284 / 13.0371 | 11.0692–13.8373 | 11.1330–13.9437 |
| 1024/38228 | layer16 | 11.6306 / 11.2261 / 11.7601 / 11.1247 | 11.8638 / 11.2815 / 11.8431 / 11.2127 | 10.3218–13.2372 | 10.4210–13.3064 |
| 1024/38228 | ffn32 | 8.4966 / 7.9484 / 8.1716 / 8.2277 | 8.8190 / 8.0117 / 8.2289 / 8.2996 | 7.3521–9.7227 | 7.4174–9.8172 |
| 1024/38228 | ffn16 | 8.4392 / 7.8698 / 7.7278 / 8.6061 | 8.5487 / 7.9473 / 7.7930 / 8.7292 | 6.8729–9.1360 | 6.9881–9.2694 |
| 1/41184 | layer32 | 1.1268 / 0.9941 / 0.9844 / 0.9805 | 1.1820 / 1.0436 / 1.0250 / 1.0190 | 0.9380–1.5944 | 0.9823–1.6601 |
| 1/41184 | layer16 | 1.1976 / 0.9871 / 0.9420 / 0.9900 | 1.2569 / 1.0604 / 0.9795 / 1.0183 | 0.9196–1.5852 | 0.9518–1.6507 |
| 1/41184 | ffn32 | 0.3662 / 0.3784 / 0.3646 / 0.3705 | 0.4005 / 0.4415 / 0.3966 / 0.4043 | 0.3574–0.4352 | 0.3854–0.5402 |
| 1/41184 | ffn16 | 0.3552 / 0.3482 / 0.3455 / 0.3476 | 0.4300 / 0.3880 / 0.3762 / 0.3774 | 0.3389–0.4168 | 0.3647–0.5426 |
| 128/41184 | layer32 | 5.8767 / 6.3447 / 6.4455 / 6.9084 | 5.9554 / 6.4104 / 6.5053 / 7.0497 | 5.4762–7.6316 | 5.5205–7.7159 |
| 128/41184 | layer16 | 5.9073 / 5.6330 / 6.2795 / 5.7527 | 5.9690 / 5.6843 / 6.3417 / 5.8413 | 5.3186–7.4885 | 5.3712–7.5408 |
| 128/41184 | ffn32 | 5.0242 / 4.8276 / 4.8900 / 5.4195 | 5.0985 / 4.9148 / 4.9371 / 5.5452 | 4.6121–6.6775 | 4.6585–6.7530 |
| 128/41184 | ffn16 | 4.8128 / 4.9786 / 4.7488 / 5.2879 | 4.9343 / 5.0371 / 4.8623 / 5.3483 | 4.5086–6.4614 | 4.5735–6.5352 |
| 1024/41184 | layer32 | 11.4780 / 12.2900 / 12.2320 / 11.6721 | 11.6669 / 12.3595 / 12.3043 / 11.7521 | 10.8132–13.9909 | 10.9183–14.0715 |
| 1024/41184 | layer16 | 11.3654 / 11.4481 / 11.9679 / 11.3183 | 11.4517 / 11.5416 / 12.0349 / 11.3904 | 10.4743–13.3345 | 10.5228–13.4200 |
| 1024/41184 | ffn32 | 7.8633 / 7.7372 / 8.5606 / 7.7107 | 7.9366 / 7.8035 / 8.7432 / 7.7765 | 7.3175–10.0362 | 7.3813–10.1334 |
| 1024/41184 | ffn16 | 7.4936 / 8.9091 / 7.9921 / 7.1096 | 7.5630 / 9.0083 / 8.0532 / 7.2980 | 6.8227–9.2447 | 6.8853–9.3101 |

## 正确性、counts与grid

- T1/real_weights/synthetic_hidden，F，errors={'full16_vs32': {'max_abs': 0.0, 'relative_l2': 0.0, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'full16_vs_official': {'max_abs': 0.00048828125, 'relative_l2': 4.52275886128478e-05, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'explicit32_vs_default': {'max_abs': 0.0, 'relative_l2': 0.0, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'gate_16_vs32': {'max_abs': 0.0, 'relative_l2': 0.0, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'gate_16_vs_torch': {'max_abs': 0.00390625, 'relative_l2': 7.113657914499556e-05, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'up_16_vs32': {'max_abs': 0.0, 'relative_l2': 0.0, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'up_16_vs_torch': {'max_abs': 0.001953125, 'relative_l2': 3.575279328231083e-05, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'down_16_vs32': {'max_abs': 0.0, 'relative_l2': 0.0, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'down_16_vs_torch': {'max_abs': 9.5367431640625e-07, 'relative_l2': 6.815156142704493e-08, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'FFN16_vs32': {'max_abs': 0.0, 'relative_l2': 0.0, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'FFN16_vs_torch': {'max_abs': 0.001953125, 'relative_l2': 0.0002101029452917724, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}}
- T1/real_weights/real_prefix_hidden，F，errors={'full16_vs32': {'max_abs': 0.0, 'relative_l2': 0.0, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'full16_vs_official': {'max_abs': 0.000244140625, 'relative_l2': 0.00022929690374159624, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'explicit32_vs_default': {'max_abs': 0.0, 'relative_l2': 0.0, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'gate_16_vs32': {'max_abs': 0.0, 'relative_l2': 0.0, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'gate_16_vs_torch': {'max_abs': 0.00390625, 'relative_l2': 0.00013350278742238126, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'up_16_vs32': {'max_abs': 0.0, 'relative_l2': 0.0, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'up_16_vs_torch': {'max_abs': 0.00390625, 'relative_l2': 0.00018875740551148646, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'down_16_vs32': {'max_abs': 0.0, 'relative_l2': 0.0, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'down_16_vs_torch': {'max_abs': 6.103515625e-05, 'relative_l2': 1.9192104810295343e-06, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'FFN16_vs32': {'max_abs': 0.0, 'relative_l2': 0.0, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'FFN16_vs_torch': {'max_abs': 0.00390625, 'relative_l2': 0.00023677237871697537, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}}
- T128/real_weights/synthetic_hidden，F，errors={'full16_vs32': {'max_abs': 0.00390625, 'relative_l2': 0.00017215762102137488, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'full16_vs_official': {'max_abs': 0.0078125, 'relative_l2': 0.0002770427216560898, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'explicit32_vs_default': {'max_abs': 0.00390625, 'relative_l2': 0.0001740736155508862, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'gate_16_vs32': {'max_abs': 0.0, 'relative_l2': 0.0, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'gate_16_vs_torch': {'max_abs': 0.0009765625, 'relative_l2': 2.1755957631431125e-06, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'up_16_vs32': {'max_abs': 0.0, 'relative_l2': 0.0, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'up_16_vs_torch': {'max_abs': 1.9073486328125e-06, 'relative_l2': 3.491915339379493e-09, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'down_16_vs32': {'max_abs': 0.0, 'relative_l2': 0.0, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'down_16_vs_torch': {'max_abs': 7.62939453125e-06, 'relative_l2': 4.1894264504784285e-08, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'FFN16_vs32': {'max_abs': 0.0, 'relative_l2': 0.0, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'FFN16_vs_torch': {'max_abs': 0.00048828125, 'relative_l2': 3.503363061357017e-06, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}}
- T128/real_weights/real_prefix_hidden，F，errors={'full16_vs32': {'max_abs': 0.0009765625, 'relative_l2': 0.0004128735546184181, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'full16_vs_official': {'max_abs': 0.0009765625, 'relative_l2': 0.000638452265953292, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'explicit32_vs_default': {'max_abs': 0.00048828125, 'relative_l2': 0.0004052518192709384, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'gate_16_vs32': {'max_abs': 0.0, 'relative_l2': 0.0, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'gate_16_vs_torch': {'max_abs': 0.0, 'relative_l2': 0.0, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'up_16_vs32': {'max_abs': 0.0, 'relative_l2': 0.0, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'up_16_vs_torch': {'max_abs': 0.0, 'relative_l2': 0.0, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'down_16_vs32': {'max_abs': 0.0, 'relative_l2': 0.0, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'down_16_vs_torch': {'max_abs': 0.0, 'relative_l2': 0.0, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'FFN16_vs32': {'max_abs': 0.0, 'relative_l2': 0.0, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'FFN16_vs_torch': {'max_abs': 0.0, 'relative_l2': 0.0, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}}
- T1024/real_weights/synthetic_hidden，F，errors={'full16_vs32': {'max_abs': 0.00390625, 'relative_l2': 9.915409828510935e-05, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'full16_vs_official': {'max_abs': 0.015625, 'relative_l2': 0.0008544280320238248, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'explicit32_vs_default': {'max_abs': 0.00390625, 'relative_l2': 7.413376199266253e-05, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'gate_16_vs32': {'max_abs': 0.0, 'relative_l2': 0.0, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'gate_16_vs_torch': {'max_abs': 0.0, 'relative_l2': 0.0, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'up_16_vs32': {'max_abs': 0.0, 'relative_l2': 0.0, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'up_16_vs_torch': {'max_abs': 0.0, 'relative_l2': 0.0, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'down_16_vs32': {'max_abs': 0.0, 'relative_l2': 0.0, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'down_16_vs_torch': {'max_abs': 0.0078125, 'relative_l2': 0.0023960581433892705, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'FFN16_vs32': {'max_abs': 0.0, 'relative_l2': 0.0, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'FFN16_vs_torch': {'max_abs': 0.0078125, 'relative_l2': 0.0023960581433892705, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}}
- T1024/real_weights/real_prefix_hidden，F，errors={'full16_vs32': {'max_abs': 0.00048828125, 'relative_l2': 0.0002355615825357283, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'full16_vs_official': {'max_abs': 0.0078125, 'relative_l2': 0.0024040762202047587, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'explicit32_vs_default': {'max_abs': 0.00048828125, 'relative_l2': 0.00023195897504003243, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'gate_16_vs32': {'max_abs': 0.0, 'relative_l2': 0.0, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'gate_16_vs_torch': {'max_abs': 0.015625, 'relative_l2': 0.0017984488094907262, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'up_16_vs32': {'max_abs': 0.0, 'relative_l2': 0.0, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'up_16_vs_torch': {'max_abs': 0.015625, 'relative_l2': 0.0018305091223247323, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'down_16_vs32': {'max_abs': 0.0, 'relative_l2': 0.0, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'down_16_vs_torch': {'max_abs': 0.03125, 'relative_l2': 0.0017290981386624072, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'FFN16_vs32': {'max_abs': 0.0, 'relative_l2': 0.0, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'FFN16_vs_torch': {'max_abs': 0.03125, 'relative_l2': 0.0033268496258968975, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}}
- T1025/real_weights/synthetic_hidden，D，errors={'full16_vs32': {'max_abs': 0.0078125, 'relative_l2': 9.868008203454583e-05, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'full16_vs_official': {'max_abs': 0.015625, 'relative_l2': 0.0008530101345885033, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'explicit32_vs_default': {'max_abs': 0.0078125, 'relative_l2': 9.327159345047471e-05, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'gate_16_vs32': {'max_abs': 0.0, 'relative_l2': 0.0, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'gate_16_vs_torch': {'max_abs': 0.0, 'relative_l2': 0.0, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'up_16_vs32': {'max_abs': 0.0, 'relative_l2': 0.0, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'up_16_vs_torch': {'max_abs': 0.0, 'relative_l2': 0.0, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'down_16_vs32': {'max_abs': 0.0, 'relative_l2': 0.0, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'down_16_vs_torch': {'max_abs': 0.015625, 'relative_l2': 0.0023486020396195316, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'FFN16_vs32': {'max_abs': 0.0, 'relative_l2': 0.0, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'FFN16_vs_torch': {'max_abs': 0.015625, 'relative_l2': 0.0023486020396195316, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}}
- T1025/real_weights/real_prefix_hidden，D，errors={'full16_vs32': {'max_abs': 0.0009765625, 'relative_l2': 0.00024334104808232913, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'full16_vs_official': {'max_abs': 0.00390625, 'relative_l2': 0.002396096864942545, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'explicit32_vs_default': {'max_abs': 0.0009765625, 'relative_l2': 0.00031740730016698173, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'gate_16_vs32': {'max_abs': 0.0, 'relative_l2': 0.0, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'gate_16_vs_torch': {'max_abs': 0.015625, 'relative_l2': 0.001794839232533522, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'up_16_vs32': {'max_abs': 0.0, 'relative_l2': 0.0, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'up_16_vs_torch': {'max_abs': 0.015625, 'relative_l2': 0.0018270390605396, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'down_16_vs32': {'max_abs': 0.0, 'relative_l2': 0.0, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'down_16_vs_torch': {'max_abs': 0.03125, 'relative_l2': 0.0017439207089788352, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'FFN16_vs32': {'max_abs': 0.0, 'relative_l2': 0.0, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}, 'FFN16_vs_torch': {'max_abs': 0.03125, 'relative_l2': 0.0033008616805291578, 'violations': 0, 'atol': 0.03, 'rtol': 0.06}}
- T1: counts=[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]; grid={'32': 60, '16': 60}; logical_efficiency={'32': 0.03125, '16': 0.0625}
- T128: counts=[0, 12, 0, 6, 20, 8, 0, 0, 0, 13, 6, 14, 5, 6, 10, 0, 17, 9, 18, 8, 6, 14, 0, 6, 6, 20, 6, 6, 11, 12, 8, 6, 6, 2, 6, 18, 0, 18, 16, 19, 0, 18, 0, 18, 13, 0, 0, 12, 19, 0, 12, 11, 10, 3, 12, 28, 0, 0, 6, 12]; grid={'32': 76, '16': 92}; logical_efficiency={'32': 0.35555555555555557, '16': 0.5714285714285714}
- T1024: counts=[0, 97, 0, 29, 191, 50, 0, 0, 0, 105, 49, 138, 4, 49, 96, 10, 151, 51, 146, 50, 49, 99, 0, 50, 48, 150, 49, 49, 83, 109, 58, 30, 49, 77, 49, 150, 0, 146, 73, 167, 0, 145, 0, 147, 99, 0, 0, 96, 147, 0, 98, 96, 92, 2, 85, 242, 0, 0, 49, 97]; grid={'32': 188, '16': 316}; logical_efficiency={'32': 0.8533333333333334, '16': 0.8982456140350877}

# A/B/C 消融 Supervisor 复核与阶段决策

日期：2026-11-29，Asia/Hong_Kong。

## 判断

本轮通过：正确性、同步消除和如实报告性能波动均符合上轮验收条件。可以进入下一阶段——以 C 为实验基线，定位剩余排序、逆置换与搬运成本。默认入口保留 A，不直接进入融合实现。

## 实际核验

- 在 <BASE_PYTHON_ENV> 中复跑全部测试：179 passed / 1 failed（4.52 秒）；唯一失败仍为已知 CPU FP32 独立参考。原22项GPU回归及新增18项全部通过。
- 代码边界：B 只在内部Top-K合法ID路径跳过min/max检查；C仅改为固定E大小int64 scatter_add计数，offsets仍是原cumsum/cat。外部严格检查保留，无公共可信ID开关。
- 与上轮已保存SHA256比较，moe/triton_grouped.py未变。当前冻结源哈希与原始结果一致。未变更默认入口。
- 独立读取原始结果：3360对event/wall样本的数量、有限性和正值通过检查，counts/offsets/permutation一致；重算逐轮中位数与报告吻合。
- 独立解析12份trace，按CPU user_annotation、同pid/tid及时间包含关系筛选24个配置/变体/范围组合。每三次生产调用及独立layout，A/B/C的aten::item为9/3/0，cudaStreamSynchronize为12/6/0。未重复累加嵌套_local_scalar_dense，未把profiler末尾device synchronize归因于生产路径。
- C相对A在三个配置三轮event与wall中位数均改善；FP16 Zipf第三轮event回退1.0747%、wall回退5.1784%，报告如实披露。

原始审计汇总：round3-artifact-audit.json。未覆盖用户results.json/audit.json。

## FP16 Zipf补充实测

新增check_round3_zipf.py：三个独立Python进程，seed=2028，重放原始FP16 uniform后Zipf输入构建顺序，counts与原始Zipf完全吻合；T=1024,E=32,H=256,I=512,K=2，注入logits，排除router matmul。

每进程对A/B/C共同预热各30次，覆盖全部六种执行顺序，每种方法每块10个样本，共每方法每进程60个event/wall样本；不同进程轮换六排列块的开始位置。未插入profiler，不与其他GPU测试同时运行。公平逐专家基线保留原始结果，此次只复核A/B/C的顺序敏感性。

| 独立进程 | A event ms | B event ms | C event ms | C相对A改善 |
|---|---:|---:|---:|---:|
| 0 | .716288 | .588800 | .529760 | 26.04% |
| 1 | .674256 | .580832 | .535040 | 20.65% |
| 2 | .663232 | .593920 | .547216 | 17.49% |

A/C同步墙钟中位数分别为 .762200/.555600、.702600/.571550、.689150/.577450 ms，三个进程的墙钟判断同样支持C。

结果支持C在这个固定FP16 Zipf工作负载下可重复改善整层中位数。没有证明原第三轮回退一定由某个WDDM因素造成，也不保证任意输入、每个短块或尾延迟都改善。WDDM未隔离，独立进程仍在同一次桌面会话内，不算跨重启或跨日期复现。

原始样本：round3-zipf-session0.json、session1.json、session2.json；可用以下命令复跑，输出覆盖的仅是本审计自己的这三个文件：

```powershell
& <BASE_PYTHON_ENV>/python.exe supervisor_evidence/check_round3_zipf.py
```

## 需补改项

无阻塞性代码修改。原ablate_layout.py有四条整层路径但仅三轮起点轮换，未使每条路径遍历全部位置。后续比较改为至少四轮完整轮换，或对A/B/C使用六排列短块，再单列公平逐专家基线。保留每轮顺序和event/墙钟原始样本，不把同一会话的三轮等同于三个独立会话。本轮补充数据解决了继续推进所需的复核，不要求重跑全部原始矩阵。

## 下一阶段任务与验收

1. 固定C为实验基线、A为原始对照，FP32 IEEE路径继续单列，暂不修改dot精度。
2. 拆分剩余layout：counts/offsets、稳定排序、inverse生成、token索引构建、hidden gather；另单列路由权重对齐与weighted merge。结合CPU/CUDA时间线和未插桩整层计时，避免把独立阶段中位数机械相加。
3. 对确认未参与热路径计算的中间结果（如inverse只供诊断）设计单项消融；先明确返回值/诊断契约，再决定是否可省略计算。每次只改变一个因素，无需引入融合kernel。

最低范围：现有FP16/BF16、E=32、uniform/Zipf alpha=2.0四配置，以及一个较小T配置检查launch主导情形；输入、权重和路由一致。独立回归、布局契约及外部非法输入语义不得回退。

进入融合方案设计的条件：剩余成本已定位，至少一个单项消融说明了可干预成本与整层收益；若收益不超过噪声，也可按无收益结案并重新选型。没有测量依据时不升级默认路径，不因局部阶段变快直接宣称整层更快。
# A/B/C 消融 Supervisor 复核与阶段决策

日期：2026-11-29，Asia/Hong_Kong。

## 判断

本轮通过：正确性、同步消除和如实报告性能波动均符合上轮验收条件。可以进入下一阶段——以 C 为实验基线，定位剩余排序、逆置换与搬运成本。默认入口保留 A，不直接进入融合实现。

## 实际核验

- 在 E:/Anaconda/envs/pytorch 中复跑全部测试：179 passed / 1 failed（4.52 秒）；唯一失败仍为已知 CPU FP32 独立参考。原22项GPU回归及新增18项全部通过。
- 代码边界：B 只在内部Top-K合法ID路径跳过min/max检查；C仅改为固定E大小int64 scatter_add计数，offsets仍是原cumsum/cat。外部严格检查保留，无公共可信ID开关。
- 与上轮已保存SHA256比较，moe/triton_grouped.py未变。当前冻结源哈希与原始结果一致。未变更默认入口。
- 独立读取原始结果：3360对event/wall样本的数量、有限性和正值通过检查，counts/offsets/permutation一致；重算逐轮中位数与报告吻合。
- 独立解析12份trace，按CPU user_annotation、同pid/tid及时间包含关系筛选24个配置/变体/范围组合。每三次生产调用及独立layout，A/B/C的aten::item为9/3/0，cudaStreamSynchronize为12/6/0。未重复累加嵌套_local_scalar_dense，未把profiler末尾device synchronize归因于生产路径。
- C相对A在三个配置三轮event与wall中位数均改善；FP16 Zipf第三轮event回退1.0747%、wall回退5.1784%，报告如实披露。

原始审计汇总：round3-artifact-audit.json。未覆盖用户results.json/audit.json。

## FP16 Zipf补充实测

新增check_round3_zipf.py：三个独立Python进程，seed=2028，重放原始FP16 uniform后Zipf输入构建顺序，counts与原始Zipf完全吻合；T=1024,E=32,H=256,I=512,K=2，注入logits，排除router matmul。

每进程对A/B/C共同预热各30次，覆盖全部六种执行顺序，每种方法每块10个样本，共每方法每进程60个event/wall样本；不同进程轮换六排列块的开始位置。未插入profiler，不与其他GPU测试同时运行。公平逐专家基线保留原始结果，此次只复核A/B/C的顺序敏感性。

| 独立进程 | A event ms | B event ms | C event ms | C相对A改善 |
|---|---:|---:|---:|---:|
| 0 | .716288 | .588800 | .529760 | 26.04% |
| 1 | .674256 | .580832 | .535040 | 20.65% |
| 2 | .663232 | .593920 | .547216 | 17.49% |

A/C同步墙钟中位数分别为 .762200/.555600、.702600/.571550、.689150/.577450 ms，三个进程的墙钟判断同样支持C。

结果支持C在这个固定FP16 Zipf工作负载下可重复改善整层中位数。没有证明原第三轮回退一定由某个WDDM因素造成，也不保证任意输入、每个短块或尾延迟都改善。WDDM未隔离，独立进程仍在同一次桌面会话内，不算跨重启或跨日期复现。

原始样本：round3-zipf-session0.json、session1.json、session2.json；可用以下命令复跑，输出覆盖的仅是本审计自己的这三个文件：

```powershell
& E:/Anaconda/envs/pytorch/python.exe supervisor_evidence/check_round3_zipf.py
```

## 需补改项

无阻塞性代码修改。原ablate_layout.py有四条整层路径但仅三轮起点轮换，未使每条路径遍历全部位置。后续比较改为至少四轮完整轮换，或对A/B/C使用六排列短块，再单列公平逐专家基线。保留每轮顺序和event/墙钟原始样本，不把同一会话的三轮等同于三个独立会话。本轮补充数据解决了继续推进所需的复核，不要求重跑全部原始矩阵。

## 下一阶段任务与验收

1. 固定C为实验基线、A为原始对照，FP32 IEEE路径继续单列，暂不修改dot精度。
2. 拆分剩余layout：counts/offsets、稳定排序、inverse生成、token索引构建、hidden gather；另单列路由权重对齐与weighted merge。结合CPU/CUDA时间线和未插桩整层计时，避免把独立阶段中位数机械相加。
3. 对确认未参与热路径计算的中间结果（如inverse只供诊断）设计单项消融；先明确返回值/诊断契约，再决定是否可省略计算。每次只改变一个因素，无需引入融合kernel。

最低范围：现有FP16/BF16、E=32、uniform/Zipf alpha=2.0四配置，以及一个较小T配置检查launch主导情形；输入、权重和路由一致。独立回归、布局契约及外部非法输入语义不得回退。

进入融合方案设计的条件：剩余成本已定位，至少一个单项消融说明了可干预成本与整层收益；若收益不超过噪声，也可按无收益结案并重新选型。没有测量依据时不升级默认路径，不因局部阶段变快直接宣称整层更快。

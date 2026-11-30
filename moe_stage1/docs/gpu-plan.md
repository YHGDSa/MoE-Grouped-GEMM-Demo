# GPU Plan — RTX 4060 恢复后的 Triton/CUDA Kernel 计划

> 状态：**未实现、未测量**。本文档只描述计划，不含任何性能数据。
> 第一阶段 CPU 数据不可外推为 GPU 结论。

## 0. 硬件与环境假设

- GPU: RTX 4060 Laptop, Ada Lovelace (AD107), 8 GB GDDR6, ~24 SM,
  SM 8.9 (Ada)，支持 TMA 之外的常规 LDG/STG 路径；无 Hopper 特性依赖。
- 软件: PyTorch 2.x + CUDA 12.x + Triton 3.x，Windows 或 WSL2 下开发。
- 精度基线: fp32（对齐 CPU Reference），后续加 bf16/fp16 路径。

## 1. 待实现 Kernel 清单（按优先级）

### K1. fused topk + renorm router
- 输入 logits `[T, E]`，输出 `topk_weights [T,K]` + `topk_ids [T,K]`。
- 每 token 一个 program；E ≤ 64 时单块 softmax + 选择排序 topk；
  归一化在块内完成，避免第二次全局读。归一化契约与 CPU Reference
  一致：`norm_topk_prob=True` 时**无条件**除以选中权重之和（K=1 后权重恒为 1）。
- **Tie-breaking 契约**：概率相同（按位相等）时取 expert id 较小者。
  注意 CPU 端 `torch.topk` 不保证该规则，但 fp32 随机输入下等值概率为
  measure-zero，CPU/GPU 对拍不受影响；K1 kernel 必须显式实现并在单测中
  用构造的等值 logits 验证。

### K2. token permute (gather-based)
- 输入 `hidden [T,H]` + `sort_idx`；输出 `x_perm [T*K, H]`。
- 每 (row, H-tile) 一个 program，coalesced 写连续的 x_perm 行。
- 顺带 fused：把 `flat_weights[sort_idx]` 打包进同一 kernel 输出，
  避免独立小 kernel launch。

### K3. grouped GEMM (gate/up + SwiGLU fused epilogue)
- 变长区间语义与 `segment_matmul` 一致：读 `offsets[e]`、`offsets[e+1]`
  作为 M 维边界；grid 按 expert × N-tile × M-tile 展开，
  M-tile 内做越界 mask（区间长度任意，空 expert 0 tile 不调度）。
- 优先实现双 buffer gate/up：一个 kernel 读一次 x，
  同时算 `gate @ Wg^T` 与 `up @ Wu^T`，epilogue 内做 `silu(g)*u`，
  把中间张量 `[N, I]` 留在 SMEM/寄存器。
- RTL 关键点：expert id → (W 指针, M 边界) 的查找须在 kernel 内完成，
  避免 host 端逐 expert launch（这正是 Naive 版的问题）。

### K4. grouped GEMM (down)
- 与 K3 同骨架，I → H 方向；可与 K3 共享 tile 配置代码。

### K5. scatter-reduce unpermute
- 输入 `y_perm [T*K, H]` + `inverse_perm` + 权重，输出 `out [T, H]`。
- K>1 时同一 token 有 K 行贡献 → 需要 atomic add 或
  "按 token 预聚合" 的两遍策略；先用 atomic_add 版本，
  若 ncu 显示 atomics 热点再做 token 级预归约变体并对比。

### K6.（进阶）persistent fused MoE block
- K2→K3→K4→K5 合并为 1–2 个 kernel，研究 launch 开销与
  expert 负载波动下的占用率权衡。仅在 K1–K5 达标后启动。

## 2. Profiling 计划：ncu + nsys

### ncu（kernel 级）

采集前先在 RTX 4060 上用 `ncu --query-metrics` 验证下述指标名在目标
架构（SM 8.9）上可用，不可用则在报告中记录替代指标。对 K3/K4
（grouped GEMM）重点关注：

| 指标 | 说明 | 关注点 |
|---|---|---|
| `sm__throughput.avg.pct_of_peak_sustained_elapsed` | SM 利用率 | 长 tail 下热点 expert vs 冷 expert 差异 |
| `dram__throughput.avg.pct_of_peak_sustained_elapsed` | 显存带宽 | H/I 较小时是否带宽受限 |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum` | 全局读 sector 数 | permute 后访存是否 coalesced |
| `smsp__inst_executed_pipe_tensor_op_hmma` (若用 mma) / Triton tl.dot 对应 | tensor core 利用 | tile 形状选择 |
| launch 统计 | kernel 数 / 总时长 | 验证"单次 launch 处理全部 expert" |

负载实验矩阵（loadgen 直接复用第一阶段代码）：uniform / zipf(α=1.3, 2.0) /
single_hot / multi_hot / sparse_experts × T ∈ {512, 4096, 32768} ×
K ∈ {1, 2, 8} × E ∈ {8, 64}。每组同时记录 expert counts 分布与 kernel 耗时，
研究负载长尾对 grouped GEMM 占用率/尾部效应的影响。

### nsys（时间线级）

- 采集命令：`nsys profile -t cuda,nvtx,osrt --gpu-metrics-device=all -o moe_trace python bench_moe.py`。
- 在 Naive（逐 expert launch）与 Permute 版的对比路径中用 NVTX range
  标注 `router / permute / grouped_gemm_gate_up / swiglu / grouped_gemm_down / unpermute`。
- 分析项：CUDA API 时间线与 kernel launch 间隔（Gaps）、每 step 的
  kernel 数（验证 grouped 版"单次 launch 处理全部 expert"）、CPU 提交
  间隙导致的 GPU idle 占比、`--gpu-metrics` 的 SM/DRAM 占用随时间变化。
- 产出：Naive vs Permute 的 kernel 数、launch 开销占比、端到端时间线图。

## 3. 正确性流程（复用第一阶段全部资产）

1. Kernel 输出 vs `permute_moe`（CPU/单卡 fp32）：
   `atol=1e-3 (bf16) / atol=1e-5 (fp32)`，pytest 参数化同一批用例。
2. 空 expert、top_k=1、T 非 tile 倍数、单 token 等边界用例直接搬用
   `tests/` 现有参数化集合。
3. 梯度验证：kernel 版输出接入 autograd（Triton kernel 需要手写 backward
   或用 torch.autograd 自定义 Function），对拍 Naive 版梯度。

## 4. 实验顺序与产出

1. K2/K5 先行（纯数据移动，易验证）→ 确认 permute 带来的访存收益。
2. K3/K4 grouped GEMM → 对比 Naive（逐 expert launch）与 Permute 版端到端时延。
3. K1 router 融合 → 端到端 block 时延。
4. ncu 报告 + 负载矩阵结果汇总表（含 counts 分布）。
5. 所有性能数字**只在 RTX 4060 上实测产出**，并注明 driver / CUDA / Triton 版本。

## 5. 风险

- 8 GB 显存限制 T×E 规模上限；large-T 实验需分桶。
- Windows 上 Triton 的编译缓存与 MSVC 工具链偶有问题，备选 WSL2。
- atomic_add 路径（K5, K>1）可能成为瓶颈；预聚合变体是后备方案。

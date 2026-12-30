<p align="right"><b>简体中文</b> · <a href="README.md">English</a></p>

# MoE Grouped GEMM

> [!IMPORTANT]
> **项目已演进并发布正式工程包 → [`YHGDSa/ai-infra-moe` (v0.2.0)](https://github.com/YHGDSa/ai-infra-moe)**
>
> 完整的 24 层整模型推理优化与标准 Python 包交付已迁移至新仓库 **[`YHGDSa/ai-infra-moe`](https://github.com/YHGDSa/ai-infra-moe)** —— 包含 **`T=1` Fused Grouped GEMV**、**`StaticCache` CUDA Graph** 与无损 **`W_bf16(experts) / A_fp32`** 混合存储，在单卡 RTX 4060 8GB 上实现 **`8.21–8.23 ms/token`（约 121.7 tok/s）**、运行峰值显存仅 **`2.91 GiB`**、保持严格 FP32 数值精度，并配备 162 项分层测试与 CI。
>
> 本仓库作为 **Stage 2 单层消融与 Qwen1.5-MoE-A2.7B 真实单层验证** 的历史归档原样保留。

基于 PyTorch 与 Triton 的稀疏混合专家（MoE）单层推理优化组件。项目完整实现路由选择、token 重排、单次 kernel launch 覆盖多专家的 Grouped FFN（`gate` / `up` / `down` 投影与 FP32 累加）以及加权聚合，并围绕启动开销、索引构建与 GEMM 分块尺寸开展系统消融评测。

![MoE 路由、重排、分组 FFN 与加权合并流程](docs/assets/flow.svg)

## 最新进展（2026-12-22）

研究已推进至 Stage7，详见[Stage3–7 进展报告](docs/PROGRESS-2026-12-22.zh-CN.md)，包含证据定位、负结果与结论边界。

- **完整 FP32 生成验收**：RTX 4060 8GB 上，Granite 24层接入通过已记录的中英文 logits/cache 与64-token greedy 检查；完整 BF16 仍未通过原数值门槛。
- **调度负结果**：Stage6 候选通过正确性检查，但三个进程的 T1 均慢约3%–4%，不推广。
- **Stage7 局部收益**：关闭额外未初始化内存填充后，固定 BF16 T1 单 MoE 块在三个独立进程的墙钟延迟下降 **19.3%–26.3%**，输出逐位一致、确定性算法仍开启。完整模型吞吐尚未验证，默认值未改变。
- 本次发布进展文档，尚未包含 Stage3–7 完整源码与原始实验资料；下方快速开始仍对应既有公开单层交付。跨形状填充正确性与完整模型计时 A/B 待完成。

## 核心特性与实测结果

- **Triton Grouped GEMM FFN**：每个投影仅通过单次 kernel launch 处理所有激活专家的不等长 token 切片，完整支持空专家、非整除 tile 边界与 FP32 累加。
- **路由与索引开销优化**：将 `counts`/`offsets` 构建从 7 次 launch 合并为 1 次，逆排列 `inverse_perm` 改为按需生成，并基于张量元数据选择执行路径，避免 GPU 到 CPU 的同步阻塞。
- **真实模型单层验证**：适配 `Qwen/Qwen1.5-MoE-A2.7B`（BF16 第 0 层 `SparseMoeBlock`），完整保留 FP32 softmax/Top-K、`norm_topk_prob` 与共享专家契约；**8/8** 组真实权重与真实前缀输入验证零超限（`atol=0.03`、`rtol=0.06`），全量回归 **366/366** 通过。

| 优化项 / 对比实验 | 实测结论 | 详细报告 |
| --- | --- | --- |
| 专用单次 launch `counts/offsets` 构建 | 在 8 组 FP16/BF16 配置（uniform 与 Zipf α=2.0 长尾分布）上整层中位延迟降低 **8.02%–15.08%** | [消融报告](moe_stage1/ROUND6_RESULTS.md) |
| `Qwen1.5-MoE-A2.7B` BF16 真实单层 | 固定 revision 共享权重与真实前缀输入，**8/8** 数值验证通过（默认 `BM=32`） | [Qwen 单层报告](moe_stage1/QWEN_LAYER_RESULTS.md) |
| 分块尺寸 `BM=16` 对比 `BM=32` | `T=1024` 场景改善 **3.12%–6.38%**，`T=128/1` 表现分化，默认保留 `BM=32` | [分块实验](moe_stage1/BM16_EXPERIMENT.md) |
| 融合重排（Fused Permute） | 减少 launch 与内存分配，但整层收益不稳定，作为负结果归档未合入默认路径 | [详细技术说明](README-DETAILS.zh-CN.md) |

## 快速开始

实测环境为 Windows + RTX 4060 8GB、Python 3.10、PyTorch 2.11.0+cu130 与 `triton-windows` 3.6.0。准备好兼容的 CUDA PyTorch 环境后执行：

```bash
git clone https://github.com/YHGDSa/MoE-Grouped-GEMM-Demo.git
cd MoE-Grouped-GEMM-Demo
python -m pip install -r requirements-public.txt
python -m pytest moe_stage1 -q --tb=short -p no:cacheprovider
```

如需运行 `Qwen1.5-MoE-A2.7B` 真实权重单层核验（脚本会下载约 3.73 GiB 首分片并校验 SHA-256）：

```bash
python moe_stage1/fetch_qwen.py
python moe_stage1/offline_selfcheck.py --output selfcheck-local.json
```

### 调用示例

```python
from moe.candidate import moe_candidate, candidate_backend

with torch.no_grad():
    result = moe_candidate(x, router, gate, up, down, config)
    y = result.output
    backend = candidate_backend(x, config)
```

## 目录结构

| 路径 | 说明 |
| --- | --- |
| `moe_stage1/moe/` | PyTorch 参考实现、Triton Grouped FFN 与按元数据分派的推理候选 |
| `moe_stage1/adapters/` | `Qwen1.5-MoE-A2.7B` 真实单层适配器 |
| `moe_stage1/tests/` | 366 项路由、数值一致性、接口与回退回归测试 |
| `moe_stage1/*_results/` | 计时原始数据、trace 与误差记录 |
| `README-DETAILS.zh-CN.md` | 完整数学定义、API 契约、回退规则与逐轮消融细节 |

## 适用范围与说明

- 本项目定位为 **CUDA 单层前向推理组件**（`MoELayer` 默认保持 PyTorch Permute 路径，Triton 路径在 `torch.no_grad()` 下显式调用），不包含完整模型服务化与训练反向传播。
- 性能数据均在 RTX 4060 8GB（Windows WDDM）受控配置下测得，不同阶段的单项改善彼此独立；Linux 端适配留待后续验证。
- 完整离线自检依赖本地 CUDA、权重分片与验收输入；重新跑性能测试建议在独立副本中执行，以免覆盖已归档结果。第三方组件声明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

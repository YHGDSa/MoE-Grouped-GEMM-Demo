<p align="right"><b>简体中文</b> · <a href="README.md">English</a></p>

# MoE Grouped GEMM

基于 PyTorch 与 Triton 的稀疏专家推理组件。通过稳定路由排序、token 重排、grouped FFN 与加权合并，分析 GPU 同步、索引和矩阵分块对单层 MoE 推理成本的影响。

![MoE 路由、重排、分组 FFN 与加权合并流程](docs/assets/flow.svg)

## 已交付结果

第二阶段回归记录为 **366 passed / 0 failed**，固定 Qwen revision 的 **8 组真实权重正确性验证通过**。默认入口为 PyTorch Permute 参考，Triton F/D 候选通过显式入口选用。

| 实验 | 实测结果与适用范围 |
| --- | --- |
| F counts/offsets 相对 D | 八组低精度配置改善 **8.02%–15.08%** |
| Qwen BF16 单层 | 固定 revision、共享权重、真实前缀输入；默认 BM32 |
| BM16 相对 BM32 | T1024 event 改善 **3.12%–6.38%**，T128/T1 为混合结果 |
| E fused permute | 减少 launch/分配，但整层收益证据不足，保留为负结果 |

以上来自 RTX 4060 8GB / Windows WDDM 的已测配置。不同实验阶段的改善不能相乘。[Round 6](moe_stage1/ROUND6_RESULTS.md) · [Qwen 单层结果](moe_stage1/QWEN_LAYER_RESULTS.md) · [BM16 实验](moe_stage1/BM16_EXPERIMENT.md)

## 安装与验证

已验证环境为 Windows、Python 3.10、PyTorch 2.11.0+cu130、triton-windows 3.6.0.post26。先准备兼容的 CUDA PyTorch 环境，再执行：

```bash
git clone https://github.com/YHGDSa/MoE-Grouped-GEMM-Demo.git
cd MoE-Grouped-GEMM-Demo
python -m pip install -r requirements-public.txt
python moe_stage1/offline_selfcheck.py --manifest-only
python -m pytest moe_stage1 -q --tb=short -p no:cacheprovider
```

真实权重验证额外需要约 3.725 GiB 的固定第一分片。下载脚本核对 revision 和 SHA-256。

```bash
python moe_stage1/fetch_qwen.py
python moe_stage1/offline_selfcheck.py --output selfcheck-new.json
```

完整自检需要 CUDA、权重缓存和验收输入工件。当前公开检出缺少清单引用的部分 safetensors 输入；清单还保留导出字节哈希，Git 换行转换后可能不同。成功自检需要先补齐对应输入和导出字节。Linux 仍待本项目验证。性能脚本会写入对应结果目录，应在独立工作副本中复跑。原始验收结果保留在仓库中。

## 代码与证据

| 路径 | 内容 |
| --- | --- |
| `moe_stage1/moe/` | PyTorch 参考、Triton grouped FFN、F/D 显式候选 |
| `moe_stage1/adapters/` | Qwen 专用单层适配器 |
| `moe_stage1/tests/` | 路由、数值、接口与候选回归 |
| `moe_stage1/*_results/` | 原始计时、trace、误差与输入工件 |
| `PUBLIC_MANIFEST.json` | 当前公开文件的哈希清单 |
| `supervisor_evidence/`、`stage2_delivery/` | 历史验收与冻结来源 |

完整 API、数学语义、回退规则与逐轮消融见 [详细技术说明](README-DETAILS.zh-CN.md)。第三方来源见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。本组件的验证范围是 CUDA 推理单层；完整模型推理、训练与其他设备需要另行验证。

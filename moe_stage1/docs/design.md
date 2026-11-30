# Design — MoE Fused Grouped GEMM + Token 路由融合（第一阶段：CPU Reference）

## 1. 目标与边界

第一阶段实现一个可替换 PyTorch MoE 层的参考组件，完整跑通：

```
hidden_states [T, H]
  → Router Top-K            (routing.py)
  → Token Permute           (permute.py)
  → Grouped GEMM (gate/up)  (grouped.py, 变长区间)
  → SwiGLU                  (grouped.py)
  → Grouped GEMM (down)     (grouped.py)
  → Token Unpermute + 路由权重合并 (permute.py + reference.py)
→ output [T, H]
```

本阶段 **不实现任何 CUDA/Triton kernel，不做 GPU 性能测量**。所有 benchmark 数据仅在
CPU 上用于验证正确性与数据排布逻辑，不代表 GPU 性能。GPU 阶段计划见 `gpu-plan.md`。

## 2. 张量约定

| 张量 | 形状 | 说明 |
|---|---|---|
| `hidden_states` | `[T, H]` | 输入 token 序列 |
| `router_weight` | `[E, H]` | 路由权重（F.linear 约定） |
| `gate_proj` / `up_proj` | `[E, I, H]` | 每专家 gate/up 权重 |
| `down_proj` | `[E, H, I]` | 每专家 down 权重 |
| `topk_weights` / `topk_ids` | `[T, K]` | 每 token 的路由权重 / 专家 id |
| `flat_ids` / `flat_weights` / `flat_token` | `[T*K]` | flat 布局：第 t 个 token 占槽位 `[t*K, (t+1)*K)`，即 `flat_token[t*K+k] = t`（`0 <= k < K`） |
| `counts` | `[E]` | 每专家收到的 (token, slot) 数，空专家为 0 |
| `offsets` | `[E+1]` | counts 的独占前缀和；专家 e 的变长区间为 `[offsets[e], offsets[e+1])` |
| `sort_idx` | `[T*K]` | 稳定排序 gather 索引：permuted 位置 p ← flat 位置 `sort_idx[p]` |
| `inverse_perm` | `[T*K]` | 逆置换：flat 位置 f → permuted 位置 `inverse_perm[f]`，满足 `sort_idx[inverse_perm[f]] == f` |
| `x_perm` | `[T*K, H]` | expert 分组布局下的 token，行序 = 排序后顺序 |

**关键点：一个 token 携带 K 份拷贝进入 expert 域**（top_k > 1 时）。因此 permuted
域共有 `T*K` 行而不是 T 行，负载统计（counts）统计的也是 (token, slot) 对。

## 3. 路由语义

固定为：`logits = hidden @ router_weight.T` → `probs = softmax(logits)`（对**全部专家**
归一）→ `topk(probs, K)`。`norm_topk_prob=True`（默认，Mixtral 语义）时**无条件**对
选中的 K 个权重归一化 `w / Σw`：K=1 时归一化后权重恒为 1（不是 softmax 概率），
K>1 时权重和为 1。`norm_topk_prob=False` 时保留原始 softmax 概率，不重归一。

Top-K 使用 `torch.topk`（值降序、tie-breaking 确定），排序使用 `torch.argsort(stable=True)`
——稳定排序保证同一专家内部保持 (token 序, slot 序)，这是 Naive 与 Permute 两版本
数值可比性的前提。

## 4. 两个语义一致版本

两个版本通过 `route_and_layout` 共享**完全相同**的路由决策与排布元数据
（topk_ids、sort_idx、offsets 均一致，测试断言了这一点），输出差异只来自
数据移动与矩阵乘的组织方式。

### A. Naive（`naive_moe`）
对每个 expert：布尔掩码在 flat 布局中找到其槽位 → `index_select` gather 出 token 行
→ 单专家 FFN（`F.linear` 链 + SwiGLU）→ 乘路由权重 → `index_add_` 散射回 token 顺序。
负载不均衡时 gather 行数随 expert 变化，访存零散，这是 GPU 阶段要消除的形态。

### B. Permute-based（`permute_moe`）
一次稳定排序得到 `sort_idx` → `permute_tokens` 把 hidden 重排成 expert 分组布局
→ `grouped_expert_ffn` 按 `offsets` 区间对每专家做三次 `segment_matmul`
（gate/up → SwiGLU → down），空专家区间直接跳过 → 输出按 `sort_idx` 对齐路由权重
→ `unpermute_tokens` 用 `index_add_` 散射回 token 顺序并完成 K 份贡献合并。

## 5. 正确性策略

1. **共享路由**：两版本调用同一 `route_and_layout`，杜绝"路由不同导致输出不同"。
2. **稳定排序**：expert 内 token 顺序确定，两版本逐 expert 的输入行集合与顺序一致。
3. **逐点对照测试**：`test_permute.py` / `test_grouped.py` 用手写循环、逐 expert
   matmul 验证排布与 GEMM 的语义，不依赖"两个版本互相验证"。
4. **数值容差**：CPU float32 下两版本 matmul 归约顺序可能有差异，
   `test_reference.py` 用 `atol=1e-5, rtol=1e-4`；实测最大偏差 ~6e-11。
5. **边界覆盖**：空 expert（区间长度 0 跳过）、全空路由（T*K=0）、T=1、
   top_k=1 / top_k=E、非整除维度（H=13, I=29 等）、极端长尾（zipf α=2.0）。
6. **可微性**：全程只用 `index_select` / `index_add_` / matmul / 逐点算子，
   backward 由 autograd 完成；测试验证两版本输入梯度与参数梯度一致、
   优化器 step 可用。不支持的能力见"已知限制"。

## 6. 数据排布工具清单（routing.py / permute.py）

| 函数 | 作用 |
|---|---|
| `topk_router` | Router Top-K（softmax → topk → 可选归一化） |
| `flatten_routing` | `[T,K]` → flat 布局（ids + token 索引） |
| `compute_expert_counts` | bincount 统计每专家负载，空专家为 0 |
| `compute_expert_offsets` | 独占前缀和 `[E+1]` |
| `sort_tokens_by_expert` | 稳定排序，产出 `sort_idx` + `inverse_perm` |
| `align_routed_weights` | 路由权重对齐到 permuted 布局 |
| `route_and_layout` | 一步完成全部排布推导（两版本共用） |
| `permute_tokens` / `unpermute_tokens` | token 收集 / 散射合并 |
| `inverse_permutation` | 独立逆置换工具（GPU scatter kernel 需要同样逻辑） |

## 7. 负载生成器（loadgen.py）

用 Gumbel-top-k 技巧按先验分布无放回采样每 token 的 K 个专家：
`logits[t,e] = log(prior[e]) + Gumbel`，天然保证 token 内不重复选专家，
且与真实 router 输出形态一致（可直接作为 `router_logits` 注入 MoE 前向，
绕过 router matmul，精确控制负载形态）。模式：

- `uniform`：均匀路由
- `zipf`：`prior ∝ 1/(rank+1)^s`，长尾（可调 α）
- `single_hot` / `multi_hot`：单 / 多 expert 集中
- `sparse_experts`：按比例将部分 expert 的 prior 压到 1e-30 → 必空

## 8. 已知限制（第一阶段）

- `segment_matmul` 是 Python 循环逐专家 `F.linear`，无 fused kernel；
  CPU 上 Permute 版收益有限甚至更慢（多了一次 permute/unpermute 数据移动），
  这是预期的——它验证的是排布正确性，不是性能。
- 路由 tie-breaking 依赖 `torch.topk` 行为；不同硬件后端理论上可能有差异，
  两版本共用同一实现因此不受影响。
- 未实现容量限制（capacity factor / token dropping）、专家并行、fp16/bf16
  数值路径、CUDA graph、任何手动 backward。
- `MoELayer` 参数为 float32；梯度接口经 autograd 验证可用，但没有自定义
  高效反向 kernel。

# Qwen 真实单层方案评审与实施指示

日期：2026-11-29，Asia/Hong_Kong。

## 判断

方案通过，可进入固定revision的Qwen第0层稀疏MLP适配实现，BF16优先。不修改既有默认入口、不新增kernel、不叠加E、不修改FP32 IEEE。以下两处文档修正与适配预检一并处理。

本轮实际完成文档/官方源码与元数据核对、哈希和预算复算，没有安装依赖、下载权重、执行模型或重跑未改变的353项回归。上一轮353通过仍为既有验收结果。

## 已核实

- Round7历史验收manifest的51个文件SHA256全部一致。
- 官方固定revision配置确认H=2048、路由E=60/I=1408/K=4、共享I=5632、SiLU、norm_topk_prob=false、配置标记BF16。
- Transformers v4.40.2的Qwen2MoeSparseMoeBlock确认：原gate输出logits；FP32 softmax和Top-K；可选归一后cast到hidden dtype；专家输出加权累加；共享专家乘sigmoid门并相加；返回(output, router_logits)。计划明确不能直接复用通用candidate forward，这一判断正确。
- 独立复算权重为553,773,056参数、1056.23828125 MiB；T1024双路径规划3441.64453125 MiB，与脚本一致。这是含人为预留的规划，仍不是实测峰值或严格上界。
- 本轮另只读获取官方checkpoint index和文件树：第0层MLP185个张量键全部落在model-00001-of-00008.safetensors。该文件大小3,999,614,664字节，约3.72493 GiB，LFS SHA256为44f12f5b3d4e8eebeb55fa733e9dbbd7e119c9bf1502251638223e0dc2a926f0。不能承诺网络下载只需单层1GiB。
- embedding与第0层attention/两项norm的10个前缀张量也都位于同一第一shard。因此目前已定位195个所需张量键，无需下载八份shard。
- 尚未读取safetensors真实header/权重payload；checkpoint dtype、shape和张量字节校验仍须在加载阶段确认，不能将config和索引误写成权重已验证。

官方只读记录：round8-official-config.json、round8-official-index.json、round8-official-tree.json。浏览器临时工作空间已关闭。

## 两处应修正的文档

1. README将A与默认PyTorch Permute混用。实际MoELayer默认dispatch=permute，使用PyTorch FFN；历史消融A在layout_ablation.moe中使用原routing加Triton grouped FFN。请分别命名“默认PyTorch参考”和“消融A/原Triton基线”，避免把历史A→候选数字误解释成另一组基线。默认入口未变这个事实成立。
2. 计划将真实第0层激活获取写成需要完整模型/外部大GPU，这是不必要的限制。依据官方DecoderLayer依赖链，第0层MLP输入只依赖embedding及第0层attention前缀：

   embedding → input_layernorm → self_attn → 加embedding residual → post_attention_layernorm。

   不依赖第0层MLP之后或第1–23层。可以仅用真实前缀权重、真实token IDs，在4060或CPU生成此激活；必须保持attention实现、causal mask、RoPE、position IDs、dtype和eval设置并记录来源。前缀权重按配置估算约625.5195 MiB（尚非header实测）。可先生成并保存hidden到CPU/磁盘，释放前缀GPU存储，再做MLP验收，避免同时驻留。

这是从官方调用图得到的适配路径推论，尚未声称前缀执行成功或已与完整24层模型运行对照。

## 下一轮实施范围

1. 依赖放项目隔离环境，复用现有CUDA/PyTorch/Triton，不升级已验收Anaconda环境。先验证固定参考版本可导入；不以“最新版”替换参考语义而不记录差异。
2. 实现独立Qwen模型适配器，保持FP32路由及选中权重cast顺序、原router/shared模块与tuple返回；只复用布局、grouped FFN及F/D counts策略。先用小规模合成预检，明确它不是真实权重验收。
3. 先检查已有缓存。若需要获取权重，范围限定上述固定revision的第一shard及必要的小型配置/tokenizer文件，不下载完整模型。完整shard按上述LFS SHA256校验；按需读取195个目标tensor，核对真实dtype/shape，记录tensor及packed权重哈希，不能用随机权重补缺。若采用Range提取，须先确认真实206/Content-Range并校验偏移，不能将未验证Range成功当作已经授权全模型下载。
4. BF16真实权重先跑T=1/128，再扩展到T=1024；T=1025验证N=4100回退D。FP16为同份真实权重cast的次级变体，单独标注来源。权重在CPU pack，参考与适配共享只读GPU存储关系要实测验证；复制方案另记实际峰值。
5. 使用固定文本、同revision tokenizer/token IDs，通过上述第0层真实前缀生成输入工件，记录文本、IDs、position/mask、attention后端、dtype、代码/权重版本与hidden哈希。共享专家无需参与前缀生成。保留“真实权重+合成hidden”和“真实权重+真实前缀hidden”两类标签，不混称。

## 验收

- 正常forward及诊断输出契约、FP32概率、Top-K IDs和cast后权重逐项核对；counts/offsets和布局整数项精确一致。
- 路由专家、共享专家及最终输出分别对拍，记录max_abs、relative L2、逐元素超限数。预先沿用FP16 .004/.015、BF16 .03/.06作为初始门槛；新形状失败时诊断并报告，不自动放宽。
- 模型正常单层延迟计入router、FP32路由、专家FFN、shared门控、最终加法和shape恢复；加载/pack、诊断、独立校验、编译排除。明确这是SparseMoeBlock，不是完整decoder或全模型。
- 记录mem_get_info、peak allocated/reserved及nvidia-smi增量；T1→128→1024逐级执行，以实际显存决定是否继续。共享与复制权重方案分别记账，不将3442MiB规划当作保证。
- 全部既有回归保持通过，新模型测试另计。即使无性能收益，只要正确性与限制如实交付，也可结案为模型适配验证；不承诺新H/I形状沿用旧加速比。

下一轮交付适配器、权重/输入来源清单、真实层正确性及峰值；性能结论必须基于实测。若无法取得真实权重或真实前缀输入，完成可验证部分并精确标记未验收项，不宣称真实模型闭环。

## 官方来源

- 固定配置：https://huggingface.co/Qwen/Qwen1.5-MoE-A2.7B/raw/9f55e3d9d56a29aeac19d3d38329e58e63d38f61/config.json
- 固定index：https://huggingface.co/Qwen/Qwen1.5-MoE-A2.7B/raw/9f55e3d9d56a29aeac19d3d38329e58e63d38f61/model.safetensors.index.json
- 固定文件树：https://huggingface.co/api/models/Qwen/Qwen1.5-MoE-A2.7B/tree/9f55e3d9d56a29aeac19d3d38329e58e63d38f61?recursive=false
- 官方参考代码：https://github.com/huggingface/transformers/blob/v4.40.2/src/transformers/models/qwen2_moe/modeling_qwen2_moe.py

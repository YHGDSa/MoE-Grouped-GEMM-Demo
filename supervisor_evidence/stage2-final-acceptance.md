# 第二阶段最终验收：交付完成

验收日期：2026-11-30，Asia/Hong_Kong。

## 决定

正式接受本次第二阶段交付，阶段结案。无待修阻塞，不自动开启新的性能优化或扩大模型范围。

默认PyTorch Permute参考保持；Qwen单层默认BM32。通用候选显式选择F/D，真实Qwen BF16单SparseMoeBlock为显式组件。E负结果及BM16混合结果保留，不叠加E，不新增按T分派。

## 本轮实际验证

- 已读取并核对README、freeze脚本、offline_selfcheck、最终manifest、原自检结果和verification-receipt。
- 代码包112个唯一条目：ZIP CRC通过、路径安全检查通过，每个成员的字节数/SHA256与清单一致；内嵌manifest与外部manifest逐字节一致。
- manifest、代码包、原selfcheck-acceptance三个SHA256均与verification-receipt相符；bundle没有模型权重、虚拟环境、编译缓存、pyc等排除项。
- 本次独立实跑已有offline_selfcheck完整入口，核对259个冻结文件和19个工件引用，全部通过。
- 同一自检内完整回归366 passed in 20.24s，0失败；8组真实权重输入分别执行BM32和BM16正确性检查，全部通过。T1025回退D，其他受测T使用F；布局/inverse一致，180项共享存储检查通过。
- 本轮没有联网、安装、下载、运行性能计时或修改默认算法。输出仅新增到Supervisor目录；旧回执、manifest、代码包和原始性能证据保留。

独立自检回执：final-selfcheck-20261130.json。

最终冻结标识：

- manifest SHA256：e6e205a2c2839f2d08778a80b0a8664db7cf496ae6cb231732312cbbadaf2a85
- source zip SHA256：f668feecab3da13d7d67f5ed99246170b42a3ec4d69ba80ef6039e359092841a
- 原自检回执 SHA256：43c3a657b4f2bde4ce7f66d953d2f9cce31671aaabdc8de5a1920ae506629e54

## 交付边界

代码zip是轻量代码/文档/清单包，不是独立携带所有数据和运行时的离线包。完整离线自检依赖本地已验证环境、权重、真实前缀输入和被引用证据。

现有性能结论仍限定于已测RTX4060/WDDM环境、配置和基线；单SparseMoeBlock结果不能等同完整模型吞吐或decode。各阶段加速比不得相乘；共享权重显存口径、模型revision和FP32路由cast语义保持明确。

## 是否进入下一阶段、下一步做什么

不再进入自动优化循环，本阶段全部必需工作完成。下一步是保留并使用这份冻结交付；维护性改动使用新副本/新清单，性能复跑在独立工作副本中执行，旧证据不覆盖。

新模型、训练、量化、更多融合或形状分派均属后续新范围，需要先指定目标与验收条件；当前没有为完成第二阶段而必须新增的任务。

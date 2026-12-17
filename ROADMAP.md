# nano-vLLM　/　学习路线

[首页](README.md)　·　[进度](05-Review/Progress.md)　·　[30 天逐日计划](02-Knowledge/Plan.md)　·　[实验台](04-Labs/Index.md)

> **终点**　用一条请求解释完整引擎，再用一份可复现实验说明自己的改造解决了什么问题。

**现在开始**　读 [step](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/llm_engine.py)，在纸上画出生成两个 token 的两轮执行。标注首词在哪轮产生，再进第 01 章。云端先做 [E1](04-Labs/Benchmark.md)。

| 阶段 | 源码章节 | 当场交付 | 按需补课 |
| --- | --- | --- | --- |
| 入口 | [01 引擎与请求入口](01-Project/01-Architecture.md) | 请求时序图 | [Transformer](02-Knowledge/Transformer.md) |
| 状态 | [02 请求生命周期](01-Project/02-Sequence.md) | 状态迁移表 | [现代 C++](02-Knowledge/Modern-CPP.md) |
| 调度 | [03 调度与抢占](01-Project/03-Scheduler.md) | 逐轮调度表 | [数据结构](02-Knowledge/Data-Structures.md) |
| 内存 | [04 分页与前缀复用](01-Project/04-BlockManager.md) | 页池模拟器 | [数据结构](02-Knowledge/Data-Structures.md) |
| 执行 | [05 输入组织与上下文](01-Project/05-ModelRunner.md) | 输入张量快照 | [PyTorch](02-Knowledge/PyTorch.md) |
| 内核 | [06 注意力与缓存写入](01-Project/06-Attention.md) | 内核正确性报告 | [GPU 架构](02-Knowledge/GPU-Architecture.md) |
| 模型 | [07 Qwen3 与算子](01-Project/07-Qwen3.md) | 分片形状表 | [Transformer](02-Knowledge/Transformer.md) |
| 输出 | [08 采样与概率](01-Project/08-Sampler.md) | 概率对照表 | [PyTorch](02-Knowledge/PyTorch.md) |
| 扩展 | [09 张量并行和进程通信](01-Project/09-TensorParallel.md) | 双卡通信图 | [分布式](02-Knowledge/Distributed.md) |
| 优化 | [10 CUDA Graph 与性能](01-Project/10-CUDAGraph.md) | 延迟对照报告 | [性能工程](02-Knowledge/Performance.md) |

**收尾**　[闭卷串联](01-Project/11-Trace.md) → [毕业设计](05-Review/Final-Project.md) → [错题复测](05-Review/Mistakes.md)

**面试周**　[基础辨析](03-Interview/Fundamentals.md)　·　[计算推导](03-Interview/Calculation.md)　·　[故障定位](03-Interview/Engineering.md)　·　[系统设计](03-Interview/System-Design.md)

每次只推进一章。先推演，再跑实验，最后闭卷作答。若答不出具体输入下会发生什么，回到对应变量，换数据重做。

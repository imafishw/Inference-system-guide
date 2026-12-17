# nano-vLLM　｜　推理系统与 GPU 算子

**[打开路线图 →](ROADMAP.md)**　　[从第一章开始](01-Project/01-Architecture.md)　　[查看进度](05-Review/Progress.md)

这套课程以一条请求为线索。先从项目里找到一个可观察现象，再按需学习背后的算法、张量布局与硬件行为。以已有 C++ 面向对象、基础 Transformer 和少量 PyTorch 经验为起点。时间表可调，双卡实验取决于云端实际资源。

## 独立基础课程

[AI-Infra-Foundations](AI-Infra-Foundations/README.md)　·　[基础课 30 天日程](AI-Infra-Foundations/Plan-30.md)　·　[从向量练习开始](AI-Infra-Foundations/PyTorch/01-Vectors.md)

基础课覆盖 PyTorch、现代 C++、计算机系统和 CUDA。它与下方 nano-vLLM 项目计划各自计时，可以按自己的进度交替学习。

## 学习导航

| 今天要做什么 | 从哪里进 |
| --- | --- |
| 读源码 | [10 个模块与成果清单](ROADMAP.md) → [端到端串联](01-Project/11-Trace.md) |
| 补基础 | [30 天全量计划与原 12 周任务表](02-Knowledge/Plan.md) |
| 跑实验 | [E1–E10 索引与记录模板](04-Labs/Index.md) |
| 准备面试 | 每章闭卷自测，共 51 题。另有 40 道模拟题，按下方四类交叉复测 |
| 提交作品 | [毕业项目与评审](05-Review/Final-Project.md) · [错题记录](05-Review/Mistakes.md) |

## 专业知识

[现代 C++](02-Knowledge/Modern-CPP.md)　·　[数据结构](02-Knowledge/Data-Structures.md)　·　[PyTorch](02-Knowledge/PyTorch.md)　·　[Transformer](02-Knowledge/Transformer.md)　·　[GPU 架构](02-Knowledge/GPU-Architecture.md)　·　[CUDA 与 Triton](02-Knowledge/CUDA-Programming.md)　·　[分布式](02-Knowledge/Distributed.md)　·　[性能工程](02-Knowledge/Performance.md)

## 分层面试

[基础辨析](03-Interview/Fundamentals.md)　·　[计算推导](03-Interview/Calculation.md)　·　[故障定位](03-Interview/Engineering.md)　·　[系统设计](03-Interview/System-Design.md)

题目供模拟练习，未归属具体企业。用支持折叠的 Markdown 阅读器，先口述再展开。可以在 Codex 打开此目录后说「用 $project-roadmap 带我学习 04，先从引用计数问起，一次一题，最后把我授权记录的错题追加到复盘表」。

## 资料与版本

- [上游提交 bb823b3e](https://github.com/GeeeekExplorer/nano-vllm/tree/bb823b3e06983d71485a8e1f23715ebd87d98ef8) 是本套阅读基线。云端先记录 git rev-parse HEAD。不同版本以实际实现为准。此目录是学习资料，运行实验需另外有项目和模型环境。
- 《nanovllm.md》模块 1–10 及对应答案分入同号章节，11–12 分入串联与毕业设计，自评表迁到进度页。小块长仅作推演，真实配置校验见 [Config](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/config.py)。
- 《必要知识.md》的知识缺口、周计划与并行练习见 Plan，分项验收进入对应专题，实验转入 04-Labs，资源与作品集见 [延伸阅读](02-Knowledge/Resources.md) 和毕业设计。参考硬件按云端实际分配替换，未假定卡型。
- 所有实验记录与个人进度保留空白。资料中的数字为推演、输入或测试条件，不能作为实测性能引用。

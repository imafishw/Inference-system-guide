# 基础能力自修 ｜ PyTorch、现代 C++ 与 CUDA

**[打开 30 天全量日程](Plan-30.md)**

**今天先做 [向量第 1 节](PyTorch/01-Vectors.md)**。先用 20 分钟学会从一排数读出元素、形状和类型。不要急着跑训练脚本，也不用先有 GPU。

## 怎样开始

用 VS Code 打开这一整个文件夹。在终端运行下面的命令。第一行适用于本机 PowerShell，第二行适用于已激活 PyTorch 环境的终端，二选一。数字 1 表示第 1 节。先手写答案，再按回车揭晓。把自己的代码另存成 practice01.py。

~~~powershell
& 'D:/Anaconda/envs/deeplearn/python.exe' examples/vectors.py 1
python examples/vectors.py 1
~~~

**第一天的小测**　不看资料，创建 [10,20,30,40]，输出形状、最后一个数、中间两个数。解释为什么 x[0] 和 x[:1] 的形状不同。能换一组数据做对再进入下一节。

## 一个月的学习顺序

原 12 周大纲按每两周 5 天重排。点开 [每日清单](Plan-30.md)，按天查看四条学习线、配套数学和验收。

| 日程 | 原阶段 | 重点 |
| --- | --- | --- |
| [Day 1–5](Plan-30.md#s1) | 第 1–2 周 | 张量入门、STL、数据表示与 GPU 架构 |
| [Day 6–10](Plan-30.md#s2) | 第 3–4 周 | 张量数学、现代内存管理与 CUDA 执行模型 |
| [Day 11–15](Plan-30.md#s3) | 第 5–6 周 | 自动求导、并发同步与基础归约 |
| [Day 16–20](Plan-30.md#s4) | 第 7–8 周 | Transformer、线程池与归一化算子 |
| [Day 21–25](Plan-30.md#s5) | 第 9–10 周 | 底层布局、内存池与性能分析 |
| [Day 26–30](Plan-30.md#s6) | 第 11–12 周 | 性能工具、扩展接入、综合复习与面试 |

[系统学习多线程](CPP/Threads.md) · [现代内存管理](CPP/Memory.md) · [训练基础](PyTorch/02-Training.md) · [CUDA 基础](CUDA/Basics.md) · [原检索选题](CUDA/Project.md)

## 示例怎么跑

Python 示例依赖 PyTorch，先用 CPU。按顺序做 [向量](examples/vectors.py)、[拟合直线](examples/line.py)、[检索参考](examples/search_ref.py)。[小语言模型](examples/torch_basics.py) 是后续选做。

[C++ 内存](examples/memory.cpp) 与 [多线程](examples/queue.cpp) 使用 C++17。Windows 在 VS 开发者终端运行，Linux 在有 g++ 的终端运行。

~~~text
cl /EHsc /std:c++17 examples/memory.cpp
cl /EHsc /std:c++17 examples/queue.cpp
~~~

~~~bash
g++ -std=c++17 examples/memory.cpp -o memory
g++ -std=c++17 -pthread examples/queue.cpp -o queue
~~~

[CUDA 归约代码](examples/reduce.cu) 的编译与测试见 CUDA 基础。示例是学习起点，请保留自己的版本、测试记录与未解决问题。

## 学习记录

| 日期 | 自己写出来的代码 | 预测错在哪里 | 下次换什么输入 |
| --- | --- | --- | --- |
| | | | |

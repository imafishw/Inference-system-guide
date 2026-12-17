# 30 天基础能力学习路线

[首页](README.md) · [向量练习](PyTorch/01-Vectors.md) · [内存](CPP/Memory.md) · [多线程](CPP/Threads.md) · [CUDA 入门](CUDA/Basics.md)

**范围**　完整保留 12 周大纲，每两周合并为 5 天。原计划按周划分，下面的逐日顺序是本次安排。每一天都有四条学习线和一项验收。数学随当天练习穿插。独立于 nano-vLLM，目标是能手写、推导和排错。

| 新日程 | 原进度 | 学习重点 |
| --- | --- | --- |
| [Day 1–5](#s1) | 第 1–2 周 | 张量入门、STL、数据表示与 GPU 架构 |
| [Day 6–10](#s2) | 第 3–4 周 | 张量数学、现代内存管理与 CUDA 执行模型 |
| [Day 11–15](#s3) | 第 5–6 周 | 自动求导、并发同步与基础归约 |
| [Day 16–20](#s4) | 第 7–8 周 | Transformer、线程池与归一化算子 |
| [Day 21–25](#s5) | 第 9–10 周 | 底层布局、内存池与性能分析 |
| [Day 26–30](#s6) | 第 11–12 周 | 性能工具、扩展接入、综合复习与面试 |

**每天怎么学**　先手算一个小输入，再自己写最小实现，最后跑边界用例。记录实际耗时和一个错因。时间不足时保留未通过项，次日先复测。进阶工具放在后十天，前面不要求先掌握。下方是一份排期，已有教程和代码均给出入口，部分新增主题需配合文末教材自学。

## S1

**张量入门、STL、数据表示与 GPU 架构**

用 [向量教程](PyTorch/01-Vectors.md) 配合 [逐题练习](examples/vectors.py)，每天改一次输入。

### Day 01

- **PyTorch**　读向量第 1 节，创建标量、向量、矩阵、三维张量，打印 shape、size、ndim、numel、dtype 和 device
- **现代 C++**　练指针、引用与 const，画局部变量的生存期
- **CUDA**　比较 CPU 和 GPU，记录云端设备型号、显存与 SM 数
- **系统与数学**　用二进制和补码表示 5 与 −5，解释位宽
- [ ] **验收**　闭卷区分 x[0] 与 x[:1]，打印三种形状

### Day 02

- **PyTorch**　做第 2 节，练负下标、切片与布尔掩码
- **现代 C++**　比较 vector、array、deque，记录查找与插入复杂度
- **CUDA**　画 Grid、Block、Warp、Thread 的关系
- **系统与数学**　把一维下标还原为矩阵行列，区分字节和元素偏移
- [ ] **验收**　手算 10 个元素每块 4 线程时的无效线程

### Day 03

- **PyTorch**　做第 3 节，区分逐元素乘、内积、外积、二范数
- **现代 C++**　练迭代器、范围循环、auto、decltype 和算法库
- **CUDA**　写 Hello CUDA，认识 host、device、global 与启动语法
- **系统与数学**　拆解 IEEE 754 的符号、指数和尾数，对比 FP16、BF16、FP32
- [ ] **验收**　用两条长度 3 的向量写出标量、向量、矩阵三种结果

### Day 04

- **PyTorch**　做第 4 节，练 reshape、view、flatten、transpose、permute
- **现代 C++**　用 lambda 和 sort 给结构体排序，比较值捕获与引用捕获
- **CUDA**　手算一维、二维、三维线程坐标和线性下标
- **系统与数学**　比较行主序和列主序，举例说明浮点舍入
- [ ] **验收**　手写矩阵转置，核对非方阵每个下标

### Day 05

- **PyTorch**　做第 5 节，练 squeeze、unsqueeze、cat、stack、split、chunk
- **现代 C++**　用 map、unordered_map、堆和队列做词频统计
- **CUDA**　分配显存，做 Host 到 Device 再回传的逐项检查
- **系统与数学**　计算一批张量的元素数和显存，解释溢出与下溢
- [ ] **验收**　闭卷拆分再拼回三维张量，测试 batch=1

## S2

**张量数学、现代内存管理与 CUDA 执行模型**

接着做向量第 6、7 节，参考 [内存示例](examples/memory.cpp) 和 [CUDA 入门](CUDA/Basics.md)。

### Day 06

- **PyTorch**　做第 6 节，练广播和 sum、mean、max、argmax 的 dim
- **现代 C++**　辨别左值、右值、拷贝与移动构造，打印调用顺序
- **CUDA**　写 Vector Add，验证 1、255、256、257 项
- **系统与数学**　画寄存器、Cache、主存层次，解释时间和空间局部性
- [ ] **验收**　解释为什么 (4,1) 与 (4,) 相减会得到 (4,4)

### Day 07

- **PyTorch**　做第 7 节，练 mm、matmul、bmm 和矩阵乘法
- **现代 C++**　练 std::move、std::forward、转发引用和完美转发
- **CUDA**　二维网格做矩阵加法，覆盖非方阵和尾块
- **系统与数学**　手算矩阵乘法内维与 FLOPs，比较顺序访问与跨行访问
- [ ] **验收**　独立做成绩统计器，换人数和权重后验证

### Day 08

- **PyTorch**　用 gather、scatter、index_select 按行选值与回填
- **现代 C++**　用 RAII 管理资源，对照 Rule of Zero 和 Rule of Five
- **CUDA**　区分 Global、Shared、Local Memory 和寄存器，写朴素转置
- **系统与数学**　画虚拟地址、页表、TLB 和物理页，解释一次缺页
- [ ] **验收**　画出重排前后索引，避免重复下标造成歧义

### Day 09

- **PyTorch**　用 einsum 对照批量矩阵乘法，手写稳定 Softmax
- **现代 C++**　运行 memory.cpp，区分 unique_ptr、shared_ptr、weak_ptr 与循环引用
- **CUDA**　改用共享内存分块转置，对比合并访存
- **系统与数学**　比较 malloc/free、new/delete、内存碎片和对齐
- [ ] **验收**　用极大 logits 验证减最大值，解释智能指针释放顺序

### Day 10

- **PyTorch**　练 clone、detach、contiguous，手写均值方差归一化
- **现代 C++**　写模板函数与模板类，练 constexpr 和对齐检查
- **CUDA**　比较共享内存 32 与 33 列布局，解释 Bank Conflict
- **系统与数学**　区分范数、均值、方差，计算一个三维张量的 stride
- [ ] **验收**　提交两版转置正确性结果和内存布局图

## S3

**自动求导、并发同步与基础归约**

从 [训练教程](PyTorch/02-Training.md) 开始，配合 [多线程教程](CPP/Threads.md) 与 [归约程序](examples/reduce.cu)。

### Day 11

- **PyTorch**　按训练第 8–9 节手算导数、偏导和链式法则，再用 autograd 检查
- **现代 C++**　用 thread 起两个线程，练参数传递、join 和引用捕获
- **CUDA**　比较线程同步与原子操作，手写直方图
- **系统与数学**　对比进程、线程、调度与上下文切换
- [ ] **验收**　换输入推导梯度并解释为何重复反传会累加

### Day 12

- **PyTorch**　画计算图，跟踪 backward 和清空梯度，运行 line.py
- **现代 C++**　用 mutex、lock_guard、unique_lock 防止数据竞争
- **CUDA**　比较全局原子直方图和块内局部统计再合并
- **系统与数学**　手推梯度下降，区分互斥锁、信号量和死锁
- [ ] **验收**　拟合另一条直线，比较一步更新前后的误差

### Day 13

- **PyTorch**　实现 nn.Module、Linear、Embedding，检查参数注册
- **现代 C++**　用 condition_variable 写生产者消费者队列，测试空队列关闭
- **CUDA**　读 reduce.cu，画共享内存树形 Reduction
- **系统与数学**　画死锁等待环，用固定锁顺序消除它
- [ ] **验收**　解释为什么条件变量要检查谓词，手算八项归约

### Day 14

- **PyTorch**　比较 ReLU、SiLU、MSE 和交叉熵，练 Dataset、DataLoader
- **现代 C++**　用 promise、future 传递结果和异常，处理超时
- **CUDA**　用 Warp Shuffle 写块内求和，测试不足一整 warp 的输入
- **系统与数学**　比较管道、共享内存、Socket 的通信边界
- [ ] **验收**　训练四点分类器，核对最后一个小批次的形状

### Day 15

- **PyTorch**　对照 SGD、Adam、AdamW，保存加载模型与优化器，复写完整训练循环
- **现代 C++**　运行 queue.cpp，改为有界队列，覆盖多个生产者与消费者
- **CUDA**　用 max 和 sum 两次归约实现稳定 Softmax
- **系统与数学**　比较并发和并行，手算吞吐量与单次延迟
- [ ] **验收**　从 checkpoint 继续训练，核对步数；测全负值和大数

## S4

**Transformer、线程池与归一化算子**

使用 [小语言模型](examples/torch_basics.py) 和 [多线程队列](examples/queue.cpp) 作为对照。

### Day 16

- **PyTorch**　手写 Linear，复制权重后对照 nn.Linear 前向与梯度
- **现代 C++**　用 atomic 计数，比较 relaxed 和 acquire/release
- **CUDA**　做单行与多行 Softmax，对照 PyTorch，检查尾部掩码
- **系统与数学**　分析缓存一致性与伪共享，区分原子性和可见性
- [ ] **验收**　举出只用原子计数器仍不能保护队列的反例

### Day 17

- **PyTorch**　手写 LayerNorm 和 RMSNorm，区分减均值与平方均值
- **现代 C++**　将队列扩成线程池，提交带返回值任务
- **CUDA**　用归约实现 RMSNorm 和 LayerNorm，两次读写与融合版对照
- **系统与数学**　推导均值、方差、均方根，解释 epsilon
- [ ] **验收**　用全零、常量和宽度 257 测两种归一化

### Day 18

- **PyTorch**　手写带因果掩码的 Self-Attention，推导 QK 转置和缩放
- **现代 C++**　补线程池异常传播、停止接单和排空测试
- **CUDA**　融合残差加法与 RMSNorm，写出临时张量的读写次数
- **系统与数学**　手算注意力权重、条件概率及期望
- [ ] **验收**　修改最后一个词，验证前面输出不变

### Day 19

- **PyTorch**　实现 Multi-Head Attention，画 MHA、MQA、GQA 的头数与形状
- **现代 C++**　写 SPSC 队列原型，学习无锁进度保证与 ABA 风险
- **CUDA**　用 CPU 和 PyTorch 对照 GPU 点积，写朴素 GEMM
- **系统与数学**　计算不同 KV 头数下的显存和带宽需求
- [ ] **验收**　提交形状表，验证 3×5 乘 5×7

### Day 20

- **PyTorch**　手写 RoPE 和 Transformer Block，运行小语言模型训练与生成
- **现代 C++**　压力测试并发队列，验证无漏取、无重复、可关闭
- **CUDA**　比较 GEMM 中每线程单元素和分块数据复用
- **系统与数学**　用 Amdahl 定律计算局部加速的全局上限
- [ ] **验收**　保存模型再加载，生成四个新符号并说明因果约束

## S5

**底层布局、内存池与性能分析**

以 [内存管理](CPP/Memory.md) 与 [CUDA 基础](CUDA/Basics.md) 为起点，先核对结果再计时。

### Day 21

- **PyTorch**　检查 Storage、storage_offset、Stride、视图和拷贝
- **现代 C++**　实现固定槽内存池，测试耗尽、归还和重复释放
- **CUDA**　写 shared memory tiled GEMM，处理非整齐边界
- **系统与数学**　按编译、汇编、链接顺序查看产物，区分静态库与动态库
- [ ] **验收**　画出切片的真实元素偏移，核对朴素和分块结果

### Day 22

- **PyTorch**　对照 Pinned Memory、普通主机内存和 non_blocking 复制
- **现代 C++**　实现简易 Allocator，对比 PMR 和单调资源的批量释放
- **CUDA**　用 Stream 与 Event 表达跨流依赖
- **系统与数学**　估算传输带宽和理论拷贝时间，区分主机与设备计时
- [ ] **验收**　记录复制结束的证据，测试提前复用源缓冲的风险

### Day 23

- **PyTorch**　用 autocast 和 GradScaler 练混合精度，比较 FP32 参考
- **现代 C++**　用 CMake 构建多文件工程与单元测试，排查未定义符号
- **CUDA**　尝试双缓冲重叠计算与异步传输
- **系统与数学**　比较浮点误差、动态范围和梯度下溢
- [ ] **验收**　给出最大绝对误差、相对误差及拷贝时间线

### Day 24

- **PyTorch**　用 PyTorch Profiler 标记前向、反向、数据搬运
- **现代 C++**　用 GDB 查调用栈，分别用 ASan、UBSan 和 TSan 排查
- **CUDA**　用 Nsight Systems 看时间线，用 Nsight Compute 看访存
- **系统与数学**　手算 Roofline、算术强度、峰值 FLOPs 与带宽上限
- [ ] **验收**　找一个瓶颈并用改变单一变量的实验验证

### Day 25

- **PyTorch**　对照 eager 与 torch.compile，区分首次编译与稳态
- **现代 C++**　练模板诊断与 CRTP，比较静态和动态分派
- **CUDA**　对照 tiled GEMM 与 cuBLAS，扫描 tile 大小
- **系统与数学**　解释占用率、寄存器压力与结果波动
- [ ] **验收**　提交不同形状的正确性、延迟、GFLOP/s 对照

## S6

**性能工具、扩展接入、综合复习与面试**

先验收基础算子。原有 [检索选题](CUDA/Project.md) 和 [参考程序](examples/search_ref.py) 保留为延伸阅读。

### Day 26

- **PyTorch**　做 CUDA Graph 的预热、捕获、固定输入缓冲与重放
- **现代 C++**　用模板元编程写编译期类型检查，复习 constexpr
- **CUDA**　改变批量，检查图重放形状和地址限制
- **系统与数学**　区分提交开销、设备执行和端到端时间
- [ ] **验收**　用新输入重放并核对结果，解释何时应回退

### Day 27

- **PyTorch**　用 PyTorch Extension 接入一个自定义 CUDA 算子
- **现代 C++**　复习 ABI、动态链接及扩展绑定，阅读构建日志
- **CUDA**　为 Vector Add 加设备、类型、形状和连续性检查
- **系统与数学**　比较连续与非连续布局的访问代价
- [ ] **验收**　从 Python 调用扩展，测试错误输入和非整齐长度

### Day 28

- **PyTorch**　对自定义算子补数值测试，明确前向与反向支持范围
- **现代 C++**　用 C++20 协程写最小挂起和恢复示例，对比线程
- **CUDA**　优化一次 Reduction 或 Softmax，比较两版基准
- **系统与数学**　按消息大小分析固定开销与有效带宽
- [ ] **验收**　说明哪些结果能复现，哪些只在当前硬件成立

### Day 29

- **PyTorch**　闭卷重写张量索引、广播、自动求导和简化注意力
- **现代 C++**　白板复写 RAII 资源类、线程池和页池核心逻辑
- **CUDA**　复跑转置、直方图、归约、归一化、GEMM，保留原始数据
- **系统与数学**　抽查页表、调度、锁和缓存，复算带宽与显存
- [ ] **验收**　模拟实习面试，按原理、实现、排障各追问一轮

### Day 30

- **PyTorch**　复跑训练与推理，解释混合精度、Profiler、编译和图捕获的边界
- **现代 C++**　完成 C++ 所有权、并发与工程工具错题复测
- **CUDA**　对比朴素和优化算子，整理正确性、误差和性能报告
- **系统与数学**　串联 CPU、内存、传输与 GPU，解释最大瓶颈
- [ ] **验收**　逐项复核四条线和数学，留下代码、实验记录、未通过项与复测日期

## 教材入口

- [PyTorch 基础教程](https://docs.pytorch.org/tutorials/beginner/basics/intro.html) · [张量操作](https://docs.pytorch.org/docs/stable/torch.html) · [CUDA 语义](https://docs.pytorch.org/docs/stable/notes/cuda.html)
- [C++ 语言与标准库](https://en.cppreference.com/w/cpp.html) · [并发库](https://en.cppreference.com/w/cpp/thread.html) · [CMake 教程](https://cmake.org/cmake/help/latest/guide/tutorial/index.html)
- [CUDA 编程指南](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html) · [CUDA 优化指南](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html)
- [操作系统导论 OSTEP](https://pages.cs.wisc.edu/~remzi/OSTEP/) · [动手学深度学习 · 数学预备知识](https://zh.d2l.ai/chapter_preliminaries/index.html)

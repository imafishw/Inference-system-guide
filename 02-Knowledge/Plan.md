[路线图](../ROADMAP.md)　/　[进度](../05-Review/Progress.md)　/　[错题](../05-Review/Mistakes.md)

# 30 天全量并行计划 ｜ AI Infra 实习准备

> **原 12 周任务全部保留**　按学习顺序合并到 30 天，平均每天推进原计划 2.8 个日历日。若严格每天只做两天的量，需要 42 天。下表将原来按周列出的任务细分到天，原文没有逐日划分。

[第 1–8 天](#s1)　·　[第 9–13 天](#s2)　·　[第 14–20 天](#s3)　·　[第 21–30 天](#s4)　·　[原始计划全文](#original)

**时间预算**　原每周 15–20 小时折合每天 6–8 小时净学习，连续 30 天。它是折算值，编译、排障与刷题可能让实际用时更长。每天可先排源码 2 小时、现代 C++ 1 小时、PyTorch 与 GPU 实验 2 小时、算法 2 小时、面试复盘 30 分钟。当天未通过的验收项写入[进度表](../05-Review/Progress.md)，不要因日期到了自动勾选。

**每天固定做**　按[算法题单](Data-Structures.md)完成 5 道不同的题，复做错题另计。按所读模块完成原章自测题和[四类面试题](../README.md)，分散在该模块的学习日。第 20 天前覆盖 51 道自测和 40 道模拟题。之后换输入复测，保留原有 L1–L3 验收标准。云端实验按 [E1–E10](../04-Labs/Index.md) 记录。需要双卡时按实际资源安排，没跑的标为待验证。

**原周任务如何接上**　“原日”按原阶段等分，仅用于核对工作量。每过原 7 天交一份短笔记、一个可运行实验和一个 C++ 练习，可直接用当天成果。每过原 14 天按各专题验收。原稿中可选的任务仍可选。

## S1

### 请求、调度与 KV 池 · 第 1–8 天

#### Day 01　｜　原日 1–3

- **源码**　01 读 Config、generate 和 step，画两轮生成
- **现代 C++**　CMake 多文件 CLI，值语义与参数校验
- **PyTorch / GPU**　张量版最小生成循环，比较 eval 与 inference_mode
- [ ] **交付**　E1 云端环境与单卡基线　·　算法累计 5 题

#### Day 02　｜　原日 4–5

- **源码**　02 跟踪 EOS、抢占和序列化
- **现代 C++**　实现 Sequence，测试拷贝、移动和析构
- **PyTorch / GPU**　切片与 stride，比较 view 和 reshape
- [ ] **交付**　请求状态表与往返测试　·　算法累计 10 题

#### Day 03　｜　原日 6–8

- **源码**　03 手算预填充和解码队列
- **现代 C++**　deque 双队列，写分块调度器
- **PyTorch / GPU**　用张量记录每轮输入与有效长度
- [ ] **交付**　改变预算，复查队头阻塞　·　算法累计 15 题

#### Day 04　｜　原日 9–11

- **源码**　03 重放抢占与回收
- **现代 C++**　实现环形队列和线程池，验证关闭与唤醒
- **PyTorch / GPU**　用 Module 和 autograd 检查线性层梯度
- [ ] **交付**　两条短请求加长请求的时序　·　算法累计 20 题

#### Day 05　｜　原日 12–13

- **源码**　04 计算 KV 容量与尾块浪费
- **现代 C++**　页池、RAII 借用凭证、引用计数
- **PyTorch / GPU**　手写带因果掩码的 attention 前向
- [ ] **交付**　验证释放顺序与共享页　·　算法累计 25 题

#### Day 06　｜　原日 14–16

- **源码**　04 跟踪哈希链和缓存命中
- **现代 C++**　实现 LRU、LFU 和 Trie
- **PyTorch / GPU**　用索引构造相同前缀与不同尾部
- [ ] **交付**　E3 冷启动、同批与跨批对照　·　算法累计 30 题

#### Day 07　｜　原日 17–18

- **源码**　04 对照页分配与准入条件
- **现代 C++**　实现 free/used 与哈希链，写随机单测
- **PyTorch / GPU**　用布尔掩码检查所有未写槽
- [ ] **交付**　E4 扫预算、块长、并发与显存比例　·　算法累计 35 题

#### Day 08　｜　原日 19–21

- **源码**　串联 01–04，讲清一次抢占
- **现代 C++**　合并调度与页池，跑 CMake 测试
- **PyTorch / GPU**　对照朴素 attention 与分步缓存输出
- [ ] **交付**　交付页池模拟器、时序图、40 题　·　算法累计 40 题

## S2

### 输入、内核与模型 · 第 9–13 天

#### Day 09　｜　原日 22–24

- **源码**　05 手算 cu_seqlens 与 slot_mapping
- **现代 C++**　实现 arena 分配器，检查对齐
- **PyTorch / GPU**　复现扁平输入，用 pinned memory 对比异步复制
- [ ] **交付**　记录输入张量快照与传输耗时　·　算法累计 45 题

#### Day 10　｜　原日 25–27

- **源码**　05 追踪 Context 设置、异常和清理
- **现代 C++**　给调度器增加异常回归测试
- **PyTorch / GPU**　用 stream 与 event 检查依赖，写 Triton 逐元素算子
- [ ] **交付**　输出 profiler 时间线　·　算法累计 50 题

#### Day 11　｜　原日 28–29

- **源码**　06 核对跨页 store 与读取边界
- **现代 C++**　写带边界检查的张量视图
- **PyTorch / GPU**　手写在线 softmax，写 Triton softmax
- [ ] **交付**　E6 对照参考索引和实际 KV 写入　·　算法累计 55 题

#### Day 12　｜　原日 30–32

- **源码**　07 推导 GQA 与 QKV 分片
- **现代 C++**　模板化线性层，核对切片形状
- **PyTorch / GPU**　复现 RMSNorm、RoPE、SwiGLU，写 Triton RMSNorm
- [ ] **交付**　与参考实现比误差，接入一个融合算子　·　算法累计 60 题

#### Day 13　｜　原日 33–35

- **源码**　07 对照权重映射与 HF logits
- **现代 C++**　补齐 BlockManager 和 Scheduler 单测
- **PyTorch / GPU**　测混合精度、torch.compile 和 eager
- [ ] **交付**　E2 同一模型单卡与双卡首轮对齐　·　算法累计 65 题

## S3

### 采样、并行与图优化 · 第 14–20 天

#### Day 14　｜　原日 36–38

- **源码**　08 推导 Gumbel-max 与温度
- **现代 C++**　用堆实现 top-k，测试并列值
- **PyTorch / GPU**　对照 multinomial 频率，写 CUDA vector add
- [ ] **交付**　采样概率表与边界测试　·　算法累计 70 题

#### Day 15　｜　原日 39–41

- **源码**　08 设计采样扩展和回退
- **现代 C++**　实现内存池与线程安全队列
- **PyTorch / GPU**　写 CUDA reduction 与 softmax，验证非整齐宽度
- [ ] **交付**　比较 PyTorch 基线，记录误差　·　算法累计 75 题

#### Day 16　｜　原日 42–44

- **源码**　09 画 IPC 控制流与集合通信
- **现代 C++**　实现 SPSC 环形队列及共享内存示例
- **PyTorch / GPU**　用 torch.distributed 做 gather 与 all-reduce
- [ ] **交付**　E9 拓扑、消息大小与通信曲线　·　算法累计 80 题

#### Day 17　｜　原日 45–47

- **源码**　09 解释 TP 切分与通信代价
- **现代 C++**　扩展 MPSC，测试阻塞与退出
- **PyTorch / GPU**　写 CUDA transpose，比较共享内存填充
- [ ] **交付**　E2 补齐不同模型规模对照与归因　·　算法累计 85 题

#### Day 18　｜　原日 48–50

- **源码**　10 核对图捕获和重放档位
- **现代 C++**　实现计时和分位数工具
- **PyTorch / GPU**　写 CUDA LayerNorm，接入 PyTorch 扩展
- [ ] **交付**　E5 对照 eager 与 Graph，采集 Nsight 时间线　·　算法累计 90 题

#### Day 19　｜　原日 51–53

- **源码**　10 分析填充与内存池开销
- **现代 C++**　检查计时开销、锁竞争与生命周期
- **PyTorch / GPU**　给两个 CUDA 内核做预热、正确性和性能对照
- [ ] **交付**　确定 E10 改造方案与回归样例　·　算法累计 95 题

#### Day 20　｜　原日 54–56

- **源码**　闭卷复原 01–10，完成改造初版
- **现代 C++**　用 ASan 检查模拟器，补边界用例
- **PyTorch / GPU**　对照改造前后输出，探查首个误差点
- [ ] **交付**　提交改动、基线数据和失败案例　·　算法累计 100 题

## S4

### 算子优化、改造与答辩 · 第 21–30 天

#### Day 21　｜　原日 57–59

- **源码**　读量化与 KV 量化，估算容量
- **现代 C++**　读 ggml 张量布局，复现索引计算
- **PyTorch / GPU**　做权重与 KV 模拟量化误差对比
- [ ] **交付**　按上下文长度列显存和误差　·　算法累计 105 题

#### Day 22　｜　原日 60–62

- **源码**　推演投机解码的接受与拒绝
- **现代 C++**　写小型接受率统计器
- **PyTorch / GPU**　实现草稿验证玩具例，检查概率分布
- [ ] **交付**　列出草稿开销与收益边界　·　算法累计 110 题

#### Day 23　｜　原日 63–64

- **源码**　读 GEMM 分块与算术强度
- **现代 C++**　核对矩阵布局、对齐与边界
- **PyTorch / GPU**　写 naive 和 shared memory tiled GEMM
- [ ] **交付**　E7 对照 cuBLAS，报告 GFLOP/s　·　算法累计 115 题

#### Day 24　｜　原日 65–67

- **源码**　分析 warp 归约与数据搬运
- **现代 C++**　复盘 OS、缓存与同步开销
- **PyTorch / GPU**　试 warp 原语、异步拷贝，优化 CUDA 内核一
- [ ] **交付**　比较带宽、占用率和计时　·　算法累计 120 题

#### Day 25　｜　原日 68–70

- **源码**　推导在线归一化的合并公式
- **现代 C++**　实现分块参考计算
- **PyTorch / GPU**　写简化 FlashAttention，检查因果掩码
- [ ] **交付**　E8 对照 FP32 和 flash-attn　·　算法累计 125 题

#### Day 26　｜　原日 71–73

- **源码**　比较调度优化与内核收益
- **现代 C++**　让模拟器重放相同负载
- **PyTorch / GPU**　优化 CUDA 内核二与 Triton 内核一
- [ ] **交付**　输出优化前后数据与 Nsight 证据　·　算法累计 130 题

#### Day 27　｜　原日 74–76

- **源码**　完成采样与算子专项
- **现代 C++**　测试 top-p 边界和重复 token
- **PyTorch / GPU**　写融合采样原型，优化 Triton 内核二
- [ ] **交付**　汇总 CUDA 两项、Triton 两项和扩展　·　算法累计 135 题

#### Day 28　｜　原日 77–78

- **源码**　E10 对照改造前后完整负载
- **现代 C++**　整理模拟器构建说明及测试
- **PyTorch / GPU**　核对 logits、吞吐、尾延迟和峰值显存
- [ ] **交付**　技术报告初稿，第一轮原理面试　·　算法累计 140 题

#### Day 29　｜　原日 79–81

- **源码**　回看全部错题与跨模块调用
- **现代 C++**　白板实现 LRU、队列，复查复杂度
- **PyTorch / GPU**　现场手写 RMSNorm 或 softmax 并测误差
- [ ] **交付**　第二轮手写面试，补齐算法记录　·　算法累计 145 题

#### Day 30　｜　原日 82–84

- **源码**　答辩并复跑毕业设计
- **现代 C++**　复现 C++ 作品，验收 150 题
- **PyTorch / GPU**　从干净进程复跑关键性能对照
- [ ] **交付**　第三轮系统设计面试，提交三份作品　·　算法累计 150 题

---

## Original

### 原始 12 周计划与全部验收要求

以下保留原稿供核对。执行日期以上方 30 天日程为准。

[路线图](../ROADMAP.md)　/　[进度](../05-Review/Progress.md)　/　[错题](../05-Review/Mistakes.md)

## 并行学习计划

以下是可选的 12 周安排。默认重心是推理系统与算子，周次和题量不作为硬性门槛。云端只有一张卡时，把多卡任务记录为待验证。

- [现代 C++](../02-Knowledge/Modern-CPP.md)　→　[请求生命周期](../01-Project/02-Sequence.md)　·　[张量并行和进程通信](../01-Project/09-TensorParallel.md)

- [数据结构](../02-Knowledge/Data-Structures.md)　→　[请求生命周期](../01-Project/02-Sequence.md)　·　[调度与抢占](../01-Project/03-Scheduler.md)　·　[分页与前缀复用](../01-Project/04-BlockManager.md)

- [PyTorch](../02-Knowledge/PyTorch.md)　→　[输入组织与上下文](../01-Project/05-ModelRunner.md)　·　[Qwen3 与算子](../01-Project/07-Qwen3.md)　·　[采样与概率](../01-Project/08-Sampler.md)

- [Transformer](../02-Knowledge/Transformer.md)　→　[引擎与请求入口](../01-Project/01-Architecture.md)　·　[注意力与缓存写入](../01-Project/06-Attention.md)　·　[Qwen3 与算子](../01-Project/07-Qwen3.md)　·　[采样与概率](../01-Project/08-Sampler.md)

- [GPU 架构](../02-Knowledge/GPU-Architecture.md)　→　[分页与前缀复用](../01-Project/04-BlockManager.md)　·　[输入组织与上下文](../01-Project/05-ModelRunner.md)　·　[注意力与缓存写入](../01-Project/06-Attention.md)

- [CUDA 与 Triton](../02-Knowledge/CUDA-Programming.md)　→　[注意力与缓存写入](../01-Project/06-Attention.md)　·　[CUDA Graph 与性能](../01-Project/10-CUDAGraph.md)

- [分布式](../02-Knowledge/Distributed.md)　→　[张量并行和进程通信](../01-Project/09-TensorParallel.md)

- [性能工程](../02-Knowledge/Performance.md)　→　[引擎与请求入口](../01-Project/01-Architecture.md)　·　[调度与抢占](../01-Project/03-Scheduler.md)　·　[CUDA Graph 与性能](../01-Project/10-CUDAGraph.md)

## 能力盘点

**A. 必须补（核心）**
1. **现代 C++（超出 OOP）**：值语义与移动语义、RAII、智能指针、模板与泛型、constexpr、lambda、`std::thread/atomic` 内存模型、编译链接与 CMake、gdb/ASan/TSan。
2. **PyTorch 深入熟练**：shape/stride/contiguous、view vs copy、广播、dtype、`autograd`、`nn.Module`/`state_dict`、safetensors、`torch.inference_mode()`、`torch.cuda`（stream/event/memory_stats、pinned memory）、`torch.profiler`、自定义算子接入（`torch.utils.cpp_extension` / pybind11 / `torch.library`）、`torch.distributed` 基础集合通信（NCCL）。
3. **GPU 体系结构与 CUDA 基础**：execution model（grid/block/warp/thread、SIMT）、内存层次（global/shared/register/L1/L2、合并访存、bank conflict）、同步、occupancy、stream/event、Nsight Compute/Systems、roofline 与算术强度、memory-bound vs compute-bound。
4. **算子开发能力**：CUDA C++ kernel（elementwise → reduction → softmax → layernorm → transpose → tiled matmul → 简化 FlashAttention）、Triton kernel、warp 原语、shared memory 优化、异步拷贝/流水线基础、Tensor Core 概念（MMA/WMMA/CUTLASS/CuTe 了解）。
5. **推理系统知识**：KV cache / PagedAttention / 前缀缓存、continuous batching、chunked prefill、preemption、FlashAttention/FlashDecoding、CUDA Graph、TP 推理、量化（INT8/INT4/FP8、GPTQ/AWQ 概念）、speculative decoding（了解）。
6. **算法与数据结构（C++）**：中等题熟练；infra 设计题：LRU/LFU、环形缓冲、线程安全队列、内存池、Trie、调度堆。
7. **计算机系统与性能工程**：OS（进程线程、虚拟内存、mmap、IO）、计算机组成（cache、内存带宽、PCIe/NVLink）、Linux 工具、benchmark 方法（warmup、延迟/吞吐/P99）、显存与 FLOPs 估算。

**B. 推理/算子岗位补充**
- 模型推理全链路：tokenizer、采样（temperature/top-k/top-p）、chat template、权重格式（safetensors/GGUF/ONNX）。
- PyTorch 编译与图优化概念：`torch.compile`、Dynamo/Inductor 基本认识、CUDA Graph 捕获条件。
- 多卡：NCCL 通信原语、TP 切分规则、通信-计算重叠、P2P/NVLink 拓扑（`nvidia-smi topo -m`）。
- 读源码能力：nano-vllm、vllm 核心目录、llama.cpp/ggml 局部、flash-attention 示例。

**C. 训练平台方向（选修，够讲清楚即可）**
- DDP/FSDP/ZeRO 基本概念与显存公式、TP/PP/EP 差异、集合通信、混合精度与 loss scaling、checkpoint 分片、Slurm/K8s 概念。
- 如后续要投训练平台，再单独补 Megatron/ZeRO 论文和 FSDP 实验；当前不占主线时间。

**D. 工程与软实力**
- Git 进阶、CMake 多文件工程、pytest/gtest、CI、debug 工具、技术文档与 benchmark 报告。
- 论文阅读与复现：Attention、FlashAttention、PagedAttention/vLLM、Orca。
- 项目表达：3 分钟/10 分钟两版讲解，强调设计取舍和踩坑。



总体原则：**不要等"学完 C++ 再学框架"**。每周围绕 nano-vllm 的一个模块，产出 C++/PyTorch/CUDA 三类小作业，让每一份时间都落在可展示的作品上。

每周 15–20 小时建议分配：
- 40% 推理系统（nano-vllm / 论文 / 调度与 KV cache 改造）
- 30% 算子（CUDA/Triton kernel + 性能分析）
- 20% C++ 与算法（每天 1–2 题 + 每周一个小型 C++ 系统练习）
- 10% PyTorch/分布式/复盘（双卡实验、NCCL、笔记）



## 里程碑

| 阶段 | 周次 | 推理系统主线 | C++ / 算法 | PyTorch / 算子（CUDA/Triton） | 验收产出 |
|---|---|---|---|---|---|
| 一 | 1–3 | nano-vllm 模块 1–4（Engine/Sequence/Scheduler/BlockManager） | 现代 C++ 复习；C++ 实现 LRU cache、环形队列、线程池；每天 1–3 算法题 | PyTorch 张量语义/autograd/Module 手写 attention 前向；跑通 `example.py`、`bench.py`（单卡基线） | 能讲清请求生命周期；C++ KV 块分配模拟器；算法 ≥40 题；有基线吞吐数据 |
| 二 | 4–5 | 模块 5–7（Context/ModelRunner/Attention/Qwen3） | C++ 重写 BlockManager/Scheduler 核心逻辑（带单测、CMake） | PyTorch 混合精度/`inference_mode`/pinned memory/profiler；**Triton 入门**：elementwise、softmax、RMSNorm | 双卡跑通 `tensor_parallel_size=2`（Qwen3-0.6B 或 1.7B）并记录 TP=1 vs TP=2 数据；Triton kernel 正确性通过 |
| 三 | 6–8 | 模块 8–10 + 毕业设计（改 nano-vllm：采样/统计/混合 batch 任选） | 线程安全队列/内存池；开始系统基础：OS/组成原理/性能 | **CUDA C++ 入门**：execution model、内存层次；手写 vector add → reduction → transpose → softmax → layernorm；接入 PyTorch 扩展 | nano-vllm 有一个可量化改动；2 个 CUDA kernel 正确 + 与 PyTorch 性能对比；Nsight 初步使用 |
| 四 | 9–12 | 推理专项：量化、FlashAttention、speculative decoding 了解、调度/调度器深度优化 | 算法题保持；读 C++ 开源项目局部（如 llama.cpp/ggml） | **算子专项**：tiled matmul（shared memory、cuBLAS 对比）、简化 FlashAttention、warp 原语、异步拷贝；Triton/CUDA 各完成 2 个优化 kernel；Nsight 报告 | 4 个以上有前后数据对比的 kernel；一个 PyTorch CUDA 扩展；技术报告 + 模拟面试 |

> 压缩到 6–8 周：保阶段一（缩到 2 周）、阶段三与四的核心实验，算法题每天保底 1 道。

## 源码与三条练习线

| nano-vllm 模块 | C++ 任务 | PyTorch 任务 | 算子/系统任务（云端双卡 可做） |
|---|---|---|---|
| 1. LLMEngine / Config | CMake 多文件 CLI/配置小工具 | 最小生成循环（tensor 版）；`inference_mode`、pin_memory | 观察显存占用、`nvidia-smi`、双卡可见性 |
| 2. Sequence | 用 struct/class 实现状态机与序列化 | shape/stride/view/slice 练习；复现 Sequence 切片 | host/device 拷贝、异步拷贝小实验（stream/event） |
| 3. Scheduler | C++ 实现 waiting/running + chunked prefill 模拟 | — | benchmark 方法（吞吐/延迟/P99）、不同 `max_num_batched_tokens` 扫描 |
| 4. BlockManager | **C++ 重写** Block、free/used、hash 链、ref_count、LRU 淘汰 + 单测 | — | 显存/块计算；前缀缓存实验（同前缀 prompt，观察命中与吞吐） |
| 5. Context / ModelRunner | 实现小 arena/内存池分配器 | 打印并手算 `cu_seqlens`、`slot_mapping`；pinned memory async copy | pinned memory + non_blocking 拷贝耗时对比；双卡 NCCL 带宽测试 |
| 6. Attention | 实现环形 buffer；算法题：滑动窗口/单调队列 | 手写 online softmax attention，对照 flash-attn 理解 | **核心**：Triton softmax/layernorm → CUDA reduction/softmax/layernorm → tiled matmul → 简化 FlashAttention；Nsight 分析 |
| 7. Qwen3 / layers | 模板化线性层/张量视图小工具；读 ggml 张量实现 | 复现 RMSNorm/RoPE/SwiGLU；对齐 HF 输出；理解权重加载 | **核心**：写 fused RMSNorm/RoPE/store_kvcache 的 Triton 或 CUDA 版本接入 nano-vllm；对比 `@torch.compile` |
| 8. Sampler | 堆/top-k/随机采样算法题；LRU cache | Gumbel-max vs `multinomial` 统计验证 | CUDA/Triton 实现 softmax + top-k/top-p 采样 kernel（warp reduction/atomic） |
| 9. TP 与 IPC | 线程安全 SPSC/MPSC 环形队列 + shared memory 小 demo | `torch.distributed` all-reduce/gather 小实验（gloo/nccl） | **双卡实验**：nano-vllm TP=2；测 `nvidia-smi topo -m`、`NCCL_DEBUG=INFO`、P2P 开关影响、ring all-reduce 原理 |
| 10. CUDA Graph / 性能 | 性能计时/统计小工具 | `torch.profiler` 找瓶颈；`torch.compile` 观察 | 对比 eager vs CUDA Graph 的 kernel launch/吞吐；Nsight Systems 时间线 |

## 复盘节奏



- **不要囤课**：每个知识点立刻写 20–100 行代码验证；每周一份短笔记 + 一个可运行实验。
- **算法题不要断**：每天至少 1 题，20 分钟限时；框架/项目忙时保底 1 题。
- **三线挂靠主线**：C++/CUDA/PyTorch 任务尽量落在 nano-vllm 模块上，避免三线割裂。
- **双卡实验先正确后性能**：先让 TP=2 跑通并验证与 TP=1 采样前 logits 在容差内一致，再谈速度；所有性能结论必须有多次测量与 warmup。
- **每两周自检**：对照各专业知识页的验收清单勾选；时间不够时砍掉选修（训练平台专项）和较低收益的实验（如复杂量化），保证 **推理系统 + 算子** 两条主线各自有完整作品。
- **面试准备**：先练"讲清 nano-vllm 的 Scheduler + BlockManager"3 分钟版本，再练"讲清自己的 CUDA kernel 优化"10 分钟版本，最后做 2–3 次模拟面试（理论追问 + 手写 kernel/算法 + 系统设计）。训练平台问题只准备高频基础题即可。




[阅读清单](../02-Knowledge/Resources.md)

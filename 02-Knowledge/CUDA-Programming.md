[路线图](../ROADMAP.md)　/　[进度](../05-Review/Progress.md)　/　[错题](../05-Review/Mistakes.md)

# CUDA 与 Triton ｜ 先建立正确性基线

> 症状：新内核在 1024 列正常，换 1025 列结果跳变。优先检查尾部掩码、归约初值和同步范围。
## 归约与稳定性

以一行一个程序的 RMSNorm 为例，载入 x，越界 lane 填 0，以 FP32 累加平方，除以真实宽度 D 后加 ε，乘 rsqrt 与权重，最后掩码写回。输入 [3,4]、权重全 1，忽略 ε 时分母 √12.5。若向上补成 4 个 lane 却除以 4，结果会多乘 √2。求最大值时无效 lane 应填负无穷。

## 在线 softmax 推导

保留目前最大值 m、指数和 l、未归一化加权和 o。新块分数 s 与值 V 到达时，令 m′=max(m,max s)，α=exp(m−m′)，更新 l′=αl+Σexp(s−m′)，o′=αo+Σexp(s−m′)V。结束才除以 l。第一块分数 0、值 2，第二块分数 ln3、值 6，新和为 4/3，分子为 20/3，结果 5。全掩码块需单独处理，避免负无穷相减。

## 从正确到快

CUDA C++ 中跨 warp 归约通常用共享内存与块内同步，不要让部分线程提前退出而其余线程进入块级屏障。Triton 先扫 BLOCK 和 num_warps，再检查寄存器溢出。用 D=1、127、128、129、1025、极大值和非连续切片做测试；不支持的输入须明确拒绝或回退。

## 算子/CUDA 路线（核心，必须每步有正确性 + 性能数据）

按顺序推进，每个 kernel 都先写对、再用 Nsight/计时优化：

1. **执行模型**：grid/block/thread、warp=32、线程索引、grid-stride loop；写 vector add、矩阵转置。
2. **内存层次**：global/shared/register、合并访存（coalescing）、bank conflict、shared memory tiling；写 tiled matmul，记录带宽/耗时并对照 cuBLAS。
3. **同步与归约**：`__syncthreads`、warp shuffle 归约；实现 sum reduction、softmax、layernorm。
4. **原子与扫描**：atomicAdd、prefix scan（block/grid 级）；histogram、top-k 等。
5. **工具与性能**：`nvcc` 编译流程与 PTX/SASS 初识；Nsight Systems/Compute、occupancy 计算、roofline 与算术强度、benchmark 与 warmup。
6. **进阶算子**：简化 FlashAttention（tiling + online softmax）、GEMM（shared memory + Tensor Core 概念/CUTLASS 了解）、异步拷贝流水线基础。
7. **Triton**：写 RMSNorm、softmax、top-k、store_kvcache 对照；理解 block program 模型与自动优化。
8. **接入 PyTorch / nano-vllm**：至少把 1 个自定义 kernel（如 fused RMSNorm 或 store_kvcache）接进 nano-vllm 并测端到端影响。

推荐材料：《Programming Massively Parallel Processors (PMPP)》、CUDA C++ Programming Guide/Best Practices、Triton tutorials、FlashAttention/vLLM 论文、Stanford CS336、NVIDIA DLI 入门课。3090 为 sm_86，编译时注意 `-arch=sm_86`；低精度实验用 fp16/bf16 前先用小例子确认 PyTorch 与 kernel 支持情况。

---


## 算子 / CUDA（目标 L2；想投算子岗则 L3）

- [ ] 能画 CUDA 执行模型与内存层次；能计算线程数、shared memory、理论带宽。
- [ ] 独立写出正确且优化过的 vector add、reduction、transpose、softmax、layernorm、tiled matmul。
- [ ] 读懂 Nsight 报告中的带宽、occupancy、stall 原因并给出优化方向。
- [ ] 理解 roofline/算术强度，能判断 kernel 是 memory-bound 还是 compute-bound。
- [ ] 至少写过 2 个 Triton kernel 和 2 个 CUDA C++ kernel，均有正确性与性能对比。
- [ ] 产出：kernel 对比表（naive vs 优化：耗时/带宽/正确性）+ Nsight 分析报告。
- [ ] （加分）理解 warp shuffle、异步拷贝、Tensor Core MMA 概念，读过 flash-attention/CUTLASS 示例。

## 回到源码

[注意力与缓存写入](../01-Project/06-Attention.md)　·　[CUDA Graph 与性能](../01-Project/10-CUDAGraph.md)

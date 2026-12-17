[路线图](../ROADMAP.md)　/　[进度](../05-Review/Progress.md)　/　[错题](../05-Review/Mistakes.md)

# 阅读清单

先带一个问题读。读 [PagedAttention](https://arxiv.org/abs/2309.06180) 时画出地址转换，读 [FlashAttention](https://arxiv.org/abs/2205.14135) 时推一遍在线归一化。用 [PyTorch](https://docs.pytorch.org/docs/stable/index.html) 和 [Triton 教程](https://triton-lang.org/main/getting-started/tutorials/index.html) 验证实现细节。



**通用**
- 论文：Attention Is All You Need；FlashAttention I/II；Efficient Memory Management for LLM Serving with PagedAttention (vLLM)；Orca (continuous batching)；speculative decoding 综述/原论文（了解）。
- 课程：Stanford CS336（LLM from scratch）、CMU 15-418（并行计算）、MIT 6.172（软件性能工程）、NVIDIA DLI CUDA 入门。
- 书：PMPP（CUDA 并行编程）、CSAPP（系统基础）、《CUDA C++ Best Practices Guide》。
- 文档：PyTorch docs（`torch.cuda`、`torch.distributed`、`torch.utils.cpp_extension`）、Triton tutorials、Nsight Compute/Systems 文档、CUDA C++ Programming Guide。

**推理框架专项**
- vLLM / SGLang 博客与源码核心目录（scheduler、block manager、worker）；llama.cpp/ggml 源码局部（C++ 张量与算子）。
- 量化：GPTQ/AWQ/FP8 基本思想、KV cache 量化。
- FlashAttention 论文 + 官方仓库示例（`flash-attention`）。

**算子/CUDA 专项**
- CUTLASS/CuTe 文档与示例（先读概念，不求写复杂模板）。
- NVIDIA CUDA samples；`nvdisasm`/`cuda-gdb`/compute-sanitizer；PTX ISA 查阅。
- 开源 kernel 项目：flash-attention、Triton 示例、tiny-cuda-nn 等（按需局部阅读）。

**训练平台（选修）**
- ZeRO 论文、Megatron-LM、PyTorch FSDP 文档、NCCL 文档。

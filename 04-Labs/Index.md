[路线图](../ROADMAP.md)　/　[进度](../05-Review/Progress.md)　/　[错题](../05-Review/Mistakes.md)

# 实验台 ｜ 云端 GPU

从 E1 开始。每个实验编号均可在下面的四份手册中找到。环境使用你实际分配的设备，双卡实验可后补。

- [E3 · E4　前缀与容量](../04-Labs/KV-Cache.md)

- [E6 · E7 · E8　算子与矩阵乘](../04-Labs/Attention.md)

- [E2 · E9　张量并行与通信](../04-Labs/Tensor-Parallel.md)

- [E1 · E5 · E10　基线与性能评审](../04-Labs/Benchmark.md)

| 编号 | 阶段 | 实验 | 关注指标/现象 | 产出 |
|---|---|---|---|---|
| E1 | 一 | 单卡 `bench.py` + `example.py` 基线（Qwen3-0.6B） | 吞吐 tok/s、prefill/decode 吞吐、显存 | 基线记录 |
| E2 | 二 | `tensor_parallel_size=2` 跑 0.6B/1.7B/4B | TP=1 vs TP=2 吞吐、每卡显存、通信开销、是否变慢 | 对比表 + 原因分析（Amdahl/PCIe/小 kernel） |
| E3 | 二 | 前缀缓存实验：两个同前缀/不同前缀 prompt | prefill `num_scheduled_tokens`、命中块数、延迟 | 命中前后对比 |
| E4 | 二 | 调参扫描：`block_size`、`max_num_batched_tokens`、`max_num_seqs`、`gpu_memory_utilization` | 吞吐/延迟/显存/OOM/抢占次数 | 参数敏感性表 |
| E5 | 三 | CUDA Graph：`enforce_eager=True/False` | decode 吞吐、kernel launch 开销、padding 浪费 | 延迟对比 |
| E6 | 三 | 手写 kernel 接入：Triton 或 CUDA 版 RMSNorm / store_kvcache / sampler | 正确性（对齐参考实现）、单 kernel 耗时 | 两个版本对比 |
| E7 | 四 | GEMM：naive → shared memory tiled → 对照 cuBLAS；记录 GFLOPs/带宽 | 占用率、带宽、算术强度 | 优化前后数据 + Nsight 截图 |
| E8 | 四 | 简化 FlashAttention（online softmax）或 attention kernel 优化 | 正确性 vs `flash_attn`、shape 支持、耗时 | 学习报告 |
| E9 | 四 | NCCL/TP 通信测试：`torch.distributed` all-reduce 带宽、P2P 开关、NVLink 对比（如有） | bus bandwidth、延迟 | 通信分析笔记 |
| E10 | 四 | 推理毕业设计：top-p/greedy 采样、或混合 batch 简化版、或统计工具 + 压测 | 正确性、吞吐变化、benchmark | 简历项目 |

## 复制到你的实验笔记

```
实验编号/名称：
代码版本/commit：
GPU 型号与拓扑（nvidia-smi topo -m）：
模型 / dtype / TP / block_size / 其他参数：
输入配置（prompt 长度分布、输出长度、请求数）：
结果：吞吐 tok/s、prefill tok/s、decode tok/s、P50/P99 延迟、每卡峰值显存
正确性验证方式：
现象与原因分析：
下一步改进或遗留问题：
```

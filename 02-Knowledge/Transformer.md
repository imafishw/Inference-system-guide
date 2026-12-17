[路线图](../ROADMAP.md)　/　[进度](../05-Review/Progress.md)　/　[错题](../05-Review/Mistakes.md)

# Transformer ｜ 从注意力公式到显存账单

> 症状：生成一枚新 token 时没有重算所有历史投影，延迟仍随上下文增长。沿单层计算区分“需要计算的新向量”和“需要读取的历史”。
## 一次注意力的数值

对每个头计算 softmax(QKᵀ/√d + mask)V。取已缩放分数 [0, ln 3] 和值 [2,6]，权重为 [1/4,3/4]，输出 5。若第二个位置在未来，屏蔽后输出 2。缓存时若 Q 长 2、K 长 6，两个查询对应绝对位置 4、5，首行应可见 0 到 4，直接用局部 2×6 左上三角会少看历史。

## 为什么缓存 K、V

历史 Q 的输出已消费，未来位置要用自己的 Q 匹配历史 K 再聚合 V。因果掩码让早期位置不受后续 token 影响。改变前缀、位置编码或模型权重时这个复用前提可能失效。RoPE 将位置相关旋转施于 Q/K，内积中的相对旋转由位置差决定。

## 容量推导

每 token 字节 = 2 × 层数 × 本地 KV 头 × 头维 × 元素字节。24 层、8 头、128 维、BF16 为 96 KiB。4096 个位置占 384 MiB。若实际 4097 且块长 256，需要 17 块即 408 MiB，最多浪费 255 个尾槽。另计权重、临时区、图池与分配器开销。

## 延伸

GQA 用多组 Q 共享 K/V。RMSNorm 按平方均值归一化，不减均值。SwiGLU 将激活后的门控分支与上投影逐元素相乘再下投影。分别改变 KV 头数与 MLP 中间宽度，预测哪个改变持久 KV、哪个主要改变参数与临时激活，并用模型配置验证。


## 推理系统（目标 L2–L3）

- [ ] 能脱稿讲清 nano-vllm 全链路：调度 → BlockManager → Context/prepare → Attention → Sampler → postprocess；能手算 `slot_mapping/cu_seqlens`。
- [ ] 能解释 PagedAttention、前缀缓存哈希链与引用计数、chunked prefill、preempt、CUDA Graph、TP 推理通信点。
- [ ] 能估算权重/KV cache/激活显存与单 token FLOPs（约 2N）。
- [ ] 完成至少 1 个 nano-vllm 功能改造并有 benchmark 数据。
- [ ] 了解 FlashAttention 原理、量化基本方法与 speculative decoding 概念。
- [ ] 产出：nano-vllm 改造报告 + 双卡 TP 实验分析 + 至少一次模拟面试讲解。

## 回到源码

[引擎与请求入口](../01-Project/01-Architecture.md)　·　[注意力与缓存写入](../01-Project/06-Attention.md)　·　[Qwen3 与算子](../01-Project/07-Qwen3.md)　·　[采样与概率](../01-Project/08-Sampler.md)

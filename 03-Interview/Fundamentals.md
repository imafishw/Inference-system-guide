[路线图](../ROADMAP.md)　/　[进度](../05-Review/Progress.md)　/　[错题](../05-Review/Mistakes.md)

# 模拟面试 / 基础辨析

先用一句话说清机制，然后给一个不成立的边界。 每题 0–3 分。结论、因果依据、可验证的反例各 1 分。低于 2 分记入错题。

[01](#m01) · [02](#m02) · [03](#m03) · [04](#m04) · [05](#m05) · [06](#m06) · [07](#m07) · [08](#m08) · [09](#m09) · [10](#m10)

## M01

[引擎与请求入口](../01-Project/01-Architecture.md)

**为什么收到第一个 token 的时间不能从 generate 返回时间反推？**

<details>
<summary>参考思路与判分依据</summary>

离线调用等全部请求结束。应记入队时刻和第一次有效 append 的时间，明确是否含排队与分词。只记 GPU 前向会漏掉两者。

</details>

## M02

[请求生命周期](../01-Project/02-Sequence.md)

**为什么不能拿 len(seq) 当 KV 有效长度？**

<details>
<summary>参考思路与判分依据</summary>

追加的 token 要到下一轮才输入模型，分块预填充更可能只算了一部分。分别查看 num_tokens、num_cached_tokens 与本轮预算。

</details>

## M03

[调度与抢占](../01-Project/03-Scheduler.md)

**有分块预填充就能保证短请求延迟吗？**

<details>
<summary>参考思路与判分依据</summary>

不能。限制单轮长度并未给 decode 保留服务机会。连续 prefill 命中可让解码等待，观察最大等待轮数及 token 间隔尾部。

</details>

## M04

[分页与前缀复用](../01-Project/04-BlockManager.md)

**为什么完全相同的整块提示也不一定全部命中？**

<details>
<summary>参考思路与判分依据</summary>

can_allocate 只查到倒数第二块。末块留给前向产生 logits。区分已登记的 hash 和本轮真的可跳过的计算。

</details>

## M05

[输入组织与上下文](../01-Project/05-ModelRunner.md)

**为什么 query 和 key 的累计长度不能共用？**

<details>
<summary>参考思路与判分依据</summary>

有历史时 query 只含新增部分，key 覆盖到本次结束位置。累计数组的相邻差分别表示每条序列的两种有效长度。

</details>

## M06

[注意力与缓存写入](../01-Project/06-Attention.md)

**FlashAttention 与分页 KV 分别处理什么问题？**

<details>
<summary>参考思路与判分依据</summary>

前者分块维护归一化统计，减少注意力中间矩阵的显存读写。后者将逻辑序列映射到可共享的物理页。两者可以同时出现，分页本身不降低精确全注意力的配对数。

</details>

## M07

[Qwen3 与算子](../01-Project/07-Qwen3.md)

**RoPE 为什么通常在写入缓存前做？**

<details>
<summary>参考思路与判分依据</summary>

缓存旋转后的 K，后续读取无需重复旋转。Q 与 K 的相对相位携带位置信息，重复旋转会破坏相位。换位置方案时需重新验证缓存有效性。

</details>

## M08

[采样与概率](../01-Project/08-Sampler.md)

**argmax 出现在采样器里，为什么仍然随机？**

<details>
<summary>参考思路与判分依据</summary>

比较的是概率与指数随机变量之比。等价于比较 log p 加 Gumbel 噪声，固定 logits 不代表固定随机数。极小值截断是数值保护。

</details>

## M09

[张量并行和进程通信](../01-Project/09-TensorParallel.md)

**共享内存能替代 NCCL 吗？**

<details>
<summary>参考思路与判分依据</summary>

当前共享内存传控制命令和序列元数据，集合通信处理 GPU 张量。比较传输对象、同步方式与完成条件，不能把 Event 当成所有 GPU 完成的证据。

</details>

## M10

[CUDA Graph 与性能](../01-Project/10-CUDAGraph.md)

**为什么只替换 Python 变量不能让图读到新输入？**

<details>
<summary>参考思路与判分依据</summary>

图重放引用捕获时的设备地址。把数据复制进固定缓冲，保持形状、布局和生命周期。比较 data_ptr 和重放前后的值。

</details>

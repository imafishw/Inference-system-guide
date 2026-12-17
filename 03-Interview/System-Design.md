[路线图](../ROADMAP.md)　/　[进度](../05-Review/Progress.md)　/　[错题](../05-Review/Mistakes.md)

# 模拟面试 / 系统设计

先说明目标与约束，再比较实现和退化路径。答案是一种可行设计。 每题 0–3 分。结论、因果依据、可验证的反例各 1 分。低于 2 分记入错题。

[01](#m01) · [02](#m02) · [03](#m03) · [04](#m04) · [05](#m05) · [06](#m06) · [07](#m07) · [08](#m08) · [09](#m09) · [10](#m10)

## M01

[引擎与请求入口](../01-Project/01-Architecture.md)

**要支持流式输出，能直接逐轮 yield step 的 outputs 吗？**

<details>
<summary>参考思路与判分依据</summary>

这里只收已完成请求。应在有效追加后按 seq_id 发增量并记录游标，处理中断、慢消费者与多字节解码。用交错结束的两条请求验证无漏发或重复。

</details>

## M02

[请求生命周期](../01-Project/02-Sequence.md)

**若增加重试，如何防止重复追加？**

<details>
<summary>参考思路与判分依据</summary>

引入请求 ID、轮次和提交状态，已提交轮次幂等返回。超时后不能仅以长度判断成功，测试写 KV 后和追加后两种中断点。

</details>

## M03

[调度与抢占](../01-Project/03-Scheduler.md)

**怎样在不混合 kernel 的条件下限制 decode 饥饿？**

<details>
<summary>参考思路与判分依据</summary>

有可运行 decode 时限制连续预填充轮数，达到阈值强制一个解码轮。保留块容量检查，测试只有长请求和块耗尽两种退化情况。轮数界不等于时间界。

</details>

## M04

[分页与前缀复用](../01-Project/04-BlockManager.md)

**怎样隔离不同租户的前缀缓存？**

<details>
<summary>参考思路与判分依据</summary>

把租户域、模型版本、适配器和影响 KV 的配置纳入键空间。按域限制容量，碰撞时校验等价性。测跨域命中应为零，并量化失去共享后的吞吐代价。

</details>

## M05

[输入组织与上下文](../01-Project/05-ModelRunner.md)

**把扁平输入改成 padding 矩阵有什么代价？**

<details>
<summary>参考思路与判分依据</summary>

长度 1 和 127 的两条请求会从 128 个有效位置变成 254 个位置。规则形状有利于复用执行图，但要屏蔽填充并按真实末位置取 logits。比较长度分桶。

</details>

## M06

[注意力与缓存写入](../01-Project/06-Attention.md)

**要支持非连续的 K/V 输入，选择拷贝还是改内核？**

<details>
<summary>参考思路与判分依据</summary>

先区分行跨度与头内连续性。显式 contiguous 简化接口但增加读写，stride 版需覆盖转置与切片。对相同形状比端到端含拷贝耗时并验证索引。

</details>

## M07

[Qwen3 与算子](../01-Project/07-Qwen3.md)

**为什么 MLP 上投影按列切，下投影按行切？**

<details>
<summary>参考思路与判分依据</summary>

门控与对应通道留在同一 rank，本地完成激活和乘法。下投影产生同形部分和再归约，省去中间全量收集。检查 bias 只累加一次。

</details>

## M08

[采样与概率](../01-Project/08-Sampler.md)

**如何增加真正的 greedy 与 top-p？**

<details>
<summary>参考思路与判分依据</summary>

修改参数校验并传递模式，greedy 在除温度前分流。按概率降序保留累计首次达到阈值的最小集合，归一化再抽样。测 p 接近零、等于一和并列值。

</details>

## M09

[张量并行和进程通信](../01-Project/09-TensorParallel.md)

**控制消息超过固定缓冲区如何处理？**

<details>
<summary>参考思路与判分依据</summary>

写入前校验长度，超限拒绝或分片并标序号，接收端确认后才重用缓冲。注入超限与迟到 worker，检查所有 rank 一致退出而非部分进入集合。

</details>

## M10

[CUDA Graph 与性能](../01-Project/10-CUDAGraph.md)

**如何决定要不要增加更多图档？**

<details>
<summary>参考思路与判分依据</summary>

用线上批大小直方图估算加权延迟收益，再扣启动捕获时间与额外显存占用。分开短作业和长服务，留出未见批次验证，避免只优化某个样例。

</details>

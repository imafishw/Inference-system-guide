[路线图](../ROADMAP.md)　/　[进度](../05-Review/Progress.md)　/　[错题](../05-Review/Mistakes.md)

# 模拟面试 / 计算推导

先列假设和单位，再推导。换一组参数复测。 每题 0–3 分。结论、因果依据、可验证的反例各 1 分。低于 2 分记入错题。

[01](#m01) · [02](#m02) · [03](#m03) · [04](#m04) · [05](#m05) · [06](#m06) · [07](#m07) · [08](#m08) · [09](#m09) · [10](#m10)

## M01

[引擎与请求入口](../01-Project/01-Architecture.md)

**两条无命中请求分别输入 8、12，输出 1、3。两条一次完成 prefill，后续 step 计数是什么？**

<details>
<summary>参考思路与判分依据</summary>

首轮 +20，第二、三轮各 −1。真实输出共 4，不能把负数绝对值之和 2 当全部生成量。检查两次首词都在预填充产生。

</details>

## M02

[请求生命周期](../01-Project/02-Sequence.md)

**提示长 255，B=256，连续生成两枚且不停止。第二次追加后逻辑块和已分配块各多少？**

<details>
<summary>参考思路与判分依据</summary>

长度 257，需要 2 个逻辑块，实际只写完 256 个位置，物理表仍有 1 项。下轮消费第 257 个 token 前才扩表。

</details>

## M03

[调度与抢占](../01-Project/03-Scheduler.md)

**预算 64，A 剩 48，B 需 20，另有 C 等待解码。第一轮谁能走？**

<details>
<summary>参考思路与判分依据</summary>

A 走 48，B 放不下且非本轮首条，不能切 16。已选 prefill 就返回，C 等待。若 B 改为 16，则 A、B 一起走。

</details>

## M04

[分页与前缀复用](../01-Project/04-BlockManager.md)

**32 层、8 个 KV 头、头维 128、BF16、块长 256，单卡一块多大？**

<details>
<summary>参考思路与判分依据</summary>

2×32×8×128×2×256 = 33554432 B = 32 MiB。若每卡均分 KV 头且无复制，TP2 每卡 16 MiB。不能把 Q 头数代入。

</details>

## M05

[输入组织与上下文](../01-Project/05-ModelRunner.md)

**两条请求分别已缓存 4、0，本轮算 2、3 个。求 positions 和两个累计数组。**

<details>
<summary>参考思路与判分依据</summary>

positions=[4,5,0,1,2]，cu_q=[0,2,5]，cu_k=[0,6,9]。总共送入 5 个 token，不能按 9 个重新做投影。

</details>

## M06

[注意力与缓存写入](../01-Project/06-Attention.md)

**块表 [7,2]、教学块长 4，位置 3、4、5，D=128 时写入各行首元素偏移？**

<details>
<summary>参考思路与判分依据</summary>

slot 是 31、8、9，元素偏移 3968、1024、1152。FP16 再乘 2 才是字节。跨页后地址减小完全合法。

</details>

## M07

[Qwen3 与算子](../01-Project/07-Qwen3.md)

**Q 有 32 头，KV 有 8 头，头维 128，TP4。每卡拼接 QKV 的输出宽度？**

<details>
<summary>参考思路与判分依据</summary>

本地 8 个 Q 头和各 2 个 K、V 头，宽度 1024+256+256=1536。4 个查询头共享一组 KV，不能按 Q 宽度乘三。

</details>

## M08

[采样与概率](../01-Project/08-Sampler.md)

**两类 logits 为 0、1，温度 0.5 与 2 时第二类概率各是多少？**

<details>
<summary>参考思路与判分依据</summary>

p=1/(1+exp(−1/T))，约 0.8808 和 0.6225。各抽一万次，标准误约 0.0032 和 0.0048，偏离多个标准误再排查。

</details>

## M09

[张量并行和进程通信](../01-Project/09-TensorParallel.md)

**两卡各有 8 MiB 部分和，按 ring all-reduce 估算每卡发送量。**

<details>
<summary>参考思路与判分依据</summary>

每阶段发送 4 MiB，reduce-scatter 和 all-gather 共 8 MiB 每卡，接收另计。实际 NCCL 算法需看追踪，不能假定一定用环。

</details>

## M10

[CUDA Graph 与性能](../01-Project/10-CUDAGraph.md)

**默认图档位下 batch 从 16 变 17，多算多少行？**

<details>
<summary>参考思路与判分依据</summary>

17 取 32 档，填充 15 行，占执行行的 46.875%。这是行数比例，不能直接当成耗时增幅。

</details>

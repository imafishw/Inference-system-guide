[路线图](../ROADMAP.md)　/　[进度](../05-Review/Progress.md)　/　[错题](../05-Review/Mistakes.md)

# 模拟面试 / 故障定位

先给能区分两种原因的最小实验，再提出修复与回归测试。 每题 0–3 分。结论、因果依据、可验证的反例各 1 分。低于 2 分记入错题。

[01](#m01) · [02](#m02) · [03](#m03) · [04](#m04) · [05](#m05) · [06](#m06) · [07](#m07) · [08](#m08) · [09](#m09) · [10](#m10)

## M01

[引擎与请求入口](../01-Project/01-Architecture.md)

**传入 max_num_seq=8 后吞吐完全没变，先查哪里？**

<details>
<summary>参考思路与判分依据</summary>

打印生效的 Config。构造时只保留合法字段，正确名为 max_num_seqs。补未知字段检查与拼写错误测试，之后再查并发是否达到阈值。

</details>

## M02

[请求生命周期](../01-Project/02-Sequence.md)

**非零 rank 上读取 seq[-1] 在 decode 报错，但 prefill 正常，怎么定位？**

<details>
<summary>参考思路与判分依据</summary>

检查序列化分支。decode 只保留 last_token，反序列化后的历史列表为空。用两种状态做往返测试，别把残缺副本当主状态。

</details>

## M03

[调度与抢占](../01-Project/03-Scheduler.md)

**平均吞吐上升但聊天卡顿，怎样复现？**

<details>
<summary>参考思路与判分依据</summary>

固定短请求，逐步注入长输入，按请求记录进入、首次追加和每次追加。比较 TTFT 与最大间隔，并关联抢占和 prefill 连续轮数，别只看批均值。

</details>

## M04

[分页与前缀复用](../01-Project/04-BlockManager.md)

**命中率很高但一直无法准入新请求，如何解释？**

<details>
<summary>参考思路与判分依据</summary>

命中仍在用的块可省新增容量，命中空闲缓存块仍需从 free 取回。分别打点 used 命中、free 命中、所需新块和可用块，核对碎片与尾块。

</details>

## M05

[输入组织与上下文](../01-Project/05-ModelRunner.md)

**同一进程两次调用，第二次误读上一批块表，先加什么检测？**

<details>
<summary>参考思路与判分依据</summary>

在 set、读、reset 三处记录批次 ID、表形状与有效长度。异常后用 finally 清理。并发重入还要隔离上下文，单靠 finally 不足。

</details>

## M06

[注意力与缓存写入](../01-Project/06-Attention.md)

**只在长短批交替时乱码，怎样区分读越界和写污染？**

<details>
<summary>参考思路与判分依据</summary>

先用哨兵填未分配槽，跑一次写入后比对所有行，再固定已知 KV 与朴素因果参考比较输出。单查最终 token 会混入采样噪声。

</details>

## M07

[Qwen3 与算子](../01-Project/07-Qwen3.md)

**加载模型形状全对但 logits 不一致，怎样定位？**

<details>
<summary>参考思路与判分依据</summary>

固定输入与 dtype，对齐 embedding、首层 QKV 分段、旋转后 QK、残差和最后投影。形状相同不能排除门控与上投影顺序错位，先找首个偏离的张量。

</details>

## M08

[采样与概率](../01-Project/08-Sampler.md)

**固定随机种子，换 batch 顺序后同一请求输出不同，能判回归吗？**

<details>
<summary>参考思路与判分依据</summary>

随机流消费顺序可能变化。先比对应位置采样前 logits，再按请求控制随机流或比频率。逐 token 对齐需要同一采样条件。

</details>

## M09

[张量并行和进程通信](../01-Project/09-TensorParallel.md)

**双卡只在某轮阻塞，先查什么？**

<details>
<summary>参考思路与判分依据</summary>

记录各 rank 最后完成的命令号、集合操作序号、shape 和 dtype，检查一侧提前异常。先用小张量验证通信，再重放相同批次，区分等待事件与集合不匹配。

</details>

## M10

[CUDA Graph 与性能](../01-Project/10-CUDAGraph.md)

**max_num_seqs=20 时 batch=19 找不到图，怎么验证？**

<details>
<summary>参考思路与判分依据</summary>

档位只到 16，因为 range 每次加 16。检查 next 的候选集合。补尾档或显式回退 eager，回归测 16、17、19、20。

</details>

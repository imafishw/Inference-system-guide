[路线图](../ROADMAP.md)　/　[进度](../05-Review/Progress.md)　/　[错题](../05-Review/Mistakes.md)

# 02　请求生命周期

> 画三列「逻辑长度 / 已缓存 / 本步调度」。无命中提示长 6，首轮只算 4，写回后是 6/4/0。次轮算 2 并追加一枚，未停时是 7/6/0。若此时结束，释放又会清零缓存计数。

[Modern-CPP](../02-Knowledge/Modern-CPP.md)　·　[Data-Structures](../02-Knowledge/Data-Structures.md)　／　[云端实验](../04-Labs/KV-Cache.md)

## 读完要能做什么

- 掌握单个请求的全部状态字段，理解每个字段由谁维护、何时变化。
- 理解 `is_prefill`、`num_cached_tokens`、`num_scheduled_tokens` 三者的相互关系。
- 理解 `__getstate__/__setstate__` 的压缩传输设计。

## 源码路线

- [nanovllm/engine/sequence.py](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/sequence.py) 全文。
- [nanovllm/sampling_params.py](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/sampling_params.py)：`temperature / max_tokens / ignore_eos`，断言 `temperature > 1e-10`。

**定位方法**　打开 [本章入口](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/sequence.py)，按函数名搜索。

## 状态迁移

~~~mermaid
stateDiagram-v2
    [*] --> WAITING
    WAITING --> WAITING : 分块尚未完成
    WAITING --> RUNNING : 已排入最后一段预填充
    RUNNING --> RUNNING : 追加后继续
    RUNNING --> WAITING : 抢占并释放
    RUNNING --> FINISHED : EOS 或达到上限
    FINISHED --> [*]
~~~

## 机制与边界

1. **状态机**：`WAITING → RUNNING → FINISHED`。被抢占时 `RUNNING → WAITING`。
2. **token 计数**：
   - `num_tokens`：总 token 数（prompt + 已生成）。
   - `num_prompt_tokens`：prompt 长度（固定）。
   - `num_completion_tokens = num_tokens - num_prompt_tokens`。
   - `num_cached_tokens`：已完成 prefill / 已进入 KV cache 的 token 数。
   - `num_scheduled_tokens`：本步要计算的 token 数（prefill 可 >1，decode 恒为 1）。
   - 关系：prefill 完成后 `num_cached_tokens == num_tokens`；每个 decode step 后 `num_cached_tokens += 1`（由 `append_token` 使 `num_tokens += 1`，但注意 `postprocess` 是先 `num_cached_tokens += num_scheduled_tokens` 再 `append_token`）。
3. **block 相关属性**：`num_blocks = ceil(num_tokens / block_size)`、`last_block_num_tokens`、`block(i)` 切出第 i 个 block 的 token 列表。`block_size` 是类变量，由 Engine 在初始化时统一注入。
4. **`last_token`**：decode 阶段的输入，避免重复传整段 token。
5. **序列化压缩**：prefill 时传整段 `token_ids`（因为模型要读），decode 时只传 `last_token` 标量；`num_prompt_tokens`、`block_table`、`num_cached_tokens` 等元数据始终传。目的：TP worker 进程间 IPC 时避免每个 decode step 都 pickle 整个 token 列表。

## 动手验证

- **任务 2.1（L1）**：写一个不依赖 GPU 的小脚本，实例化 `Sequence` 并模拟 `append_token`、验证 `num_blocks`/`last_block_num_tokens`/`block(i)`。
- **任务 2.2（L2）**：解释如果把 `block_size` 从 256 改成 16，对 `Scheduler`、`BlockManager`、`ModelRunner` 各有什么影响（至少各一条）。

## 闭卷自测

每题先写预测，再给代码依据。能独立解释得 1 分，猜对结果但无法指出原因得 0 分。

### 02 · 1

一个请求 `max_tokens=3`、`ignore_eos=False`，第 1 个生成 token 恰好是 eos，`num_completion_tokens` 是多少？这个 token 会被计入 completion 吗？看 `postprocess` 与 `append_token` 的顺序回答。

<details>
<summary>核对第 1 题</summary>

`num_completion_tokens` = 1（token 先 append 再判断结束）；该 token 会被计入 completion，因为 `append_token` 在判断 eos 之前执行。

</details>

### 02 · 2

被 preempt 的序列重新进入 waiting 后，`is_prefill`、`block_table`、`num_cached_tokens` 分别是什么状态？

<details>
<summary>核对第 2 题</summary>

`WAITING`、`is_prefill=True`、`block_table` 清空（`deallocate` 清空并 `num_cached_tokens=0`）；等待重新调度时复用前缀缓存。

</details>

### 02 · 3

为什么 `num_tokens` 不直接用 `len(token_ids)`？两者何时会不一致？

<details>
<summary>核对第 3 题</summary>

`num_tokens` 是逻辑计数，decode 期间 `__setstate__` 重建的 Sequence 没有完整 `token_ids`（只有 last_token 标量用于模型输入，`token_ids` 为空列表），因此 worker 侧 `len(token_ids)` 不成立，必须显式维护 `num_tokens` 等元数据。

</details>

### 02 · 4

`Sequence.counter` 是全局递增的，为什么 `generate` 里还能用 `sorted(outputs.keys())` 恢复输入顺序？

<details>
<summary>核对第 4 题</summary>

因为 seq_id 单调递增对应创建顺序，与完成顺序无关，排序后即恢复输入顺序。

</details>

## 面试加练

[基础辨析](../03-Interview/Fundamentals.md#m02)　/　[计算推导](../03-Interview/Calculation.md#m02)　/　[故障定位](../03-Interview/Engineering.md#m02)　/　[系统设计](../03-Interview/System-Design.md#m02)

## 过关标准

- [ ] 能列出 `Sequence` 的关键字段并标注"谁写它"（Engine/Scheduler/BlockManager/Sequence 自己）。
- [ ] 能手算：prompt 长 5、block_size=4，prefill 后 `num_blocks`、`last_block_num_tokens`、`block(0)`、`block(1)` 分别是什么。
- [ ] 能解释 `append_token` 与 `postprocess` 中 `num_cached_tokens` 更新的先后关系是否会导致 off-by-one。
- [ ] 能解释 `__getstate__` 中 `self.last_token if not self.is_prefill else self.token_ids` 的意图。
- [ ] 知道 `SamplingParams` 为什么禁止 greedy（`temperature > 1e-10`）。

- 能不看源码写出 `Sequence` 的字段表。
- 任务 2.1 通过，且能解释每个属性的边界情况（如 `num_tokens % block_size == 0`）。

---

[下一章 → 调度与抢占](../01-Project/03-Scheduler.md)

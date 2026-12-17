[路线图](../ROADMAP.md)　/　[进度](../05-Review/Progress.md)　/　[错题](../05-Review/Mistakes.md)

# 01　引擎与请求入口

> 输入 [A,B,C]，生成 D、E。第一次前向读 ABC 并给 D，第二次只读 D 并给 E。把两个时刻标在调用图上。若生成上限为 1，独立 decode 轮为零。

[Transformer](../02-Knowledge/Transformer.md)　·　[Performance](../02-Knowledge/Performance.md)　／　[云端实验](../04-Labs/Benchmark.md)

## 读完要能做什么

- 说清整个推理引擎由哪几个组件组成、各自只负责什么。
- 能默写 `LLMEngine.step()` 的三行主流程，并解释每一步输入输出。
- 理解"离线批处理推理"和"单条生成"的差别。

## 源码路线

- [nanovllm/__init__.py](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/__init__.py)：导出 `LLM`、`SamplingParams`。
- [nanovllm/llm.py](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/llm.py)：`LLM(LLMEngine)`，空壳别名。
- [nanovllm/engine/llm_engine.py](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/llm_engine.py)：
  - `__init__`：初始化 Config、TP 子进程、`ModelRunner`、tokenizer、`Scheduler`、`atexit`。
  - `add_request`：tokenize + 入队。
  - `step`：`schedule → run → postprocess`。
  - `generate`：循环 `step` 直到 `is_finished()`，统计吞吐，收集结果。
- [nanovllm/config.py](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/config.py)：全部超参（`max_num_batched_tokens=16384`、`max_num_seqs=512`、`max_model_len=4096`、`kvcache_block_size=256`、`tensor_parallel_size`、`enforce_eager`、`gpu_memory_utilization=0.9`）。

**定位方法**　打开 [本章入口](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/llm_engine.py)，按函数名搜索。

## 机制与边界

1. **离线 vs 在线**：nano-vllm 是离线批推理，没有 HTTP server / 异步队列；`generate` 会一次性把所有 prompt 塞进 waiting，然后同步循环直到全部结束。
2. **Engine 负责编排并持有运行组件**：所有请求状态在 `Sequence` 和 `Scheduler` 里；Engine 只是编排者。
3. **多进程启动顺序**：先在主进程 spawn 创建 rank 1..N-1 的 `ModelRunner` 子进程（它们会在 `__init__` 末尾进入 `loop()` 阻塞），然后主进程创建 rank 0 的 `ModelRunner`。rank 0 的 `event` 列表用于通知其他 rank。
4. **吞吐统计**：`step` 返回 `num_tokens`：prefill 是本次 token 总数（正），decode 是 `-序列数`（负）；`generate` 中用正负区分 prefill/decode 吞吐。
5. **`Config.__post_init__`**：断言 block_size 是 256 的倍数、TP 在 1..8、`max_model_len` 不超过模型位置编码上限。

## 动手验证

- **任务 1.1（L1）**：在 `step()` 里加一行 debug 日志，打印 `len(seqs)`、`is_prefill`、每个 `seq.seq_id`、`seq.num_scheduled_tokens`，跑 `example.py` 观察前 10 个 step 的输出模式。
- **任务 1.2（L2）**：把 `example.py` 改成 5 条不同长度 prompt + 不同 `max_tokens`，预测输出顺序并与实际结果对照。

## 闭卷自测

每题先写预测，再给代码依据。能独立解释得 1 分，猜对结果但无法指出原因得 0 分。

### 01 · 1

`LLMEngine.step()` 中 `token_ids = self.model_runner.call("run", seqs, is_prefill)` 在 TP=2 时，rank 1 的进程是怎么"收到"这个调用的？它返回什么？

<details>
<summary>核对第 1 题</summary>

rank0 的 `call` 把 `("run", seqs, is_prefill)` pickle 后写入共享内存并 set 所有 event；rank1 的 `ModelRunner.loop` 中 `read_shm` 被 event 唤醒，反序列化后调用自己的 `run`。rank1 返回 `None`（`run` 中只有 rank0 采样并返回 token_ids），返回值不传回 rank0。

</details>

### 01 · 2

如果 `prompts` 有 2 条但 `sampling_params` 传了 1 个，会发生什么？

<details>
<summary>核对第 2 题</summary>

单个 `SamplingParams` 会被复制成 `[sp] * len(prompts)`（`generate`），每个请求各用同一参数。

</details>

### 01 · 3

`generate` 返回结果按什么顺序排列？为什么能保证顺序？

<details>
<summary>核对第 3 题</summary>

按 `seq_id` 升序（`sorted(outputs.keys())`）。`Sequence.counter` 全局递增，`add_request` 按输入顺序创建 seq，因此 seq_id 顺序即输入顺序。

</details>

### 01 · 4

`num_tokens` 为什么 decode 要返回负数，而不是再加一个 `is_prefill` 字段？

<details>
<summary>核对第 4 题</summary>

用符号编码模式可以只用一个返回值同时传递"调度模式"和统计量；prefill 吞吐 = tokens/time，decode 吞吐 = 序列数/time，负数取反区分。这是简洁但可读性一般的技巧。

</details>

## 面试加练

[基础辨析](../03-Interview/Fundamentals.md#m01)　/　[计算推导](../03-Interview/Calculation.md#m01)　/　[故障定位](../03-Interview/Engineering.md#m01)　/　[系统设计](../03-Interview/System-Design.md#m01)

## 过关标准

- [ ] 能画出 `LLM.generate` 的完整调用链：`add_request → scheduler.add → while not finished → step → schedule/run/postprocess`。
- [ ] 能解释为什么 `LLMEngine` 要把 `Sequence.block_size` 设为类变量。
- [ ] 能解释 TP=1 和 TP>1 时 `__init__` 的执行差异（谁在子进程、谁在主进程、谁调 `loop()`）。
- [ ] 能说出 `num_tokens > 0` 和 `< 0` 分别代表什么。
- [ ] 能解释 `atexit.register(self.exit)` 的必要性（CUDA graph pool、shm unlink、destroy_process_group）。

- 能脱稿讲 3 分钟"`LLM.generate` 从 prompt 到文本发生了什么"。
- 任务 1.1 能解释看到的每一行日志（哪一步是 prefill、哪一步 decode、为什么某些 step 有多个 seq）。

---

[下一章 → 请求生命周期](../01-Project/02-Sequence.md)

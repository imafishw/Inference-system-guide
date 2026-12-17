[路线图](../ROADMAP.md)　/　[进度](../05-Review/Progress.md)　/　[错题](../05-Review/Mistakes.md)

# 09　张量并行和进程通信

> 输入 X=[1,2]，行切权重两行分别为 [3,4] 和 [5,6]。两个 rank 的局部输出是 [3,4] 与 [10,12]，求和后 [13,16]。若两边都加相同 bias 再归约，会多加一次。

[Distributed](../02-Knowledge/Distributed.md)　·　[Modern-CPP](../02-Knowledge/Modern-CPP.md)　／　[云端实验](../04-Labs/Tensor-Parallel.md)

## 读完要能做什么

- 理解 nano-vllm 的 TP 架构：主从进程、NCCL 集合通信、共享内存广播调用。
- 理解各 rank 的模型/数据分工与 rank0 的特殊职责。

## 源码路线

- `llm_engine.py`：spawn 子进程、`Event`、`ModelRunner(config, i, event)`。
- `model_runner.py`：
  - `__init__`：`dist.init_process_group("nccl", "tcp://localhost:2333", world_size, rank)`、`torch.cuda.set_device(rank)`。
  - `write_shm / read_shm`：4 字节长度前缀 + pickle 内容，写入 `2**20` 字节共享内存；主进程 set event，worker wait/clear。
  - `call`：rank0 广播后本地 `getattr(self, method_name)` 调用；worker 在 `loop()` 中 `read_shm → call`。
  - `exit`：shm close/unlink、barrier、释放 graph/pool、synchronize、destroy process group。
- `layers/linear.py`、`embed_head.py`：TP 划分与通信。
- `qwen3.py`：`dist.get_world_size()/get_rank()` 在构造时决定本地 head 数。

**定位方法**　打开 [本章入口](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/model_runner.py)，按函数名搜索。

## 机制与边界

1. **SPMD（单程序多数据）**：每个 rank 运行相同 Python 代码，模型权重按 TP 规则切分；每个 rank 的 `ModelRunner` 独立持有本卡 KV cache（`num_kv_heads / world_size`）。
2. **调用广播**：rank0 把 `(method_name, args)` pickle 到共享内存并 set 所有 event；worker 是被动执行器，`call` 返回后不广播结果（`run` 返回 token_ids 只有 rank0 有）。
3. **通信需求**：`RowParallelLinear.all_reduce`、`VocabParallelEmbedding.all_reduce`、`ParallelLMHead.gather`；NCCL 后端要求每个 rank 都执行相同顺序的集合通信，否则死锁。
4. **序列化压缩**与 IPC：见模块二 `Sequence.__getstate__`。
5. **初始化屏障**：rank0 创建 shm 后和非 0 rank 用 `dist.barrier()` 同步，确保 shm 已创建再 attach。
6. **数据不对称**：只有 rank0 算 temperatures、采样、返回 token；其他 rank 的 `prepare_sample` 不调用（见 `run`）。

## 动手验证

- **任务 9.1（L1）**：读代码画出 `ModelRunner.call` 在 TP=2 的时序图。
- **任务 9.2（L3）**：增加一种新的 RPC 方法（例如 `health_check` 返回 rank 信息），在 `run` 前后调用并验证各 rank 都执行、rank0 收到预期结果（注意共享内存大小与返回值传递方式，若返回值需从 worker 回到 rank0，需要你自己设计，例如反向 shm 或 gather）。

## 闭卷自测

每题先写预测，再给代码依据。能独立解释得 1 分，猜对结果但无法指出原因得 0 分。

### 09 · 1

为什么 `Sequence.__getstate__` 在 decode 时不传完整 token 列表，这会破坏什么功能吗？

<details>
<summary>核对第 1 题</summary>

decode 时只传 `last_token`，不传历史 token 列表可以省 IPC 带宽；不会破坏模型计算，因为 decode 的输入只需最后一个 token，历史信息都在各 rank 自己的 KV cache（通过 `slot_mapping/block_tables/context_lens` 引用），而 `Sequence` 的 token 历史只在 rank0 用于返回结果（各 rank 的 `__setstate__` 把 `token_ids=[]`、`last_token=last_state`）；同时 `num_tokens` 等元数据完整传递保证了 `positions/context_lens` 计算正确。

</details>

### 09 · 2

rank0 传给 worker 的 `seqs` 里的 `block_table` 是各自独立的内存，worker 修改它会影响 rank0 吗？

<details>
<summary>核对第 2 题</summary>

不会。IPC 用 pickle 深拷贝（多进程不共享 Python 对象），各自独立内存；rank 间的同步靠相同方法的集体通信（NCCL）和相同的逻辑计算。

</details>

### 09 · 3

`ParallelLMHead.forward` 中非 rank0 的 `all_logits` 是 None，`dist.gather` 在非 rank0 传 None 可以吗？

<details>
<summary>核对第 3 题</summary>

可以，PyTorch `dist.gather` 约定仅 dst rank（rank0）提供输出列表，其他 rank 传 None。

</details>

### 09 · 4

如果 TP=2 时环境没有 NCCL 或多卡，`init_process_group` 会怎样？

<details>
<summary>核对第 4 题</summary>

会因无法初始化 NCCL/找到设备而报错（需 CUDA 环境与足够 GPU/NCCL 配置）；单卡环境应保持 `tensor_parallel_size=1`，此时不初始化多进程但仍会 `dist.init_process_group(world_size=1)`（注意代码总是初始化进程组）。

</details>

### 09 · 5

为什么 `write_shm` 用 `self.event` 列表而 worker 用单个 `self.event`？

<details>
<summary>核对第 5 题</summary>

rank0 要向所有 worker 广播（每个 worker 一个 event），因此需要 event 列表；worker 只需要等待主进程给自己的事件。

</details>

## 面试加练

[基础辨析](../03-Interview/Fundamentals.md#m09)　/　[计算推导](../03-Interview/Calculation.md#m09)　/　[故障定位](../03-Interview/Engineering.md#m09)　/　[系统设计](../03-Interview/System-Design.md#m09)

## 过关标准

- [ ] 能画出 TP=2 时主进程与子进程的时间线（启动、barrier、loop、exit）。
- [ ] 能解释共享内存协议（长度 4 字节、pickle、event 等待/清除）。
- [ ] 能列举至少 3 处需要跨卡通信的操作及其后端的通信原语。
- [ ] 能解释每个 rank 的 KV cache 形状/大小与 `num_kv_heads / world_size` 的关系。
- [ ] 能指出如果 `rank0` 只调用 `all_reduce` 而 rank1 不调用会发生什么（死锁/挂起）。
- [ ] 能解释 `call("exit")` 如何让 worker 退出 `loop()`。

- 时序图无错，能说出每一步由哪个进程执行。
- 任务 9.2 在双卡环境跑通，或单卡环境下能写出设计并说明验证方式。

---

[下一章 → CUDA Graph 与性能](../01-Project/10-CUDAGraph.md)

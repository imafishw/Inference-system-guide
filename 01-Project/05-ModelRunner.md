[路线图](../ROADMAP.md)　/　[进度](../05-Review/Progress.md)　/　[错题](../05-Review/Mistakes.md)

# 05　输入组织与上下文

> 逻辑位置 5，教学块长 4，页表 [7,2]。逻辑页 1、偏移 1，所以写入槽 9。读历史却需要页表的两页。解释为何写入只需一个 slot，而读取需要表与长度。

[PyTorch](../02-Knowledge/PyTorch.md)　·　[GPU-Architecture](../02-Knowledge/GPU-Architecture.md)　／　[云端实验](../04-Labs/Attention.md)

## 读完要能做什么

- 理解模型执行需要的全部输入元数据：`input_ids / positions / slot_mapping / cu_seqlens_q/k / max_seqlen_q/k / context_lens / block_tables`。
- 掌握 prefill 与 decode 两种打包方式的差异。
- 理解 `Context` 全局单例的作用（不通过参数层层传递）。

## 源码路线

- [nanovllm/utils/context.py](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/utils/context.py)：`Context` dataclass + `set_context / get_context / reset_context`（模块级全局变量）。
- [nanovllm/engine/model_runner.py](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/model_runner.py)：
  - `__init__`：NCCL 进程组（`tcp://localhost:2333`）、`torch.cuda.set_device`、设默认 dtype/device、建模型、加载权重、`Sampler`、`warmup_model`、`allocate_kv_cache`、`capture_cudagraph`、TP>1 时建 `SharedMemory`（1 MiB）并进入/等待 `loop()`。
  - `prepare_prefill`。
  - `prepare_decode`。
  - `prepare_block_tables`：按最大块表长度右侧补 `-1`。
  - `prepare_sample`。
  - `run`：prepare → run_model → rank0 sampler → `reset_context`。

**定位方法**　打开 [本章入口](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/model_runner.py)，按函数名搜索。小块长只用于手算，真实配置要求块长为 256 的倍数。

## 机制与边界

1. **Prefill 打包**：
   - 变长序列拼成扁平 `input_ids`；`positions` 是每个 token 的绝对位置（注意前缀缓存时从 `num_cached_tokens` 开始，位置也从此处开始）。
   - `cu_seqlens_q`：每条序列 query 长度的累积和（变长 attention 的分段边界）；`cu_seqlens_k` 累积 key 长度 = `end`（含前缀缓存的历史长度）；`max_seqlen_q/k` 用于 flash attention 选 kernel。
   - `slot_mapping` 计算：从 `start_block = start // B` 到 `end_block = ceil(end / B)` 逐块填 slot 范围；首块从 `start % B` 偏移开始，末块截到 `end - i*B`。即每个待计算 token 对应 KV cache 中唯一物理槽位。
   - **前缀缓存判断**：若 `cu_seqlens_k[-1] > cu_seqlens_q[-1]`（有历史 KV 需要读），需要传 `block_tables` 给 flash_attn 的 `block_table` 参数。
   - 所有 tensor 用 `pin_memory=True` + `non_blocking=True` 异步拷到 GPU。
2. **Decode 打包**：
   - `input_ids` 每个序列只有 `last_token`；`positions[i] = len(seq) - 1`；`context_lens[i] = len(seq)`（KV cache 中的历史长度，用于 flash_attn_with_kvcache 的 `cache_seqlens`）。
   - `slot_mapping[i] = block_table[-1] * B + last_block_num_tokens - 1`：新 token KV 写入最后一个块的对应位置。
   - 必须传 `block_tables`（每步都要按块表 gather 历史 KV）。
3. **Warmup**：在分配 KV cache 前用假序列（全 0 token）跑一次 prefill，触发 CUDA/triton workspace 初始化、`torch.compile` 编译（Sampler/RMSNorm/RoPE 等），并让 `used - peak + current` 的显存计算更准确。
4. **KV cache 分配**：
   - `block_bytes = 2 * num_layers * block_size * local_kv_heads * head_dim * dtype.itemsize`。
   - `num_kvcache_blocks = int(total * util - used - peak + current) // block_bytes`。
   - 分配单一大张量 `self.kv_cache[2, layers, blocks, block_size, local_kv_heads, head_dim]`，再遍历 model.modules 找到带 `k_cache/v_cache` 的 `Attention` 逐层绑定 slice（共享存储视图）。
   - 注意 `num_kv_heads` 在 TP 时已除 `world_size`。
5. **`run`**：只有 rank 0 做采样（`temperatures` 和 `token_ids` 在非 rank0 为 None）；最后必须 `reset_context()`，否则下一轮残留旧元数据。

## 动手验证

- **任务 5.1（L2）**：不跑 GPU，给 `prepare_prefill` / `prepare_decode` 写桩（把 `.cuda()` 替换成保持 CPU），构造几个 seq 打印所有生成 tensor，与手算结果核对。
- **任务 5.2（L2）**：同一引擎分两次运行共享至少一整页且带尾 token 的 prompt，打印 `prepare_prefill` 的 `start`、`end`、`cu_seqlens_k`、`block_tables` 是否非 None，验证前缀缓存路径。
- **任务 5.3（L3）**：把 `set_context` 的调用改为 `try/finally` 包裹或显式异常安全清理，验证正常路径不回归。

## 闭卷自测

每题先写预测，再给代码依据。能独立解释得 1 分，猜对结果但无法指出原因得 0 分。

### 05 · 1

为什么 prefill 需要 `cu_seqlens_q` 和 `cu_seqlens_k` 两个不同的累积数组，而 decode 不需要？

<details>
<summary>核对第 1 题</summary>

prefill 时多个序列的 q 只来自本步新计算 token，而 k 需要覆盖历史缓存 + 本步新 token（前缀缓存/preempt 重算），所以 q/k 长度不同需要两个累积数组；decode 每序列 q=1、k=历史+1，由 `cache_seqlens` 直接表达，无需累积数组。

</details>

### 05 · 2

前缀缓存命中 2 个块（block_size=4）的 8-token 前缀，新 prompt 总长 10，chunked 第一步只算 2 个 token。`input_ids`、`positions`、`slot_mapping` 各是什么？

<details>
<summary>核对第 2 题</summary>

前缀 8 tokens 占 2 块（完整 block_table 假设 [b0,b1,b2]），新 prompt 总长 10，第一步算 2 tokens（位置 8、9）。`input_ids` 为 prompt[8:10]；`positions=[8,9]`；`start_block=8//4=2`，`end_block=ceil(10/4)=3`；token 8 所在块 `block_table[2]`，offset 0；token 9 offset 1；`slot_mapping=[block_table[2]*4, block_table[2]*4+1]`；`cu_seqlens_q=[0,2]`，`cu_seqlens_k=[0,10]`，`max_seqlen_q=2`，`max_seqlen_k=10`；`block_tables` 非 None。

</details>

### 05 · 3

Warmup 为什么必须在 `allocate_kv_cache` 之前？如果放在之后会怎样？

<details>
<summary>核对第 3 题</summary>

两个原因：(1) `allocate_kv_cache` 用 `used = total - free`、`peak = memory_stats()["allocated_bytes.all.peak"]`、`current` 来估算还能分配多少块，warmup 必须在分配前跑完，让 CUDA/triton workspace 与 `torch.compile` 的临时分配都计入峰值，否则算出的块数会偏大导致后续 OOM；(2) warmup 序列 `block_table` 为空，`prepare_prefill` 不填 `slot_mapping`；如果已经在 `allocate_kv_cache` 之后、`Attention` 已绑定真实 cache，warmup 会拿着空/无效 slot_mapping 走 `store_kvcache`，此时真实输入行数非零而映射为空，会违反写入函数的长度断言。

</details>

### 05 · 4

`run_model` 中 `input_ids.size(0)` 是总 token 数还是 batch size？prefill 和 decode 时各代表什么？

<details>
<summary>核对第 4 题</summary>

`input_ids.size(0)` 是扁平 token 总数；prefill 时是总待算 token 数（可为 1），decode 时是 batch size（每序列 1 个）。

</details>

### 05 · 5

如果忘记在新一轮 `run` 前 `set_context`，会发生什么？如果忘记 `reset_context` 呢？

<details>
<summary>核对第 5 题</summary>

不 set_context 会用上一轮/默认 Context，导致 kernel 读到错误 slot/长度甚至报错；不 reset_context 则全局残留 tensor 引用（显存无法释放），且下一轮 warmup/其他调用可能误用旧元数据。

</details>

### 05 · 6

`prepare_block_tables` 为什么补 `-1`？GPU 侧哪些地方会跳过 `block_id == -1`？

<details>
<summary>核对第 6 题</summary>

不同序列块数不同，补 -1 对齐成矩形张量；GPU 侧 flash-attn 按 `cache_seqlens` 只读有效长度，`slot_mapping == -1` 在 store kernel 中跳过；padding 块表不会被有效 token 引用。

</details>

## 面试加练

[基础辨析](../03-Interview/Fundamentals.md#m05)　/　[计算推导](../03-Interview/Calculation.md#m05)　/　[故障定位](../03-Interview/Engineering.md#m05)　/　[系统设计](../03-Interview/System-Design.md#m05)

## 过关标准

- [ ] 能手算一个 2 序列（长度 3 和 5，block_size=4）的 prefill `input_ids`、`positions`、`cu_seqlens_q/k`、`slot_mapping` 全部值（假设 block_table 分别为 [0,1] 和 [2,3]）。
- [ ] 能解释 `cu_seqlens_k > cu_seqlens_q` 为何等价于"存在前缀缓存"（也可能是 preempt 后重算——两者都会触发）。
- [ ] 能解释 `prepare_prefill` 里 `start = seq.num_cached_tokens` 在 chunked prefill 第二次调用时的作用。
- [ ] 能推导 decode 的 `slot_mapping` 公式，并解释 `last_block_num_tokens - 1` 的 -1。
- [ ] 能解释 `pin_memory` + `non_blocking=True` 的性能考虑。
- [ ] 能解释 `allocate_kv_cache` 公式中每一项（`total * util`、`used`、`peak`、`current`）的物理含义。
- [ ] 能解释 `reset_context` 为什么必须放在 `run` 末尾（异常路径是否也会漏？可思考 try/finally）。
- [ ] 能解释为什么 `prepare_sample` 只在 rank0 调用。

- 手算题 1、2 全对。
- 能画出"一个 token 从 Sequence → prepare_* → context → Attention kernel"的字段流转图。

---

[下一章 → 注意力与缓存写入](../01-Project/06-Attention.md)

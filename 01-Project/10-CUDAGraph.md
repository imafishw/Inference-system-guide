[路线图](../ROADMAP.md)　/　[进度](../05-Review/Progress.md)　/　[错题](../05-Review/Mistakes.md)

# 10　CUDA Graph 与性能

> 80 ms 预填充加 20 ms 解码，即使解码加速 2 倍也只到 90 ms，整段加速约 1.11 倍。把启动捕获、稳定重放和输出投影分开，避免将一次性开销算入每步。

[Performance](../02-Knowledge/Performance.md)　·　[CUDA-Programming](../02-Knowledge/CUDA-Programming.md)　／　[云端实验](../04-Labs/Benchmark.md)

## 读完要能做什么

- 理解为什么 decode 适合 CUDA Graph，prefill 不适合。
- 掌握固定 buffer + padding + 多档 batch size 的实现方式，及其正确性边界。

## 源码路线

- `model_runner.py`：
  - `capture_cudagraph`：
    - `max_bs = min(max_num_seqs, 512)`；`max_num_blocks = ceil(max_model_len / block_size)`。
    - 固定 buffer：`input_ids/positions/slot_mapping/context_lens` (max_bs)、`block_tables` (max_bs, max_num_blocks)、`outputs` (max_bs, hidden)。
    - `graph_bs = [1, 2, 4, 8] + list(range(16, max_bs+1, 16))`。
    - 倒序捕获各档 bs：先普通 forward warmup（保证 kernel/allocator 就绪），再 `with torch.cuda.graph(graph, self.graph_pool)` 捕获；第一个捕获的 graph 创建 pool，后续 graph 共享 pool 省显存。
  - `run_model`：
    - 条件：`is_prefill or enforce_eager or input_ids.size(0) > 512` 走 eager。
    - 否则找最小满足 `x >= bs` 的档位 `next(x for x in self.graph_bs if x >= bs)`，把输入拷到固定 buffer（`slot_mapping.fill_(-1)`、`context_lens.zero_()` 清除 padding 脏数据，`block_tables[:bs, :cols]` 拷贝），`graph.replay()`，取 `outputs[:bs]` 算 logits。
  - `enforce_eager` 配置（`config.py`）绕过 graph。
- `layers/*` 中 `@torch.compile`：运行时算子融合/编译优化。

**定位方法**　打开 [本章入口](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/model_runner.py)，按函数名搜索。

## 机制与边界

1. **Decoder-only 因果 + decode 单 token**：模型图结构只依赖 batch size（无动态 seq 长度，KV 长度通过 buffer 传入 kernel），适合固定地址 + 固定形状的图捕获。
2. **Padding 正确性**：`slot_mapping=-1` 让 store kernel 跳过 padding token；`context_lens=0` 避免无效 KV 读取；`outputs[:bs]` 丢弃 padding 结果；`block_tables` 未用列填 0 但只按 `context_lens` 取有效范围。
3. **多档位**：按 bs 选档减少 padding 浪费；`[1,2,4,8]` 小 batch 密集档位 + 16 步长。
4. **graph pool 共享**：降低显存占用；但捕获期间需要 `torch.cuda.synchronize()` 等。
5. **为什么 prefill 不进 graph**：prefill 的 token 数动态变化、attention 走 varlen 路径、有 `block_tables` 条件分支，图捕获代价与复用率不划算；代码里 `input_ids.size(0) > 512` 也退回 eager。

## 动手验证

- **任务 10.1（L2）**：分别用 `enforce_eager=True/False` 跑 `bench.py` 对比吞吐，记录差异并解释来源。
- **任务 10.2（L3）**：调整 `graph_bs` 档位（例如全部 [1..32] 每个整数），观察显存占用与速度变化，写出你的结论。
- **任务 10.3（L2）**：在 `run_model` 中临时打印每个 decode step 命中的 graph size 和实际 bs，观察 padding 比例。

## 闭卷自测

每题先写预测，再给代码依据。能独立解释得 1 分，猜对结果但无法指出原因得 0 分。

### 10 · 1

实际 decode batch=5 时选哪个 graph？`input_ids[:bs]` 的 bs 是多少？其他位置填什么？

<details>
<summary>核对第 1 题</summary>

选 `graph_bs` 中 ≥5 的第一个，即 `8`（列表 `[1,2,4,8,16,...]`）；`run_model` 中 `bs = input_ids.size(0)` 是真实 batch=5，只把固定 buffer 的前 5 行覆盖成真实数据（`graph_vars["input_ids"][:bs] = input_ids` 等），`block_tables` 只拷 `:bs` 行；其余 3 行保留上次残留值，但被 `slot_mapping.fill_(-1)`（store 跳过）和 `context_lens.zero_()`（不读 KV）屏蔽。`graph.replay()` 执行的是按整档 8 形状捕获的图，最后 `outputs[:bs]` 裁回 5 行算 logits。

</details>

### 10 · 2

捕获时用了 `self.graph_pool` 在第一个 graph 为 None 的初始值，`torch.cuda.graph(graph, None)` 是什么行为？之后的 graph 怎么共享？

<details>
<summary>核对第 2 题</summary>

`torch.cuda.graph(graph, pool=None)` 会新建内存池，随后 `self.graph_pool = graph.pool()`；后续 `torch.cuda.graph(graph, self.graph_pool)` 复用同一池，捕获期间分配的临时显存可跨图复用，节省显存。

</details>

### 10 · 3

如果 `slot_mapping` 不清成 -1 而保留上次脏数据，会发生什么？

<details>
<summary>核对第 3 题</summary>

脏 slot 会导致 `store_kvcache` 把 padding 的 key/value 写进某些真实块位置，破坏已有 KV cache/污染后续 attention 结果（或越界写）。

</details>

### 10 · 4

为什么 `capture_cudagraph` 在 `allocate_kv_cache` 之后（顺序能否调换？）？

<details>
<summary>核对第 4 题</summary>

不能随意调换：分配 KV cache 后 `Attention.k_cache/v_cache` 才绑定到真实张量，捕获的 graph 里包含 `store_kvcache` kernel 访问这些地址；若先捕获，模块持有的还是空 tensor 或旧地址，replay 时不会写到正确 cache（除非捕获时也分配并在之后重绑——不可行，因 kernel 参数地址被固化进图）。另外 warmup 要在分配前完成显存统计。

</details>

### 10 · 5

`@torch.compile` 与 CUDA Graph 各优化什么层面？会不会冲突？

<details>
<summary>核对第 5 题</summary>

`@torch.compile` 在 Python/图级别做算子融合与编译优化（Dynamo+Inductor，减少 Python 开销/eager kernel）；CUDA Graph 捕获整段 GPU kernel 序列并重放，降低逐个提交 kernel 的开销，两者层面不同可叠加；但 compiled 函数的图在捕获时被固化，形状需稳定（decode 用固定 buffer/padding 档位正好满足）。

</details>

## 面试加练

[基础辨析](../03-Interview/Fundamentals.md#m10)　/　[计算推导](../03-Interview/Calculation.md#m10)　/　[故障定位](../03-Interview/Engineering.md#m10)　/　[系统设计](../03-Interview/System-Design.md#m10)

## 过关标准

- [ ] 能解释 `graph_bs` 档位设计的取舍，以及 bs 在 `(8,16)` 之间时选哪个档、padding 几个。
- [ ] 能逐条解释 `run_model` 里对五种 buffer 的拷贝/填充操作及防脏数据原因。
- [ ] 能解释 `slot_mapping.fill_(-1)` 与 `store_kvcache_kernel` 的配合。
- [ ] 能解释 graph pool 共享与 `torch.cuda.graph` 上下文作用。
- [ ] 能说明 CUDA Graph 要求静态形状/地址的限制，以及为什么 `is_prefill` 时要走 eager。
- [ ] 能解释 `outputs[:bs]` 取回真实结果的原因，以及 padding 行不参与采样的地方（`prepare_sample` 只构造 bs 个温度、却输入 graph 的 max_bs 输出？请核对 `run` 中 `logits` 与 `temperatures` 的 shape 是否匹配——注意 `run_model` 返回 `compute_logits(outputs[:bs])` 已裁剪到 bs！）。

- 能准确说出一次 batch=5 的 decode 从拷贝 buffer 到 `replay` 取结果的全过程。
- 实验有数据支撑结论。

---

[闭卷串联 → 一条请求的全程](../01-Project/11-Trace.md)

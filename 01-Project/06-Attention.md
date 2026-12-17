[路线图](../ROADMAP.md)　/　[进度](../05-Review/Progress.md)　/　[错题](../05-Review/Mistakes.md)

# 06　注意力与缓存写入

> 先把每个槽填成 −99。只写位置 3、4、5 并加一条 padding，验收时逐行做差。slot=-1 若直接用作 Python 索引会写最后一行，内核必须显式跳过。

[GPU-Architecture](../02-Knowledge/GPU-Architecture.md)　·　[CUDA-Programming](../02-Knowledge/CUDA-Programming.md)　·　[Transformer](../02-Knowledge/Transformer.md)　／　[云端实验](../04-Labs/Attention.md)

## 读完要能做什么

- 理解 Triton kernel `store_kvcache_kernel` 如何按 `slot_mapping` 散写 KV。
- 理解 prefill（varlen + 可选 block_table）与 decode（paged KV）两条路径的 flash-attn API 差异。
- 理解 GQA/MQA 在 attention 层的体现和 TP 分片。

## 源码路线

- [nanovllm/layers/attention.py](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/layers/attention.py) 全文：
  - Triton kernel：每个 program 处理一个 token（idx），读 slot，`slot == -1` 直接 return（CUDA graph padding 用），其余按 `idx * stride` 读 K/V 并写到 `k_cache[slot]`、`v_cache[slot]`。
  - `store_kvcache`：断言 stride/维度布局（要求 contiguous 通过 stride 检查），发射 `(N,)` 个 program。
  - `Attention`：`k_cache/v_cache` 初始为空 tensor；forward 中若有 cache 则先 `store_kvcache`；prefill 时有 `block_tables`（前缀缓存）就将 k/v 替换成整张 kv_cache 并传给 `flash_attn_varlen_func` 的 `block_table`（否则用当前计算出的局部 k/v）；decode 调 `flash_attn_with_kvcache`（q 需 `unsqueeze(1)`，`cache_seqlens=context_lens`）。
- [nanovllm/models/qwen3.py](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/models/qwen3.py) 的 `Qwen3Attention.forward`：`qkv_proj → split → view(heads, head_dim) → q_norm/k_norm → RoPE → Attention → o_proj`。

**定位方法**　打开 [本章入口](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/layers/attention.py)，按函数名搜索。小块长只用于手算，真实配置要求块长为 256 的倍数。

## 机制与边界

1. **KV cache 布局**：`[blocks, block_size, num_kv_heads, head_dim]` 每层；`slot = block_id * block_size + offset`；kernel 用 `slot * D + arange(D)` 寻址（D = kv_heads * head_dim）。
2. **为什么 store 用 Triton**：一次性把本步所有 token（prefill 是变长扁平、decode 是 batch 各 1 个）的 K/V 写到分散的 slot，避免 Python 循环和多次 kernel launch。
3. **Prefill 无前缀缓存**：k/v 就是本次前向算出的局部张量，varlen attention 直接在局部序列上算（每个 token 只需看本序列内 ≤ 自己位置的 key）。
4. **Prefill 有前缀缓存**：历史 KV 在 cache 里，新算的 k/v 已通过 store_kvcache 写入 cache，因此把整张 kv_cache 作为 k/v、配合 `block_table` 让 flash-attn 按块表拼出连续逻辑序列；`cu_seqlens_k` 覆盖历史长度，`cu_seqlens_q` 只覆盖新算部分，实现"只算增量 query、读取完整 key"。
5. **Decode**：`flash_attn_with_kvcache` 每序列 1 个 query，按 `block_table` + `cache_seqlens` 读取历史 KV，causal=True（唯一 query 在末尾，天然因果）。
6. **GQA**：`num_kv_heads < num_heads`，Q 头分组共享 K/V 头；flash-attn 原生支持。

## 动手验证

- **任务 6.1（L2）**：用 Python 写一个 `store_kvcache_kernel` 的 CPU 等价函数（按 slot_mapping 把 key/value 写到 cache 对应 slot），与真实调用后的 cache 做对比（可选小模型或单层）。
- **任务 6.2（L3）**：把 `store_kvcache` 换成纯 PyTorch 的 scatter 实现（如 `k_cache.view(-1, D).index_copy_(0, slot_mapping, k.reshape(-1, D))`，注意处理 -1），对比正确性与耗时，理解 Triton 优化的价值。

## 闭卷自测

每题先写预测，再给代码依据。能独立解释得 1 分，猜对结果但无法指出原因得 0 分。

### 06 · 1

一个 prefill batch 有两个 seq，总待算 token 为 10，`store_kvcache` 启动了多少个 program？每个 program 读写多少元素？

<details>
<summary>核对第 1 题</summary>

启动 N=10 个 program（每 program 对应一个 token）；每个读写 `num_kv_heads * head_dim` 个元素（即 K 和 V 各一份）。

</details>

### 06 · 2

没有前缀缓存时，prefill 传进 `flash_attn_varlen_func` 的 k 是什么形状（按 token 扁平化）？有前缀缓存时 k 是 `k_cache`，它的形状是什么？flash-attn 如何知道有效范围（哪两个参数）？

<details>
<summary>核对第 2 题</summary>

无前缀缓存时 k 是本次前向算出的扁平局部 K（N_tokens × kv_heads × dim，形状与 q 对应）；有前缀缓存时 k 为 `k_cache`（形状 `[num_blocks, block_size, kv_heads, head_dim]`，可通过 `block_table` 看作逻辑序列）；flash-attn 通过 `cu_seqlens_k`（及 `max_seqlen_k`）确定每条序列 key 的有效长度（以及 block_table 将逻辑位置映射到块）。

</details>

### 06 · 3

Decode 时如果某序列在第 256 个 token（block_size=256），`slot_mapping` 的值是多少？（结合 `last_block_num_tokens` 回答）

<details>
<summary>核对第 3 题</summary>

按题意"第 256 个 token（block_size=256）"：它属于第 1 个块（逻辑块 0）的偏移 255，slot = `block_table[0]*256+255`。

</details>

### 06 · 4

`Attention.forward` 中 `if k_cache.numel() and v_cache.numel()` 在 warmup 阶段成立吗？为什么 warmup 也能正常跑？

<details>
<summary>核对第 4 题</summary>

不成立（`k_cache` 为空），所以不会调 `store_kvcache`，直接用局部 k/v 计算，warmup 能正常跑。

</details>

### 06 · 5

为什么 decode 用 `flash_attn_with_kvcache` 而不是把整段 KV gather 出来再调普通 attention？

<details>
<summary>核对第 5 题</summary>

`with_kvcache` 在 kernel 内按块表/长度直接读 paged KV，避免 gather 成连续大张量的额外 kernel 和显存拷贝，且专为单 query decode 优化。

</details>

## 面试加练

[基础辨析](../03-Interview/Fundamentals.md#m06)　/　[计算推导](../03-Interview/Calculation.md#m06)　/　[故障定位](../03-Interview/Engineering.md#m06)　/　[系统设计](../03-Interview/System-Design.md#m06)

## 过关标准

- [ ] 能手写 `store_kvcache_kernel` 的访存地址计算式（key_offsets、cache_offsets 以及各种 stride）。
- [ ] 能解释为什么 kernel 第一个分支是 `if slot == -1: return`，以及哪个模块会产生 `-1`（提示：CUDA graph padding 时 `slot_mapping.fill_(-1)`）。
- [ ] 能区分 prefill 的两条路径（有无 block_tables）分别调用什么、传入的 k/v 是什么。
- [ ] 能解释 `q.unsqueeze(1)` 在 decode 的作用（每个序列 1 个 query token → 形状 [bs, 1, heads, dim]）。
- [ ] 能说明 KV cache 的 dtype/形状在 `allocate_kv_cache` 和 `Attention` 之间如何对齐。
- [ ] 能指出 `store_kvcache` 里 stride 断言的约束（要求 k/v 最后一维连续、head 维 stride == head_dim，而实际来自 `view` 的 q/k/v 满足这些条件）。
- [ ] 知道 `flash_attn_varlen_func` 各参数（`cu_seqlens_q/k`、`max_seqlen`、`causal`、`block_table`）含义。

- 能画出 prefill-decode 两条数据路径中 K/V 的流向（计算出的局部 k/v → cache → attention 读取）。
- 任务 6.2 结果正确且能解释为什么 index_copy 需要特殊处理 `-1`（否则越界写最后一行）。

---

[下一章 → Qwen3 与算子](../01-Project/07-Qwen3.md)

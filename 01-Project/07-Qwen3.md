[路线图](../ROADMAP.md)　/　[进度](../05-Review/Progress.md)　/　[错题](../05-Review/Mistakes.md)

# 07　Qwen3 与算子

> 从 hidden=[3,2048] 出发，16 个 Q 头、4 个 KV 头、头维 128。未切分的投影宽度是 2048+512+512。残差相加前要恢复 2048 宽。GQA 缩小 K/V，不缩小最终残差。

[Transformer](../02-Knowledge/Transformer.md)　·　[PyTorch](../02-Knowledge/PyTorch.md)　／　[云端实验](../04-Labs/Attention.md)

## 读完要能做什么

- 对照 HF Qwen3 结构，理解 nano-vllm 为推理做的融合与优化。
- 掌握 TP 下的并行线性层划分规则、权重加载映射。

## 源码路线

- [nanovllm/models/qwen3.py](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/models/qwen3.py)：`Qwen3Attention`、`Qwen3MLP`、`Qwen3DecoderLayer`、`Qwen3Model`、`Qwen3ForCausalLM`。
- [nanovllm/layers/linear.py](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/layers/linear.py)：`LinearBase`、`ReplicatedLinear`、`ColumnParallelLinear`、`MergedColumnParallelLinear`（gate_up 合并）、`QKVParallelLinear`（QKV 合并）、`RowParallelLinear`（输出维切分 + all_reduce）。
- [nanovllm/layers/embed_head.py](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/layers/embed_head.py)：`VocabParallelEmbedding`（词表切分 + all_reduce）、`ParallelLMHead`（词表切分 + gather + prefill 时只取每条序列最后一个位置）。
- [nanovllm/layers/rotary_embedding.py](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/layers/rotary_embedding.py)：预计算 cos/sin cache、`apply_rotary_emb`（注意 chunk 前半/后半而非交错）。
- [nanovllm/layers/layernorm.py](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/layers/layernorm.py)：RMSNorm，融合 residual add（`add_rms_forward`，返回 `(x, residual)`）。
- [nanovllm/layers/activation.py](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/layers/activation.py)：SiluAndMul（SwiGLU，chunk 后 `silu(x)*y`）。
- [nanovllm/utils/loader.py](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/utils/loader.py)：遍历 safetensors，按 `packed_modules_mapping` 把 HF 名（q_proj/k_proj/v_proj/gate_proj/up_proj）映射到融合参数，并调用参数上的 `weight_loader(param, tensor[, shard_id])`。

**定位方法**　打开 [本章入口](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/models/qwen3.py)，按函数名搜索。

## 机制与边界

1. **融合**：
   - QKV 合并一个 matmul（`qkv_proj`），减少 kernel launch 与读激活。
   - MLP gate+up 合并（`gate_up_proj`），`SiluAndMul` 切半计算。
   - RMSNorm 融合 residual：`DecoderLayer` 维护 `(hidden_states, residual)` 交替传，避免单独 add kernel 与多余访存。
   - Qwen3 特有 `q_norm/k_norm`（per-head RMSNorm，仅当 `qkv_bias` 为 False 时——注意 Qwen3 配置通常 `attention_bias=False`）。
2. **权重加载约定**：每个 `nn.Parameter` 挂 `weight_loader` 属性；`load_model` 用 `model.get_parameter(param_name)`，注意 safetensors 中名字（`model.layers.0.self_attn.q_proj.weight` 等）需与 `nn.Module` 参数名对应或用 `packed_modules_mapping` 替换。
3. **TP 划分**：
   - Column 并行（QKV、gate_up）：输出维按 rank 切；权重按 `narrow(tp_dim, start_idx, shard_size)` 切分；`QKVParallelLinear` 需要按 q/k/v 各段分别切（`loaded_shard_id`），且 k/v 的 head 数可能小于 q（GQA）。
   - Row 并行（o_proj、down_proj）：输入维切；forward 后 `dist.all_reduce(y)`；bias 只在 rank0 加一次（避免重复）。
   - Embedding：词表维切，forward 用 mask 屏蔽不属于本 rank 的词表区间后 all_reduce。
   - LM head：prefill 时先按 `cu_seqlens_q[1:] - 1` 选出每个序列最后一个位置的 hidden，再算本分片 logits，rank0 `gather` 后 concat。
4. **RoPE**：`inv_freq = 1 / base^(arange(0, dim, 2)/dim)`；cache 形状 `[max_pos, 1, dim]`（cos 与 sin 各占一半）；`apply_rotary_emb` 把 x 分成前后两半旋转（非 GPT-NeoX 的偶数/奇数交错，与 Qwen 的 half-split 一致）。`@lru_cache(1)` 让所有层共享同一 RoPE 模块实例/缓存。
5. **`lm_head` tie weights**：`config.tie_word_embeddings` 时直接共享 embedding 权重。
6. **`@torch.compile`**：用于 Sampler、RMSNorm、RoPE、SiluAndMul，首次 warmup 触发编译。

## 动手验证

- **任务 7.1（L1）**：用 `torch` 验证 `apply_rotary_emb` 与 HF `apply_rotary_pos_emb` 结果一致（小维度构造 cos/sin）。
- **任务 7.2（L2）**：用 TP=1 加载模型后，检查 `QKVParallelLinear.weight_loader` 为 q/k/v 分配的 offset 是否连续覆盖整块权重；打印 `q_size/kv_size`。
- **任务 7.3（L3）**：为 `SamplingParams` 增加 `top_p`（或其他采样参数），实现到 `Sampler` 和 `Sequence` / `prepare_sample` 传递链路并测试（注意 `Sampler` 是 `@torch.compile` 的，留意动态 shape/graph 问题）。

## 闭卷自测

每题先写预测，再给代码依据。能独立解释得 1 分，猜对结果但无法指出原因得 0 分。

### 07 · 1

TP=2、hidden=2048、num_heads=16、num_kv_heads=4、head_dim=128。每个 rank 的 `qkv_proj` 输出维度是多少？q/k/v 各占多少？`o_proj` 的输入维度是多少？

<details>
<summary>核对第 1 题</summary>

`num_heads=8`、`num_kv_heads=2` per rank；`qkv_proj` 输出维度 `(8 + 2*2) * 128 = 1536`；q 占 1024，k/v 各 256；`o_proj` 输入维度 = `total_num_heads * head_dim / tp_size = 16*128/2 = 1024`。

</details>

### 07 · 2

一个 prefill 批次有两个序列，长度分别为 5 和 3，`cu_seqlens_q = [0,5,8]`。`ParallelLMHead` 选中的位置索引是什么？输出的 logits 形状是什么（假设 vocab 分片后本 rank 有 V/2）？

<details>
<summary>核对第 2 题</summary>

`last_indices = [5-1, 8-1] = [4, 7]`（`cu_seqlens_q[1:] - 1`）；选出 2 行 hidden；本 rank logits 形状 `[2, V/2]`；rank0 gather 后 `[2, V]`。

</details>

### 07 · 3

`DecoderLayer.forward` 第一次调用时 `residual is None`，走哪条分支？在 `Qwen3Model.forward` 最后 `self.norm(hidden_states, residual)` 返回什么？`hidden_states` 与 `residual` 最终如何合并？

<details>
<summary>核对第 3 题</summary>

第一次 `residual is None`：`hidden_states, residual = input_layernorm(x), x`（z = norm(x), residual=x）。最后 `self.norm(hidden_states, residual)` 做 `add_rms_forward`，返回归一化后的 hidden 和新的 residual；`_` 丢弃 residual（最终只需归一化 hidden）。

</details>

### 07 · 4

为什么 `get_rope` 用 `lru_cache(1)`？如果模型有多组不同的 RoPE 参数会怎样？

<details>
<summary>核对第 4 题</summary>

所有层的 RoPE 参数相同，复用实例避免每层重复计算 cos/sin cache 和编译；若参数不同，`lru_cache(1)` 会反复驱逐、失去缓存意义（且可能反复重编译），应为不同参数分别缓存或增大 maxsize。

</details>

### 07 · 5

如果把 `RowParallelLinear` 的 bias 改成所有 rank 都加，结果会怎样？

<details>
<summary>核对第 5 题</summary>

Bias 会被加 tp_size 次（all_reduce 把每个 rank 的 bias 相加），结果偏大 tp_size 倍。

</details>

### 07 · 6

`ParallelLMHead` 为什么不用 `all_reduce` 而用 `gather`？

<details>
<summary>核对第 6 题</summary>

不同 rank 输出的是词表不同分片（列切分），gather 后拼接得到完整词表 logits；而 embedding 的输出需要各 rank 相加合并 hidden 维度（all_reduce）。

</details>

## 面试加练

[基础辨析](../03-Interview/Fundamentals.md#m07)　/　[计算推导](../03-Interview/Calculation.md#m07)　/　[故障定位](../03-Interview/Engineering.md#m07)　/　[系统设计](../03-Interview/System-Design.md#m07)

## 过关标准

- [ ] 能对照 Qwen3 结构图说出每个子模块用哪个自定义 Layer 实现。
- [ ] 能手算 TP=2 时 `QKVParallelLinear` 每个 rank 的权重形状、`q_size/kv_size`、以及 `weight_loader` 的 `shard_offset/shard_size`。
- [ ] 能解释 RowParallelLinear 为什么 all_reduce 且只有 rank0 加 bias。
- [ ] 能解释 `VocabParallelEmbedding.forward` 的 mask 逻辑（不属于本分片的 token 置 0，避免越界 embedding）。
- [ ] 能解释 `ParallelLMHead.forward` 在 prefill 时为什么只取 `cu_seqlens_q[1:] - 1` 对应位置（因为只需要每条序列最后一个 token 的 logits 做采样）。
- [ ] 能解释 `apply_rotary_emb` 的旋转公式和 half-split 约定。
- [ ] 能解释 `RMSNorm.add_rms_forward` 返回 residual 的用途与数值精度处理（float 中间计算后转回原 dtype）。
- [ ] 能解释 `load_model` 的 `packed_modules_mapping` 如何把 HF 权重名映射到融合后参数名及 shard。
- [ ] 知道为什么 decode 时 `Qwen3ForCausalLM.forward` 输出只有 batch 个 hidden 而不是所有 token。

- 手算题 1、2 正确。
- 能独立解释权重从 HF safetensors 到本 rank 参数的分片全过程。

---

[下一章 → 采样与概率](../01-Project/08-Sampler.md)

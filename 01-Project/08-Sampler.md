[路线图](../ROADMAP.md)　/　[进度](../05-Review/Progress.md)　/　[错题](../05-Review/Mistakes.md)

# 08　采样与概率

> 令 E 独立服从单位指数分布。Eᵢ/pᵢ 的生存函数为 exp(−pᵢt)，最先到达 i 的概率为积分 ∫₀∞ pᵢ exp(−Σpⱼt)dt=pᵢ。最大化 pᵢ/Eᵢ 与此相同，有限精度的截断会引入微小差别。

[PyTorch](../02-Knowledge/PyTorch.md)　·　[Transformer](../02-Knowledge/Transformer.md)　／　[云端实验](../04-Labs/Benchmark.md)

## 读完要能做什么

- 理解温度缩放、多项式采样、Gumbel-max trick 的等价性。
- 理解为什么采样只在 rank0 做、以及 `@torch.compile` 的作用。

## 源码路线

- [nanovllm/layers/sampler.py](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/layers/sampler.py)：
  ```python
  logits = logits.float().div_(temperatures.unsqueeze(1))
  probs = torch.softmax(logits, dim=-1)
  sample_tokens = probs.div_(torch.empty_like(probs).exponential_(1).clamp_min_(1e-10)).argmax(dim=-1)
  ```
- `sequence` / `sampling_params` 中温度传递链：`SamplingParams → Sequence.temperature → prepare_sample → Sampler`。

**定位方法**　打开 [本章入口](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/layers/sampler.py)，按函数名搜索。

## 机制与边界

1. 温度采样：`logits / T` 后 softmax；`T` 越大分布越平。
2. **Gumbel-max**：`argmax(p_i / E_i)`，其中 `E_i ~ Exp(1)`；因为 `-log E_i ~ Gumbel(0,1)`，最大化 `log p_i - log E_i` 等价于从 `p` 中采样。用除法 + argmax 避免显式 `torch.multinomial` 的逐样本 kernel 开销，且对 `@torch.compile` 友好。
3. `clamp_min_(1e-10)` 防止除零/指数采样得到 0。
4. `logits.float()` 保证 softmax 在 fp32 精度下计算，避免 fp16/bf16 溢出。
5. rank0 采样：`ParallelLMHead` 已经把各 rank 的 logits gather 到 rank0；其他 rank 只需要参与 forward，不需要 token。

## 动手验证

- **任务 8.1（L2）**：写脚本对比 `torch.multinomial` 与 Gumbel-max 实现在同一分布上的采样频率（大样本），验证一致。
- **任务 8.2（L3）**：实现 greedy 采样（`temperature == 0` 时直接 argmax），打通参数断言与链路（思考：`@torch.compile` 条件分支怎么处理，可用独立函数或不同 path）。

## 闭卷自测

每题先写预测，再给代码依据。能独立解释得 1 分，猜对结果但无法指出原因得 0 分。

### 08 · 1

为什么 `probs` 在 fp32 下算，即使模型权重是 bf16？

<details>
<summary>核对第 1 题</summary>

bf16/fp16 softmax 易溢出/精度不足；温度除法与指数采样对数值稳定性敏感，升 fp32 更稳，采样后 token 是整数无精度问题。

</details>

### 08 · 2

如果把 `exponential_(1)` 换成 `rand(1)`（均匀分布），采样分布还正确吗？为什么？

<details>
<summary>核对第 2 题</summary>

不正确。正确性依赖 `-log E` 服从 Gumbel 分布；均匀分布不满足 Gumbel-max 等价性。

</details>

### 08 · 3

`logits.div_(temperatures.unsqueeze(1))` 中的 `unsqueeze(1)` 作用是什么？

<details>
<summary>核对第 3 题</summary>

`temperatures` 形状 `[bs]`，`unsqueeze(1)` 变 `[bs,1]`，与 logits `[bs,V]` 广播，每行除以其温度。

</details>

### 08 · 4

`Sampler` 的输入 logits 在 prefill 时行数等于序列数还是 token 总数？为什么？

<details>
<summary>核对第 4 题</summary>

行数等于序列数（batch 中每条序列一个采样位置），因为 `ParallelLMHead` 在 prefill 时已按 `cu_seqlens_q[1:]-1` 只保留每条序列最后一个 token 的 hidden。

</details>

## 面试加练

[基础辨析](../03-Interview/Fundamentals.md#m08)　/　[计算推导](../03-Interview/Calculation.md#m08)　/　[故障定位](../03-Interview/Engineering.md#m08)　/　[系统设计](../03-Interview/System-Design.md#m08)

## 过关标准

- [ ] 能证明 `argmax(p_i / E_i)` 与按 `p` 采样同分布（写出 Gumbel 关系即可）。
- [ ] 能解释为什么不用 `torch.multinomial`。
- [ ] 能解释温度趋于 0 时 `SamplingParams` 断言的意义；温度很大时分布行为。
- [ ] 能解释采样在 TP 架构中的位置（为什么 `run` 里 `self.rank == 0` 分支）。
- [ ] 知道 `torch.compile` 在首次 warmup 时编译以及影响（形状必须稳定/可接受 guard 重编译）。

- 能用 5 行数学说明 Gumbel-max 正确性。
- 任务 8.1 统计结果吻合。

---

[下一章 → 张量并行和进程通信](../01-Project/09-TensorParallel.md)

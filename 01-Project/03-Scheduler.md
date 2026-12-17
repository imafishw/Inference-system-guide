[路线图](../ROADMAP.md)　/　[进度](../05-Review/Progress.md)　/　[错题](../05-Review/Mistakes.md)

# 03　调度与抢占

> A 需 10 个 token，每轮预算 6，另有 C 等待解码。两轮先算 6 再算 4，第一轮跳过追加，第二轮才出首词。剩余预算 2 不能给 C。改变预算后重新画队列。

[Data-Structures](../02-Knowledge/Data-Structures.md)　·　[Performance](../02-Knowledge/Performance.md)　／　[云端实验](../04-Labs/KV-Cache.md)

## 读完要能做什么

- 掌握 `waiting / running` 双队列模型、prefill 优先策略、chunked prefill、decode 抢占。
- 能推演任意给定请求集合 + 空闲显存下，每一步的调度结果。

## 源码路线

- [nanovllm/engine/scheduler.py](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/scheduler.py) 全文：
  - `schedule()`：先 prefill 循环，若 `scheduled_seqs` 非空直接返回 `(seqs, True)`；否则 decode 循环。
  - `preempt()`。
  - `postprocess()`。

**定位方法**　打开 [本章入口](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/scheduler.py)，按函数名搜索。小块长只用于手算，真实配置要求块长为 256 的倍数。

## 机制与边界

1. **Prefill 调度**：
   - 条件：`waiting` 非空 且 `len(scheduled_seqs) < max_num_seqs`。
   - 计算本步可给该 seq 的 token 配额 `remaining = max_num_batched_tokens - num_batched_tokens`；为 0 则 break。
   - 首次调度（`block_table` 为空）：调 `block_manager.can_allocate(seq)` 得到可复用前缀块数 `num_cached_blocks`（-1 表示显存不够，break）；`num_tokens = seq.num_tokens - num_cached_blocks * block_size`。
   - 续跑（尚未释放块表的分块预填充）：`num_tokens = seq.num_tokens - seq.num_cached_tokens`。
   - **chunked prefill 限制**：`remaining < num_tokens and scheduled_seqs` 才 break —— 即只允许**本轮第一个**序列被切块，避免多个长请求同时只推进一点点。若它是第一个（`scheduled_seqs` 空），则 `num_scheduled_tokens = min(num_tokens, remaining)` 切块。
   - 分配 block（`allocate`），设置 `num_scheduled_tokens`；若本步把整个 prompt 算完（`seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens`），则 `popleft` 并转入 `running`，状态设 RUNNING。注意 chunked prefill 未完成的序列**留在 waiting 队首**，但 `block_table` 非空，下轮走"续跑"分支。
   - 只要本步有 prefill，就只返回 prefill，**不和 decode 混跑**。
2. **Decode 调度**：
   - `running` 中取序列，每个 `num_scheduled_tokens=1`，`is_prefill=False`。
   - **显存不足时的抢占**：`while not block_manager.can_append(seq)`：若 `running` 里还有别的序列就 `preempt(running.pop())`（从队尾踢），否则 `preempt(seq)` 并 break（本步不调度它）。否则 `may_append(seq)` 分配跨块新块并加入调度。
   -：`self.running.extendleft(reversed(scheduled_seqs))` 把本步被取出的序列按原顺序放回队首（恢复原顺序，不能保证公平）。
3. **`can_append`** 只需要 1 个新块当 `len(seq) % block_size == 1`，即即将跨块时。
4. **Prefill/Decode 不混跑**是 nano-vllm 的简化；真实 vLLM 支持 chunked prefill 与 decode 混合批次。
5. **`postprocess`**：
   - 对每个 seq：`hash_blocks`（登记新满块 hash）→ `num_cached_tokens += num_scheduled_tokens` → 清 `num_scheduled_tokens`。
   - 若 `is_prefill and num_cached_tokens < num_tokens`（chunked prefill 没跑完）→ `continue`，不 append token、不判断结束。
   - 否则 `append_token(token_id)`；命中 eos（且不 ignore）或 completion 达 `max_tokens` → `FINISHED`、`deallocate`、从 `running` 移除。

## 动手验证

- **任务 3.1（L2）**：用 2 个 prompt（构造长度使 A 超 `max_num_batched_tokens` 的 0.6 倍、B 很小）+ 调小 `max_num_batched_tokens`，打印 `scheduler.schedule()` 每步返回的 seq 和 `num_scheduled_tokens`，验证 chunked prefill 只切第一个。
- **任务 3.2（L2）**：故意把 `gpu_memory_utilization` 调小或 `block_size` 调大，触发一次 preemption（也可直接把 `BlockManager` 的 free 列表临时减少），打印 `preempt` 日志，跟踪被抢占序列的重新 prefill。
- **任务 3.3（L3）**：修改 `schedule()` 支持"prefill 与 decode 混跑"（难度较高，可先只允许 decode 序列插入 prefill 批次之后），并说明 `ModelRunner` 需要改什么（提示：当前 `is_prefill` 是单个 bool，context 只准备一种模式）。

## 闭卷自测

每题先写预测，再给代码依据。能独立解释得 1 分，猜对结果但无法指出原因得 0 分。

### 03 · 1

`max_num_batched_tokens=100`，waiting 中有 A（prompt 150）、B（prompt 20），`max_num_seqs=512`。第 1、2、3 步分别调度什么？

<details>
<summary>核对第 1 题</summary>

第 1 步：A 为第一个序列，允许切块，`num_scheduled_tokens=100`，`remaining=0`；A 未完成留在 waiting 队首（block_table 非空）。第 2 步：remaining=100，A 续跑 `num_tokens = 150 - 100 = 50`（`num_cached_tokens=100`），`num_scheduled_tokens=min(50,100)=50`；A 完成转 running，`num_batched_tokens=50`；继续 while，B 是 waiting[0]，`remaining=50`，`num_tokens=20 <= 50` 且 `scheduled_seqs` 非空、条件 `remaining < num_tokens` 不成立，故 B 也被调度，`num_batched_tokens=70`，B 完成转 running。第 3 步：waiting 空，进入 decode，调度 A、B 各 1 token。

</details>

### 03 · 2

接上题，A 的 chunked prefill 在第 2 步完成，第 2 步还能一起调度 B 吗？为什么？

<details>
<summary>核对第 2 题</summary>

能。条件只阻止"remaining 不够且已有序列"时的切块；B 完整放得下。

</details>

### 03 · 3

一个 seq 当前 `num_tokens=257`、`block_size=256`，`can_append` 的判定式返回什么？为什么是 `len(seq) % block_size == 1` 而不是 `== 0`？

<details>
<summary>核对第 3 题</summary>

`num_tokens=257`，`257 % 256 == 1` → `can_append` 判定为 `len(free) >= 1`，即本步需要新块。原因：`len(seq)=257` 表示最后一个 token 位于位置 256，正好是第 1 个逻辑块（0-indexed）的 offset 0；`may_append` 在其后的 `prepare_decode` 构造 `slot_mapping` 前分配新块，使 `block_table[-1]` 指向新块，`last_block_num_tokens = 257 - 256 = 1`，slot = `new_block*256 + 0`，写入正确。

</details>

### 03 · 4

Decode 时 `running` 有 [A, B, C]，可用块为 0，且 A 本步需要跨块。会抢占谁？被抢占的序列什么时候能再跑？

<details>
<summary>核对第 4 题</summary>

抢占 `running.pop()` 的 C（队尾），C 回 waiting 队首并释放块；A 仍可能因无块再次触发循环：若此时 `running` 空则 `preempt(A)` 并 break，A 本步不调度，下轮再参与。被抢占序列需等 waiting 被 prefill 调度（显存允许）才会重新运行。

</details>

### 03 · 5

`preempt()` 里为什么 `waiting.appendleft(seq)` 而 `preempt(running.pop())`？

<details>
<summary>核对第 5 题</summary>

appendleft 让被抢占序列优先重入，减少已做工作的等待。它也可能造成队头阻塞，不能证明系统不会饥饿。

</details>

### 03 · 6

一个被 preempt 的序列重入调度时，`block_table` 为空还是非空？这会影响 `num_tokens` 的计算分支吗？

<details>
<summary>核对第 6 题</summary>

为空（`deallocate` 清空 block_table）。为空所以走 `can_allocate` 分支重新找前缀缓存；`num_cached_tokens` 也被清 0，但 `can_allocate` 可能重新命中已有 hash 块，恢复部分已算前缀。

</details>

## 面试加练

[基础辨析](../03-Interview/Fundamentals.md#m03)　/　[计算推导](../03-Interview/Calculation.md#m03)　/　[故障定位](../03-Interview/Engineering.md#m03)　/　[系统设计](../03-Interview/System-Design.md#m03)

## 过关标准

- [ ] 能白板画出 `schedule()` 的两个分支流程图。
- [ ] 能准确解释 `can_allocate` 返回 `-1` vs 非零的含义，以及 `num_cached_blocks` 如何影响本步 prefill 的 token 数。
- [ ] 能解释 chunked prefill 的 `remaining == 0` 和 `remaining < num_tokens and scheduled_seqs` 两个 break 的区别。
- [ ] 能推演 preempt 的完整过程：被抢占序列的 block 释放、状态变化、被放到 waiting 哪里、下次如何重新 prefill、为什么有前缀缓存后重算变便宜。
- [ ] 能解释 postprocess 里 `is_prefill and num_cached_tokens < num_tokens → continue` 的必要性。
- [ ] 能指出 `postprocess` 只遍历本步 `seqs`，但 `running.remove(seq)` 对 preempt 后的序列有没有风险（思考：被 preempt 的 seq 不在本步 seqs 里，也不会在 postprocess 被处理）。

- 能对任意小例子手写每步调度结果，与程序打印一致。
- 能说出至少 2 处 nano-vllm 相比 vLLM 的简化。

---

[下一章 → 分页与前缀复用](../01-Project/04-BlockManager.md)

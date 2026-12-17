[路线图](../ROADMAP.md)　/　[进度](../05-Review/Progress.md)　/　[错题](../05-Review/Mistakes.md)

# 04　分页与前缀复用

> A、B 各 6 个 token，教学块长 4。A 已写完且存活，B 命中首块。若物理表为 [7,2] 和 [7,5]，则 7 的引用为 2，A 结束只归还 2。若首次同批，两者可能都没有命中。

[Data-Structures](../02-Knowledge/Data-Structures.md)　·　[GPU-Architecture](../02-Knowledge/GPU-Architecture.md)　／　[云端实验](../04-Labs/KV-Cache.md)

## 读完要能做什么

- 彻底理解分页 KV cache 的数据结构：块、块表、空闲队列、引用计数、哈希索引。
- 掌握链式前缀哈希算法，能手算 hash 链和复用行为。
- 理解"为什么只缓存完整块"和"为什么最后一个块不参与前缀匹配"。

## 源码路线

- [nanovllm/engine/block_manager.py](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/block_manager.py) 全文：
  - `Block`：`block_id / ref_count / hash / token_ids`。
  - `BlockManager.__init__`：`blocks`、`hash_to_block_id`、`free_block_ids`（deque）、`used_block_ids`（set）。
  - `compute_hash`：xxhash64，`prefix`（上一块 hash，int）先写入 8 字节小端，再写入 token 数组的原始字节。
  - `_allocate_block / _deallocate_block`：空闲队列维护 + 释放时清理 hash 表里指向自己的条目。
  - `can_allocate`：只遍历前 `num_blocks - 1` 块找缓存命中；累加 `num_cached_blocks`；若命中的块已被占用则 `num_new_blocks -= 1`（共享不额外占块）；最后比较 `len(free_block_ids) < num_new_blocks` 返回 -1。
  - `allocate`：先对前缀命中块复用（若在 used 中 ref_count+1，否则从 free 取走设 ref_count=1），再为新块调 `_allocate_block`，最后 `seq.num_cached_tokens = num_cached_blocks * block_size`。
  - `deallocate`：逆序遍历块表，ref_count-1，归零则回收；清空 `num_cached_tokens` 和 `block_table`。
  - `can_append / may_append`：decode 跨块时补充新块。
  - `hash_blocks`：postprocess 时把刚算完的**完整块**登记 hash：`start = num_cached_tokens // block_size`，`end = (num_cached_tokens + num_scheduled_tokens) // block_size`；从 `start-1` 块的 hash 作为前缀继续链式哈希。

**定位方法**　打开 [本章入口](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/block_manager.py)，按函数名搜索。小块长只用于手算，真实配置要求块长为 256 的倍数。

## 同一页的两个所有者

~~~text
A  [逻辑页 0] ──┐
                ├── 物理页 7   ref 2 → 1
B  [逻辑页 0] ──┘
A  [逻辑页 1] ───── 物理页 2   ref 1 → 0   归还
B  [逻辑页 1] ───── 物理页 5   ref 1 → 1
~~~

右侧表示 A 先结束。若 B 也结束，页 7 的内容仍可能保留到下一次覆写。

## 机制与边界

1. **块表**：`seq.block_table[逻辑块号] = 物理块号`。模型侧用 `slot = block_id * block_size + offset` 定位 KV cache。
2. **引用计数与共享**：多个序列 prompt 前缀相同时，前缀块 ref_count > 1；`deallocate` 只减计数，最后一个引用释放才真正回收。`_allocate_block` 会清掉失效的 hash 映射（避免指向被复用的旧块）。
3. **链式哈希**：`h_i = hash(block_i_tokens, h_{i-1})`。这样 token 块相同但前缀不同的块不会误命中。`allocate` 与 `can_allocate` 必须用完全相同的链式顺序重算。
4. **边界约定**：
   - `can_allocate` 循环 `range(seq.num_blocks - 1)`：**最后一个块可能未填满，不参与前缀缓存**。
   - `hash_blocks` 只哈希 `[start, end)` 中完整块（floor 除法决定 end）。
   - 槽位映射：`block(i)` 取 `token_ids[i*B:(i+1)*B]`，未满块也会被计算 hash 吗？不会——只有 `num_tokens // block_size` 个完整块被登记。
5. **hash_blocks 时机**：postprocess 中先 `hash_blocks` 再 `num_cached_tokens += num_scheduled_tokens`，所以 start/end 用的是本步开始前的 cached 和本步 scheduled。注意 chunked prefill 会分多次逐步把满块登记。
6. **`used_block_ids` 与 free 的一致性**：`_deallocate_block` 时 `used.remove` + `free.append`；`allocate` 复用未 used 的缓存块时要 `free_block_ids.remove(block_id)`（O(n) 但块表通常不小，是简化实现，可思考优化）。

## 动手验证

- **任务 4.1（L2）**：写纯 CPU 单测脚本（`BlockManager` 不依赖 GPU），构造两个共享 2 个完整块的序列，验证 `ref_count`、`free_block_ids` 长度、`num_cached_tokens`，再释放其中一个序列，验证块仍被占用；释放另一个后全部归还。
- **任务 4.2（L2）**：在 `can_allocate` 里加临时日志，在同一引擎内先后两次 generate，使用共享至少一个完整块且另有尾 token 的输入，确认第二个请求复用前缀块且 prefill 的 `num_scheduled_tokens` 变少。
- **任务 4.3（L3）**：实现一个 `BlockManager` 的统计接口（返回空闲块数、已用块数、被共享块数、缓存命中块数），并写脚本验证数字守恒。

## 闭卷自测

每题先写预测，再给代码依据。能独立解释得 1 分，猜对结果但无法指出原因得 0 分。

### 04 · 1

`block_size=4`，序列 prompt tokens `[1,2,3,4,5]`。prefill 完成后哪些块会被 `hash_blocks` 登记？`hash_to_block_id` 有几个条目？

<details>
<summary>核对第 1 题</summary>

`[1,2,3,4]`（整块）被登记，最后一个未满块 `[5]` 不登记；`hash_to_block_id` 1 个条目。

</details>

### 04 · 2

接上题，另一序列 prompt `[1,2,3,4,9]`。`can_allocate` 返回几？`allocate` 后它的 `block_table`、两个序列的块 ref_count、`free_block_ids` 各是多少？

<details>
<summary>核对第 2 题</summary>

`can_allocate` 返回 1（第一块前缀可复用；循环 `range(num_blocks - 1)`，第二序列 num_blocks=2，只检查块 0）。`allocate` 后第二序列 `block_table=[block0, 新块]`，block0 `ref_count=2`，第二序列 `num_cached_tokens=4`；`free_block_ids` 减少 1 个（仅新块；block0 已 used 不占新块）。

</details>

### 04 · 3

一个序列 decode 到长度从 4 变 5 时，哪一步调 `can_append/may_append`？新块在什么时候分配？`slot_mapping` 指向哪个 slot？

<details>
<summary>核对第 3 题</summary>

分两个时刻看：产生第 5 个 token 的这一步，调度时 `len(seq)=4`，`4 % 4 == 0`，`can_append` 恒 true、`may_append` 不分配新块；`prepare_decode` 计算 `slot = block_table[-1]*4 + last_block_num_tokens - 1 = b*4 + 4 - 1 = b*4 + 3`，即写入最后一个块的 offset 3，正确。`postprocess` append 后 `len(seq)=5`、`num_blocks=2`。下一步（消费第 5 个 token、位置 4）调度时 `len(seq)=5`，`5 % 4 == 1`，此时才由 `may_append` 分配新块，`slot = new_b*4 + 0`。即：**新块总是在长度跨过块边界的下一轮 decode 调度时补上**。

</details>

### 04 · 4

为什么 `_allocate_block` 里要检查 `self.hash_to_block_id.get(block.hash) == block_id` 再删？

<details>
<summary>核对第 4 题</summary>

防止删除已被新块覆盖的新 hash 映射（如果旧块 hash 已被同一 hash 的新块覆盖，不能误删新映射；只有映射指向自己才删）。

</details>

### 04 · 5

如果把 `hash_blocks` 改成对最后未满块也哈希，会导致什么 bug？

<details>
<summary>核对第 5 题</summary>

未满块内容会继续变化，哈希覆盖的是会变的 token 序列，导致后续命中到不完整/错误前缀，且新 token 追加后 hash 对不上旧条目，造成脏缓存与重复分配；缓存语义要求块内容不可变。

</details>

### 04 · 6

`_deallocate_block` 的 assert 是什么含义？什么情况下会触发？

<details>
<summary>核对第 6 题</summary>

`assert block.ref_count == 0` 表示回收前必须已无引用；若 `deallocate` 逻辑错误（如页表错误地保留失效条目或 ref_count 维护错）会触发，可及早发现共享块被误回收。

</details>

## 面试加练

[基础辨析](../03-Interview/Fundamentals.md#m04)　/　[计算推导](../03-Interview/Calculation.md#m04)　/　[故障定位](../03-Interview/Engineering.md#m04)　/　[系统设计](../03-Interview/System-Design.md#m04)

## 过关标准

- [ ] 能手画 BlockManager 的五个核心容器关系图（blocks / hash_to_block_id / free / used / seq.block_table）。
- [ ] 能手算：两个共享前缀的 prompt，`can_allocate`、`allocate`、`deallocate` 后各计数器的值（含 ref_count）。
- [ ] 能解释 `prefix` 参数为什么能防止"同块内容不同前缀"的碰撞语义问题（不是防 hash 碰撞，是防上下文不同）。
- [ ] 能解释 `deallocate` 为什么逆序遍历（提示：与共享块的释放顺序、hash 表清理有关，思考 ref_count 与释放次序是否有依赖）。
- [ ] 能解释 `hash_blocks` 在 chunked prefill 的多次调用中如何避免重复哈希（start/end 区间）。
- [ ] 能推导 `can_append` 的边界条件为何是 `len(seq) % block_size == 1`：decode 调度时 `len(seq)` 是"已 append 的上一个生成 token 之后的长度"，本步输入 `last_token` 位于位置 `len(seq)-1`；当 `len(seq) % B == 1` 时该位置正好是新逻辑块的第一个槽位，`block_table` 需要先扩一块，否则 `prepare_decode` 的 `slot_mapping` 会落到旧块之外。

- 手算题 1、2 与代码运行结果完全一致。
- 能解释清楚 `num_cached_tokens` 在"前缀复用 + chunked prefill + 抢占"三种情况下的变化轨迹。
- 能说明前缀缓存对显存和算力的双重收益，以及它什么时候失效（token 不同、块未满、被回收）。

---

[下一章 → 输入组织与上下文](../01-Project/05-ModelRunner.md)

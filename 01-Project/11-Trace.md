[路线图](../ROADMAP.md)　/　[进度](../05-Review/Progress.md)　/　[错题](../05-Review/Mistakes.md)

# 11　闭卷串联

先填三行，再展开路径。假定无前缀命中，提示长 5，单轮预算 3，输出上限 2 且忽略 EOS。

| 轮次 | 输入位置 | 输出数增量 | 写回后有效缓存 |
|---|---|---|---|
| 1 | | | |
| 2 | | | |
| 3 | | | |

<details>
<summary>展开核对</summary>

第一轮位置 0–2，未追加，缓存 3。第二轮位置 3–4，追加 1，缓存 5。第三轮位置 5，追加 1，释放前缓存 6，释放后归零。末枚生成 token 未送入下一轮。

请合上代码，画一张图/写一份 1 页流程，把下面所有要素串起来：

```
prompt(str)
 → tokenizer.encode
 → Sequence(WAITING, token_ids, block_table=[])
 → Scheduler.waiting
 → schedule(): prefill / chunked / 前缀复用 / 转 running
 → BlockManager: allocate / ref_count / hash chain
 → prepare_prefill(): input_ids, positions, cu_seqlens_q/k, slot_mapping, block_tables
 → Context(global)
 → Qwen3ForCausalLM.forward: Embedding → layers(RMSNorm+Attention+RoPE+MLP) → compute_logits / lm_head
     Attention: store_kvcache(Triton) + flash_attn_varlen_func
 → Sampler(rank0, Gumbel-max)
 → postprocess(): hash_blocks, num_cached_tokens+=, append_token, finished/deallocate
 → decode steps: schedule decode → prepare_decode → flash_attn_with_kvcache / CUDA graph replay
 → 收集 completion_token_ids → tokenizer.decode
```

**自检点**：图中每个箭头都能说出"传了什么数据、关键调用位置、数据形状是什么"。

</details>

再把第一轮替换成前缀命中，指出哪些位置不再计算。最后画 TP=2 时控制消息与张量通信的两条路径。

[选择毕业设计](../05-Review/Final-Project.md)

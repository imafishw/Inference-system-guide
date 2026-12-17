[路线图](../ROADMAP.md)　/　[进度](../05-Review/Progress.md)　/　[错题](../05-Review/Mistakes.md)

# 毕业设计 ｜ 一项能被复验的改造

1. **连续批处理升级**：让 scheduler 支持 prefill 与 decode 混合批次（需改 `Context`、`prepare_*` 与 attention 路径，工作量较大，建议先做"decode-only/prefill-only 交替 + 共享 max_num_batched_tokens 配额"的简化版）。
2. **采样参数扩展**：实现 top-k / top-p / repetition penalty / greedy，完整打通 `SamplingParams → Sequence → prepare_sample → Sampler → postprocess`（`postprocess` 需按 `SamplingParams` 传更多字段）。
3. **KV cache 观测工具**：实现 `BlockManager.stats()` + `Scheduler` 日志 + 一个脚本，输出任意请求集合的每步 block 使用率、前缀命中率、抢占次数。
4. **支持另一个模型**（如 Llama 或 Qwen2.5）：实现对应 `models/xxx.py` 并在 Engine 中按 `hf_config.model_type` 选择模型类，复用 layers；验证与 HF 输出 logits 对齐（先比采样前误差，再比较独立 argmax，固定种子不能保证一致）。
5. **流式输出**：把 `generate` 改成生成器/回调，支持每个 decode step 返回增量 token（理解这与 Engine 同步循环的耦合点）。

**验收要求**：提交改动 + 说明文档（问题定义、设计、改动文件与原因、正确性验证方法、性能/行为对比、限制与未做项）。改动不破坏原有 `example.py` 与 `bench.py`。

## 建议起点 · 观察块池

先写只读统计，记录每轮计划处理数、命中块、抢占、空闲与在用块。用 [E3](../04-Labs/KV-Cache.md) 验证冷、热、同批三组。将命中 token 总量除以可复用的提示长度，写清分母是否排除末块，分母为零时记 N/A。再测日志关闭、仅计数和逐轮输出三档开销。

## 答辩清单

- [ ] 复现命令、版本、设备、输入分布和原始数据齐全。
- [ ] 正常路径、边界和反例都有测试，能解释第一个偏离的状态。
- [ ] 至少比较两种方案，给出不选另一种的具体代价。
- [ ] 用 3 分钟讲因果，10 分钟讲证据和局限。

## 作品集



1. **nano-vllm 二次开发**（推理系统）：一个可量化改动（top-p/greedy、混合 batch 简化版、统计与压测工具、新模型支持任选）+ 正确性测试 + 双卡 TP=2 与单卡对比数据 + 技术报告。**这是主线作品。**
2. **算子作品集**（算子/CUDA）：Triton/CUDA kernel 优化集合（reduction/softmax/layernorm/tiled matmul/简化 FlashAttention/自定义 fused 算子接入 nano-vllm），每个有 naive vs 优化数据、Nsight 分析截图、正确性验证。**这是区分度最高的作品。**
3. **C++ 系统作品**：C++ 版 BlockManager/Scheduler 模拟器（带 gtest 单测、CMake）或线程安全队列/内存池。证明 C++ 工程能力，不是只会写算法题。

每个作品准备：**为什么做、怎么设计、数据怎么证明有效、至少 2 个踩坑细节**。踩坑素材可直接来自双卡实验（例如 TP=2 反而变慢的归因、P2P 不可用、CUDA Graph padding 的 `slot_mapping=-1`、前缀缓存未满块不能哈希）。

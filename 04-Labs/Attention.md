[路线图](../ROADMAP.md)　/　[进度](../05-Review/Progress.md)　/　[错题](../05-Review/Mistakes.md)

# 云端实验 ｜ Attention

[环境与基线](../04-Labs/Benchmark.md)　·　[实验记录表](../04-Labs/Index.md)

## E6　先测索引，再测真实内核

执行 [gpu_check.py](gpu_check.py)，核对跨页槽 31、8、9，检查其余行不变。该脚本还用 multinomial 提供采样频率参照。下一步在项目环境运行 [check_store.py](check_store.py)，它直接调用 Triton 写入函数。比较 K 和 V 全量缓存，覆盖 padding 与输入行间空隙。若参考版通过而实际内核失败，先查 dtype、stride 和槽地址。

## E7　分块矩阵乘

先做 512²、1024² 和非整齐边界 513×769×255。给出 M、N、K 的含义，固定输入精度和累加精度。依次测 naive、共享内存分块、torch.matmul。每轮先用 FP32 小样本比较最大绝对误差和相对误差，再用 CUDA Events 测稳定区间。GFLOP/s = 2MNK / 秒 / 10⁹。矩阵太小时记录启动代价；边缘块必须掩码。不要把理论最少读写当作实际带宽。

## E8　在线归一化

按 [在线公式](../02-Knowledge/CUDA-Programming.md) 实现两块后合并。先用 Q 长 2、K 长 6 的右对齐因果掩码比 FP32 参考，再试全长、单 query 和跨块。记录 NaN、最大误差和峰值临时显存。公开支持的 head_dim 与掩码约束。比较 FlashAttention 时避免把分配和首次编译只算进一组。

## 记录

| 组别 | 唯一变量 | 正确性证据 | 测量值与单位 | 解释或复测 |
|---|---|---|---|---|
| A | | | | |
| B | | | | |

## 回到项目

[输入组织与上下文](../01-Project/05-ModelRunner.md)　·　[注意力与缓存写入](../01-Project/06-Attention.md)　·　[Qwen3 与算子](../01-Project/07-Qwen3.md)

[路线图](../ROADMAP.md)　/　[进度](../05-Review/Progress.md)　/　[错题](../05-Review/Mistakes.md)

# 云端实验 ｜ Tensor-Parallel

[环境与基线](../04-Labs/Benchmark.md)　·　[实验记录表](../04-Labs/Index.md)

## E2　单卡和双卡

在同一台分配了两张可用卡的云端机器上，确认模型的 Q 头与 KV 头都能均分。先检查 nvidia-smi topo -m。顺序运行 probe.py 的默认模式和 --tp 2，固定模型和输入，总并发相等。先比较 rank0 采样前 logits 的最大误差、余弦相似度和 top-1 差距。脚本只检查输出长度，数值比对需要另在 run_model 返回后记录首轮 logits。逐层找第一处偏差。不要把相同种子当成跨卡数值一致的证明。

## E9　通信曲线

独立运行 [comm.py](comm.py)，不要同时启动引擎。按实际资源使用 torchrun --standalone --nproc-per-node=2 comm.py。每个进程绑定 LOCAL_RANK，先对小张量校验，再比较三个消息尺寸。记录两卡最慢的平均耗时。算法带宽为每卡消息字节/时间，环形总线带宽换算系数为 2(P−1)/P，P=2 时恰好为 1。小消息看延迟，大消息看平台期。出现异常先保存各 rank 日志和拓扑，检查集合顺序与设备可见性。

## 记录

| 组别 | 唯一变量 | 正确性证据 | 测量值与单位 | 解释或复测 |
|---|---|---|---|---|
| A | | | | |
| B | | | | |

## 回到项目

[张量并行和进程通信](../01-Project/09-TensorParallel.md)

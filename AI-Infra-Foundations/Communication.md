# 04　集合通信 ｜ 两个 rank 的数据如何变化

[学习表](Plan-30.md) · [双卡断言脚本](examples/collectives.py) · [torchrun](https://docs.pytorch.org/docs/stable/elastic/run.html)

进程组有两个参与者，world size 为 2。rank 是组内编号，LOCAL_RANK 决定本机用哪张可见卡。两台单卡时全局编号不同，本地编号都是 0。点对点 Send/Recv 只涉及指定双方，集合操作要求组内进程按匹配的顺序参与。

## 先手推

每行独立从 rank 0 的 [1,2] 和 rank 1 的 [3,4] 出发，归约取和，根为 0。

| 操作 | rank 0 | rank 1 | 适用情形 |
|---|---|---|---|
| Broadcast | [1,2] | [1,2] | 分发同一份参数 |
| Reduce | [4,6] | 结果未定义 | 只有根汇总指标 |
| AllReduce | [4,6] | [4,6] | 每卡都要完整的和 |
| AllGather 后拼接 | [1,2,3,4] | [1,2,3,4] | 还原按行切分的张量 |
| ReduceScatter | [4] | [6] | 每卡保留一段和 |
| AllToAll 等分 | [1,3] | [2,4] | 按目标交换分片 |

把 ReduceScatter 的输出按 rank 顺序 AllGather，就还原了 AllReduce 的结果。脚本验证这条等式和广播、收集。Reduce 与 AllToAll 留作手推。换成每卡四个元素时记得同步修改分片长度及期望值。

## 选择一种云端启动方式

同机两张可见卡时运行一次。

~~~bash
torchrun --standalone --nproc-per-node=2 examples/collectives.py
~~~

两台单卡时在两边进入相同代码目录。MASTER_ADDR 填第一台机器两边可达的内网地址，端口选集群允许的空闲端口。第一台设 NODE_RANK=0，第二台设 NODE_RANK=1，接着各运行一次。

~~~bash
torchrun --nnodes=2 --node-rank="${NODE_RANK:?}" --nproc-per-node=1 \
  --master-addr="${MASTER_ADDR:?}" --master-port=29500 examples/collectives.py
~~~

预期两边都打印 PASS，分片分别为 4、6。若启动前卡住，检查两个节点是否同时启动、会合地址与端口。初始化后卡住，开启 NCCL_DEBUG=INFO 和 TORCH_DISTRIBUTED_DEBUG=DETAIL，核对网卡可达性、设备绑定、操作顺序、元素数和 dtype。先找最早出错的 rank，再看其他进程超时。

## 从结果推到代价

理想 Ring AllReduce 把每卡 S 字节切成 P 片。先用 P−1 轮边传边加，再用 P−1 轮传回各片，每轮每卡发送 S/P 字节。因此单卡发送量是 2(P−1)S/P，接收量相同。两卡每卡输入 64 MiB 时，每卡发送 64 MiB。实际 NCCL 选择的算法要看日志。

**测量题**　在销毁进程组前分配 256、262144、16777216 个 FP32 零元素，分别代表 1 KiB、1 MiB、64 MiB。每档预热 10 次，barrier 后同步设备，用 time.perf_counter 包围 50 次 all_reduce 和末尾设备同步，除以 50。把两卡耗时用 MAX 汇总，汇总本身放在计时外。报告每档延迟及 S/秒。小消息看启动成本，大消息看吞吐，不能把业务带宽直接当作链路峰值。

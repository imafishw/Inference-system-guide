[路线图](../ROADMAP.md)　/　[进度](../05-Review/Progress.md)　/　[错题](../05-Review/Mistakes.md)

# 云端实验 ｜ Benchmark

[环境与基线](../04-Labs/Benchmark.md)　·　[实验记录表](../04-Labs/Index.md)

## E1　云端基线

在云端 checkout 中检查环境。按 [上游依赖清单](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/pyproject.toml) 确认环境，用 git rev-parse HEAD 与课程提交核对。保留云平台分配的可见卡设置。example.py 和 bench.py 默认读取 ~/huggingface/Qwen3-0.6B/，先核对本地权重路径。基准默认压力较高，先从 probe.py 的小批量开始。

~~~bash
git rev-parse HEAD
nvidia-smi
python -c "import torch, triton, flash_attn, nanovllm; print(torch.__version__, torch.version.cuda, torch.cuda.device_count(), nanovllm.__file__)"
python example.py
~~~

参考版固定进程组端口 2333，TP 使用共享内存名 nanovllm。在隔离环境一次运行一个实例。冲突时先确认进程归属。bench.py 统计所有请求输出总量除以整批墙钟，进度条展示的则是最近对应 step 的速率。

## E5　图重放

把 [probe.py](probe.py) 复制到仓库根目录后分进程运行。先记录冷启动，再对比脚本报告的预热后整批 P50、P95 和输出吞吐。它包含预填充与解码，单独归因需再记录每个 step 的时间与模式。

~~~bash
python probe.py ~/huggingface/Qwen3-0.6B --repeat 30
python probe.py ~/huggingface/Qwen3-0.6B --repeat 30 --graph
~~~

固定每条输出 16，改变批量 4、5、8、9、16、17，查看档位边界。若重放不快，检查运行分支、padding 开销与未捕获的采样或投影。性能测试关闭额外日志，另跑诊断轮。

## E10　毕业对照

选 [一项改造](../05-Review/Final-Project.md)，给出基线和改造版在同一工作负载上的正确性、吞吐、尾延迟与内存。保留不利结果，说明最差情形和回退方法。

## 记录

| 组别 | 唯一变量 | 正确性证据 | 测量值与单位 | 解释或复测 |
|---|---|---|---|---|
| A | | | | |
| B | | | | |

## 回到项目

[引擎与请求入口](../01-Project/01-Architecture.md)　·　[采样与概率](../01-Project/08-Sampler.md)　·　[CUDA Graph 与性能](../01-Project/10-CUDAGraph.md)

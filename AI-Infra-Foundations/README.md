# AI Infra 基础课 ｜ 云端 RTX 3090 × 2

[30 天学习表](Plan-30.md) · [双卡启动与排错](Communication.md) · [CUDA 结课题](GEMM.md)

五个模块分别验收。语言和框架练习都在云端完成，硬件实验先观察单卡再看互联，集合通信使用两张卡，GEMM 只用一张。所有命令从云端仓库的 AI-Infra-Foundations 目录执行。按 Linux、PyTorch 2.x CUDA 版、NCCL 和带 nvcc 的开发环境编写。

| 顺序 | 学完能独立回答什么 | 参考章节 |
|---|---|---|
| [编程语言基础](Language.md) | Python 调用 C++ 时谁拥有内存，错误发生在编译、链接还是加载？ | [第 1 章](https://caomaolufei.github.io/AIInfraGuide/prerequisites/%E6%A8%A1%E5%9D%97%E4%B8%80-%E5%89%8D%E7%BD%AE%E7%9F%A5%E8%AF%86/%E7%AC%AC1%E7%AB%A0-%E7%BC%96%E7%A8%8B%E8%AF%AD%E8%A8%80%E5%9F%BA%E7%A1%80/) |
| [PyTorch 框架](Framework.md) | 一次 forward 到参数更新，哪些数据共享存储，梯度从哪里来？ | [第 4 章](https://caomaolufei.github.io/AIInfraGuide/prerequisites/%E6%A8%A1%E5%9D%97%E4%B8%80-%E5%89%8D%E7%BD%AE%E7%9F%A5%E8%AF%86/%E7%AC%AC4%E7%AB%A0-pytorch%E6%A1%86%E6%9E%B6/) |
| [GPU 硬件](Hardware.md) | 线程在哪执行，字节从哪来，怎样验证瓶颈？ | [第 5 章](https://caomaolufei.github.io/AIInfraGuide/prerequisites/%E6%A8%A1%E5%9D%97%E4%B8%80-%E5%89%8D%E7%BD%AE%E7%9F%A5%E8%AF%86/%E7%AC%AC5%E7%AB%A0-gpu%E7%A1%AC%E4%BB%B6%E6%A6%82%E8%AE%BA/) |
| [集合通信](Communication.md) | 每个 rank 最终需要哪些数据，代价多少？ | [第 6 章](https://caomaolufei.github.io/AIInfraGuide/prerequisites/%E6%A8%A1%E5%9D%97%E4%B8%80-%E5%89%8D%E7%BD%AE%E7%9F%A5%E8%AF%86/%E7%AC%AC6%E7%AB%A0-%E9%9B%86%E5%90%88%E9%80%9A%E4%BF%A1%E5%9F%BA%E7%A1%80/) |
| [CUDA C++](GEMM.md) | 能否从空文件写出 FP32 矩阵乘法并测对？ | [CUDA 入门](https://caomaolufei.github.io/AIInfraGuide/cuda/%E6%A8%A1%E5%9D%97%E4%BA%8C-cuda%E7%BC%96%E7%A8%8B%E4%B8%8E%E7%AE%97%E5%AD%90%E4%BC%98%E5%8C%96/cuda%E7%BC%96%E7%A8%8B%E5%85%A5%E9%97%A8%E6%8C%87%E5%8D%97/) |

## 第一次登录云端

每台机器分别执行，记录主机名、可见设备、驱动、编译器与框架版本。两台机器时核对代码版本和软件环境。

~~~bash
hostname
nvidia-smi -L
nvidia-smi topo -m
nvcc --version
g++ --version
python - <<'PY'
import torch
print(torch.__version__, torch.version.cuda, torch.distributed.is_nccl_available())
for i in range(torch.cuda.device_count()):
    print(i, torch.cuda.get_device_properties(i))
PY
~~~

如果 PyTorch 可用但找不到 nvcc，先做框架练习，编译 GEMM 前切到有 CUDA Toolkit 的开发镜像。按调度器分配的可见卡编号运行。两台单卡主机各自只看到一张卡是正常情况。

[原四线日程](Archive-30.md)只作资料索引。训练大模型、线程池、其他 CUDA 算子与项目均不计入结课要求。

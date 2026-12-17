[路线图](../ROADMAP.md)　/　[进度](../05-Review/Progress.md)　/　[错题](../05-Review/Mistakes.md)

# PyTorch ｜ 从 stride 看懂写入内核

> 症状：形状正确的 K/V 张量写入后出现错行。形状只描述逻辑范围，步长才描述每个维度前进一步跨过多少元素。
## 一次可运行的反例

~~~python
import torch
x = torch.arange(24).reshape(2, 3, 4)
y = x.transpose(0, 1)
assert y.stride() == (4, 12, 1)
assert y[2, 1, 3].item() == 23
z = y.reshape(6, 4)
assert torch.equal(z, y.contiguous().view(6, 4))
print(y.is_contiguous(), z.data_ptr() == y.data_ptr())
~~~

偏移 = storage_offset + Σ(index × stride)，单位是元素。上例 2×4+1×12+3=23。view 要求可合并维满足步长关系，reshape 必要时复制。对切片比较底层存储时要区分 storage_offset 与首元素地址。

## 与项目连接

QKV 切分后同一 token 内多个头可能连续，相邻 token 间却跨过完整投影宽度。store 内核接收行 stride，但头内仍按连续读取。若 D=512、行跨度 2048，第二行从 2048 开始，按 512 读取就会串到别的投影。先打印 shape、stride、dtype、device，再决定是否复制。

inference_mode 控制自动求导相关开销，eval 控制模块训练行为，两者不互相替代。异步传输要核对 pinned 源和流依赖，复制尚未完成时不能改写源缓冲。

## PyTorch 熟练度路线（精简但硬性验收）

1. **张量语义**：解释 `shape/stride/storage_offset/contiguous`；判断 `view/reshape/transpose/slice/expand` 是否拷贝；手算广播与内存布局。
2. **自动求导**：手写两层 MLP/attention forward 并用 autograd 校验梯度；`detach/no_grad/retain_graph`。
3. **训练工程（够用即可）**：完整训练循环、DataLoader、optimizer/scheduler、梯度裁剪、保存加载 `state_dict`、`autocast + GradScaler`、梯度累积。
4. **推理工程**：`inference_mode`、pinned memory + non_blocking、CUDA stream/event、`torch.profiler`、`torch.compile`、`torch.cuda.memory_stats`。
5. **分布式基础**：`torch.distributed` 初始化（gloo/nccl）、rank/world_size、`all_reduce/all_gather/broadcast/scatter/reduce_scatter` 小实验。
6. **扩展接入**：用 `torch.utils.cpp_extension` 写一个 CUDA 扩展（如 vector add / add bias）并在 Python 中调用；了解 pybind11。
7. **源码对照**：读 nano-vllm `qwen3.py/linear.py` 对照 HF `transformers`，说清融合 QKV、TP 切分、RoPE half-split、RMSNorm 融合 residual 的差异。

## PyTorch（目标 L2）

- [ ] 张量视图/拷贝、stride/contiguous、广播、dtype/device、pinned memory。
- [ ] 手写 transformer 前向与训练循环，独立 debug 维度错误。
- [ ] 会 `autocast/GradScaler`、DataLoader、checkpoint、`torch.profiler`。
- [ ] 会写一个 CUDA/Triton 扩展并在模型或 nano-vllm 中调用。
- [ ] 能用 `torch.distributed` 跑通 all-reduce 与单机双进程实验。
- [ ] 产出：小 LM 训练脚本（可含混合精度）+ 双卡分布式小实验。

## 回到源码

[输入组织与上下文](../01-Project/05-ModelRunner.md)　·　[Qwen3 与算子](../01-Project/07-Qwen3.md)　·　[采样与概率](../01-Project/08-Sampler.md)

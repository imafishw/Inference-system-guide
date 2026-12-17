# 02　PyTorch 框架

[学习表](Plan-30.md) · [张量补课](PyTorch/01-Vectors.md) · [求导补课](PyTorch/02-Training.md) · [单卡实验](examples/framework.py)

## 从地址推导张量行为

连续的 3×4 张量每行跨 4 个元素。取 x[1:, ::2] 后，形状为 (2,2)，stride 为 (4,2)，起点为 4。v[1,1] 对应原存储第 4+4+2=10 号元素。换成 FP32，距存储起点 40 字节。转置通常只交换维度与步长。view 要求步长兼容，reshape 必要时复制，contiguous 在布局已满足时可返回原张量。

detach 断开求导关系，仍可能共享数据。保存独立快照用 detach().clone()。在云端运行 python examples/framework.py，先预测修改 v 后 x 和 snapshot 各自的值。再把切片改为转置，重算偏移再改断言。

## 一次参数更新

DataLoader 把样本组成批次。用 TensorDataset 放 5 条二维样本，batch_size=2，保留尾批，预期批量依次 2、2、1。将每批输入和标签移到同一 GPU。标签保留 [B,1]，因为 [B] 与 [B,1] 相减会广播成 [B,B]。

调用 model(x) 经过 Module 调用逻辑进入 forward。线性层计算 Y=XWᵀ，底层张量操作根据设备和类型分派到相应实现。Parameter 会进入 named_parameters，注册的持久 buffer 会随 state_dict 保存，普通张量属性不会自动注册。

无偏置单输出层的平均平方损失为 sum((Y−T)²)/B。先求 dY=2(Y−T)/B，再得 dW=dYᵀX。backward 沿图累加梯度，step 根据梯度修改参数。实验逐步对照公式。删掉第二轮清梯度的操作，预测哪条断言失败，再恢复。

## 推理与诊断

eval 切换 Dropout 等模块的行为，inference_mode 关闭求导记录。分别测试两个开关，用 requires_grad 和重复输出验证差别。恢复训练时同时保存优化器状态和步数。实验只验证权重重载后的前向一致性。

用 torch.profiler.profile 同时记录 CPU 和 CUDA 活动，包住预热后的十轮，按 self_cuda_time_total 排序。将每轮 loss.item() 移到循环外，对比主机等待。对照 memory_allocated 与 memory_reserved，前者统计活跃张量占用，后者包含缓存分配器保留的空间。记录一次输入形状、峰值和最耗时操作，避免拿这个微型例子推断大模型性能。

# 从预测一个数到训练一个模型

[首页](../README.md) · [向量练习](01-Vectors.md) · [拟合一条直线](../examples/line.py)

## 08　数据为什么要有两层括号

4 个样本，每个样本有 1 个特征，输入形状为 (4,1)。模型每行输出一个数。标签也应是 (4,1)。若写成 (4,)，相减会广播成 (4,4)，把每个人的预测都和每个人的标签比较。程序仍能运行，但目标已经错了。先在脚本里打印 pred.shape 和 y.flatten().shape，再打印两者相减的形状。

## 09　先手算一次更新

输入 x=3，目标 1，模型只有一个参数 w=2，预测 wx=6。平方误差为 25，导数 2(wx−1)x=30。学习率 0.01 时，w 更新为 1.7，新误差 16.81。梯度表示局部变化率，优化器决定如何利用它。

~~~python
import torch
w = torch.tensor(2., requires_grad=True)
loss = (3*w - 1)**2
loss.backward()
print(w.grad)
with torch.no_grad():
    w -= 0.01*w.grad
print(w)
~~~

再建立一次新的 loss 并反传。若不清梯度，会得到 30+24.6。用 w.grad=None 后再算一次，比较两次输出。不要直接对已经释放中间结果的同一张计算图重复反传。

## 10　跑通训练循环

运行 python examples/line.py。把每一步指给自己看。清空旧梯度 → 前向预测 → 计算平均平方误差 → backward 填充梯度 → step 修改参数。先检查梯度，再检查权重，最后检查没见过的 x=4。把数据改成 y=−3x+2，同时把测试期望改成 −10。若只改输入，断言应失败。

## 11　分类与批次

每行三个类别的原始分数叫 logits。标签是正确类别的整数下标。交叉熵内部处理归一化，训练时不先取 argmax。

~~~python
import torch
scores = torch.tensor([[2.,0.,1.],[0.,1.,4.]], requires_grad=True)
labels = torch.tensor([0,2], dtype=torch.long)
loss = torch.nn.functional.cross_entropy(scores, labels)
loss.backward()
print(scores.argmax(1), loss.item(), scores.grad)
~~~

把第二个标签改成 0，预测类别不会变，损失会增加。用 TensorDataset 包装四个样本，DataLoader 设 batch_size=3，打印最后一批的形状。理解为什么不该写死批大小。

## 12　独立小测

给四个二维点 (0,0)、(0,1)、(1,0)、(1,1)，标签分别为 0、1、1、1。用 Linear(2,2) 和交叉熵训练，验收四个预测全对。解释为何模型输出 (4,2)，标签为 (4,)。若输入与权重分处 CPU 和 GPU，先打印各自的 device 并统一迁移。

## 后续选做

[小语言模型](../examples/torch_basics.py) 用可重复的符号序列演示 Embedding、Attention、状态保存和生成。逐段看数据、模型、损失、推理。eval 切换 Dropout 等层的行为，inference_mode 关闭反向记录等开销。测试中改变最后一个词，前面输出应不变。这个玩具数据只验证流程，不衡量模型泛化。

参考 [PyTorch 基础教程](https://docs.pytorch.org/tutorials/beginner/basics/intro.html) 与 [自动求导](https://docs.pytorch.org/docs/stable/notes/autograd.html)。

# 从一排数字开始学 PyTorch

[学习首页](../README.md) · [练习程序](../examples/vectors.py) · [下一阶段](02-Training.md)

每次只做一节。先打开 Python 输入 import torch，再复制本节起始代码。每题先写预期形状和数值，再自己敲表达式。不会时只展开这一题。程序可逐题揭晓答案，不会自动给你的写法打分。

## 1　向量是什么

把向量想成一排有编号的格子。一个数 2 是标量，形状 ()。一排 [2] 只有一个数，形状仍是 (1,)。[2,4,6,8] 有一个轴、四个元素。shape 描述各轴长度，ndim 数轴，numel 数格子。

~~~python
import torch
x = torch.tensor([2, 4, 6, 8])
~~~

**1. 向量的形状**

<details>
<summary>核对写法</summary>

~~~python
print(x.shape)
~~~

</details>

**2. 有几个轴**

<details>
<summary>核对写法</summary>

~~~python
print(x.ndim)
~~~

</details>

**3. 共有几个数**

<details>
<summary>核对写法</summary>

~~~python
print(x.numel())
~~~

</details>

**4. 元素是什么类型**

<details>
<summary>核对写法</summary>

~~~python
print(x.dtype)
~~~

</details>

**5. 把整数向量转为浮点向量**

<details>
<summary>核对写法</summary>

~~~python
print(x.float())
~~~

</details>

---

## 2　取出想要的数

下标从 0 开始，负数从末尾数。区间左闭右开，1:3 只取下标 1 和 2。x > 4 得到四个布尔值，拿它们去筛选原向量。用单个整数索引会移除一个维度。

~~~python
import torch
x = torch.tensor([2, 4, 6, 8])
~~~

**1. 取第一个数**

<details>
<summary>核对写法</summary>

~~~python
print(x[0])
~~~

</details>

**2. 取最后一个数**

<details>
<summary>核对写法</summary>

~~~python
print(x[-1])
~~~

</details>

**3. 取中间两个数**

<details>
<summary>核对写法</summary>

~~~python
print(x[1:3])
~~~

</details>

**4. 从第一个数开始隔一个取一个**

<details>
<summary>核对写法</summary>

~~~python
print(x[::2])
~~~

</details>

**5. 仅保留大于 4 的元素**

<details>
<summary>核对写法</summary>

~~~python
print(x[x > 4])
~~~

</details>

---

## 3　向量运算

先在纸上算。[1,2,3] 和 [4,5,6] 对位相乘得到 [4,10,18]，再相加得到点积 32。前者仍有三个数，后者只剩一个数。长度取平方和再开根号。

~~~python
import torch
x = torch.tensor([1., 2., 3.])
y = torch.tensor([4., 5., 6.])
~~~

**1. 每个数加 2**

<details>
<summary>核对写法</summary>

~~~python
print(x + 2)
~~~

</details>

**2. 对应位置相乘**

<details>
<summary>核对写法</summary>

~~~python
print(x * y)
~~~

</details>

**3. 求点积**

<details>
<summary>核对写法</summary>

~~~python
print(x @ y)
~~~

</details>

**4. 求和**

<details>
<summary>核对写法</summary>

~~~python
print(x.sum())
~~~

</details>

**5. 求平均数**

<details>
<summary>核对写法</summary>

~~~python
print(x.mean())
~~~

</details>

**6. 求欧氏长度**

<details>
<summary>核对写法</summary>

~~~python
print(torch.linalg.vector_norm(x))
~~~

</details>

---

## 4　从向量变成矩阵

把 1 到 6 写成两行。dim 指被合并的轴，压掉第 0 轴就只剩列。dim=0 得 [5,7,9]，dim=1 得 [6,15]。检查 a[:,1] 与 a[:,1:2] 形状为何不同。

~~~python
import torch
a = torch.arange(1, 7).reshape(2, 3)
~~~

**1. 取第二行第三列**

<details>
<summary>核对写法</summary>

~~~python
print(a[1, 2])
~~~

</details>

**2. 第二列，一维**

<details>
<summary>核对写法</summary>

~~~python
print(a[:, 1])
~~~

</details>

**3. 第二列，保留二维**

<details>
<summary>核对写法</summary>

~~~python
print(a[:, 1:2])
~~~

</details>

**4. 把两行相加**

<details>
<summary>核对写法</summary>

~~~python
print(a.sum(dim=0))
~~~

</details>

**5. 每一行单独求和**

<details>
<summary>核对写法</summary>

~~~python
print(a.sum(dim=1))
~~~

</details>

**6. 交换行列**

<details>
<summary>核对写法</summary>

~~~python
print(a.T)
~~~

</details>

---

## 5　调整形状

unsqueeze 在指定位置插入长度为 1 的轴，元素顺序不变。stack 新建轴，cat 沿现有轴拼接。不要无条件 squeeze，批大小为 1 时容易把样本轴一起去掉。

~~~python
import torch
x = torch.tensor([3., 4., 5.])
~~~

**1. 构造一行三列**

<details>
<summary>核对写法</summary>

~~~python
print(x.unsqueeze(0))
~~~

</details>

**2. 构造三行一列**

<details>
<summary>核对写法</summary>

~~~python
print(x.unsqueeze(1))
~~~

</details>

**3. 只去掉刚加的第 0 维**

<details>
<summary>核对写法</summary>

~~~python
print(x.unsqueeze(0).squeeze(0))
~~~

</details>

**4. 沿新轴堆成两行**

<details>
<summary>核对写法</summary>

~~~python
print(torch.stack([x,x]))
~~~

</details>

**5. 沿原轴接成六个数**

<details>
<summary>核对写法</summary>

~~~python
print(torch.cat([x,x]))
~~~

</details>

---

## 6　广播和矩阵乘法

广播从最右轴对齐，两个长度相同或其中一个是 1 才能扩展。矩阵乘法则要求内维匹配。(2,3) @ (3,1) 得 (2,1)，向量 (3,) 参与右乘时结果是 (2,)。

~~~python
import torch
a = torch.arange(1.,7.).reshape(2,3)
x = torch.tensor([1.,2.,3.])
~~~

**1. 每一行加同一个向量**

<details>
<summary>核对写法</summary>

~~~python
print(a + x)
~~~

</details>

**2. 各列分别乘 1、2、3**

<details>
<summary>核对写法</summary>

~~~python
print(a * x)
~~~

</details>

**3. 每行和 x 做点积**

<details>
<summary>核对写法</summary>

~~~python
print(a @ x)
~~~

</details>

**4. 同上但结果保留列维度**

<details>
<summary>核对写法</summary>

~~~python
print(a @ x[:,None])
~~~

</details>

**5. 每行减本行均值**

<details>
<summary>核对写法</summary>

~~~python
print(a - a.mean(1,keepdim=True))
~~~

</details>

**6. 两行之间两两做点积**

<details>
<summary>核对写法</summary>

~~~python
print(a @ a.T)
~~~

</details>

---

## 7　第一次小作品

每行一个人，每列一科。权重与科目对齐。先手算第一人 70×0.2+80×0.3+90×0.5=83。再把行数改成 4，检查自己的写法是否仍然有效。

~~~python
import torch
scores = torch.tensor([[70.,80.,90.],[50.,60.,70.],[90.,90.,90.]])
weights = torch.tensor([0.2,0.3,0.5])
~~~

**1. 三科各自平均分**

<details>
<summary>核对写法</summary>

~~~python
print(scores.mean(0))
~~~

</details>

**2. 每人平均分**

<details>
<summary>核对写法</summary>

~~~python
print(scores.mean(1))
~~~

</details>

**3. 三人加权总分**

<details>
<summary>核对写法</summary>

~~~python
print(scores @ weights)
~~~

</details>

**4. 最高分所在行的下标**

<details>
<summary>核对写法</summary>

~~~python
print((scores @ weights).argmax())
~~~

</details>

**5. 取出加权分至少 80 的人的完整成绩**

<details>
<summary>核对写法</summary>

~~~python
print(scores[(scores @ weights)>=80])
~~~

</details>

## 过关

不查答案，给 4 人 3 科的成绩写出每科平均分、每人总分和所有低于 60 的位置。能说明输出形状，且增加第 5 人时不用改公式，再进入训练。

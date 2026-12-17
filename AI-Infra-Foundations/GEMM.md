# 05　CUDA C++ 结课题 ｜ 从空文件写一个 GEMM

[学习表](Plan-30.md) · [硬件推导](Hardware.md) · [测试程序](examples/gemm.cu)

**唯一必修实现**　连续行主序 FP32，A[M,K] 乘 B[K,N] 得 C[M,N]，正整数维度，无转置，α=1、β=0。每个线程独立算一个输出。无需实现其他算子或达到特定加速比。

## 先在纸上写出地址

A 的两行是 [1,2,3]、[4,5,6]，B 的三行是 [1,0]、[0,1]、[1,1]。C 应为 [[4,5],[10,11]]。算 C[1,0] 时，A 读 3、4、5 号位置，B 读 0、2、4 号位置。解释为什么 A 的行跨度是 K，B 和 C 的行跨度是 N。

## 在云端完成

在 examples 目录新建 student.cuh，写下方函数的定义。测试程序已处理主机参考计算、显存、拷贝、启动和错误检查。先读调用处，手写函数体。

~~~cpp
__global__ void gemm(const float* A, const float* B, float* C,
                     int M, int N, int K);
~~~

1. 用 x 轴决定列、y 轴决定行。块为 16×16，网格在两个方向分别向上取整。
2. 对超出 M 或 N 的线程提前返回。用局部浮点变量累加 K 次乘加，循环后只写一次 C。
3. 从基础课目录执行下列命令。成功后换一组 M、N、K 互不相同的输入重测。

~~~bash
nvcc -std=c++17 -O2 -lineinfo -Xptxas=-v examples/gemm.cu -o gemm
./gemm
compute-sanitizer --tool memcheck ./gemm
~~~

<details><summary>卡住时展开核对索引</summary>

~~~cpp
int r = blockIdx.y * blockDim.y + threadIdx.y;
int c = blockIdx.x * blockDim.x + threadIdx.x;
if (r >= M || c >= N) return;
float s = 0;
for (int k = 0; k < K; ++k) s += A[r*K+k] * B[k*N+c];
C[r*N+c] = s;
~~~

</details>

## 怎样判定通过

每组都和云端主机的双精度累加结果逐项比较，不能有非有限值。方阵通过、非方阵失败先查行跨度，整块通过、尾块失败先查网格和边界。能解释 K 是点积长度、每个输出只有一个写者，并在新形状通过检查即可结课。

**选做**　用 CUDA Event 包围预热后的重复启动，等待结束事件，计算每次毫秒数与 2MNK/(毫秒数×10⁶) GFLOP/s。只计 kernel。想验证复用时再加共享内存分块，越界加载补零，所有线程参与加载后和覆盖前的两次块同步，不能沿用提前返回。

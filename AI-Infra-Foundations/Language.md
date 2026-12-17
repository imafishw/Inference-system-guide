# 01　编程语言基础

[学习表](Plan-30.md) · [内存详解](CPP/Memory.md) · [并发详解](CPP/Threads.md)

## Python 的名字与对象

先预测再运行。赋值改变名字的绑定，修改列表影响所有指向这个列表的引用。切片复制外层列表，内部元素仍然共享。

~~~python
a = [[1], [2]]
b, c = a, a[:]
b[0].append(3)
c[1] = [4]
print(a, b is a, c[0] is a[0])
~~~

答案是 [[1,3],[2]]、True、True。再写一个默认参数为列表的函数，连续调用两次，改用 None 在函数内建列表。用生成器逐批 yield 数据，解释为何第二次遍历同一个已耗尽的生成器没有输出。

## 从 C++ 到 Python

指针只提供地址。长度、元素类型、有效期都要靠接口约定。下面的调用方持有数组，C++ 在返回前读完数据，不保存指针。用 extern "C" 导出稳定的函数名，模板留在 C++ 内部。

~~~bash
cat > sum_demo.cpp <<'CPP'
#include <cstddef>
template<class T> T sum(const T* p, std::size_t n) {
    T s{};
    for (std::size_t i=0; i<n; ++i) s+=p[i];
    return s;
}
extern "C" float sum32(const float* p, std::size_t n) { return sum(p,n); }
CPP
g++ -std=c++17 -Wall -fPIC -c sum_demo.cpp -o sum_demo.o
g++ -shared sum_demo.o -o libsum_demo.so
nm -D libsum_demo.so | grep sum32
python - <<'PY'
import ctypes as c
lib = c.CDLL("./libsum_demo.so")
f = lib.sum32
f.argtypes = [c.POINTER(c.c_float), c.c_size_t]
f.restype = c.c_float
a = (c.c_float*3)(1, 2, 3)
assert f(a, len(a)) == 6 and f(a, 0) == 0
PY
~~~

把 Python 里的符号改成 sum64，观察加载库成功后查找符号失败。对比缺头文件、链接时缺目标文件、运行时找不到动态库，分别查编译命令、链接命令、ldd 和路径。不要用超长 n 试错，裸指针没有边界保护。

## 所有权与并发

在云端执行下列命令。给 vector 扩容前后打印 data()，重新取地址后才能继续访问。比较 unique_ptr 移交所有权、shared_ptr 延长寿命和普通引用借用三种情形。

~~~bash
g++ -std=c++17 examples/memory.cpp -o memory && ./memory
g++ -std=c++17 -pthread examples/queue.cpp -o queue && ./queue
~~~

线程共享进程地址空间，互斥锁保护队列状态，条件变量负责等待。画出消费者先到、生产者后到、空队列关闭三条路径。对照 Python 多进程，进程间传普通对象常涉及序列化，先用 cProfile 区分计算和等待，再决定是否并行。记录 python 可执行路径、git diff 与最小失败输入，让另一台云主机能复现。

**闭卷题**　为什么把局部 vector 的 data() 返回给 Python 会出错？函数退出时局部对象析构，拥有的存储已释放。改由调用方分配输出，或返回带明确释放接口的对象。

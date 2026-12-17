[路线图](../ROADMAP.md)　/　[进度](../05-Review/Progress.md)　/　[错题](../05-Review/Mistakes.md)

# 现代 C++ ｜ 谁负责归还缓存页

> 症状：请求被抢占与正常结束都调用释放，某页被插入空闲队列两次。先把“页的存储归谁”和“谁正在借用”分开。
## 所有权与生存期

让 Pool 独占固定容量的页数组。请求只持有页号及一次借用凭证。析构时由凭证归还一次引用，显式 release 后清空凭证。复制会凭空多出一个归还者，可禁用复制或明确定义复制增引用。移动要将源置空，默认移动整数页号不会自动做到。

~~~cpp
struct Lease {
    Pool* pool;
    int id;
    Lease(Pool& p, int i) : pool(&p), id(i) { p.retain(i); }
    Lease(const Lease&) = delete;
    Lease& operator=(const Lease&) = delete;
    Lease(Lease&& x) noexcept
        : pool(std::exchange(x.pool, nullptr)), id(x.id) {}
    ~Lease() { if (pool) pool->release(id); }
};
~~~

片段假定已包含 utility、Pool 已定义且活得更久，release 不抛异常。这里没有实现移动赋值。先写用例：同一页两个凭证，移动一个后引用数仍为 2，内层析构降为 1，外层结束才归零。

## 并发边界

原子减一只能保证计数变化。最后一次归还还涉及哈希映射、空闲表与代际号。若旧的异步回调晚到，页号可能已被重用。把 (id, generation) 一起校验，并在锁内完成检查和迁移。多线程等待条件变量时用谓词检查“已关闭或队列非空”，避免虚假唤醒。不要持锁等待 GPU 完成。

## 现代 C++（目标 L2）

- [ ] 栈/堆、对象生命周期、拷贝/移动语义、RAII、Rule of Five/Zero。
- [ ] `unique_ptr/shared_ptr`、常用容器/算法、lambda、`optional/variant`、`string_view`。
- [ ] 模板类/函数与编译错误阅读；了解 CRTP 等。
- [ ] `std::thread/mutex/condition_variable/atomic` 基本正确使用；理解数据竞争。
- [ ] CMake 多文件工程；gdb/ASan/TSan 会用来排查。
- [ ] 产出：C++ 版 BlockManager 模拟器 + 线程池 + LRU cache，带单测。

## 回到源码

[请求生命周期](../01-Project/02-Sequence.md)　·　[张量并行和进程通信](../01-Project/09-TensorParallel.md)

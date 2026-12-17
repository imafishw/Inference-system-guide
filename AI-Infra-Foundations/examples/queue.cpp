#include <cassert>
#include <condition_variable>
#include <iostream>
#include <memory>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>

// A null result means closed and drained. All enqueued jobs are non-null.
class Jobs {
    std::mutex mu;
    std::condition_variable changed;
    std::queue<std::unique_ptr<int>> q;
    bool closed = false;
public:
    bool submit(int id) {
        auto item = std::make_unique<int>(id);
        {
            std::lock_guard<std::mutex> lock(mu);
            if (closed) return false;
            q.push(std::move(item));
        }
        changed.notify_one();
        return true;
    }
    std::unique_ptr<int> take() {
        std::unique_lock<std::mutex> lock(mu);
        changed.wait(lock, [&]{ return closed || !q.empty(); });
        if (q.empty()) return {};
        auto result = std::move(q.front());
        q.pop();
        return result;
    }
    void close() {
        { std::lock_guard<std::mutex> lock(mu); closed = true; }
        changed.notify_all();
    }
};

int main() {
    for (int n : {0, 1, 10000}) {
        Jobs jobs;
        std::vector<int> seen(n);
        std::mutex results;
        auto consume = [&] {
            while (auto task = jobs.take()) {
                std::lock_guard<std::mutex> lock(results);
                ++seen.at(*task);
            }
        };
        std::thread a(consume), b(consume);
        auto produce = [&](int start) {
            for (int i=start; i<n; i+=2) {
                bool ok = jobs.submit(i);
                assert(ok);
            }
        };
        std::thread p(produce,0), q(produce,1);
        p.join(); q.join();
        jobs.close(); jobs.close();
        a.join(); b.join();
        bool late = jobs.submit(n);
        assert(!late);
        for (int count : seen) assert(count == 1);
        std::cout << "PASS jobs=" << n << std::endl;
    }
}

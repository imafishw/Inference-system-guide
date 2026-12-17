#include <cassert>
#include <cstddef>
#include <iostream>
#include <memory>
#include <memory_resource>
#include <vector>

struct Page {
    static inline int live = 0;
    Page() { ++live; }
    ~Page() { --live; }
    Page(const Page&) = delete;
    Page& operator=(const Page&) = delete;
};

int main() {
    auto only = std::make_unique<Page>();
    auto moved = std::move(only);
    assert(!only && moved && Page::live == 1);
    std::shared_ptr<Page> a(std::move(moved));
    std::weak_ptr<Page> observer = a;
    auto b = a;
    a.reset();
    assert(!observer.expired() && Page::live == 1);
    b.reset();
    assert(observer.expired() && Page::live == 0);

    alignas(std::max_align_t) std::byte bytes[4096];
    for (int batch=0; batch<10; ++batch) {
        std::pmr::monotonic_buffer_resource arena(bytes, sizeof bytes,
                                                   std::pmr::null_memory_resource());
        std::pmr::vector<int> ids(&arena);
        ids.reserve(256);
        for (int i=0;i<256;++i) ids.push_back(i);
        assert(ids.back()==255);
    }
    std::pmr::monotonic_buffer_resource arena(bytes, sizeof bytes,
                                               std::pmr::null_memory_resource());
    bool failed=false;
    try { (void)arena.allocate(8192); }
    catch (const std::bad_alloc&) { failed=true; }
    assert(failed);
    std::cout << "PASS ownership, batches and arena limit" << std::endl;
}

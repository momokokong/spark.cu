#include "../src/kv_budget.hpp"

#include <cstdio>
#include <string>

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond); \
            return 1;                                                              \
        }                                                                          \
    } while (0)

int main() {
    using chonk::check_kv_headroom;

    // Exact `max_batch * max_seq` (issue #3 default): no room for decode growth or snapshots.
    {
        const auto r = check_kv_headroom(1048576, 4, 262144);
        CHECK(r.warn);
        CHECK(r.message.find("no headroom") != std::string::npos);
    }

    // 2x the worst case: no warning.
    CHECK(!check_kv_headroom(2097152, 4, 262144).warn);

    // Under 5% headroom: warning, but the "tight" wording.
    {
        const auto r = check_kv_headroom(1048576 + 40000, 4, 262144);
        CHECK(r.warn);
        CHECK(r.message.find("under 5%") != std::string::npos);
    }

    // A large max_batch with a 512K sequence length leaves only two full-length slots.
    {
        const auto r = check_kv_headroom(1048576, 32, 524288);
        CHECK(r.warn);
        CHECK(r.message.find("2.00 full-length") != std::string::npos);
    }

    // Nonsense/disabled inputs never warn.
    CHECK(!check_kv_headroom(0, 32, 524288).warn);
    CHECK(!check_kv_headroom(1048576, 0, 524288).warn);
    CHECK(!check_kv_headroom(1048576, 32, 0).warn);

    std::printf("[PASS] kv headroom\n");
    return 0;
}

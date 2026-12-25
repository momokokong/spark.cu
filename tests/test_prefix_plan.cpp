#include "prefix_plan.hpp"

#include <cstdio>
#include <cstdlib>

using namespace chonk;
#define CHECK(c) do { if (!(c)) { std::printf("[FAIL] %s:%d %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)

int main() {
    using V = std::vector<int>;
    CHECK(plan_snapshot_cuts(0, 100, 0, 4096).empty());
    CHECK(plan_snapshot_cuts(0, 1000, 0, 4096).empty());
    CHECK((plan_snapshot_cuts(0, 3000, 0, 4096) == V{2880}));
    // Warm turn: only the snapshot at the end of the prompt, no extra pause
    CHECK(plan_snapshot_cuts(7000, 8200, 7000, 4096).empty());
    // Fork at a shared system prompt, and a repeated identical prompt
    CHECK((plan_snapshot_cuts(0, 3000, 2010, 4096) == V{1984, 2880}));
    CHECK((plan_snapshot_cuts(1000, 3000, 3000, 4096) == V{2944}));
    CHECK(plan_snapshot_cuts(1984, 3000, 2010, 4096).empty());

    CHECK(plan_fork_cut(0, 200, 200) == 0);
    CHECK(plan_fork_cut(0, 3000, 255) == 0);
    CHECK(plan_fork_cut(0, 3000, 2010) == 1984);
    CHECK(plan_fork_cut(1800, 3000, 2010) == 0);
    CHECK(plan_fork_cut(0, 1984, 1984) == 1920); // always leaves at least one token to prefill

    for (int start : {0, 7001}) {
        for (int total = start + 1; total < 262144; total += 997) {
            for (int shared : {0, start, total / 2, total}) {
                const auto c = plan_snapshot_cuts(start, total, shared, 4096);
                CHECK(c.size() <= 5);
                for (size_t i = 0; i < c.size(); ++i) {
                    CHECK(c[i] > start && c[i] < total);
                    CHECK(i == 0 || c[i] > c[i - 1]);
                }
            }
        }
    }

    const auto a = digest_image("data-a"), b = digest_image("data-b");
    CHECK(image_key_token(a, 0) < 0 && image_key_token(b, 5) < 0);
    CHECK(image_key_token(a, 0) == image_key_token(digest_image("data-a"), 0));
    CHECK(image_key_token(a, 0) != image_key_token(b, 0));
    CHECK(image_key_token(a, 0) != image_key_token(a, 1));
    std::printf("[PASS] prefix plan\n");
    return 0;
}

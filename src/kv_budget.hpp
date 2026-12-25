// Startup sanity check for the paged KV pool.
//
// The pool must cover every token that can be resident at once: active sequences, their decode
// growth, and prefix-cache snapshots. `max_batch * max_seq` is the worst case with every slot at
// full length, and snapshots on top of that need extra room. Warn instead of letting the pool
// exhaust at runtime, where the failure is much harder to read.
#pragma once

#include <cstdint>
#include <cstdio>
#include <string>

namespace chonk {

struct KvHeadroomCheck {
    bool warn = false;
    std::string message;
};

inline KvHeadroomCheck check_kv_headroom(int64_t kv_tokens, int32_t max_batch, int32_t max_seq) {
    KvHeadroomCheck out;
    if (kv_tokens <= 0 || max_batch <= 0 || max_seq <= 0) return out;

    const int64_t need = static_cast<int64_t>(max_batch) * max_seq;
    const double full_slots = static_cast<double>(kv_tokens) / static_cast<double>(max_seq);

    auto describe = [&]() {
        char slots[32];
        std::snprintf(slots, sizeof(slots), "%.2f", full_slots);
        return std::string(slots);
    };

    if (kv_tokens <= need) {
        out.warn = true;
        out.message =
            "KV pool has no headroom over max_batch * max_seq (" + std::to_string(kv_tokens) +
            " vs " + std::to_string(max_batch) + " * " + std::to_string(max_seq) + " = " +
            std::to_string(need) + "): at most " + describe() +
            " full-length (" + std::to_string(max_seq) + "-token) sequences fit. A burst of long "
            "requests will evict prefix snapshots and can fail with 'Paged KV pool exhausted'. "
            "Size --kv-tokens for the number of full-length slots you actually need, or lower "
            "--max-batch/--max-seq.";
    } else if (kv_tokens < need + need / 20) {
        out.warn = true;
        out.message =
            "KV pool headroom is under 5% over max_batch * max_seq (" + std::to_string(kv_tokens) +
            " vs " + std::to_string(need) + "): " + describe() +
            " full-length sequences fit and snapshots/decodes have little room. Consider raising "
            "--kv-tokens or lowering --max-batch/--max-seq.";
    }
    return out;
}

} // namespace chonk

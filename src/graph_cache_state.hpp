#pragma once

#include <algorithm>

namespace chonk {

// Cascade shared-prefix batching quantizes P_common down to a power-of-two page
// bucket (0 or >=4). Pages beyond the bucket stay on the normal suffix path, so
// correctness is preserved while small shared-prefix changes reuse one graph.
constexpr int quantize_cascade_p_common_pages(int p_common) {
    if (p_common < 4) return 0;
    int q = 4;
    while ((q << 1) <= p_common) q <<= 1;
    return q;
}

constexpr int dflash_fused_graph_variant(bool allow_shortlist, bool use_shortlist_lm,
                                              bool fast_lm, bool lat_tier, bool b1_tier,
                                              bool need_sample, bool use_dosa_long) {
    return (allow_shortlist ? 1 : 0) | (use_shortlist_lm ? 2 : 0) |
           (fast_lm ? 4 : 0) | (lat_tier ? 8 : 0) | (b1_tier ? 16 : 0) |
           (need_sample ? 32 : 0) | (use_dosa_long ? 64 : 0);
}

constexpr int mtp3_graph_variant(bool allow_shortlist, bool fast_lm, int sync_stride,
                                 bool lat_tier = false, bool b1_tier = false) {
    return (allow_shortlist ? 1 : 0) | (fast_lm ? 2 : 0) | ((sync_stride & 7) << 2) |
           (lat_tier ? 32 : 0) | (b1_tier ? 64 : 0);
}

constexpr int trunk_verify_graph_variant(bool allow_shortlist, bool fast_lm, bool cap_taps) {
    return (allow_shortlist ? 1 : 0) | (fast_lm ? 2 : 0) | (cap_taps ? 4 : 0);
}

constexpr int dflash_v10_draft_blk_index(int M_blk) {
    return std::max(0, std::min(8, M_blk - 4)); // M_blk in 4..12
}

constexpr int dflash_tree_graph_variant(bool use_multistem, int eff_forks,
                                             bool use_dosa_long, bool allow_shortlist,
                                             bool use_shortlist_lm, bool fast_lm,
                                             bool lat_tier, bool b1_tier, bool need_sample) {
    int v = (use_multistem ? 1 : 0);
    v = v * 5 + std::min(4, eff_forks);
    v = v * 2 + (use_dosa_long ? 1 : 0);
    v = v * 2 + (allow_shortlist ? 1 : 0);
    v = v * 2 + (use_shortlist_lm ? 1 : 0);
    v = v * 2 + (fast_lm ? 1 : 0);
    v = v * 2 + (lat_tier ? 1 : 0);
    v = v * 2 + (b1_tier ? 1 : 0);
    v = v * 2 + (need_sample ? 1 : 0);
    return v;
}

} // namespace chonk

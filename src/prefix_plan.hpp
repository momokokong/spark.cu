// Host-only policy for the prefix cache: where to take snapshots, and how images enter the cache key.
//
// GDP layers are recurrent, so a prefix can only be resumed at a position where a snapshot was taken.
#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace chonk {

static constexpr int kSnapAlign = 64;          // KV page size: aligned snapshots never share a half-filled page
static constexpr int kSnapMinPrompt = 256;     // shorter prompts are cheaper to prefill than to track
static constexpr int kSnapMinGenerated = 64;   // shorter replies are cheaper to prefill than to track
static constexpr int kSnapMaxBoundary = 3;     // evenly spaced snapshots inside one long prefill

// Page-aligned position where this prompt diverges from a cached one (shared system prompt/tools, edited
// history), or 0 if a snapshot there would save too little over resuming at `start`.
inline int plan_fork_cut(int start, int total, int shared_prefix) {
    if (total < kSnapMinPrompt) return 0;
    const int fork = std::min(shared_prefix, total - 1) / kSnapAlign * kSnapAlign;
    return fork - start >= kSnapMinPrompt ? fork : 0;
}

// Positions strictly inside (start, total) where prefill must pause for a snapshot, ascending.
// The snapshot at `total` itself needs no pause and is not listed.
//   start:         tokens restored from the cache (0 = cold)
//   shared_prefix: longest prefix this prompt shares with any cached prompt, resumable or not
inline std::vector<int> plan_snapshot_cuts(int start, int total, int shared_prefix, int chunk) {
    std::vector<int> cuts;
    if (total < kSnapMinPrompt || chunk <= 0) return cuts;
    auto add = [&](int p) {
        if (p > start && p < total) cuts.push_back(p);
    };

    // Another prompt already diverged here (shared system prompt/tools, edited history): expect it again.
    if (const int fork = plan_fork_cut(start, total, shared_prefix)) add(fork);

    // Same long prompt with a different last line.
    if (start == 0 && total >= 1024) add((total - kSnapAlign) / kSnapAlign * kSnapAlign);

    // Long prefills: a few resume points on natural chunk boundaries, not one per chunk, which would
    // evict every other conversation from the cache.
    const int chunks = (total - start - 1) / chunk;
    if (chunks > 0) {
        const int stride = (chunks + kSnapMaxBoundary - 1) / kSnapMaxBoundary * chunk;
        for (int p = start + stride; p < total; p += stride) add(p);
    }

    std::sort(cuts.begin(), cuts.end());
    cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
    return cuts;
}

struct ImageDigest {
    uint64_t a = 0;
    uint64_t b = 0;
    bool operator<(const ImageDigest& o) const { return a != o.a ? a < o.a : b < o.b; }
};

inline ImageDigest digest_image(const std::string& encoded) {
    ImageDigest d{0xcbf29ce484222325ULL, 0x9e3779b97f4a7c15ULL ^ encoded.size()};
    for (unsigned char c : encoded) {
        d.a = (d.a ^ c) * 0x100000001b3ULL;
        d.b = (d.b + c) * 0xff51afd7ed558ccdULL;
        d.b ^= d.b >> 32;
    }
    return d;
}

// Every image expands to the same [IMG] token, so the cache key replaces each one with an id derived from
// the image content. The id is negative: it never equals a real token, and must never be fed to the model.
inline int32_t image_key_token(const ImageDigest& d, uint32_t index) {
    uint64_t x = d.a ^ (d.b + index * 0x9e3779b97f4a7c15ULL);
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return static_cast<int32_t>(static_cast<uint32_t>(x) | 0x80000000u);
}

} // namespace chonk

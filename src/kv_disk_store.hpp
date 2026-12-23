#pragma once

// =============================================================================
// spark.cu v8 — `.skv` Persistent Disk KV + GDP Prefix Store (`SKV8`)
// =============================================================================
// Pure C++17 / POSIX header-only persistent prefix store (ZERO CUDA headers):
//   - Fixed 128-byte binary header with magic `"SKV8"`, format version, 128-bit
//     FNV-1a content hash of `(model_id, token_ids)`, section byte sizes, IEEE
//     CRC32 over metadata and payload, and LRU timestamps + hit counts.
//   - Persists complete hybrid NemoChonk prefix state:
//       * `gdp_states`  (32-layer GDP recurrent S matrices)
//       * `conv_states` (32-layer conv_q / conv_k / conv_v buffers)
//       * `kv_pages`    (8-layer paged FP8 KV + Lightning Indexer pages)
//       * `last_hidden` (BF16 [3072])
//       * `last_taps`   (optional BF16 [3 * 3072] for EAGLE-3 3-tap MTP!)
//   - Atomic temp-file + `rename()` writes (sync or non-blocking async worker)
//     so crashes never corrupt the store.
//   - Strict LRU disk quota eviction enforcing `max_bytes` across restarts.
//   - In-memory header + token-prefix index rebuilt on `open()` for instant
//     O(entries) longest-prefix matching with zero disk reads on miss.
// =============================================================================

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

namespace chonk {

static constexpr char     kSkv8Magic[4]    = {'S', 'K', 'V', '8'};
static constexpr uint32_t kSkv8Version     = 1u;

static constexpr uint32_t kSkvFlagHasMtp   = 1u << 0;
static constexpr uint32_t kSkvFlagHasTaps  = 1u << 1;
static constexpr uint32_t kSkvFlagFp8Kv    = 1u << 2;
static constexpr uint32_t kSkvFlagPeriodic = 1u << 3;

static constexpr size_t   kSkvMaxPendingSpills = 4u;
static constexpr uint64_t kSkvMaxPendingBytes  = 2ULL << 30; // 2 GiB pending async queue cap

// 128-bit FNV-1a + SplitMix64 content hash of (model_id, token_ids)
struct ContentHash128 {
    uint64_t hi = 0ull;
    uint64_t lo = 0ull;

    bool operator==(const ContentHash128& o) const noexcept {
        return hi == o.hi && lo == o.lo;
    }
    bool operator!=(const ContentHash128& o) const noexcept {
        return !(*this == o);
    }

    std::string to_hex() const {
        char buf[33];
        std::snprintf(buf, sizeof(buf), "%016llx%016llx",
                      static_cast<unsigned long long>(hi),
                      static_cast<unsigned long long>(lo));
        return std::string(buf, 32u);
    }
};

namespace detail {

inline uint64_t fnv1a_64_mix(uint64_t h, const void* data, size_t len) noexcept {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0u; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

inline uint64_t splitmix64_finalize(uint64_t z) noexcept {
    z ^= z >> 30;
    z *= 0xbf58476d1ce4e5b9ULL;
    z ^= z >> 27;
    z *= 0x94d049bb133111ebULL;
    z ^= z >> 31;
    return z ? z : 1ULL;
}

// Fast slicing-by-8 IEEE 802.3 CRC32 (>3 GB/s on a single core)
class SkvCrc32 {
public:
    static uint32_t update(uint32_t crc, const void* data, size_t len) noexcept {
        if (!data || len == 0u) return crc;
        const auto& tbl = tables();
        const uint8_t* p = static_cast<const uint8_t*>(data);
        uint32_t c = ~crc;
        while (len >= 8u) {
            uint32_t lo = 0u, hi = 0u;
            std::memcpy(&lo, p, 4u);
            std::memcpy(&hi, p + 4u, 4u);
            lo ^= c;
            c = tbl[7][(lo      ) & 0xFFu] ^
                tbl[6][(lo >>  8) & 0xFFu] ^
                tbl[5][(lo >> 16) & 0xFFu] ^
                tbl[4][(lo >> 24) & 0xFFu] ^
                tbl[3][(hi      ) & 0xFFu] ^
                tbl[2][(hi >>  8) & 0xFFu] ^
                tbl[1][(hi >> 16) & 0xFFu] ^
                tbl[0][(hi >> 24) & 0xFFu];
            p += 8u;
            len -= 8u;
        }
        while (len > 0u) {
            c = tbl[0][(c ^ *p++) & 0xFFu] ^ (c >> 8);
            --len;
        }
        return ~c;
    }

    static uint32_t compute(const void* data, size_t len) noexcept {
        return update(0u, data, len);
    }

private:
    struct Tables {
        uint32_t t[8][256];
        Tables() {
            for (uint32_t i = 0u; i < 256u; ++i) {
                uint32_t c = i;
                for (int b = 0; b < 8; ++b) {
                    c = (c >> 1) ^ (0xEDB88320u & static_cast<uint32_t>(-static_cast<int32_t>(c & 1u)));
                }
                t[0][i] = c;
            }
            for (int s = 1; s < 8; ++s) {
                for (uint32_t i = 0u; i < 256u; ++i) {
                    const uint32_t prev = t[s - 1][i];
                    t[s][i] = (prev >> 8) ^ t[0][prev & 0xFFu];
                }
            }
        }
    };

    static const uint32_t (&tables())[8][256] {
        static const Tables inst{};
        return inst.t;
    }
};

} // namespace detail

// Compute deterministic 128-bit content hash over (model_id, token_ids).
inline ContentHash128 compute_skv8_hash(std::string_view model_id,
                                        const int32_t* token_ids,
                                        size_t num_tokens) noexcept {
    constexpr uint64_t kSeedHi = 0xcbf29ce484222325ULL;
    constexpr uint64_t kSeedLo = 0x84222325cbf29ce4ULL;
    const uint64_t mlen = static_cast<uint64_t>(model_id.size());
    const uint64_t ntok = static_cast<uint64_t>(num_tokens);

    uint64_t h1 = detail::fnv1a_64_mix(kSeedHi, &mlen, sizeof(mlen));
    h1 = detail::fnv1a_64_mix(h1, model_id.data(), model_id.size());
    h1 = detail::fnv1a_64_mix(h1, &ntok, sizeof(ntok));
    if (token_ids && num_tokens > 0u) {
        h1 = detail::fnv1a_64_mix(h1, token_ids, num_tokens * sizeof(int32_t));
    }

    uint64_t h2 = detail::fnv1a_64_mix(kSeedLo, &ntok, sizeof(ntok));
    if (token_ids && num_tokens > 0u) {
        h2 = detail::fnv1a_64_mix(h2, token_ids, num_tokens * sizeof(int32_t));
    }
    h2 = detail::fnv1a_64_mix(h2, &mlen, sizeof(mlen));
    h2 = detail::fnv1a_64_mix(h2, model_id.data(), model_id.size());

    return ContentHash128{
        detail::splitmix64_finalize(h1 ^ 0x9e3779b97f4a7c15ULL),
        detail::splitmix64_finalize(h2 ^ 0x517cc1b727220a95ULL)
    };
}

inline ContentHash128 compute_skv8_hash(std::string_view model_id,
                                        const std::vector<int32_t>& token_ids) noexcept {
    return compute_skv8_hash(model_id, token_ids.data(), token_ids.size());
}

inline uint64_t compute_model_id_hash(std::string_view model_id) noexcept {
    const uint64_t h = detail::fnv1a_64_mix(0xcbf29ce484222325ULL, model_id.data(), model_id.size());
    return detail::splitmix64_finalize(h ^ static_cast<uint64_t>(model_id.size()));
}

// Fixed 128-byte on-disk binary header for `.skv` files.
struct __attribute__((packed)) Skv8Header {
    char     magic[4];           //   0: "SKV8"
    uint32_t version;            //   4: 1
    uint32_t header_bytes;       //   8: 128
    uint32_t flags;              //  12: kSkvFlag*
    uint64_t content_hash_hi;    //  16: FNV-1a-128 high 64 bits of (model_id, token_ids)
    uint64_t content_hash_lo;    //  24: FNV-1a-128 low 64 bits of (model_id, token_ids)
    uint64_t model_id_hash;      //  32: 64-bit hash of model_id
    uint32_t model_id_len;       //  40: byte length of model_id string
    uint32_t token_count;        //  44: number of int32_t token_ids
    uint32_t num_kv_pages;       //  48: number of paged FP8 KV pages stored
    uint32_t page_size;          //  52: tokens per KV page (e.g., 64)
    uint64_t gdp_state_bytes;    //  56: raw 32-layer GDP S state bytes
    uint64_t conv_state_bytes;   //  64: raw 32-layer conv_q/k/v state bytes
    uint64_t kv_pages_bytes;     //  72: raw 8-layer paged FP8 KV + idx_k bytes
    uint32_t last_hidden_bytes;  //  80: BF16 [dim] bytes (e.g. 3072*2 = 6144)
    uint32_t last_taps_bytes;    //  84: optional BF16 [3*3072] bytes (0 or 18432)
    uint32_t meta_crc32;         //  88: IEEE CRC32 over model_id || token_ids[]
    uint32_t payload_crc32;      //  92: IEEE CRC32 over gdp || conv || kv_pages || last_hidden || last_taps
    uint64_t created_ts;         //  96: Unix epoch seconds
    uint64_t last_access_ts;     // 104: Unix epoch seconds (updated on hit for LRU)
    uint32_t hit_count;          // 112: reuse count
    uint32_t reserved[3];        // 116..127: zero-filled reserved
};
static_assert(sizeof(Skv8Header) == 128u, "Skv8Header must be exactly 128 bytes");

// Complete serializable prefix snapshot for `.skv` disk persistence.
struct Skv8Snapshot {
    std::string          model_id;
    std::vector<int32_t> token_ids;
    uint32_t             flags        = kSkvFlagFp8Kv;
    uint32_t             num_kv_pages = 0u;
    uint32_t             page_size    = 64u;

    std::vector<uint8_t> gdp_states;   // raw GDP S matrices
    std::vector<uint8_t> conv_states;  // raw conv_q / conv_k / conv_v buffers
    std::vector<uint8_t> kv_pages;     // raw paged FP8 KV + idx_k buffers
    std::vector<uint8_t> last_hidden;  // BF16 [dim]
    std::vector<uint8_t> last_taps;    // optional BF16 [3 * 3072] (empty if absent)

    uint64_t payload_bytes() const noexcept {
        return static_cast<uint64_t>(gdp_states.size()) +
               static_cast<uint64_t>(conv_states.size()) +
               static_cast<uint64_t>(kv_pages.size()) +
               static_cast<uint64_t>(last_hidden.size()) +
               static_cast<uint64_t>(last_taps.size());
    }
};

struct KvDiskIndexEntry {
    std::string          hex_key;
    std::string          path;
    ContentHash128       hash{};
    uint64_t             model_id_hash  = 0ull;
    bool                 model_matches  = false;
    uint32_t             token_count    = 0u;
    uint32_t             flags          = 0u;
    uint32_t             num_kv_pages   = 0u;
    uint32_t             page_size      = 64u;
    uint64_t             payload_bytes  = 0ull;
    uint64_t             file_size      = 0ull;
    uint64_t             created_ts     = 0ull;
    uint64_t             last_access_ts = 0ull;
    uint64_t             lru_tick       = 0ull;
    uint32_t             hit_count      = 0u;
    std::vector<int32_t> token_ids; // loaded for matching model_id for RAM longest-prefix search
};

struct KvDiskPrefixMatch {
    std::string hex_key;
    uint32_t    matched_tokens = 0u;
    uint32_t    entry_tokens   = 0u;
    bool        has_mtp        = false;
    bool        has_taps       = false;
};

struct KvDiskStoreStats {
    bool     enabled       = false;
    uint32_t total_entries = 0u;
    uint32_t model_entries = 0u;
    uint64_t used_bytes    = 0ull;
    uint64_t max_bytes     = 0ull;
    uint64_t hits          = 0ull;
    uint64_t misses        = 0ull;
    uint64_t saves         = 0ull;
    uint64_t evictions     = 0ull;
    uint64_t corrupt_purged = 0ull;
};

class KvDiskStore {
public:
    KvDiskStore() = default;
    ~KvDiskStore() { close(); }

    KvDiskStore(const KvDiskStore&) = delete;
    KvDiskStore& operator=(const KvDiskStore&) = delete;

    // Open (or create) the `.skv` store directory, scan existing valid entries into
    // the in-memory index, enforce LRU disk quota `max_bytes`, and start the async worker.
    bool open(const std::string& dir, uint64_t max_bytes, const std::string& model_id) {
        close();
        if (dir.empty() || max_bytes == 0ull || model_id.empty()) return false;
        if (!mkdir_p(dir)) return false;

        {
            std::lock_guard<std::mutex> lk(index_mu_);
            dir_           = dir;
            max_bytes_     = max_bytes;
            model_id_      = model_id;
            model_id_hash_ = compute_model_id_hash(model_id);
            entries_.clear();
            used_bytes_     = 0ull;
            lru_clock_      = 1ull;
            hits_           = 0ull;
            misses_         = 0ull;
            saves_          = 0ull;
            evictions_      = 0ull;
            corrupt_purged_ = 0ull;
            scan_dir_locked();
            evict_lru_locked(0ull);
        }
        {
            std::lock_guard<std::mutex> lk(queue_mu_);
            spill_queue_.clear();
            pending_bytes_ = 0ull;
            worker_stop_   = false;
            worker_active_ = false;
        }
        enabled_.store(true, std::memory_order_release);
        spill_worker_ = std::thread(&KvDiskStore::spill_worker_loop, this);
        return true;
    }

    void close() {
        if (spill_worker_.joinable()) {
            {
                std::lock_guard<std::mutex> lk(queue_mu_);
                worker_stop_ = true;
            }
            queue_cv_.notify_all();
            spill_worker_.join();
        }
        enabled_.store(false, std::memory_order_release);
    }

    void flush_pending() {
        if (!enabled()) return;
        std::unique_lock<std::mutex> lk(queue_mu_);
        done_cv_.wait(lk, [&]() {
            return spill_queue_.empty() && !worker_active_;
        });
    }

    bool enabled() const noexcept { return enabled_.load(std::memory_order_acquire); }
    const std::string& dir() const noexcept { return dir_; }
    const std::string& model_id() const noexcept { return model_id_; }
    uint64_t max_bytes() const noexcept { return max_bytes_; }

    // Synchronous atomic write to `<dir>/<32-hex>.skv` + LRU quota enforcement.
    bool save(const Skv8Snapshot& snap, std::string* out_hex_key = nullptr) {
        if (!enabled()) return false;
        Skv8Snapshot copy = snap;
        if (copy.model_id.empty()) copy.model_id = model_id_;
        return write_snapshot_atomic(std::move(copy), out_hex_key);
    }

    // Non-blocking background write (moves snapshot onto bounded async spill queue).
    // Returns false immediately if queue is full so GPU decode never stalls on disk I/O.
    bool save_async(Skv8Snapshot snap, bool blocking = false) {
        if (!enabled() || snap.token_ids.empty()) return false;
        if (snap.model_id.empty()) snap.model_id = model_id_;
        const uint64_t pbytes = snap.payload_bytes();
        const uint64_t est_sz = sizeof(Skv8Header) + snap.model_id.size() +
                                snap.token_ids.size() * sizeof(int32_t) + pbytes;
        if (est_sz > max_bytes_) return false;

        std::unique_lock<std::mutex> lk(queue_mu_);
        if (worker_stop_) return false;
        if (blocking) {
            queue_cv_.wait(lk, [&]() {
                return worker_stop_ ||
                       (spill_queue_.size() < kSkvMaxPendingSpills &&
                        (pending_bytes_ + pbytes <= kSkvMaxPendingBytes || spill_queue_.empty()));
            });
            if (worker_stop_) return false;
        } else {
            if (spill_queue_.size() >= kSkvMaxPendingSpills) return false;
            if (pending_bytes_ + pbytes > kSkvMaxPendingBytes && !spill_queue_.empty()) return false;
        }
        pending_bytes_ += pbytes;
        spill_queue_.push_back(std::move(snap));
        lk.unlock();
        queue_cv_.notify_all();
        return true;
    }

    // Find the longest cached exact prefix of `prompt_ids` in RAM (zero disk I/O).
    // Only matches entries whose entire `entry.token_ids` is a prefix of `prompt_ids`
    // (required for GDP recurrent state consistency) and has at least `min_prefix_tokens`.
    bool find_longest_prefix(const std::vector<int32_t>& prompt_ids,
                             KvDiskPrefixMatch& out_match,
                             uint32_t min_prefix_tokens = 1u) const {
        out_match = KvDiskPrefixMatch{};
        if (!enabled() || prompt_ids.size() < min_prefix_tokens) return false;

        std::lock_guard<std::mutex> lk(index_mu_);
        bool found = false;
        for (const auto& kv : entries_) {
            const auto& e = kv.second;
            if (!e.model_matches) continue;
            if (e.token_ids.size() < min_prefix_tokens || e.token_ids.size() > prompt_ids.size()) {
                continue;
            }
            if (found && e.token_ids.size() <= out_match.matched_tokens) {
                continue;
            }
            if (std::memcmp(e.token_ids.data(), prompt_ids.data(),
                            e.token_ids.size() * sizeof(int32_t)) == 0) {
                out_match.hex_key        = e.hex_key;
                out_match.matched_tokens = static_cast<uint32_t>(e.token_ids.size());
                out_match.entry_tokens   = e.token_count;
                out_match.has_mtp        = (e.flags & kSkvFlagHasMtp) != 0u;
                out_match.has_taps       = (e.flags & kSkvFlagHasTaps) != 0u;
                found = true;
            }
        }
        return found;
    }

    // Exact-key load by `token_ids` (using configured `model_id`).
    bool load(const std::vector<int32_t>& token_ids, Skv8Snapshot& out_snap) {
        if (!enabled() || token_ids.empty()) return false;
        const std::string key = compute_skv8_hash(model_id_, token_ids).to_hex();
        return load_by_key(key, out_snap);
    }

    // Load and fully verify (magic, version, model_id, file size, meta CRC32, payload CRC32)
    // a `.skv` file by its 32-char hex key. Updates LRU timestamp and hit_count on success.
    // Automatically unlinks corrupt/truncated files and returns false.
    bool load_by_key(const std::string& hex_key, Skv8Snapshot& out_snap) {
        out_snap = Skv8Snapshot{};
        if (!enabled() || hex_key.size() != 32u) return false;

        std::string path;
        {
            std::lock_guard<std::mutex> lk(index_mu_);
            auto it = entries_.find(hex_key);
            if (it == entries_.end() || !it->second.model_matches) {
                ++misses_;
                return false;
            }
            path = it->second.path;
        }

        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            remove_entry(hex_key, false, false);
            std::lock_guard<std::mutex> lk(index_mu_);
            ++misses_;
            return false;
        }

        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(Skv8Header))) {
            ::close(fd);
            remove_entry(hex_key, true, true);
            return false;
        }
        const uint64_t actual_size = static_cast<uint64_t>(st.st_size);

        Skv8Header hdr{};
        if (!read_exact(fd, &hdr, sizeof(hdr)) || !validate_header_basic(hdr)) {
            ::close(fd);
            remove_entry(hex_key, true, true);
            return false;
        }
        if (hdr.model_id_hash != model_id_hash_) {
            ::close(fd);
            return false; // valid file for another model; never unlink
        }

        uint64_t expected_size = 0ull;
        if (!compute_expected_file_size(hdr, expected_size) || actual_size != expected_size) {
            ::close(fd);
            remove_entry(hex_key, true, true);
            return false;
        }

        // Read metadata: model_id + token_ids
        std::string mid(hdr.model_id_len, '\0');
        std::vector<int32_t> toks(hdr.token_count);
        if ((hdr.model_id_len > 0u && !read_exact(fd, &mid[0], hdr.model_id_len)) ||
            (hdr.token_count > 0u && !read_exact(fd, toks.data(), static_cast<size_t>(hdr.token_count) * sizeof(int32_t)))) {
            ::close(fd);
            remove_entry(hex_key, true, true);
            return false;
        }

        uint32_t mcrc = 0u;
        mcrc = detail::SkvCrc32::update(mcrc, mid.data(), mid.size());
        mcrc = detail::SkvCrc32::update(mcrc, toks.data(), toks.size() * sizeof(int32_t));
        if (mcrc != hdr.meta_crc32) {
            ::close(fd);
            remove_entry(hex_key, true, true);
            return false;
        }
        if (mid != model_id_) {
            ::close(fd);
            return false;
        }
        const ContentHash128 expected_hash = compute_skv8_hash(mid, toks);
        if (expected_hash.hi != hdr.content_hash_hi || expected_hash.lo != hdr.content_hash_lo) {
            ::close(fd);
            remove_entry(hex_key, true, true);
            return false;
        }

        // Read payload sections
        Skv8Snapshot snap;
        snap.model_id     = std::move(mid);
        snap.token_ids    = std::move(toks);
        snap.flags        = hdr.flags;
        snap.num_kv_pages = hdr.num_kv_pages;
        snap.page_size    = hdr.page_size;
        try {
            snap.gdp_states.resize(static_cast<size_t>(hdr.gdp_state_bytes));
            snap.conv_states.resize(static_cast<size_t>(hdr.conv_state_bytes));
            snap.kv_pages.resize(static_cast<size_t>(hdr.kv_pages_bytes));
            snap.last_hidden.resize(static_cast<size_t>(hdr.last_hidden_bytes));
            snap.last_taps.resize(static_cast<size_t>(hdr.last_taps_bytes));
        } catch (...) {
            ::close(fd);
            return false;
        }

        const bool payload_read_ok =
            (snap.gdp_states.empty()  || read_exact(fd, snap.gdp_states.data(),  snap.gdp_states.size())) &&
            (snap.conv_states.empty() || read_exact(fd, snap.conv_states.data(), snap.conv_states.size())) &&
            (snap.kv_pages.empty()    || read_exact(fd, snap.kv_pages.data(),    snap.kv_pages.size())) &&
            (snap.last_hidden.empty() || read_exact(fd, snap.last_hidden.data(), snap.last_hidden.size())) &&
            (snap.last_taps.empty()   || read_exact(fd, snap.last_taps.data(),   snap.last_taps.size()));
        ::close(fd);

        if (!payload_read_ok) {
            remove_entry(hex_key, true, true);
            return false;
        }

        uint32_t pcrc = 0u;
        pcrc = detail::SkvCrc32::update(pcrc, snap.gdp_states.data(),  snap.gdp_states.size());
        pcrc = detail::SkvCrc32::update(pcrc, snap.conv_states.data(), snap.conv_states.size());
        pcrc = detail::SkvCrc32::update(pcrc, snap.kv_pages.data(),    snap.kv_pages.size());
        pcrc = detail::SkvCrc32::update(pcrc, snap.last_hidden.data(), snap.last_hidden.size());
        pcrc = detail::SkvCrc32::update(pcrc, snap.last_taps.data(),   snap.last_taps.size());
        if (pcrc != hdr.payload_crc32) {
            remove_entry(hex_key, true, true);
            return false;
        }

        // Update LRU metadata in RAM and on disk
        const uint64_t now_ts = static_cast<uint64_t>(::time(nullptr));
        uint32_t new_hits = 1u;
        {
            std::lock_guard<std::mutex> lk(index_mu_);
            ++hits_;
            auto it = entries_.find(hex_key);
            if (it != entries_.end()) {
                it->second.last_access_ts = now_ts;
                it->second.lru_tick       = ++lru_clock_;
                it->second.hit_count     += 1u;
                new_hits = it->second.hit_count;
            }
        }
        touch_header_on_disk(path, now_ts, new_hits);

        out_snap = std::move(snap);
        return true;
    }

    bool contains(const std::string& hex_key) const {
        if (!enabled()) return false;
        std::lock_guard<std::mutex> lk(index_mu_);
        auto it = entries_.find(hex_key);
        return it != entries_.end() && it->second.model_matches;
    }

    KvDiskStoreStats stats() const {
        KvDiskStoreStats s{};
        s.enabled = enabled();
        std::lock_guard<std::mutex> lk(index_mu_);
        s.total_entries  = static_cast<uint32_t>(entries_.size());
        for (const auto& kv : entries_) {
            if (kv.second.model_matches) ++s.model_entries;
        }
        s.used_bytes     = used_bytes_;
        s.max_bytes      = max_bytes_;
        s.hits           = hits_;
        s.misses         = misses_;
        s.saves          = saves_;
        s.evictions      = evictions_;
        s.corrupt_purged = corrupt_purged_;
        return s;
    }

private:
    static bool mkdir_p(const std::string& path) {
        if (path.empty()) return false;
        std::string tmp = path;
        for (size_t i = 1u; i < tmp.size(); ++i) {
            if (tmp[i] != '/') continue;
            tmp[i] = '\0';
            if (::mkdir(tmp.c_str(), 0700) != 0 && errno != EEXIST) return false;
            tmp[i] = '/';
        }
        if (::mkdir(tmp.c_str(), 0700) != 0 && errno != EEXIST) return false;
        struct stat st{};
        return ::stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
    }

    static bool is_skv_filename(const char* name, std::string& out_hex_key) {
        if (!name) return false;
        const size_t len = std::strlen(name);
        if (len != 36u || std::memcmp(name + 32, ".skv", 4u) != 0) return false;
        for (size_t i = 0u; i < 32u; ++i) {
            const unsigned char c = static_cast<unsigned char>(name[i]);
            const bool hex = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
            if (!hex) return false;
        }
        out_hex_key.assign(name, 32u);
        for (char& ch : out_hex_key) {
            if (ch >= 'A' && ch <= 'F') ch = static_cast<char>(ch - 'A' + 'a');
        }
        return true;
    }

    static bool read_exact(int fd, void* dst, size_t len) {
        uint8_t* p = static_cast<uint8_t*>(dst);
        size_t rem = len;
        while (rem > 0u) {
            const ssize_t r = ::read(fd, p, rem);
            if (r < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (r == 0) return false;
            p += static_cast<size_t>(r);
            rem -= static_cast<size_t>(r);
        }
        return true;
    }

    static bool write_exact(int fd, const void* src, size_t len) {
        const uint8_t* p = static_cast<const uint8_t*>(src);
        size_t rem = len;
        while (rem > 0u) {
            const ssize_t w = ::write(fd, p, rem);
            if (w < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (w == 0) return false;
            p += static_cast<size_t>(w);
            rem -= static_cast<size_t>(w);
        }
        return true;
    }

    static bool validate_header_basic(const Skv8Header& h) {
        if (std::memcmp(h.magic, kSkv8Magic, 4u) != 0) return false;
        if (h.version != kSkv8Version) return false;
        if (h.header_bytes != sizeof(Skv8Header)) return false;
        if (h.model_id_len == 0u || h.model_id_len > 4096u) return false;
        if (h.token_count == 0u || h.token_count > (4u << 20)) return false;
        if (h.last_hidden_bytes > (16u << 20) || h.last_taps_bytes > (64u << 20)) return false;
        return true;
    }

    static bool compute_expected_file_size(const Skv8Header& h, uint64_t& out_size) {
        auto add_checked = [](uint64_t a, uint64_t b, uint64_t& dst) -> bool {
            if (UINT64_MAX - a < b) return false;
            dst = a + b;
            return true;
        };
        uint64_t sz = sizeof(Skv8Header);
        if (!add_checked(sz, h.model_id_len, sz)) return false;
        if (!add_checked(sz, static_cast<uint64_t>(h.token_count) * sizeof(int32_t), sz)) return false;
        if (!add_checked(sz, h.gdp_state_bytes, sz)) return false;
        if (!add_checked(sz, h.conv_state_bytes, sz)) return false;
        if (!add_checked(sz, h.kv_pages_bytes, sz)) return false;
        if (!add_checked(sz, h.last_hidden_bytes, sz)) return false;
        if (!add_checked(sz, h.last_taps_bytes, sz)) return false;
        out_size = sz;
        return true;
    }

    static void touch_header_on_disk(const std::string& path, uint64_t last_access_ts, uint32_t hit_count) {
        int fd = ::open(path.c_str(), O_RDWR);
        if (fd < 0) return;
        uint8_t buf[12];
        std::memcpy(buf, &last_access_ts, 8u);
        std::memcpy(buf + 8u, &hit_count, 4u);
        const off_t off = static_cast<off_t>(offsetof(Skv8Header, last_access_ts));
        ssize_t r;
        do {
            r = ::pwrite(fd, buf, sizeof(buf), off);
        } while (r < 0 && errno == EINTR);
        ::close(fd);
    }

    void scan_dir_locked() {
        DIR* d = ::opendir(dir_.c_str());
        if (!d) return;
        struct dirent* de = nullptr;
        while ((de = ::readdir(d)) != nullptr) {
            std::string hex_key;
            if (!is_skv_filename(de->d_name, hex_key)) continue;
            std::string full_path = dir_;
            if (!full_path.empty() && full_path.back() != '/') full_path.push_back('/');
            full_path += de->d_name;

            struct stat st{};
            if (::stat(full_path.c_str(), &st) != 0 || !S_ISREG(st.st_mode) ||
                st.st_size < static_cast<off_t>(sizeof(Skv8Header))) {
                continue;
            }
            const uint64_t actual_size = static_cast<uint64_t>(st.st_size);

            int fd = ::open(full_path.c_str(), O_RDONLY);
            if (fd < 0) continue;
            Skv8Header hdr{};
            uint64_t expected_size = 0ull;
            if (!read_exact(fd, &hdr, sizeof(hdr)) || !validate_header_basic(hdr) ||
                !compute_expected_file_size(hdr, expected_size) || actual_size != expected_size) {
                ::close(fd);
                ::unlink(full_path.c_str());
                ++corrupt_purged_;
                continue;
            }

            KvDiskIndexEntry e{};
            e.hex_key        = hex_key;
            e.path           = full_path;
            e.hash           = ContentHash128{hdr.content_hash_hi, hdr.content_hash_lo};
            e.model_id_hash  = hdr.model_id_hash;
            e.model_matches  = (hdr.model_id_hash == model_id_hash_);
            e.token_count    = hdr.token_count;
            e.flags          = hdr.flags;
            e.num_kv_pages   = hdr.num_kv_pages;
            e.page_size      = hdr.page_size;
            e.payload_bytes  = hdr.gdp_state_bytes + hdr.conv_state_bytes + hdr.kv_pages_bytes +
                               hdr.last_hidden_bytes + hdr.last_taps_bytes;
            e.file_size      = actual_size;
            e.created_ts     = hdr.created_ts;
            e.last_access_ts = hdr.last_access_ts;
            e.lru_tick       = ++lru_clock_;
            e.hit_count      = hdr.hit_count;

            if (e.model_matches) {
                std::string mid(hdr.model_id_len, '\0');
                e.token_ids.resize(hdr.token_count);
                const bool ok =
                    read_exact(fd, &mid[0], hdr.model_id_len) &&
                    read_exact(fd, e.token_ids.data(), static_cast<size_t>(hdr.token_count) * sizeof(int32_t));
                ::close(fd);
                if (!ok) {
                    ::unlink(full_path.c_str());
                    ++corrupt_purged_;
                    continue;
                }
                uint32_t mcrc = 0u;
                mcrc = detail::SkvCrc32::update(mcrc, mid.data(), mid.size());
                mcrc = detail::SkvCrc32::update(mcrc, e.token_ids.data(), e.token_ids.size() * sizeof(int32_t));
                if (mcrc != hdr.meta_crc32) {
                    ::unlink(full_path.c_str());
                    ++corrupt_purged_;
                    continue;
                }
                if (mid != model_id_) {
                    e.model_matches = false;
                    e.token_ids.clear();
                    e.token_ids.shrink_to_fit();
                }
            } else {
                ::close(fd);
            }

            used_bytes_ += e.file_size;
            entries_.emplace(e.hex_key, std::move(e));
        }
        ::closedir(d);
    }

    void remove_entry(const std::string& hex_key, bool unlink_file, bool count_corrupt) {
        std::string path;
        {
            std::lock_guard<std::mutex> lk(index_mu_);
            auto it = entries_.find(hex_key);
            if (it == entries_.end()) return;
            path = it->second.path;
            used_bytes_ = (used_bytes_ >= it->second.file_size) ? (used_bytes_ - it->second.file_size) : 0ull;
            entries_.erase(it);
            if (count_corrupt) ++corrupt_purged_;
        }
        if (unlink_file && !path.empty()) {
            ::unlink(path.c_str());
        }
    }

    // Strict LRU eviction until used_bytes_ + extra_bytes <= max_bytes_.
    // Orders victims by: (1) foreign-model entries first, (2) oldest last_access_ts,
    // (3) lowest lru_tick, (4) lowest hit_count.
    void evict_lru_locked(uint64_t extra_bytes, const std::string& exclude_key = "") {
        if (extra_bytes > max_bytes_) return;
        const uint64_t target = max_bytes_ - extra_bytes;

        while (used_bytes_ > target && !entries_.empty()) {
            auto victim = entries_.end();
            for (auto it = entries_.begin(); it != entries_.end(); ++it) {
                if (!exclude_key.empty() && it->first == exclude_key) continue;
                if (victim == entries_.end()) {
                    victim = it;
                    continue;
                }
                const auto& a = it->second;
                const auto& b = victim->second;
                const bool a_older =
                    (a.model_matches != b.model_matches) ? (!a.model_matches) :
                    (a.last_access_ts != b.last_access_ts) ? (a.last_access_ts < b.last_access_ts) :
                    (a.lru_tick != b.lru_tick) ? (a.lru_tick < b.lru_tick) :
                    (a.hit_count < b.hit_count);
                if (a_older) victim = it;
            }
            if (victim == entries_.end()) break;
            const uint64_t fsz = victim->second.file_size;
            const std::string fpath = victim->second.path;
            entries_.erase(victim);
            used_bytes_ = (used_bytes_ >= fsz) ? (used_bytes_ - fsz) : 0ull;
            ++evictions_;
            if (!fpath.empty()) {
                ::unlink(fpath.c_str());
            }
        }
    }

    bool write_snapshot_atomic(Skv8Snapshot&& snap, std::string* out_hex_key = nullptr) {
        if (snap.model_id.empty() || snap.token_ids.empty()) return false;

        const ContentHash128 hash = compute_skv8_hash(snap.model_id, snap.token_ids);
        const std::string hex_key = hash.to_hex();
        const uint64_t now_ts = static_cast<uint64_t>(::time(nullptr));

        uint32_t eff_flags = snap.flags;
        if (!snap.last_taps.empty()) eff_flags |= kSkvFlagHasTaps;
        else                         eff_flags &= ~kSkvFlagHasTaps;

        uint32_t mcrc = 0u;
        mcrc = detail::SkvCrc32::update(mcrc, snap.model_id.data(), snap.model_id.size());
        mcrc = detail::SkvCrc32::update(mcrc, snap.token_ids.data(), snap.token_ids.size() * sizeof(int32_t));

        uint32_t pcrc = 0u;
        pcrc = detail::SkvCrc32::update(pcrc, snap.gdp_states.data(),  snap.gdp_states.size());
        pcrc = detail::SkvCrc32::update(pcrc, snap.conv_states.data(), snap.conv_states.size());
        pcrc = detail::SkvCrc32::update(pcrc, snap.kv_pages.data(),    snap.kv_pages.size());
        pcrc = detail::SkvCrc32::update(pcrc, snap.last_hidden.data(), snap.last_hidden.size());
        pcrc = detail::SkvCrc32::update(pcrc, snap.last_taps.data(),   snap.last_taps.size());

        Skv8Header hdr{};
        std::memcpy(hdr.magic, kSkv8Magic, 4u);
        hdr.version           = kSkv8Version;
        hdr.header_bytes      = sizeof(Skv8Header);
        hdr.flags             = eff_flags;
        hdr.content_hash_hi   = hash.hi;
        hdr.content_hash_lo   = hash.lo;
        hdr.model_id_hash     = compute_model_id_hash(snap.model_id);
        hdr.model_id_len      = static_cast<uint32_t>(snap.model_id.size());
        hdr.token_count       = static_cast<uint32_t>(snap.token_ids.size());
        hdr.num_kv_pages      = snap.num_kv_pages;
        hdr.page_size         = snap.page_size;
        hdr.gdp_state_bytes   = snap.gdp_states.size();
        hdr.conv_state_bytes  = snap.conv_states.size();
        hdr.kv_pages_bytes    = snap.kv_pages.size();
        hdr.last_hidden_bytes = static_cast<uint32_t>(snap.last_hidden.size());
        hdr.last_taps_bytes   = static_cast<uint32_t>(snap.last_taps.size());
        hdr.meta_crc32        = mcrc;
        hdr.payload_crc32     = pcrc;
        hdr.created_ts        = now_ts;
        hdr.last_access_ts    = now_ts;
        hdr.hit_count         = 0u;

        uint64_t file_size = 0ull;
        if (!compute_expected_file_size(hdr, file_size) || file_size > max_bytes_) {
            return false;
        }

        // Pre-evict LRU entries so disk usage stays within quota across rename.
        {
            std::lock_guard<std::mutex> lk(index_mu_);
            uint64_t existing_sz = 0ull;
            auto it = entries_.find(hex_key);
            if (it != entries_.end()) existing_sz = it->second.file_size;
            const uint64_t net_extra = (file_size > existing_sz) ? (file_size - existing_sz) : 0ull;
            evict_lru_locked(net_extra, hex_key);
        }

        std::string base = dir_;
        if (!base.empty() && base.back() != '/') base.push_back('/');
        const std::string final_path = base + hex_key + ".skv";
        const uint64_t seq = tmp_seq_.fetch_add(1ull, std::memory_order_relaxed);
        char tmp_suf[64];
        std::snprintf(tmp_suf, sizeof(tmp_suf), ".tmp.%ld.%llu",
                      static_cast<long>(::getpid()),
                      static_cast<unsigned long long>(seq));
        const std::string tmp_path = final_path + tmp_suf;

        int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
        if (fd < 0) return false;

        bool ok = write_exact(fd, &hdr, sizeof(hdr)) &&
                  write_exact(fd, snap.model_id.data(), snap.model_id.size()) &&
                  write_exact(fd, snap.token_ids.data(), snap.token_ids.size() * sizeof(int32_t)) &&
                  (snap.gdp_states.empty()  || write_exact(fd, snap.gdp_states.data(),  snap.gdp_states.size())) &&
                  (snap.conv_states.empty() || write_exact(fd, snap.conv_states.data(), snap.conv_states.size())) &&
                  (snap.kv_pages.empty()    || write_exact(fd, snap.kv_pages.data(),    snap.kv_pages.size())) &&
                  (snap.last_hidden.empty() || write_exact(fd, snap.last_hidden.data(), snap.last_hidden.size())) &&
                  (snap.last_taps.empty()   || write_exact(fd, snap.last_taps.data(),   snap.last_taps.size()));
        if (::close(fd) != 0) ok = false;
        if (!ok || ::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
            ::unlink(tmp_path.c_str());
            return false;
        }

        KvDiskIndexEntry e{};
        e.hex_key        = hex_key;
        e.path           = final_path;
        e.hash           = hash;
        e.model_id_hash  = hdr.model_id_hash;
        e.model_matches  = (snap.model_id == model_id_);
        e.token_count    = hdr.token_count;
        e.flags          = eff_flags;
        e.num_kv_pages   = hdr.num_kv_pages;
        e.page_size      = hdr.page_size;
        e.payload_bytes  = snap.payload_bytes();
        e.file_size      = file_size;
        e.created_ts     = now_ts;
        e.last_access_ts = now_ts;
        e.hit_count      = 0u;
        if (e.model_matches) {
            e.token_ids = std::move(snap.token_ids);
        }

        {
            std::lock_guard<std::mutex> lk(index_mu_);
            e.lru_tick = ++lru_clock_;
            auto it = entries_.find(hex_key);
            if (it != entries_.end()) {
                used_bytes_ = (used_bytes_ >= it->second.file_size) ? (used_bytes_ - it->second.file_size) : 0ull;
                it->second = std::move(e);
            } else {
                entries_.emplace(hex_key, std::move(e));
            }
            used_bytes_ += file_size;
            ++saves_;
            evict_lru_locked(0ull, hex_key);
        }

        if (out_hex_key) *out_hex_key = hex_key;
        return true;
    }

    void spill_worker_loop() {
        while (true) {
            Skv8Snapshot snap;
            uint64_t pbytes = 0ull;
            {
                std::unique_lock<std::mutex> lk(queue_mu_);
                queue_cv_.wait(lk, [&]() { return worker_stop_ || !spill_queue_.empty(); });
                if (spill_queue_.empty()) {
                    if (worker_stop_) break;
                    continue;
                }
                snap = std::move(spill_queue_.front());
                spill_queue_.pop_front();
                pbytes = snap.payload_bytes();
                pending_bytes_ = (pending_bytes_ >= pbytes) ? (pending_bytes_ - pbytes) : 0ull;
                worker_active_ = true;
            }
            queue_cv_.notify_all();

            (void)write_snapshot_atomic(std::move(snap), nullptr);

            {
                std::lock_guard<std::mutex> lk(queue_mu_);
                worker_active_ = false;
            }
            done_cv_.notify_all();
        }
    }

    std::atomic<bool>     enabled_{false};
    std::string           dir_;
    std::string           model_id_;
    uint64_t              model_id_hash_ = 0ull;
    uint64_t              max_bytes_     = 0ull;
    std::atomic<uint64_t> tmp_seq_{1ull};

    mutable std::mutex                                index_mu_;
    std::unordered_map<std::string, KvDiskIndexEntry> entries_;
    uint64_t                                          used_bytes_     = 0ull;
    uint64_t                                          lru_clock_      = 1ull;
    uint64_t                                          hits_           = 0ull;
    uint64_t                                          misses_         = 0ull;
    uint64_t                                          saves_          = 0ull;
    uint64_t                                          evictions_      = 0ull;
    uint64_t                                          corrupt_purged_ = 0ull;

    mutable std::mutex       queue_mu_;
    std::condition_variable  queue_cv_;
    std::condition_variable  done_cv_;
    std::deque<Skv8Snapshot> spill_queue_;
    uint64_t                 pending_bytes_ = 0ull;
    bool                     worker_active_ = false;
    bool                     worker_stop_   = false;
    std::thread              spill_worker_;
};

} // namespace chonk

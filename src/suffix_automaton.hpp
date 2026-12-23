#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

namespace chonk {

// Output draft proposed by the Online Suffix Automaton (sa_spec / SuffixDecoding).
// V9: Raised to 32 tokens (SAM-32) for long repetitive/code/tool-schema bursts!
struct SamDraft {
    int len = 0;             // number of valid continuation tokens in `tokens[0 .. len-1]`
    int match_len = 0;       // longest suffix match length that produced this draft
    int32_t tokens[32] = {}; // proposed continuation token IDs
};

// Online O(1)-amortized Suffix Automaton (SAM) over int32_t Tekken token IDs.
//
// Architecture (zero external deps, C++17, < 4 MB RAM at 65,536 tokens):
//   - Flat contiguous `states_` (20 B/state) and `edges_` pool (12 B/edge) with zero per-state
//     heap allocations (`reset()` reuses capacity in microseconds).
//   - 2-tier O(1) transition lookup:
//       * Root state (0, never cloned): flat open-addressing hash table `root_edges_`.
//       * Non-root states with degree <= 8: inline linked-list scan in `edges_` (~5 ns).
//       * Non-root states with degree > 8: promoted to flat open-addressing hash table `big_edges_`.
//   - Exact `endpos` recency tracking: every state stores the most recent historical occurrence
//     index in `history_` strictly excluding the current sequence tip (`endpos < history_.size() - 1`),
//     eliminating self-matches while preferring fresh multi-turn / code-edit continuations.
class SuffixAutomaton {
public:
    static constexpr int32_t kDefaultMaxTokens = 65536;
    static constexpr int32_t kMaxDraftTokens   = 32;

    struct Cursor {
        int32_t state = 0;
        int32_t match_len = 0;
    };

    explicit SuffixAutomaton(int32_t max_tokens = kDefaultMaxTokens)
        : max_tokens_(std::max<int32_t>(64, max_tokens)) {
        init_root();
    }

    // Reset automaton state while reusing all allocated heap capacity (zero reallocs on reuse).
    void reset() {
        history_.clear();
        states_.clear();
        edges_.clear();
        if (!root_edges_.empty()) {
            std::fill(root_edges_.begin(), root_edges_.end(), RootEdge{kEmptyTok, -1});
        }
        root_count_ = 0;
        if (!big_edges_.empty()) {
            std::fill(big_edges_.begin(), big_edges_.end(), BigEdge{kEmptyKey, -1});
        }
        big_count_ = 0;
        last_ = 0;
        cur_state_ = 0;
        cur_match_len_ = 0;
        next_separator_ = -2;
        init_root();
    }

    // Reserve capacity upfront for expected token count `n` to avoid growth reallocations.
    void reserve(int32_t expected_tokens) {
        int32_t n = std::min(expected_tokens, max_tokens_);
        if (n <= 0) return;
        history_.reserve(static_cast<size_t>(n));
        // Typical BPE token stream creates ~1.35*N states and ~1.5*N non-root edges
        states_.reserve(static_cast<size_t>(n) + static_cast<size_t>(n / 2) + 4u);
        edges_.reserve(static_cast<size_t>(n) + static_cast<size_t>(n / 2) + 16u);
    }

    // Incrementally extend the SAM by a single token ID (`tok >= 0`).
    void feed_one(int32_t tok) {
        if (static_cast<int32_t>(history_.size()) >= max_tokens_) {
            compact_window();
        }
        extend_internal(tok);
    }

    // Incrementally extend the SAM over a contiguous buffer of `n` tokens.
    void feed(const int32_t* tokens, int n) {
        if (!tokens || n <= 0) return;
        if (static_cast<int32_t>(history_.size()) + n <= max_tokens_) {
            if (history_.capacity() < history_.size() + static_cast<size_t>(n)) {
                reserve(static_cast<int32_t>(history_.size()) + n);
            }
            for (int i = 0; i < n; ++i) {
                extend_internal(tokens[i]);
            }
            return;
        }
        // If incoming batch alone exceeds max_tokens_, index its trailing window
        int start = 0;
        if (n > max_tokens_) {
            reset();
            start = n - max_tokens_;
        }
        for (int i = start; i < n; ++i) {
            feed_one(tokens[i]);
        }
    }

    void feed(const std::vector<int32_t>& tokens) {
        feed(tokens.data(), static_cast<int>(tokens.size()));
    }

    // Insert a unique negative document separator (used by global cross-request Hot Pattern SAM
    // so unrelated request boundaries never falsely splice together).
    void feed_separator() {
        if (history_.empty() || history_.back() < 0) return;
        if (static_cast<int32_t>(history_.size()) >= max_tokens_) {
            compact_window();
        }
        int32_t sep = next_separator_--;
        if (next_separator_ <= kEmptyTok + 1) next_separator_ = -2;
        extend_internal(sep);
    }

    // V9 Adaptive draft length rule (SAM-32 SuffixDecoding / sa_spec):
    //   match_len == 1..2   -> up to match_len
    //   match_len == 3      -> up to 3 tokens
    //   match_len == 4..5   -> up to 6 tokens
    //   match_len == 6..9   -> up to 10 tokens
    //   match_len == 10..15 -> up to 16 tokens
    //   match_len == 16..23 -> up to 24 tokens
    //   match_len >= 24     -> up to 31 tokens
    static int adaptive_draft_len(int match_len, int max_draft) {
        int clamped_max = std::clamp(max_draft, 0, kMaxDraftTokens);
        if (clamped_max <= 0 || match_len <= 0) return 0;
        if (match_len <= 2)  return std::min(clamped_max, match_len);
        if (match_len == 3)  return std::min(clamped_max, 3);
        if (match_len <= 5)  return std::min(clamped_max, 6);
        if (match_len <= 9)  return std::min(clamped_max, 10);
        if (match_len <= 15) return std::min(clamped_max, 16);
        if (match_len <= 23) return std::min(clamped_max, 24);
        return std::min(clamped_max, 31);
    }

    // Propose up to `min(max_draft, adaptive_draft_len(match_len))` continuation tokens
    // from the longest earlier suffix match of the live sequence tip.
    SamDraft propose(int max_draft = 8, int min_match_len = 3) const {
        SamDraft draft;
        const int32_t n = static_cast<int32_t>(history_.size());
        if (n < 2 || max_draft <= 0 || cur_state_ <= 0) return draft;

        int32_t v = cur_state_;
        while (v > 0) {
            const State& st = states_[static_cast<size_t>(v)];
            const int32_t st_len = st.len();
            if (st_len < min_match_len) break;
            const int32_t prev_end = st.endpos;
            // Strictly exclude current tip (`n - 1`) and verify continuation exists & isn't a separator
            if (prev_end >= 0 && prev_end + 1 < n && history_[static_cast<size_t>(prev_end + 1)] >= 0) {
                const int match_len = st_len;
                const int target = adaptive_draft_len(match_len, max_draft);
                const int avail = n - (prev_end + 1);
                const int take = std::min(target, avail);
                int out_len = 0;
                for (int i = 0; i < take; ++i) {
                    int32_t t = history_[static_cast<size_t>(prev_end + 1 + i)];
                    if (t < 0) break; // stop at document separator
                    draft.tokens[out_len++] = t;
                }
                if (out_len > 0) {
                    draft.len = out_len;
                    draft.match_len = match_len;
                    return draft;
                }
            }
            v = st.link;
        }
        return draft;
    }

    // Advance a read-only external cursor against this SAM (used for querying a shared
    // global Hot Pattern SAM without mutating it). Gracefully backs off along `link` on mismatch!
    void advance_cursor(Cursor& cur, int32_t tok) const {
        if (states_.empty() || tok < 0) {
            cur.state = 0;
            cur.match_len = 0;
            return;
        }
        int32_t v = cur.state;
        int32_t mlen = cur.match_len;
        if (v < 0 || v >= static_cast<int32_t>(states_.size())) {
            v = 0;
            mlen = 0;
        }
        while (v != 0 && find_edge(v, tok) < 0) {
            v = states_[static_cast<size_t>(v)].link;
            mlen = states_[static_cast<size_t>(v)].len();
        }
        int32_t nxt = find_edge(v, tok);
        if (nxt >= 0) {
            cur.state = nxt;
            cur.match_len = mlen + 1;
        } else {
            cur.state = 0;
            cur.match_len = 0;
        }
    }

    // Propose continuation tokens from a read-only external cursor into this SAM.
    SamDraft propose_from_cursor(const Cursor& cur, int max_draft = 8, int min_match_len = 3) const {
        SamDraft draft;
        const int32_t n = static_cast<int32_t>(history_.size());
        if (n < 2 || max_draft <= 0 || cur.state <= 0 || cur.match_len < min_match_len) {
            return draft;
        }
        int32_t v = cur.state;
        int32_t mlen = cur.match_len;
        while (v > 0 && mlen >= min_match_len) {
            const State& st = states_[static_cast<size_t>(v)];
            const int32_t end = st.endpos;
            if (end >= 0 && end + 1 < n && history_[static_cast<size_t>(end + 1)] >= 0) {
                const int target = adaptive_draft_len(mlen, max_draft);
                const int avail = n - (end + 1);
                const int take = std::min(target, avail);
                int out_len = 0;
                for (int i = 0; i < take; ++i) {
                    int32_t t = history_[static_cast<size_t>(end + 1 + i)];
                    if (t < 0) break;
                    draft.tokens[out_len++] = t;
                }
                if (out_len > 0) {
                    draft.len = out_len;
                    draft.match_len = mlen;
                    return draft;
                }
            }
            v = st.link;
            mlen = (v > 0) ? states_[static_cast<size_t>(v)].len() : 0;
        }
        return draft;
    }

    // Inspection & telemetry helpers
    int32_t size() const { return static_cast<int32_t>(history_.size()); }
    int32_t max_tokens() const { return max_tokens_; }
    int32_t num_states() const { return static_cast<int32_t>(states_.size()); }
    int32_t num_edges() const { return static_cast<int32_t>(edges_.size()) + root_count_; }
    int32_t current_state() const { return cur_state_; }
    int32_t current_match_len() const { return cur_match_len_; }
    const std::vector<int32_t>& history() const { return history_; }

    size_t memory_bytes() const {
        return history_.capacity() * sizeof(int32_t) +
               states_.capacity() * sizeof(State) +
               edges_.capacity() * sizeof(Edge) +
               root_edges_.capacity() * sizeof(RootEdge) +
               big_edges_.capacity() * sizeof(BigEdge);
    }

private:
    static constexpr int32_t  kEmptyTok = std::numeric_limits<int32_t>::min();
    static constexpr uint64_t kEmptyKey = std::numeric_limits<uint64_t>::max();
    static constexpr uint32_t kSmallDegThreshold = 8u;
    static constexpr uint32_t kLenMask = 0x00FFFFFFu; // supports up to 16.7M tokens
    static constexpr uint32_t kDegShift = 24u;
    static constexpr uint32_t kDegMask = 0x7Fu;
    static constexpr uint32_t kFlagIndexedBit = 0x80000000u;
    static constexpr int32_t  kMaxRecencyHops = 16;

    // 16-byte cache-line-aligned state (4 states per 64-byte cache line!)
    struct State {
        int32_t  link = -1;
        uint32_t len_meta = 0;    // [0..23]: len, [24..30]: small degree, [31]: indexed in big_edges_
        int32_t  endpos = -1;     // most recent historical occurrence (< current tip for link[last_])
        int32_t  head_edge = -1;  // head of linked list in `edges_` (unused for root state 0)

        inline int32_t len() const { return static_cast<int32_t>(len_meta & kLenMask); }
        inline uint32_t degree() const { return (len_meta >> kDegShift) & kDegMask; }
        inline bool is_indexed() const { return (len_meta & kFlagIndexedBit) != 0u; }
        inline void set_indexed() { len_meta |= kFlagIndexedBit; }
        inline void inc_degree() {
            uint32_t d = degree();
            if (d < kDegMask) {
                len_meta = (len_meta & ~(kDegMask << kDegShift)) | ((d + 1u) << kDegShift);
            }
        }
    };
    static_assert(sizeof(State) == 16, "State must stay 16 bytes (4 per cache line)");

    struct Edge {
        int32_t tok = 0;
        int32_t to = -1;
        int32_t next = -1;
    };
    static_assert(sizeof(Edge) == 12, "Edge must stay compact (12 bytes)");

    struct RootEdge {
        int32_t tok = kEmptyTok;
        int32_t to = -1;
    };

    struct BigEdge {
        uint64_t key = kEmptyKey; // (uint64_t(state) << 32) | uint32_t(tok)
        int32_t  edge_idx = -1;
        int32_t  pad = 0;
    };

    static inline uint32_t hash_u32(uint32_t x) {
        x ^= x >> 16;
        x *= 0x7FEB352Du;
        x ^= x >> 15;
        x *= 0x846CA68Bu;
        x ^= x >> 16;
        return x;
    }

    static inline uint64_t make_big_key(int32_t state, int32_t tok) {
        return (static_cast<uint64_t>(static_cast<uint32_t>(state)) << 32) |
               static_cast<uint64_t>(static_cast<uint32_t>(tok));
    }

    static inline uint32_t hash_u64(uint64_t k) {
        k ^= k >> 33;
        k *= 0xFF51AFD7ED558CCDULL;
        k ^= k >> 33;
        return static_cast<uint32_t>(k);
    }

    void init_root() {
        states_.push_back(State{-1, 0u, -1, -1});
        if (root_edges_.empty()) {
            root_edges_.assign(256, RootEdge{kEmptyTok, -1});
        }
        last_ = 0;
        cur_state_ = 0;
        cur_match_len_ = 0;
    }

    // --- Root transition hash table (state 0, never cloned) ---

    void grow_root_table() {
        size_t new_cap = root_edges_.empty() ? 256u : (root_edges_.size() * 2u);
        std::vector<RootEdge> next(new_cap, RootEdge{kEmptyTok, -1});
        const size_t mask = new_cap - 1u;
        for (const auto& e : root_edges_) {
            if (e.tok == kEmptyTok) continue;
            size_t idx = hash_u32(static_cast<uint32_t>(e.tok)) & mask;
            while (next[idx].tok != kEmptyTok) idx = (idx + 1u) & mask;
            next[idx] = e;
        }
        root_edges_.swap(next);
    }

    int32_t find_root_edge(int32_t tok) const {
        if (root_edges_.empty()) return -1;
        const size_t mask = root_edges_.size() - 1u;
        size_t idx = hash_u32(static_cast<uint32_t>(tok)) & mask;
        while (true) {
            const RootEdge& e = root_edges_[idx];
            if (e.tok == kEmptyTok) return -1;
            if (e.tok == tok) return e.to;
            idx = (idx + 1u) & mask;
        }
    }

    void set_root_edge(int32_t tok, int32_t to) {
        if (static_cast<size_t>(root_count_ + 1) * 2u >= root_edges_.size()) {
            grow_root_table();
        }
        const size_t mask = root_edges_.size() - 1u;
        size_t idx = hash_u32(static_cast<uint32_t>(tok)) & mask;
        while (true) {
            RootEdge& e = root_edges_[idx];
            if (e.tok == kEmptyTok) {
                e.tok = tok;
                e.to = to;
                ++root_count_;
                return;
            }
            if (e.tok == tok) {
                e.to = to;
                return;
            }
            idx = (idx + 1u) & mask;
        }
    }

    // --- High-degree non-root edge hash table (`degree > kSmallDegThreshold`) ---

    void grow_big_table() {
        size_t new_cap = big_edges_.empty() ? 256u : (big_edges_.size() * 2u);
        std::vector<BigEdge> next(new_cap, BigEdge{kEmptyKey, -1, 0});
        const size_t mask = new_cap - 1u;
        for (const auto& e : big_edges_) {
            if (e.key == kEmptyKey) continue;
            size_t idx = hash_u64(e.key) & mask;
            while (next[idx].key != kEmptyKey) idx = (idx + 1u) & mask;
            next[idx] = e;
        }
        big_edges_.swap(next);
    }

    int32_t find_big_edge_idx(int32_t state, int32_t tok) const {
        if (big_edges_.empty()) return -1;
        const uint64_t key = make_big_key(state, tok);
        const size_t mask = big_edges_.size() - 1u;
        size_t idx = hash_u64(key) & mask;
        while (true) {
            const BigEdge& e = big_edges_[idx];
            if (e.key == kEmptyKey) return -1;
            if (e.key == key) return e.edge_idx;
            idx = (idx + 1u) & mask;
        }
    }

    void insert_big_edge(int32_t state, int32_t tok, int32_t edge_idx) {
        if (static_cast<size_t>(big_count_ + 1) * 2u >= big_edges_.size()) {
            grow_big_table();
        }
        const uint64_t key = make_big_key(state, tok);
        const size_t mask = big_edges_.size() - 1u;
        size_t idx = hash_u64(key) & mask;
        while (true) {
            BigEdge& e = big_edges_[idx];
            if (e.key == kEmptyKey) {
                e.key = key;
                e.edge_idx = edge_idx;
                ++big_count_;
                return;
            }
            if (e.key == key) {
                e.edge_idx = edge_idx;
                return;
            }
            idx = (idx + 1u) & mask;
        }
    }

    void promote_to_big(int32_t state) {
        State& st = states_[static_cast<size_t>(state)];
        if (st.is_indexed()) return;
        st.set_indexed();
        int32_t e = st.head_edge;
        while (e >= 0) {
            insert_big_edge(state, edges_[static_cast<size_t>(e)].tok, e);
            e = edges_[static_cast<size_t>(e)].next;
        }
    }

    // --- Unified transition lookup & mutation ---

    int32_t find_edge(int32_t state, int32_t tok) const {
        if (state == 0) return find_root_edge(tok);
        const State& st = states_[static_cast<size_t>(state)];
        if (st.is_indexed()) {
            int32_t eidx = find_big_edge_idx(state, tok);
            return (eidx >= 0) ? edges_[static_cast<size_t>(eidx)].to : -1;
        }
        int32_t e = st.head_edge;
        while (e >= 0) {
            const Edge& ed = edges_[static_cast<size_t>(e)];
            if (ed.tok == tok) return ed.to;
            e = ed.next;
        }
        return -1;
    }

    // Add a BRAND-NEW transition (caller already verified `find_edge(state, tok) < 0`).
    void add_new_edge(int32_t state, int32_t tok, int32_t to) {
        if (state == 0) {
            set_root_edge(tok, to);
            return;
        }
        const int32_t eidx = static_cast<int32_t>(edges_.size());
        State& st = states_[static_cast<size_t>(state)];
        edges_.push_back(Edge{tok, to, st.head_edge});
        st.head_edge = eidx;
        st.inc_degree();
        if (st.is_indexed()) {
            insert_big_edge(state, tok, eidx);
        } else if (st.degree() > kSmallDegThreshold) {
            promote_to_big(state);
        }
    }

    // Update an EXISTING transition in-place (used during SAM clone redirect).
    void replace_edge(int32_t state, int32_t tok, int32_t new_to) {
        if (state == 0) {
            set_root_edge(tok, new_to);
            return;
        }
        const State& st = states_[static_cast<size_t>(state)];
        if (st.is_indexed()) {
            int32_t eidx = find_big_edge_idx(state, tok);
            if (eidx >= 0) edges_[static_cast<size_t>(eidx)].to = new_to;
            return;
        }
        int32_t e = st.head_edge;
        while (e >= 0) {
            Edge& ed = edges_[static_cast<size_t>(e)];
            if (ed.tok == tok) {
                ed.to = new_to;
                return;
            }
            e = ed.next;
        }
    }

    // Copy all outgoing edges of non-root state `src` into fresh `dst`.
    void clone_edges(int32_t src, int32_t dst) {
        int32_t e = states_[static_cast<size_t>(src)].head_edge;
        while (e >= 0) {
            // Note: read by value because add_new_edge may reallocate `edges_`!
            const int32_t tok = edges_[static_cast<size_t>(e)].tok;
            const int32_t to  = edges_[static_cast<size_t>(e)].to;
            const int32_t nxt = edges_[static_cast<size_t>(e)].next;
            add_new_edge(dst, tok, to);
            e = nxt;
        }
    }

    // Sliding-window compaction when `history_.size() >= max_tokens_`:
    // keeps the trailing half of history so RAM stays strictly bounded (< 4 MB).
    void compact_window() {
        const size_t keep = static_cast<size_t>(max_tokens_ / 2);
        if (history_.size() <= keep) return;
        std::vector<int32_t> tail(history_.end() - static_cast<std::ptrdiff_t>(keep), history_.end());
        reset();
        for (int32_t t : tail) {
            extend_internal(t);
        }
    }

    // Core O(1)-amortized online Suffix Automaton extension.
    void extend_internal(int32_t tok) {
        const int32_t pos = static_cast<int32_t>(history_.size());

        // 1. Lazy recency propagation: `prev_pos = pos - 1` is now strictly historical (< pos).
        //    Update `endpos` along suffix links of `last_` so future matches always pick the
        //    MOST RECENT occurrence while guaranteeing `states_[link[last_]].endpos < pos`!
        if (pos > 0 && last_ > 0) {
            const int32_t prev_pos = pos - 1;
            int32_t u = states_[static_cast<size_t>(last_)].link;
            int hops = 0;
            while (u > 0 && hops < kMaxRecencyHops) {
                State& ust = states_[static_cast<size_t>(u)];
                if (ust.endpos == prev_pos) break;
                ust.endpos = prev_pos;
                u = ust.link;
                ++hops;
            }
        }

        history_.push_back(tok);

        // 2. Standard Blumer / McCreight online SAM extension
        const int32_t cur = static_cast<int32_t>(states_.size());
        const uint32_t cur_len = static_cast<uint32_t>(states_[static_cast<size_t>(last_)].len() + 1) & kLenMask;
        states_.push_back(State{-1, cur_len, pos, -1});

        int32_t p = last_;
        int32_t q = -1;
        while (p != -1 && (q = find_edge(p, tok)) < 0) {
            add_new_edge(p, tok, cur);
            p = states_[static_cast<size_t>(p)].link;
        }
        if (p == -1) {
            states_[static_cast<size_t>(cur)].link = 0;
        } else {
            const int32_t p_len = states_[static_cast<size_t>(p)].len();
            if (p_len + 1 == states_[static_cast<size_t>(q)].len()) {
                states_[static_cast<size_t>(cur)].link = q;
            } else {
                const int32_t clone = static_cast<int32_t>(states_.size());
                const State q_copy = states_[static_cast<size_t>(q)];
                State cl;
                cl.link = q_copy.link;
                cl.len_meta = static_cast<uint32_t>(p_len + 1) & kLenMask;
                // Inherit historical endpos (< pos) so clone never self-matches!
                cl.endpos = q_copy.endpos;
                cl.head_edge = -1;
                states_.push_back(cl);

                clone_edges(q, clone);

                while (p != -1 && find_edge(p, tok) == q) {
                    replace_edge(p, tok, clone);
                    p = states_[static_cast<size_t>(p)].link;
                }
                states_[static_cast<size_t>(q)].link = clone;
                states_[static_cast<size_t>(cur)].link = clone;
            }
        }

        last_ = cur;
        // Fundamental SAM invariant: `link[last_]` is the exact longest proper suffix
        // of `history_[0 .. pos]` that also occurred strictly earlier in `history_[0 .. pos - 1]`!
        cur_state_ = states_[static_cast<size_t>(last_)].link;
        cur_match_len_ = (cur_state_ > 0) ? states_[static_cast<size_t>(cur_state_)].len() : 0;
    }

    int32_t max_tokens_ = kDefaultMaxTokens;
    std::vector<int32_t>  history_;
    std::vector<State>    states_;
    std::vector<Edge>     edges_;
    std::vector<RootEdge> root_edges_;
    int32_t               root_count_ = 0;
    std::vector<BigEdge>  big_edges_;
    int32_t               big_count_ = 0;

    int32_t last_ = 0;
    int32_t cur_state_ = 0;
    int32_t cur_match_len_ = 0;
    int32_t next_separator_ = -2;
};

// Hybrid Per-Slot + Optional Global Cross-Request Hot Pattern SAM Drafter.
// Combines per-slot prompt/history matching with a shared ring-bounded global SAM
// (e.g. recent OpenClaw tool schemas, JSON headers, boilerplate) at zero extra overhead.
class HybridSuffixDrafter {
public:
    explicit HybridSuffixDrafter(int32_t slot_max_tokens = SuffixAutomaton::kDefaultMaxTokens,
                                 const SuffixAutomaton* global_sam = nullptr)
        : slot_sam_(slot_max_tokens), global_sam_(global_sam) {}

    void attach_global(const SuffixAutomaton* global_sam) {
        global_sam_ = global_sam;
        mutable_global_sam_ = nullptr;
        global_cursor_ = SuffixAutomaton::Cursor{};
    }

    void attach_global(SuffixAutomaton* global_sam) {
        global_sam_ = global_sam;
        mutable_global_sam_ = global_sam;
        global_cursor_ = SuffixAutomaton::Cursor{};
    }

    // Feed a completed request / hot tool schema into a shared global Hot Pattern SAM.
    static void feed_global(SuffixAutomaton& global_sam, const int32_t* tokens, int n) {
        if (!tokens || n <= 0) return;
        global_sam.feed_separator();
        global_sam.feed(tokens, n);
    }

    static void feed_global(SuffixAutomaton& global_sam, const std::vector<int32_t>& tokens) {
        feed_global(global_sam, tokens.data(), static_cast<int>(tokens.size()));
    }

    // V9 Wave-B convenience API: feed cross-request tokens into attached mutable global SAM
    // (or lazily-created owned global SAM if none is attached).
    void add_global_tokens(const int32_t* tokens, int n) {
        if (!tokens || n <= 0) return;
        if (!mutable_global_sam_) {
            if (!owned_global_sam_) {
                owned_global_sam_ = std::make_unique<SuffixAutomaton>(SuffixAutomaton::kDefaultMaxTokens);
            }
            mutable_global_sam_ = owned_global_sam_.get();
            global_sam_ = mutable_global_sam_;
        }
        feed_global(*mutable_global_sam_, tokens, n);
    }

    void add_global_tokens(const std::vector<int32_t>& tokens) {
        add_global_tokens(tokens.data(), static_cast<int>(tokens.size()));
    }

    static void add_global_tokens(SuffixAutomaton& global_sam, const int32_t* tokens, int n) {
        feed_global(global_sam, tokens, n);
    }

    static void add_global_tokens(SuffixAutomaton& global_sam, const std::vector<int32_t>& tokens) {
        feed_global(global_sam, tokens);
    }

    void reset() {
        slot_sam_.reset();
        global_cursor_ = SuffixAutomaton::Cursor{};
    }

    void feed_one(int32_t tok) {
        slot_sam_.feed_one(tok);
        if (global_sam_) {
            global_sam_->advance_cursor(global_cursor_, tok);
        }
    }

    void feed(const int32_t* tokens, int n) {
        if (!tokens || n <= 0) return;
        slot_sam_.feed(tokens, n);
        if (global_sam_) {
            int start = 0;
            if (n >= 64) {
                global_cursor_ = SuffixAutomaton::Cursor{};
                start = n - 64;
            }
            for (int i = start; i < n; ++i) {
                global_sam_->advance_cursor(global_cursor_, tokens[i]);
            }
        }
    }

    void feed(const std::vector<int32_t>& tokens) {
        feed(tokens.data(), static_cast<int>(tokens.size()));
    }

    // Propose draft from whichever SAM (per-slot or global) yields the longer valid match
    // (per-slot wins on tie for maximum in-context accuracy).
    SamDraft propose(int max_draft = 31, int min_match_len = 3) const {
        SamDraft best = slot_sam_.propose(max_draft, min_match_len);
        if (global_sam_) {
            SamDraft g = global_sam_->propose_from_cursor(global_cursor_, max_draft, min_match_len);
            if (g.len > 0 && (best.len == 0 || g.match_len > best.match_len)) {
                return g;
            }
        }
        return best;
    }

    // V9 Wave-B clean query API:
    //   1) query(max_draft, min_match_len): query current tip (alias for propose).
    //   2) query(tail_tokens, tail_len, max_draft, min_match_len): non-mutating cursor query
    //      across both slot_sam_ and global_sam_ (ideal for speculative lookahead / rollback!).
    SamDraft query(int max_draft = 31, int min_match_len = 3) const {
        return propose(max_draft, min_match_len);
    }

    SamDraft query(const int32_t* tail_tokens, int tail_len,
                   int max_draft = 31, int min_match_len = 3) const {
        if (!tail_tokens || tail_len <= 0) return propose(max_draft, min_match_len);
        const int start = (tail_len > 64) ? (tail_len - 64) : 0;
        SuffixAutomaton::Cursor sc{};
        for (int i = start; i < tail_len; ++i) {
            slot_sam_.advance_cursor(sc, tail_tokens[i]);
        }
        SamDraft best = slot_sam_.propose_from_cursor(sc, max_draft, min_match_len);
        if (global_sam_) {
            SuffixAutomaton::Cursor gc{};
            for (int i = start; i < tail_len; ++i) {
                global_sam_->advance_cursor(gc, tail_tokens[i]);
            }
            SamDraft g = global_sam_->propose_from_cursor(gc, max_draft, min_match_len);
            if (g.len > 0 && (best.len == 0 || g.match_len > best.match_len)) {
                return g;
            }
        }
        return best;
    }

    SamDraft query(const std::vector<int32_t>& tail_tokens,
                   int max_draft = 31, int min_match_len = 3) const {
        return query(tail_tokens.data(), static_cast<int>(tail_tokens.size()), max_draft, min_match_len);
    }

    const SuffixAutomaton& slot_sam() const { return slot_sam_; }
    SuffixAutomaton& slot_sam() { return slot_sam_; }
    const SuffixAutomaton* global_sam() const { return global_sam_; }

private:
    SuffixAutomaton slot_sam_;
    const SuffixAutomaton* global_sam_ = nullptr;
    SuffixAutomaton* mutable_global_sam_ = nullptr;
    std::unique_ptr<SuffixAutomaton> owned_global_sam_;
    SuffixAutomaton::Cursor global_cursor_;
};

} // namespace chonk

#include "../src/suffix_automaton.hpp"

#include <chrono>
#include <cstdio>
#include <cstdint>
#include <vector>

using namespace chonk;

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond); \
            return 1;                                                              \
        }                                                                          \
    } while (0)

// Exact O(N^2) brute-force oracle for longest earlier suffix match at tip `n - 1`.
static std::pair<int, int> brute_force_longest_suffix(const std::vector<int32_t>& h) {
    const int n = static_cast<int>(h.size());
    if (n < 2) return {0, -1};
    int best_len = 0;
    int best_end = -1;
    // Scan from most recent earlier end position backwards so ties prefer newest endpos
    for (int e = n - 2; e >= 0; --e) {
        int l = 0;
        while (e - l >= 0 && h[static_cast<size_t>(e - l)] == h[static_cast<size_t>(n - 1 - l)]) {
            ++l;
        }
        if (l > best_len) {
            best_len = l;
            best_end = e;
        }
    }
    return {best_len, best_end};
}

int main() {
    // -----------------------------------------------------------------------
    // Test 1: Exactness on repeated code/JSON/SQL/tool-call patterns,
    //         zero self-match, adaptive draft length, and recency preference
    // -----------------------------------------------------------------------
    {
        SuffixAutomaton sam;

        // 1a. Purely novel tokens must NEVER self-match!
        std::vector<int32_t> novel;
        for (int32_t i = 1000; i < 1050; ++i) novel.push_back(i);
        sam.feed(novel);
        auto d_novel = sam.propose(8, 3);
        CHECK(d_novel.len == 0 && d_novel.match_len == 0);
        CHECK(sam.current_match_len() == 0);

        // 1b. Repeated OpenClaw JSON tool-call pattern + adaptive draft length (3 -> 3, 4..5 -> 6, >=6 -> 8)
        // Pattern: [2001..2008] followed by continuation [3001..3010]
        sam.reset();
        std::vector<int32_t> prompt = {
            9, 2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008,
            3001, 3002, 3003, 3004, 3005, 3006, 3007, 3008, 3009, 3010,
            9999, 9998, 9997
        };
        sam.feed(prompt);

        // Feed 2 matching tokens (< min_match_len = 3) -> empty draft
        sam.feed_one(2001);
        sam.feed_one(2002);
        CHECK(sam.propose(8, 3).len == 0);

        // Feed 3rd token (match_len == 3) -> adaptive length caps at 3 tokens!
        sam.feed_one(2003);
        auto d3 = sam.propose(8, 3);
        CHECK(d3.match_len == 3);
        CHECK(d3.len == 3);
        CHECK(d3.tokens[0] == 2004 && d3.tokens[1] == 2005 && d3.tokens[2] == 2006);

        // Feed 4th & 5th tokens (match_len == 4, 5) -> adaptive length caps at 6 tokens!
        sam.feed_one(2004);
        auto d4 = sam.propose(8, 3);
        CHECK(d4.match_len == 4 && d4.len == 6);
        CHECK(d4.tokens[0] == 2005 && d4.tokens[4] == 3001);

        sam.feed_one(2005);
        auto d5 = sam.propose(8, 3);
        CHECK(d5.match_len == 5 && d5.len == 6);
        CHECK(d5.tokens[0] == 2006 && d5.tokens[4] == 3002);

        // Feed 6th..8th tokens (match_len >= 6) -> adaptive length reaches full max_draft = 8!
        sam.feed_one(2006);
        sam.feed_one(2007);
        sam.feed_one(2008);
        auto d8 = sam.propose(8, 3);
        CHECK(d8.match_len == 8);
        CHECK(d8.len == 8);
        for (int i = 0; i < 8; ++i) {
            CHECK(d8.tokens[i] == 3001 + i);
        }

        // 1c. Recency preference: older SQL clause vs newer edited SQL clause
        sam.reset();
        std::vector<int32_t> sql_hist = {
            // Older occurrence: SELECT id, name FROM -> users WHERE active
            4001, 4002, 4003, 4004, 5001, 5002, 5003, 5004,
            // Separator noise
            8801, 8802, 8803,
            // Newer occurrence: SELECT id, name FROM -> accounts ORDER BY created_at
            4001, 4002, 4003, 4004, 6001, 6002, 6003, 6004,
            // More noise
            8804, 8805, 8806,
            // Now model starts emitting: SELECT id, name FROM
            4001, 4002, 4003, 4004
        };
        sam.feed(sql_hist);
        auto d_rec = sam.propose(8, 3);
        CHECK(d_rec.match_len == 4);
        CHECK(d_rec.len == 6); // adaptive cap for match_len=4 is 6 (6001..6004, 8804, 8805)
        CHECK(d_rec.tokens[0] == 6001 && d_rec.tokens[1] == 6002 &&
              d_rec.tokens[2] == 6003 && d_rec.tokens[3] == 6004);

        std::printf("[PASS] Test 1: Exactness, zero self-match, adaptive length (3/6/8) & recency preference\n");
    }

    // -----------------------------------------------------------------------
    // Test 2: Variable-length suffix fallback along `link` pointers
    //         (10-token match fails at token 11 -> backs off to 4-token match!)
    // -----------------------------------------------------------------------
    {
        SuffixAutomaton sam;

        // Pattern 1 (10 tokens + W1 + tail1): [100..109, 777, 701..705]
        std::vector<int32_t> pat1 = {
            100, 101, 102, 103, 104, 105, 106, 107, 108, 109,
            777, 701, 702, 703, 704, 705
        };
        // Pattern 2 (last 3 tokens of pat1 + W2 + tail2): [107, 108, 109, 888, 801..806]
        std::vector<int32_t> pat2 = {
            107, 108, 109, 888, 801, 802, 803, 804, 805, 806
        };

        sam.feed(pat1);
        sam.feed_one(9001);
        sam.feed_one(9002);
        sam.feed(pat2);
        sam.feed_one(9003);
        sam.feed_one(9004);

        // Emit the 10-token prefix [100..109]
        for (int32_t t = 100; t <= 109; ++t) sam.feed_one(t);
        auto d10 = sam.propose(8, 3);
        CHECK(d10.match_len == 10);
        CHECK(d10.len >= 6);
        CHECK(d10.tokens[0] == 777 && d10.tokens[1] == 701 && d10.tokens[2] == 702);

        // Token 11 diverges! Model rejects 777 and emits 888 instead ->
        // must back off along suffix link from 10-token match to 4-token match [107, 108, 109, 888]!
        sam.feed_one(888);
        auto d4 = sam.propose(8, 3);
        CHECK(d4.match_len == 4);
        CHECK(d4.len == 6); // adaptive cap for match_len=4 is 6
        CHECK(d4.tokens[0] == 801 && d4.tokens[1] == 802 &&
              d4.tokens[2] == 803 && d4.tokens[3] == 804 && d4.tokens[4] == 805);

        // Also test the exact same 10 -> 4 backoff via read-only Cursor (global SAM path)!
        SuffixAutomaton sam_ro;
        sam_ro.feed(pat1);
        sam_ro.feed_separator();
        sam_ro.feed(pat2);
        SuffixAutomaton::Cursor cur;
        for (int32_t t = 100; t <= 109; ++t) sam_ro.advance_cursor(cur, t);
        CHECK(cur.match_len == 10);
        sam_ro.advance_cursor(cur, 888);
        CHECK(cur.match_len == 4);
        auto dc = sam_ro.propose_from_cursor(cur, 8, 3);
        CHECK(dc.match_len == 4 && dc.len == 6);
        CHECK(dc.tokens[0] == 801 && dc.tokens[4] == 805);

        std::printf("[PASS] Test 2: Variable-length suffix fallback (10-tok mismatch -> 4-tok link backoff)\n");
    }

    // -----------------------------------------------------------------------
    // Test 3: Brute-force O(N^2) oracle equivalence torture test (500 tokens, heavy cloning)
    // -----------------------------------------------------------------------
    {
        SuffixAutomaton sam;
        std::vector<int32_t> seq;
        seq.reserve(500);

        uint64_t rng = 0xCAFEBABE12345678ULL;
        auto next_tok = [&]() -> int32_t {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            // Small alphabet (6 tokens) forces massive state cloning & suffix link chains!
            return static_cast<int32_t>(100 + (rng % 6u));
        };

        for (int step = 0; step < 500; ++step) {
            int32_t t = next_tok();
            seq.push_back(t);
            sam.feed_one(t);

            auto [exp_len, exp_end] = brute_force_longest_suffix(seq);
            CHECK(sam.current_match_len() == exp_len);

            auto d = sam.propose(8, 3);
            if (exp_len < 3) {
                CHECK(d.len == 0);
            } else {
                CHECK(d.match_len == exp_len);
                CHECK(d.len > 0);
                // Verify drafted tokens match an ACTUAL historical suffix occurrence of length `exp_len`!
                // (Specifically, verify the occurrence in `seq` that matches `seq[end - exp_len + 1 .. end]`
                // followed by `d.tokens[0 .. d.len - 1]` exists strictly before `step`!)
                bool found_valid_occ = false;
                for (int e = step - 1; e >= exp_len - 1; --e) {
                    bool ok = true;
                    for (int k = 0; k < exp_len; ++k) {
                        if (seq[static_cast<size_t>(e - k)] != seq[static_cast<size_t>(step - k)]) {
                            ok = false;
                            break;
                        }
                    }
                    if (!ok) continue;
                    if (e + d.len <= step) {
                        bool cont_ok = true;
                        for (int k = 0; k < d.len; ++k) {
                            if (seq[static_cast<size_t>(e + 1 + k)] != d.tokens[k]) {
                                cont_ok = false;
                                break;
                            }
                        }
                        if (cont_ok) {
                            found_valid_occ = true;
                            break;
                        }
                    }
                }
                CHECK(found_valid_occ);
            }
        }
        std::printf("[PASS] Test 3: Brute-force oracle exact match_len & continuation equivalence over 500 heavy-clone steps\n");
    }

    // -----------------------------------------------------------------------
    // Test 4: Global cross-request Hot Pattern SAM + separator isolation + reset() reuse
    // -----------------------------------------------------------------------
    {
        SuffixAutomaton global_sam(8192);
        std::vector<int32_t> tool_schema = {
            501, 502, 503, 504, 505, 506, 507, 508, 509, 510, 511, 512
        };
        std::vector<int32_t> second_req = {
            601, 602, 603, 604, 605, 606
        };
        HybridSuffixDrafter::feed_global(global_sam, tool_schema);
        HybridSuffixDrafter::feed_global(global_sam, second_req);

        HybridSuffixDrafter drafter(4096, &global_sam);
        // Cold new request starts generating tool_schema prefix [501..506]
        for (int32_t t = 501; t <= 506; ++t) drafter.feed_one(t);
        auto dg = drafter.propose(8, 3);
        CHECK(dg.match_len == 6);
        CHECK(dg.len == 6); // stops cleanly before separator (507..512 = 6 tokens, NOT bleeding into 601!)
        for (int i = 0; i < 6; ++i) CHECK(dg.tokens[i] == 507 + i);

        // Verify reset() reuses capacity without growing
        size_t cap_before = drafter.slot_sam().memory_bytes();
        drafter.reset();
        CHECK(drafter.slot_sam().size() == 0);
        CHECK(drafter.slot_sam().memory_bytes() == cap_before);

        // Verify sliding-window compaction at max_tokens=256 preserves exact suffix matching & bounded RAM
        SuffixAutomaton small_sam(256);
        for (int32_t i = 0; i < 600; ++i) {
            small_sam.feed_one(1000 + (i % 50));
        }
        CHECK(small_sam.size() <= 256);
        // Feed a fresh repeated pattern after compaction and confirm exact continuation
        for (int32_t t = 7001; t <= 7012; ++t) small_sam.feed_one(t);
        small_sam.feed_one(9999);
        for (int32_t t = 7001; t <= 7006; ++t) small_sam.feed_one(t);
        auto dc_comp = small_sam.propose(6, 3);
        CHECK(dc_comp.match_len == 6 && dc_comp.len == 6);
        for (int i = 0; i < 6; ++i) CHECK(dc_comp.tokens[i] == 7007 + i);

        std::printf("[PASS] Test 4: Global Hot Pattern SAM (cross-request hit, separator isolation, reset & compaction)\n");
    }

    // -----------------------------------------------------------------------
    // Test 5: Performance & Memory Benchmarks
    //         - 8,192-token prompt index (< 1.5 ms target, < 2.0 ms hard check)
    //         - 1,000 incremental feed_one + propose decode steps (< 5 us/step)
    //         - 65,536-token memory footprint (< 4 MB!)
    // -----------------------------------------------------------------------
    {
        // Build a realistic 8,192-token code + JSON + multi-turn prompt (mix of idioms & unique tokens)
        std::vector<int32_t> prompt_8k;
        prompt_8k.reserve(8192);
        uint64_t rng = 0x123456789ABCDEF0ULL;
        auto rand_u32 = [&]() -> uint32_t {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            return static_cast<uint32_t>(rng);
        };

        // 40 reusable code/JSON phrases (12..24 tokens each) interleaved with unique identifiers
        std::vector<std::vector<int32_t>> idioms(40);
        for (size_t i = 0; i < idioms.size(); ++i) {
            size_t len = 12 + (i % 13);
            idioms[i].resize(len);
            for (size_t j = 0; j < len; ++j) {
                idioms[i][j] = static_cast<int32_t>(1000 + (rand_u32() % 4096u));
            }
        }
        while (prompt_8k.size() < 8192) {
            if ((rand_u32() & 3u) == 0u) {
                const auto& ph = idioms[rand_u32() % idioms.size()];
                for (int32_t t : ph) {
                    if (prompt_8k.size() < 8192) prompt_8k.push_back(t);
                }
            } else {
                // Zipf-like token distribution over Tekken vocab
                uint32_t r = rand_u32();
                int32_t tok = (r & 1u) ? static_cast<int32_t>(1000 + (r % 512u))
                                       : static_cast<int32_t>(2000 + (r % 32768u));
                prompt_8k.push_back(tok);
            }
        }

        // Warm up capacity once (steady-state serving slot reuse)
        SuffixAutomaton sam(65536);
        sam.feed(prompt_8k);
        sam.reset();

        auto t0 = std::chrono::steady_clock::now();
        sam.feed(prompt_8k);
        auto t1 = std::chrono::steady_clock::now();
        double index_8k_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        // 1,000 incremental feed_one + propose steps (simulating decode on repeating + novel tokens)
        std::vector<int32_t> decode_stream;
        decode_stream.reserve(1000);
        while (decode_stream.size() < 1000) {
            const auto& ph = idioms[rand_u32() % idioms.size()];
            for (int32_t t : ph) {
                if (decode_stream.size() < 1000) decode_stream.push_back(t);
            }
            for (int k = 0; k < 5 && decode_stream.size() < 1000; ++k) {
                decode_stream.push_back(static_cast<int32_t>(50000 + (rand_u32() % 20000u)));
            }
        }

        int hits = 0;
        int total_drafted = 0;
        auto d0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 1000; ++i) {
            sam.feed_one(decode_stream[static_cast<size_t>(i)]);
            SamDraft dr = sam.propose(8, 3);
            if (dr.len > 0) {
                ++hits;
                total_drafted += dr.len;
            }
        }
        auto d1 = std::chrono::steady_clock::now();
        double decode_total_us = std::chrono::duration<double, std::micro>(d1 - d0).count();
        double us_per_step = decode_total_us / 1000.0;

        // Also check 65,536-token memory footprint!
        SuffixAutomaton sam_64k(65536);
        std::vector<int32_t> prompt_64k;
        prompt_64k.reserve(65536);
        for (int i = 0; i < 65536; ++i) {
            prompt_64k.push_back(prompt_8k[static_cast<size_t>(i) % prompt_8k.size()] +
                                 static_cast<int32_t>((i / 8192) * 17));
        }
        auto m0 = std::chrono::steady_clock::now();
        sam_64k.feed(prompt_64k);
        auto m1 = std::chrono::steady_clock::now();
        double index_64k_ms = std::chrono::duration<double, std::milli>(m1 - m0).count();
        double mem_64k_mb = static_cast<double>(sam_64k.memory_bytes()) / (1024.0 * 1024.0);
        double mem_8k_mb = static_cast<double>(sam.memory_bytes()) / (1024.0 * 1024.0);

        std::printf("[BENCH] 8,192-tok prompt index: %.3f ms (states=%d, edges=%d, mem=%.2f MB)\n",
                    index_8k_ms, sam.num_states(), sam.num_edges(), mem_8k_mb);
        std::printf("[BENCH] 1,000 decode feed_one+propose: %.3f us/step (hits=%d/1000, avg_draft=%.2f tok)\n",
                    us_per_step, hits, hits > 0 ? static_cast<double>(total_drafted) / hits : 0.0);
        std::printf("[BENCH] 65,536-tok full capacity: %.2f ms index, states=%d, edges=%d, mem=%.2f MB\n",
                    index_64k_ms, sam_64k.num_states(), sam_64k.num_edges(), mem_64k_mb);

        CHECK(index_8k_ms < 1.5);
        CHECK(us_per_step < 5.0);
        CHECK(mem_64k_mb < 4.0); // strictly < 4 MB even at 65,536 tokens!
        CHECK(hits > 500);
        std::printf("[PASS] Test 5: Speed (< 1.5 ms index, < 5 us/step) & compact memory (< 4 MB @ 65K)\n");
    }

    std::printf("ALL SUFFIX AUTOMATON (sa_spec) TESTS PASSED!\n");
    return 0;
}

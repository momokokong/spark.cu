#pragma once

// =============================================================================
// spark.cu v8 — Grace ARMv9 Cortex-X925 P-Core Pinning & RT Priority Helper
// =============================================================================
// Header-only C++17 in `namespace chonk` (zero external dependencies; clean
// zero-op on macOS / non-Linux).
//
// Auto-detects NVIDIA DGX Spark GB10 P-cores (10x Cortex-X925, typically CPUs
// 5..9 and 15..19) strictly within the process's allowed `sched_getaffinity`
// mask via:
//   1. Primary: `/sys/devices/system/cpu/cpu*/regs/identification/midr_el1`
//      matching ARM Cortex-X925 (implementer `0x41`, part `0xd85`) or other
//      heterogeneous ARM P-cores (`0xd82` X4, `0xd4e` X3, `0xd48` X2, `0xd44` X1,
//      `0xd4f` Neoverse V2) when paired with lower-tier E-cores (`0xd87` A725, etc.).
//   2. Fallback: `/sys/devices/system/cpu/cpu*/cpufreq/cpuinfo_max_freq`
//      selecting the top frequency tier (>= 95% of max_khz when spread >= 2%).
//
// Provides `pin_thread_to_pcores()`, `pin_thread_to_http_pcores()`, and
// `set_realtime_priority_if_allowed()` for GPU dispatch & HTTP/scheduler threads.
// =============================================================================

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#include <sys/resource.h>
#endif

namespace chonk {

// ARM MIDR_EL1 constants (Implementer 0x41 = ARM Ltd.)
static constexpr uint32_t kArmImplementer       = 0x41u;
static constexpr uint32_t kMidrPartCortexX925   = 0xd85u; // Grace GB10 P-core
static constexpr uint32_t kMidrPartCortexA725   = 0xd87u; // Grace GB10 E-core

// Format logical CPU indices into compact Linux cpulist syntax (e.g. "5-9,15-19").
inline std::string format_cpu_list(const std::vector<int>& cpus) {
    if (cpus.empty()) return "";
    std::vector<int> sorted = cpus;
    std::sort(sorted.begin(), sorted.end());
    sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());

    std::string out;
    size_t i = 0u;
    while (i < sorted.size()) {
        const int start = sorted[i];
        int end = start;
        while (i + 1u < sorted.size() && sorted[i + 1u] == end + 1) {
            ++i;
            end = sorted[i];
        }
        if (!out.empty()) out.push_back(',');
        out += std::to_string(start);
        if (end > start) {
            out.push_back('-');
            out += std::to_string(end);
        }
        ++i;
    }
    return out;
}

struct CpuTopology {
    bool             heterogeneous     = false;
    bool             detected_via_midr = false;
    uint32_t         pcore_part_num    = 0u;
    uint32_t         max_khz           = 0u;
    uint32_t         min_khz           = 0u;
    std::vector<int> pcores;
    std::vector<int> ecores;

    std::string summary() const {
        if (!heterogeneous || pcores.empty()) {
            return "homogeneous";
        }
        std::string out = std::to_string(pcores.size()) + "x P-cores [" + format_cpu_list(pcores) + "]";
        if (detected_via_midr && pcore_part_num == kMidrPartCortexX925) {
            out += " (Cortex-X925 0xd85)";
        } else if (detected_via_midr && pcore_part_num != 0u) {
            char part_buf[32];
            std::snprintf(part_buf, sizeof(part_buf), " (MIDR part 0x%03x)", pcore_part_num);
            out += part_buf;
        }
        if (max_khz > 0u) {
            char ghz_buf[32];
            std::snprintf(ghz_buf, sizeof(ghz_buf), " @ %.2fGHz", static_cast<double>(max_khz) / 1e6);
            out += ghz_buf;
        }
        return out;
    }
};

namespace detail {

inline bool is_known_arm_pcore_part(uint32_t part) noexcept {
    switch (part) {
        case 0xd85u: // Cortex-X925 (NVIDIA GB10 Grace)
        case 0xd82u: // Cortex-X4
        case 0xd4eu: // Cortex-X3
        case 0xd48u: // Cortex-X2
        case 0xd44u: // Cortex-X1
        case 0xd4cu: // Cortex-X1C
        case 0xd4fu: // Neoverse V2
        case 0xd84u: // Neoverse V3
            return true;
        default:
            return false;
    }
}

#ifdef __linux__
inline bool read_sysfs_hex_u64(const char* path, uint64_t& out) {
    FILE* f = std::fopen(path, "r");
    if (!f) return false;
    unsigned long long val = 0ull;
    const int n = std::fscanf(f, "%llx", &val);
    std::fclose(f);
    if (n != 1) return false;
    out = static_cast<uint64_t>(val);
    return true;
}

inline bool read_sysfs_dec_u32(const char* path, uint32_t& out) {
    FILE* f = std::fopen(path, "r");
    if (!f) return false;
    unsigned long val = 0ul;
    const int n = std::fscanf(f, "%lu", &val);
    std::fclose(f);
    if (n != 1 || val == 0ul || val > 0xFFFFFFFFul) return false;
    out = static_cast<uint32_t>(val);
    return true;
}
#endif

} // namespace detail

// Auto-detect Grace GB10 / big.LITTLE P-cores within the process's allowed CPU set.
inline CpuTopology detect_pcores() {
    CpuTopology topo{};
#ifdef __linux__
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) {
        return topo;
    }

    // Collect optional cpufreq stats for summary & fallback
    std::vector<std::pair<int, uint32_t>> freqs;
    freqs.reserve(64u);
    for (int c = 0; c < CPU_SETSIZE; ++c) {
        if (!CPU_ISSET(c, &allowed)) continue;
        char path[128];
        std::snprintf(path, sizeof(path),
                      "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", c);
        uint32_t khz = 0u;
        if (detail::read_sysfs_dec_u32(path, khz)) {
            freqs.emplace_back(c, khz);
            if (topo.min_khz == 0u || khz < topo.min_khz) topo.min_khz = khz;
            if (khz > topo.max_khz) topo.max_khz = khz;
        }
    }

    // 1. Primary: MIDR_EL1 identification (exact Cortex-X925 0xd85 detection on GB10)
    std::vector<int> midr_pcores;
    std::vector<int> midr_ecores;
    uint32_t detected_part = 0u;
    size_t midr_seen = 0u;
    for (int c = 0; c < CPU_SETSIZE; ++c) {
        if (!CPU_ISSET(c, &allowed)) continue;
        char path[128];
        std::snprintf(path, sizeof(path),
                      "/sys/devices/system/cpu/cpu%d/regs/identification/midr_el1", c);
        uint64_t midr = 0ull;
        if (!detail::read_sysfs_hex_u64(path, midr)) continue;
        ++midr_seen;
        const uint32_t impl = static_cast<uint32_t>((midr >> 24) & 0xFFu);
        const uint32_t part = static_cast<uint32_t>((midr >> 4) & 0xFFFu);
        if (impl == kArmImplementer && detail::is_known_arm_pcore_part(part)) {
            midr_pcores.push_back(c);
            if (detected_part == 0u || part == kMidrPartCortexX925) {
                detected_part = part;
            }
        } else {
            midr_ecores.push_back(c);
        }
    }

    if (midr_seen >= 2u && !midr_pcores.empty() && !midr_ecores.empty()) {
        topo.heterogeneous     = true;
        topo.detected_via_midr = true;
        topo.pcore_part_num    = detected_part;
        topo.pcores            = std::move(midr_pcores);
        topo.ecores            = std::move(midr_ecores);
        return topo;
    }

    // 2. Fallback: cpufreq frequency tiers (>= 2% spread, P-core >= 95% of max_khz)
    if (freqs.size() < 2u || topo.max_khz == 0u) {
        return topo;
    }
    if (static_cast<uint64_t>(topo.max_khz - topo.min_khz) * 100ull <
        static_cast<uint64_t>(topo.max_khz) * 2ull) {
        return topo;
    }
    const uint64_t thresh_khz = (static_cast<uint64_t>(topo.max_khz) * 95ull) / 100ull;
    std::vector<int> f_pcores;
    std::vector<int> f_ecores;
    for (const auto& kv : freqs) {
        if (static_cast<uint64_t>(kv.second) >= thresh_khz) {
            f_pcores.push_back(kv.first);
        } else {
            f_ecores.push_back(kv.first);
        }
    }
    if (!f_pcores.empty() && !f_ecores.empty()) {
        topo.heterogeneous = true;
        topo.pcores        = std::move(f_pcores);
        topo.ecores        = std::move(f_ecores);
    }
#endif
    return topo;
}

// Cached process-wide P-core topology (computed once per process).
inline const CpuTopology& cached_pcore_topology() {
    static const CpuTopology topo = detect_pcores();
    return topo;
}

// Pin calling thread to a specific list of logical CPUs (zero-op on macOS/non-Linux).
inline bool pin_thread_to_cpus(const std::vector<int>& cpus) {
#ifdef __linux__
    if (cpus.empty()) return false;
    cpu_set_t set;
    CPU_ZERO(&set);
    int count = 0;
    for (int cpu : cpus) {
        if (cpu >= 0 && cpu < CPU_SETSIZE) {
            CPU_SET(cpu, &set);
            ++count;
        }
    }
    if (count == 0) return false;
    return pthread_setaffinity_np(pthread_self(), sizeof(set), &set) == 0;
#else
    (void)cpus;
    return false;
#endif
}

// Pin calling thread to a single dedicated logical CPU (zero-op on macOS/non-Linux).
inline bool pin_thread_to_single_cpu(int cpu) {
#ifdef __linux__
    if (cpu < 0 || cpu >= CPU_SETSIZE) return false;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    return pthread_setaffinity_np(pthread_self(), sizeof(set), &set) == 0;
#else
    (void)cpu;
    return false;
#endif
}

// Pin calling thread to Grace Cortex-X925 P-cores.
//   - dedicated_pcore_index >= 0: pin to single P-core `pcores[idx % pcores.size()]`
//     (e.g., `dedicated_pcore_index = 0` for the GPU dispatch / scheduler thread).
//   - dedicated_pcore_index < 0:  pin to the full P-core mask.
// Zero-op returning false on macOS / non-Linux or homogeneous systems.
inline bool pin_thread_to_pcores(int dedicated_pcore_index = -1) {
#ifdef __linux__
    const CpuTopology& topo = cached_pcore_topology();
    if (!topo.heterogeneous || topo.pcores.empty()) return false;
    if (dedicated_pcore_index >= 0) {
        const size_t idx = static_cast<size_t>(dedicated_pcore_index) % topo.pcores.size();
        return pin_thread_to_single_cpu(topo.pcores[idx]);
    }
    return pin_thread_to_cpus(topo.pcores);
#else
    (void)dedicated_pcore_index;
    return false;
#endif
}

// Pin HTTP / SSE / worker threads to P-cores [1..N-1], leaving P-core 0 dedicated
// to the GPU dispatch / scheduler loop.
inline bool pin_thread_to_http_pcores() {
#ifdef __linux__
    const CpuTopology& topo = cached_pcore_topology();
    if (!topo.heterogeneous || topo.pcores.empty()) return false;
    if (topo.pcores.size() == 1u) {
        return pin_thread_to_single_cpu(topo.pcores[0]);
    }
    std::vector<int> http_cpus(topo.pcores.begin() + 1, topo.pcores.end());
    return pin_thread_to_cpus(http_cpus);
#else
    return false;
#endif
}

// Elevate the calling thread's scheduling priority if permitted by OS capabilities.
// Tries SCHED_FIFO first, then nice(-5) as an unprivileged/CAP_SYS_NICE fallback.
// Never throws or aborts if permissions are restricted; zero-op on macOS/non-Linux.
inline bool set_realtime_priority_if_allowed(int fifo_priority = 10) {
#ifdef __linux__
    const int pmin = sched_get_priority_min(SCHED_FIFO);
    const int pmax = sched_get_priority_max(SCHED_FIFO);
    if (pmin >= 0 && pmax >= pmin) {
        sched_param sp{};
        sp.sched_priority = std::max(pmin, std::min(pmax, fifo_priority));
        if (pthread_setschedparam(pthread_self(), SCHED_FIFO, &sp) == 0) {
            return true;
        }
    }
    // Fallback: mild negative nice value if allowed (e.g., RLIMIT_NICE set).
    if (::setpriority(PRIO_PROCESS, 0, -5) == 0) {
        return true;
    }
    return false;
#else
    (void)fifo_priority;
    return false;
#endif
}

} // namespace chonk

#pragma once

// =============================================================================
// spark.cu v8 — Zero-`-lcuda` CUDA VMM Demand-Paged GPU Memory Slab
// =============================================================================
// Reserves a contiguous virtual address (VA) range upfront so CUDA Graphs can
// bind stable device pointers at startup, while committing physical 2 MiB-aligned
// GPU memory granules ONLY on demand via `ensure_committed(needed_bytes)`.
//
// Properties:
//   - Header-only C++17 inside `namespace chonk`, ZERO `-lcuda` link dependency:
//     dynamically resolves all Driver API symbols via
//     `cudaGetDriverEntryPointByVersion(..., 12000u, cudaEnableDefault, &status)`
//     (verified on NVIDIA DGX Spark GB10 sm_121a CUDA 13.0).
//   - Lock-free O(1) steady-state fast path in `ensure_committed()` (single
//     atomic acquire load + branch).
//   - Zero uninitialized reads: newly mapped granules are zeroed via
//     `cudaMemsetAsync` / `cudaMemset`, with full transactional rollback on OOM.
//   - Clean fallback to `cudaMalloc` + `cudaMemset` if VMM is disabled
//     (`CHONK_DISABLE_VMM=1`), unsupported, or if `reserve_bytes < granule_bytes`.
// =============================================================================

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

namespace chonk {

namespace detail {

// Use Driver API version 12000 (not CUDA_VERSION) for portability across native
// CUDA 13.0 and forward-compat drivers without linking `-lcuda`.
static constexpr unsigned int kVmmDriverApiVersion = 12000u;

struct VmmDriverApi {
    using FnCuDeviceGet                   = CUresult(CUDAAPI*)(CUdevice*, int);
    using FnCuDeviceGetAttribute          = CUresult(CUDAAPI*)(int*, CUdevice_attribute, CUdevice);
    using FnCuMemGetAllocationGranularity = CUresult(CUDAAPI*)(size_t*, const CUmemAllocationProp*, CUmemAllocationGranularity_flags);
    using FnCuMemAddressReserve           = CUresult(CUDAAPI*)(CUdeviceptr*, size_t, size_t, CUdeviceptr, unsigned long long);
    using FnCuMemAddressFree              = CUresult(CUDAAPI*)(CUdeviceptr, size_t);
    using FnCuMemCreate                   = CUresult(CUDAAPI*)(CUmemGenericAllocationHandle*, size_t, const CUmemAllocationProp*, unsigned long long);
    using FnCuMemRelease                  = CUresult(CUDAAPI*)(CUmemGenericAllocationHandle);
    using FnCuMemMap                      = CUresult(CUDAAPI*)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long);
    using FnCuMemUnmap                    = CUresult(CUDAAPI*)(CUdeviceptr, size_t);
    using FnCuMemSetAccess                = CUresult(CUDAAPI*)(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t);

    FnCuDeviceGet                   cuDeviceGet                   = nullptr;
    FnCuDeviceGetAttribute          cuDeviceGetAttribute          = nullptr;
    FnCuMemGetAllocationGranularity cuMemGetAllocationGranularity = nullptr;
    FnCuMemAddressReserve           cuMemAddressReserve           = nullptr;
    FnCuMemAddressFree              cuMemAddressFree              = nullptr;
    FnCuMemCreate                   cuMemCreate                   = nullptr;
    FnCuMemRelease                  cuMemRelease                  = nullptr;
    FnCuMemMap                      cuMemMap                      = nullptr;
    FnCuMemUnmap                    cuMemUnmap                    = nullptr;
    FnCuMemSetAccess                cuMemSetAccess                = nullptr;
    bool                            loaded                        = false;

    template <typename FnPtr>
    static bool load_symbol(const char* name, FnPtr& out) {
        void* fn = nullptr;
        cudaDriverEntryPointQueryResult status = cudaDriverEntryPointSymbolNotFound;
        const cudaError_t err = cudaGetDriverEntryPointByVersion(
            name, &fn, kVmmDriverApiVersion, cudaEnableDefault, &status);
        if (err != cudaSuccess || status != cudaDriverEntryPointSuccess || fn == nullptr) {
            out = nullptr;
            return false;
        }
        out = reinterpret_cast<FnPtr>(fn);
        return true;
    }

    static const VmmDriverApi& instance() {
        static VmmDriverApi api{};
        static std::once_flag once;
        std::call_once(once, []() {
            api.loaded =
                load_symbol("cuDeviceGet",                   api.cuDeviceGet) &&
                load_symbol("cuDeviceGetAttribute",          api.cuDeviceGetAttribute) &&
                load_symbol("cuMemGetAllocationGranularity", api.cuMemGetAllocationGranularity) &&
                load_symbol("cuMemAddressReserve",           api.cuMemAddressReserve) &&
                load_symbol("cuMemAddressFree",              api.cuMemAddressFree) &&
                load_symbol("cuMemCreate",                   api.cuMemCreate) &&
                load_symbol("cuMemRelease",                  api.cuMemRelease) &&
                load_symbol("cuMemMap",                      api.cuMemMap) &&
                load_symbol("cuMemUnmap",                    api.cuMemUnmap) &&
                load_symbol("cuMemSetAccess",                api.cuMemSetAccess);
        });
        return api;
    }
};

inline bool vmm_disabled_by_env() {
    const char* env = std::getenv("CHONK_DISABLE_VMM");
    return env != nullptr && env[0] != '\0' && std::strcmp(env, "0") != 0;
}

inline size_t vmm_align_up(size_t value, size_t alignment) {
    if (alignment <= 1u) return value;
    const size_t rem = value % alignment;
    return (rem == 0u) ? value : (value + (alignment - rem));
}

inline bool vmm_ensure_device_context(int device) {
    int cur = -1;
    if (cudaGetDevice(&cur) != cudaSuccess || cur != device) {
        if (cudaSetDevice(device) != cudaSuccess) return false;
    }
    // Materialize the CUDA primary context before invoking Driver API entry points.
    (void)cudaFree(nullptr);
    return true;
}

} // namespace detail

class VmmSlab {
public:
    static constexpr size_t kDefaultGranuleBytes = 2ULL << 20; // 2 MiB demand-page granule

    VmmSlab() = default;
    ~VmmSlab() { release(); }

    VmmSlab(const VmmSlab&) = delete;
    VmmSlab& operator=(const VmmSlab&) = delete;

    VmmSlab(VmmSlab&& other) noexcept {
        move_from(other);
    }

    VmmSlab& operator=(VmmSlab&& other) noexcept {
        if (this != &other) {
            release();
            move_from(other);
        }
        return *this;
    }

    // Query whether CUDA VMM is supported on `device` without reserving memory.
    static bool is_vmm_available(int device = 0) {
        if (detail::vmm_disabled_by_env()) return false;
        if (!detail::vmm_ensure_device_context(device)) return false;
        const auto& api = detail::VmmDriverApi::instance();
        if (!api.loaded) return false;
        CUdevice cu_dev = 0;
        int supported = 0;
        if (api.cuDeviceGet(&cu_dev, device) != CUDA_SUCCESS) return false;
        if (api.cuDeviceGetAttribute(
                &supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cu_dev) != CUDA_SUCCESS) {
            return false;
        }
        return supported != 0;
    }

    // Reserve a virtual address range of `reserve_bytes` (aligned up to VMM minimum granularity).
    // Commits physical memory ONLY when `ensure_committed()` / `ensure_range_committed()` is called
    // (or upfront up to `initial_commit_bytes`).
    // Gracefully falls back to `cudaMalloc` if VMM is unavailable or `reserve_bytes < granule_bytes`.
    bool reserve(size_t reserve_bytes,
                 size_t granule_bytes = kDefaultGranuleBytes,
                 size_t initial_commit_bytes = 0u,
                 int device = 0) {
        release();
        if (reserve_bytes == 0u) return true;
        if (!detail::vmm_ensure_device_context(device)) return false;

        device_ = device;
        logical_bytes_ = reserve_bytes;

        bool can_vmm = !detail::vmm_disabled_by_env();
        size_t min_gran = 0u;
        const auto& api = detail::VmmDriverApi::instance();

        if (can_vmm && !api.loaded) {
            can_vmm = false;
        }
        if (can_vmm) {
            CUdevice cu_dev = 0;
            int supported = 0;
            if (api.cuDeviceGet(&cu_dev, device) != CUDA_SUCCESS ||
                api.cuDeviceGetAttribute(
                    &supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cu_dev) != CUDA_SUCCESS ||
                supported == 0) {
                can_vmm = false;
            }
        }
        if (can_vmm) {
            CUmemAllocationProp prop{};
            prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            prop.location.id = device;
            if (api.cuMemGetAllocationGranularity(
                    &min_gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS ||
                min_gran == 0u) {
                can_vmm = false;
            }
        }

        const size_t req_granule = (granule_bytes > 0u) ? granule_bytes : kDefaultGranuleBytes;
        const size_t eff_granule = (can_vmm && min_gran > 0u)
            ? detail::vmm_align_up(std::max(req_granule, min_gran), min_gran)
            : req_granule;

        if (!can_vmm || reserve_bytes < eff_granule) {
            return fallback_cuda_malloc(reserve_bytes);
        }

        const size_t aligned_reserve = detail::vmm_align_up(reserve_bytes, min_gran);
        CUdeviceptr va = 0;
        if (api.cuMemAddressReserve(&va, aligned_reserve, min_gran, 0, 0) != CUDA_SUCCESS || va == 0) {
            return fallback_cuda_malloc(reserve_bytes);
        }

        const size_t n_granules = (aligned_reserve + eff_granule - 1u) / eff_granule;
        va_              = va;
        ptr_             = reinterpret_cast<void*>(va);
        reserved_bytes_  = aligned_reserve;
        logical_bytes_   = reserve_bytes;
        min_granularity_ = min_gran;
        granule_bytes_   = eff_granule;
        is_vmm_          = true;
        granule_mapped_.assign(n_granules, 0u);
        contiguous_committed_bytes_.store(0u, std::memory_order_release);
        committed_bytes_.store(0u, std::memory_order_release);

        if (initial_commit_bytes > 0u) {
            const size_t init_req = std::min(initial_commit_bytes, reserved_bytes_);
            if (!ensure_committed(init_req, nullptr)) {
                release();
                return false;
            }
        }
        return true;
    }

    // Demand-commit [0, needed_bytes) in 2 MiB-aligned granules.
    // Steady-state fast path is a single lock-free atomic acquire load + comparison.
    bool ensure_committed(size_t needed_bytes, cudaStream_t zero_stream = nullptr) {
        if (needed_bytes <= contiguous_committed_bytes_.load(std::memory_order_acquire)) {
            return true;
        }
        return ensure_range_committed(0u, needed_bytes, zero_stream);
    }

    // Demand-commit an arbitrary byte range [byte_offset, byte_offset + byte_len).
    // Newly committed physical granules are zeroed before returning.
    bool ensure_range_committed(size_t byte_offset, size_t byte_len, cudaStream_t zero_stream = nullptr) {
        if (byte_len == 0u) return true;
        if (ptr_ == nullptr || byte_offset > reserved_bytes_ || byte_len > reserved_bytes_ - byte_offset) {
            return false;
        }
        if (!is_vmm_) {
            return true; // cudaMalloc fallback is already fully backed
        }
        if (byte_offset + byte_len <= contiguous_committed_bytes_.load(std::memory_order_acquire)) {
            return true;
        }

        std::lock_guard<std::mutex> lk(mu_);
        if (byte_offset + byte_len <= contiguous_committed_bytes_.load(std::memory_order_relaxed)) {
            return true;
        }
        if (granule_bytes_ == 0u || granule_mapped_.empty()) {
            return false;
        }

        const size_t first_g = byte_offset / granule_bytes_;
        const size_t last_g  = (byte_offset + byte_len - 1u) / granule_bytes_;
        if (last_g >= granule_mapped_.size()) {
            return false;
        }

        size_t missing = 0u;
        for (size_t gi = first_g; gi <= last_g; ++gi) {
            if (granule_mapped_[gi] == 0u) ++missing;
        }
        if (missing == 0u) {
            return true;
        }

        const auto& api = detail::VmmDriverApi::instance();
        if (!api.loaded) return false;
        if (!detail::vmm_ensure_device_context(device_)) return false;

        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = device_;

        CUmemAccessDesc access{};
        access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        access.location.id = device_;
        access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

        struct MappedGranule {
            size_t                       index;
            CUmemGenericAllocationHandle handle;
            size_t                       offset;
            size_t                       size;
        };
        std::vector<MappedGranule> newly_mapped;
        newly_mapped.reserve(missing);

        auto rollback = [&]() {
            for (auto it = newly_mapped.rbegin(); it != newly_mapped.rend(); ++it) {
                (void)api.cuMemUnmap(va_ + it->offset, it->size);
                (void)api.cuMemRelease(it->handle);
            }
        };

        for (size_t gi = first_g; gi <= last_g; ++gi) {
            if (granule_mapped_[gi] != 0u) continue;
            const size_t off  = gi * granule_bytes_;
            const size_t step = std::min(granule_bytes_, reserved_bytes_ - off);
            CUmemGenericAllocationHandle handle = 0;
            if (api.cuMemCreate(&handle, step, &prop, 0) != CUDA_SUCCESS) {
                rollback();
                return false;
            }
            if (api.cuMemMap(va_ + off, step, 0, handle, 0) != CUDA_SUCCESS) {
                (void)api.cuMemRelease(handle);
                rollback();
                return false;
            }
            if (api.cuMemSetAccess(va_ + off, step, &access, 1u) != CUDA_SUCCESS) {
                (void)api.cuMemUnmap(va_ + off, step);
                (void)api.cuMemRelease(handle);
                rollback();
                return false;
            }
            newly_mapped.push_back(MappedGranule{gi, handle, off, step});
        }

        // Coalesce contiguous newly mapped spans and zero them cleanly.
        size_t i = 0u;
        while (i < newly_mapped.size()) {
            const size_t run_off = newly_mapped[i].offset;
            size_t run_len = newly_mapped[i].size;
            ++i;
            while (i < newly_mapped.size() && newly_mapped[i].offset == run_off + run_len) {
                run_len += newly_mapped[i].size;
                ++i;
            }
            uint8_t* dst = static_cast<uint8_t*>(ptr_) + run_off;
            const cudaError_t zerr = (zero_stream != nullptr)
                ? cudaMemsetAsync(dst, 0, run_len, zero_stream)
                : cudaMemset(dst, 0, run_len);
            if (zerr != cudaSuccess) {
                rollback();
                return false;
            }
        }

        handles_.reserve(handles_.size() + newly_mapped.size());
        spans_.reserve(spans_.size() + newly_mapped.size());
        size_t added_bytes = 0u;
        for (const auto& g : newly_mapped) {
            handles_.push_back(g.handle);
            spans_.push_back(MappedSpan{g.offset, g.size});
            granule_mapped_[g.index] = 1u;
            added_bytes += g.size;
        }
        committed_bytes_.fetch_add(added_bytes, std::memory_order_release);

        size_t contig = contiguous_committed_bytes_.load(std::memory_order_relaxed);
        size_t gi = contig / granule_bytes_;
        while (gi < granule_mapped_.size() && granule_mapped_[gi] != 0u) {
            const size_t off  = gi * granule_bytes_;
            const size_t step = std::min(granule_bytes_, reserved_bytes_ - off);
            contig = off + step;
            ++gi;
        }
        contiguous_committed_bytes_.store(contig, std::memory_order_release);
        return true;
    }

    // Convenience aliases
    bool ensure_mapped(size_t needed_bytes, cudaStream_t zero_stream = nullptr) {
        return ensure_committed(needed_bytes, zero_stream);
    }
    bool ensure_range_mapped(size_t byte_offset, size_t byte_len, cudaStream_t zero_stream = nullptr) {
        return ensure_range_committed(byte_offset, byte_len, zero_stream);
    }

    void release() {
        std::lock_guard<std::mutex> lk(mu_);
        if (ptr_ == nullptr) return;
        if (is_vmm_) {
            const auto& api = detail::VmmDriverApi::instance();
            if (api.loaded) {
                for (size_t i = spans_.size(); i > 0u; --i) {
                    const auto& sp = spans_[i - 1u];
                    (void)api.cuMemUnmap(va_ + sp.offset, sp.size);
                }
                for (size_t i = handles_.size(); i > 0u; --i) {
                    (void)api.cuMemRelease(handles_[i - 1u]);
                }
                if (va_ != 0 && reserved_bytes_ > 0u) {
                    (void)api.cuMemAddressFree(va_, reserved_bytes_);
                }
            }
        } else {
            (void)cudaFree(ptr_);
        }
        handles_.clear();
        spans_.clear();
        granule_mapped_.clear();
        va_              = 0;
        ptr_             = nullptr;
        reserved_bytes_  = 0u;
        logical_bytes_   = 0u;
        granule_bytes_   = 0u;
        min_granularity_ = 0u;
        is_vmm_          = false;
        contiguous_committed_bytes_.store(0u, std::memory_order_release);
        committed_bytes_.store(0u, std::memory_order_release);
    }

    void* data() const { return ptr_; }
    template <typename T>
    T* data_as() const { return static_cast<T*>(ptr_); }

    size_t reserved_bytes() const  { return reserved_bytes_; }
    size_t logical_bytes() const   { return logical_bytes_; }
    size_t committed_bytes() const { return committed_bytes_.load(std::memory_order_acquire); }
    size_t granule_bytes() const   { return granule_bytes_; }
    size_t min_granularity() const { return min_granularity_; }
    bool   using_vmm() const       { return is_vmm_; }
    bool   is_allocated() const    { return ptr_ != nullptr; }

private:
    struct MappedSpan {
        size_t offset;
        size_t size;
    };

    bool fallback_cuda_malloc(size_t bytes) {
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess || p == nullptr) {
            return false;
        }
        if (cudaMemset(p, 0, bytes) != cudaSuccess) {
            (void)cudaFree(p);
            return false;
        }
        va_              = 0;
        ptr_             = p;
        reserved_bytes_  = bytes;
        logical_bytes_   = bytes;
        granule_bytes_   = 0u;
        min_granularity_ = 0u;
        is_vmm_          = false;
        granule_mapped_.clear();
        contiguous_committed_bytes_.store(bytes, std::memory_order_release);
        committed_bytes_.store(bytes, std::memory_order_release);
        return true;
    }

    void move_from(VmmSlab& other) noexcept {
        std::lock_guard<std::mutex> lk(other.mu_);
        va_              = other.va_;
        ptr_             = other.ptr_;
        reserved_bytes_  = other.reserved_bytes_;
        logical_bytes_   = other.logical_bytes_;
        granule_bytes_   = other.granule_bytes_;
        min_granularity_ = other.min_granularity_;
        device_          = other.device_;
        is_vmm_          = other.is_vmm_;
        handles_         = std::move(other.handles_);
        spans_           = std::move(other.spans_);
        granule_mapped_  = std::move(other.granule_mapped_);
        contiguous_committed_bytes_.store(
            other.contiguous_committed_bytes_.load(std::memory_order_relaxed), std::memory_order_relaxed);
        committed_bytes_.store(
            other.committed_bytes_.load(std::memory_order_relaxed), std::memory_order_relaxed);

        other.va_              = 0;
        other.ptr_             = nullptr;
        other.reserved_bytes_  = 0u;
        other.logical_bytes_   = 0u;
        other.granule_bytes_   = 0u;
        other.min_granularity_ = 0u;
        other.is_vmm_          = false;
        other.handles_.clear();
        other.spans_.clear();
        other.granule_mapped_.clear();
        other.contiguous_committed_bytes_.store(0u, std::memory_order_relaxed);
        other.committed_bytes_.store(0u, std::memory_order_relaxed);
    }

    mutable std::mutex                        mu_;
    CUdeviceptr                               va_              = 0;
    void*                                     ptr_             = nullptr;
    size_t                                    reserved_bytes_  = 0u;
    size_t                                    logical_bytes_   = 0u;
    size_t                                    granule_bytes_   = 0u;
    size_t                                    min_granularity_ = 0u;
    std::atomic<size_t>                       contiguous_committed_bytes_{0u};
    std::atomic<size_t>                       committed_bytes_{0u};
    int                                       device_          = 0;
    bool                                      is_vmm_          = false;
    std::vector<CUmemGenericAllocationHandle> handles_;
    std::vector<MappedSpan>                   spans_;
    std::vector<uint8_t>                      granule_mapped_;
};

} // namespace chonk

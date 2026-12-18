// ipc_exchanger.cpp — CUDA IPC and Fabric handle management and push target construction.

#include "ipc_dev_meta.hpp"
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <stdexcept>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <algorithm>
#include <utility>

namespace dynamis_model {

// Forward declarations for kernel launchers (defined in ipc_exchange_kernels.cu)
void launch_gather_and_push(torch::Tensor x_buffer, torch::Tensor send_offsets,
                            torch::Tensor send_local_indices, torch::Tensor fwd_targets,
                            int64_t total_send, int64_t feature_dim, int64_t world_size,
                            int64_t slot, cudaStream_t stream);

void launch_gather_ghost_grad_and_push(torch::Tensor grad, torch::Tensor recv_offsets,
                                       torch::Tensor bwd_targets, int64_t num_local,
                                       int64_t total_recv, int64_t feature_dim, int64_t world_size,
                                       int64_t slot, cudaStream_t stream);

void launch_gather_to_staging(torch::Tensor x_buffer, torch::Tensor send_local_indices,
                              torch::Tensor staging, int64_t total_send, int64_t feature_dim,
                              cudaStream_t stream);

void launch_watchdog_or(torch::Tensor sync_word_ptrs, int64_t world_size, uint32_t slot,
                        torch::Tensor global_flag, cudaStream_t stream);

// Bytes in one rank's sync word: [counter | flag[0] | flag[1] | pad].
static constexpr size_t kSyncBytes = IPCExchanger::kSyncWords * sizeof(uint32_t);

namespace {

enum MetadataFlags : uint32_t {
    kReallocX = 1u << 0,
    kReallocGrad = 1u << 1,
    kReallocSync = 1u << 2,
};

struct IPCRankMetadataHeader {
    int64_t num_local;
    int64_t max_feature_dim;
    int64_t num_slots;
    int64_t x_cap_rows;
    int64_t grad_cap_rows;
    uint64_t handle_size;
    uint32_t flags;
    uint32_t reserved;
};

constexpr double kDefaultBufferGrowthFactor = 1.25;

double resolve_default_buffer_growth_factor()
{
    const char *env = std::getenv("DYNAMIS_EXCHANGER_BUFFER_GROWTH_FACTOR");
    if (env == nullptr || env[0] == '\0') {
        return kDefaultBufferGrowthFactor;
    }
    char *endptr = nullptr;
    double val = std::strtod(env, &endptr);
    TORCH_CHECK(endptr != env && *endptr == '\0' && std::isfinite(val) && val >= 1.0,
                "Invalid DYNAMIS_EXCHANGER_BUFFER_GROWTH_FACTOR='", env,
                "': must be a finite number >= 1.0");
    return val;
}

struct CudaDeviceGuard {
    int prev_device = 0;
    bool switched = false;

    explicit CudaDeviceGuard(int target_device)
    {
        auto err = cudaGetDevice(&prev_device);
        TORCH_CHECK(err == cudaSuccess, "cudaGetDevice failed: ", cudaGetErrorString(err));
        if (prev_device != target_device) {
            err = cudaSetDevice(target_device);
            TORCH_CHECK(err == cudaSuccess, "cudaSetDevice failed: ", cudaGetErrorString(err));
            switched = true;
        }
    }

    ~CudaDeviceGuard()
    {
        if (switched) {
            cudaSetDevice(prev_device);
        }
    }
};

} // namespace

// ---------------------------------------------------------------------------
// Error checking helper for CUDA Driver API
// ---------------------------------------------------------------------------
static inline void check_cu_call(CUresult res, const char *msg)
{
    if (res != CUDA_SUCCESS) {
        const char *err_str = nullptr;
        cuGetErrorString(res, &err_str);
        TORCH_CHECK(false, msg, ": ", (err_str ? err_str : "unknown driver error"), " (code ",
                    static_cast<int>(res), ")");
    }
}

// ---------------------------------------------------------------------------
// Capability detection for Fabric handles (CUDA 12.3+ / Multi-node NVLink / NVL72)
// ---------------------------------------------------------------------------
static std::mutex g_fabric_support_mutex;
static std::unordered_map<int, bool> g_fabric_support_cache;

bool supports_fabric_handles(int device_id)
{
    if (const char *disable_env = std::getenv("DYNAMIS_DISABLE_FABRIC")) {
        if (disable_env[0] != '\0' && std::strcmp(disable_env, "0") != 0) {
            return false;
        }
    }

    int dev = device_id;
    if (dev < 0) {
        auto err = cudaGetDevice(&dev);
        if (err != cudaSuccess)
            return false;
    }

    {
        std::lock_guard<std::mutex> lock(g_fabric_support_mutex);
        auto it = g_fabric_support_cache.find(dev);
        if (it != g_fabric_support_cache.end()) {
            return it->second;
        }
    }

    bool supported = false;
#if defined(CUDA_VERSION) && (CUDA_VERSION >= 12030)
    cuInit(0);
    CUdevice cu_dev;
    if (cuDeviceGet(&cu_dev, dev) == CUDA_SUCCESS) {
        int fabric_attr = 0;
        CUresult res = cuDeviceGetAttribute(&fabric_attr,
                                            CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED,
                                            cu_dev);
        if (res == CUDA_SUCCESS && fabric_attr != 0) {
            // Hardware/driver advertises Fabric handles, but allocation still requires
            // an active IMEX domain on this node. Probe one minimum-granularity
            // cuMemCreate + export once (cached per device) so non-IMEX nodes fall back
            // cleanly to legacy CUDA IPC instead of crashing with CUDA_ERROR_NOT_PERMITTED.
            CUmemAllocationProp prop = {};
            prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            prop.location.id = dev;
            prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_FABRIC;

            size_t granularity = 0;
            res = cuMemGetAllocationGranularity(&granularity, &prop,
                                                CU_MEM_ALLOC_GRANULARITY_MINIMUM);
            if (res == CUDA_SUCCESS && granularity > 0) {
                CUmemGenericAllocationHandle probe_handle = 0;
                res = cuMemCreate(&probe_handle, granularity, &prop, 0);
                if (res == CUDA_SUCCESS) {
                    CUmemFabricHandle probe_fabric_handle;
                    std::memset(&probe_fabric_handle, 0, sizeof(probe_fabric_handle));
                    CUresult export_res = cuMemExportToShareableHandle(
                            &probe_fabric_handle, probe_handle, CU_MEM_HANDLE_TYPE_FABRIC, 0);
                    cuMemRelease(probe_handle);
                    supported = (export_res == CUDA_SUCCESS);
                }
            }
        }
    }
#endif

    {
        std::lock_guard<std::mutex> lock(g_fabric_support_mutex);
        g_fabric_support_cache[dev] = supported;
    }
    return supported;
}

bool IPCExchanger::supports_fabric_handles(int device_id)
{
    return dynamis_model::supports_fabric_handles(device_id);
}

// ---------------------------------------------------------------------------
// Thread-safe registry for locally allocated Fabric VMM buffers
// ---------------------------------------------------------------------------
#if defined(CUDA_VERSION) && (CUDA_VERSION >= 12030)
struct FabricAllocRecord {
    CUmemGenericAllocationHandle alloc_handle;
    CUmemFabricHandle fabric_handle;
    size_t padded_size;
    int device_id;
};

static std::mutex g_fabric_registry_mutex;
static std::unordered_map<void *, FabricAllocRecord> g_fabric_registry;

static void register_fabric_alloc(void *ptr, const FabricAllocRecord &record)
{
    std::lock_guard<std::mutex> lock(g_fabric_registry_mutex);
    g_fabric_registry[ptr] = record;
}

static bool lookup_fabric_alloc(void *ptr, FabricAllocRecord &record)
{
    std::lock_guard<std::mutex> lock(g_fabric_registry_mutex);
    auto it = g_fabric_registry.find(ptr);
    if (it != g_fabric_registry.end()) {
        record = it->second;
        return true;
    }
    return false;
}

static void unregister_fabric_alloc(void *ptr)
{
    std::lock_guard<std::mutex> lock(g_fabric_registry_mutex);
    g_fabric_registry.erase(ptr);
}
#endif

// ---------------------------------------------------------------------------

torch::Tensor IPCExchanger::allocate_ipc_buffer(int64_t rows, int64_t cols, int64_t device_index)
{
    TORCH_CHECK(rows >= 0 && cols >= 0, "rows and cols must be non-negative");

    int prev_device;
    auto err = cudaGetDevice(&prev_device);
    TORCH_CHECK(err == cudaSuccess, "cudaGetDevice failed: ", cudaGetErrorString(err));
    err = cudaSetDevice(static_cast<int>(device_index));
    TORCH_CHECK(err == cudaSuccess, "cudaSetDevice failed: ", cudaGetErrorString(err));

    size_t num_bytes = static_cast<size_t>(rows) * cols * sizeof(float);
    // Minimum 1 float to avoid 0-byte allocation edge cases
    if (num_bytes == 0)
        num_bytes = sizeof(float);

#if defined(CUDA_VERSION) && (CUDA_VERSION >= 12030)
    if (supports_fabric_handles(static_cast<int>(device_index))) {
        CUmemAllocationProp prop = {};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = static_cast<int>(device_index);
        prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_FABRIC;

        size_t granularity = 0;
        CUresult res = cuMemGetAllocationGranularity(&granularity, &prop,
                                                     CU_MEM_ALLOC_GRANULARITY_MINIMUM);
        check_cu_call(res, "cuMemGetAllocationGranularity failed");

        size_t padded_size = ((num_bytes + granularity - 1) / granularity) * granularity;

        CUmemGenericAllocationHandle alloc_handle;
        res = cuMemCreate(&alloc_handle, padded_size, &prop, 0);
        check_cu_call(res, "cuMemCreate failed");

        CUmemFabricHandle fabric_handle;
        std::memset(&fabric_handle, 0, sizeof(fabric_handle));
        res = cuMemExportToShareableHandle(&fabric_handle, alloc_handle, CU_MEM_HANDLE_TYPE_FABRIC,
                                           0);
        check_cu_call(res, "cuMemExportToShareableHandle failed");

        CUdeviceptr d_ptr = 0;
        res = cuMemAddressReserve(&d_ptr, padded_size, 0, 0, 0);
        check_cu_call(res, "cuMemAddressReserve failed");

        res = cuMemMap(d_ptr, padded_size, 0, alloc_handle, 0);
        check_cu_call(res, "cuMemMap failed");

        CUmemAccessDesc access_desc = {};
        access_desc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        access_desc.location.id = static_cast<int>(device_index);
        access_desc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        res = cuMemSetAccess(d_ptr, padded_size, &access_desc, 1);
        check_cu_call(res, "cuMemSetAccess failed");

        void *raw_ptr = reinterpret_cast<void *>(d_ptr);
        err = cudaMemset(raw_ptr, 0, num_bytes);
        TORCH_CHECK(err == cudaSuccess, "cudaMemset failed: ", cudaGetErrorString(err));

        err = cudaSetDevice(prev_device);
        TORCH_CHECK(err == cudaSuccess,
                    "cudaSetDevice (restore) failed: ", cudaGetErrorString(err));

        FabricAllocRecord record{ alloc_handle, fabric_handle, padded_size,
                                  static_cast<int>(device_index) };
        register_fabric_alloc(raw_ptr, record);

        auto options =
                torch::TensorOptions().dtype(torch::kFloat).device(torch::kCUDA, device_index);
        auto tensor = torch::from_blob(
                raw_ptr, { rows, cols },
                [d_ptr, padded_size, alloc_handle](void *p) {
                    unregister_fabric_alloc(p);
                    cuMemUnmap(d_ptr, padded_size);
                    cuMemRelease(alloc_handle);
                    cuMemAddressFree(d_ptr, padded_size);
                },
                options);

        return tensor;
    }
#endif

    // Legacy cudaMalloc fallback path
    float *ptr = nullptr;
    err = cudaMalloc(&ptr, num_bytes);
    TORCH_CHECK(err == cudaSuccess, "cudaMalloc failed for IPC buffer: ", cudaGetErrorString(err));

    err = cudaMemset(ptr, 0, num_bytes);
    TORCH_CHECK(err == cudaSuccess, "cudaMemset failed: ", cudaGetErrorString(err));

    err = cudaSetDevice(prev_device);
    TORCH_CHECK(err == cudaSuccess, "cudaSetDevice (restore) failed: ", cudaGetErrorString(err));

    auto options = torch::TensorOptions().dtype(torch::kFloat).device(torch::kCUDA, device_index);
    auto tensor = torch::from_blob(
            ptr, { rows, cols }, /*deleter=*/[](void *p) { cudaFree(p); }, options);

    return tensor;
}

IPCExchanger::IPCExchanger()
    : buffer_growth_factor_(resolve_default_buffer_growth_factor())
{
}

IPCExchanger::~IPCExchanger()
{
    if (is_setup_ || sync_setup_)
        teardown();
    if (dev_meta_) {
        cudaFree(dev_meta_);
        dev_meta_ = nullptr;
    }
}

void IPCExchanger::set_buffer_growth_factor(double factor)
{
    TORCH_CHECK(std::isfinite(factor) && factor >= 1.0,
                "buffer_growth_factor must be a finite number >= 1.0, got ", factor);
    buffer_growth_factor_ = factor;
}

void IPCExchanger::set_counter_reset_threshold(uint32_t threshold)
{
    TORCH_CHECK(threshold > 0, "counter_reset_threshold must be positive");
    counter_reset_threshold_ = threshold;
}

std::vector<uint8_t> IPCExchanger::export_ipc_handle(torch::Tensor buffer)
{
    TORCH_CHECK(buffer.is_cuda(), "export_ipc_handle: buffer must be on CUDA device");
    TORCH_CHECK(buffer.is_contiguous(), "export_ipc_handle: buffer must be contiguous");

#if defined(CUDA_VERSION) && (CUDA_VERSION >= 12030)
    FabricAllocRecord record;
    if (lookup_fabric_alloc(buffer.data_ptr(), record)) {
        std::vector<uint8_t> bytes(sizeof(CUmemFabricHandle));
        std::memcpy(bytes.data(), &record.fabric_handle, sizeof(CUmemFabricHandle));
        return bytes;
    }
#endif

    cudaIpcMemHandle_t handle;
    auto err = cudaIpcGetMemHandle(&handle, buffer.data_ptr());
    TORCH_CHECK(err == cudaSuccess, "cudaIpcGetMemHandle failed: ", cudaGetErrorString(err));

    std::vector<uint8_t> bytes(sizeof(cudaIpcMemHandle_t));
    std::memcpy(bytes.data(), &handle, sizeof(handle));
    return bytes;
}

// ---------------------------------------------------------------------------
// Unified 2-step CommBackend setup (single collective in Python)
// ---------------------------------------------------------------------------

std::vector<uint8_t> IPCExchanger::prepare_local_metadata(
    torch::Tensor &x_buffer,
    torch::Tensor &grad_recv_buffer,
    const dynamis_state::PartitionMessagePassingInfo &partition_info,
    int64_t max_feature_dim,
    int64_t rank,
    int64_t world_size,
    int64_t device_index)
{
    TORCH_CHECK(max_feature_dim > 0, "max_feature_dim must be positive, got ", max_feature_dim);
    TORCH_CHECK(world_size >= 1 && rank >= 0 && rank < world_size,
                "Invalid rank (", rank, ") or world_size (", world_size, ")");

    const bool can_reuse = is_setup_ && sync_setup_ && rank_ == rank && world_size_ == world_size &&
            device_id_ == static_cast<int>(device_index) && num_slots_ == 2 &&
            x_buffer.defined() && grad_recv_buffer.defined();

    dev_meta_ready_ = false;

    if (!can_reuse && (is_setup_ || sync_setup_)) {
        teardown();
    }

    // Sync device-side generation counter back to host before checking counter_reset_threshold_.
    if (can_reuse && sync_setup_ && local_counter_ != nullptr) {
        sync_device_counter_to_host();
    }

    CudaDeviceGuard dev_guard(static_cast<int>(device_index));

    int64_t num_local = partition_info.partition_indices.numel();
    auto cpu_send_offsets = partition_info.send_offsets.to(torch::kCPU, torch::kInt64).contiguous();
    auto cpu_recv_offsets = partition_info.recv_offsets.to(torch::kCPU, torch::kInt64).contiguous();
    TORCH_CHECK(cpu_send_offsets.numel() == world_size + 1,
                "send_offsets must have world_size + 1 elements");
    TORCH_CHECK(cpu_recv_offsets.numel() == world_size + 1,
                "recv_offsets must have world_size + 1 elements");

    const int64_t *so_ptr = cpu_send_offsets.data_ptr<int64_t>();
    const int64_t *ro_ptr = cpu_recv_offsets.data_ptr<int64_t>();
    TORCH_CHECK(so_ptr[0] == 0, "send_offsets[0] must be 0, got ", so_ptr[0]);
    TORCH_CHECK(ro_ptr[0] == 0, "recv_offsets[0] must be 0, got ", ro_ptr[0]);
    for (int64_t r = 0; r < world_size; ++r) {
        TORCH_CHECK(so_ptr[r + 1] >= so_ptr[r], "send_offsets must be non-decreasing at rank ", r);
        TORCH_CHECK(ro_ptr[r + 1] >= ro_ptr[r], "recv_offsets must be non-decreasing at rank ", r);
    }

    int64_t total_send = so_ptr[world_size];
    int64_t total_recv = ro_ptr[world_size];
    TORCH_CHECK(total_send >= 0 && total_recv >= 0, "total_send and total_recv must be non-negative");
    TORCH_CHECK(partition_info.send_local_indices.numel() >= total_send,
                "send_local_indices numel (", partition_info.send_local_indices.numel(),
                ") < total_send (", total_send, ")");

    const int64_t effective_max_dim =
            can_reuse ? std::max(max_feature_dim, max_feature_dim_) : max_feature_dim;
    const bool dim_grew = can_reuse && (effective_max_dim > max_feature_dim_);

    rank_ = rank;
    world_size_ = world_size;
    max_feature_dim_ = effective_max_dim;
    num_local_ = num_local;
    total_send_ = total_send;
    total_recv_ = total_recv;
    num_slots_ = 2; // Double-buffered across consecutive pushes
    device_id_ = static_cast<int>(device_index);
    if (!can_reuse) {
        use_fabric_ = supports_fabric_handles(device_id_);
    }

    auto dev = torch::Device(torch::kCUDA, device_index);
    send_offsets_ = partition_info.send_offsets.to(dev, torch::kInt64).contiguous();
    send_local_indices_ = partition_info.send_local_indices.to(dev, torch::kInt64).contiguous();
    recv_offsets_ = partition_info.recv_offsets.to(dev, torch::kInt64).contiguous();
    cpu_send_offsets_ = cpu_send_offsets;
    cpu_recv_offsets_ = cpu_recv_offsets;

    const int64_t x_rows_needed = std::max<int64_t>(1, num_local_ + total_recv_);
    const int64_t grad_rows_needed = std::max<int64_t>(1, total_send_);

    const bool realloc_x = !can_reuse || dim_grew || (x_rows_needed > x_cap_rows_);
    const bool realloc_grad = !can_reuse || dim_grew || (grad_rows_needed > grad_cap_rows_);
    // Reset the uint32 sync counter before it can wrap and break CU_STREAM_WAIT_VALUE_GEQ.
    const bool realloc_sync = !can_reuse || (call_counter_ >= counter_reset_threshold_);

    size_t fabric_granularity = 0;
#if defined(CUDA_VERSION) && (CUDA_VERSION >= 12030)
    if (use_fabric_ && (realloc_x || realloc_grad) && buffer_growth_factor_ > 1.0) {
        CUmemAllocationProp prop = {};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = device_id_;
        prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_FABRIC;
        CUresult res = cuMemGetAllocationGranularity(&fabric_granularity, &prop,
                                                     CU_MEM_ALLOC_GRANULARITY_MINIMUM);
        check_cu_call(res, "cuMemGetAllocationGranularity failed");
    }
#endif

    auto compute_cap_rows = [&](int64_t needed, int64_t current_cap) -> int64_t {
        int64_t grown = static_cast<int64_t>(
                std::ceil(static_cast<double>(needed) * buffer_growth_factor_));
        int64_t target = std::max<int64_t>({ needed, grown, dim_grew ? needed : current_cap });
        if (fabric_granularity > 0) {
            // Fill the already-allocated VMM granularity chunk for free.
            size_t row_bytes = static_cast<size_t>(num_slots_) *
                    static_cast<size_t>(max_feature_dim_) * sizeof(float);
            size_t req_bytes = static_cast<size_t>(target) * row_bytes;
            size_t padded =
                    ((req_bytes + fabric_granularity - 1) / fabric_granularity) * fabric_granularity;
            int64_t fit_rows = static_cast<int64_t>(padded / row_bytes);
            target = std::max(target, fit_rows);
        }
        return std::max<int64_t>(1, target);
    };

#if defined(CUDA_VERSION) && (CUDA_VERSION >= 12030)
    const size_t handle_size =
            use_fabric_ ? sizeof(CUmemFabricHandle) : sizeof(cudaIpcMemHandle_t);
#else
    const size_t handle_size = sizeof(cudaIpcMemHandle_t);
#endif

    std::vector<uint8_t> x_handle(handle_size, 0);
    std::vector<uint8_t> grad_handle(handle_size, 0);
    std::vector<uint8_t> sync_handle(handle_size, 0);
    uint32_t flags = 0;

    if (realloc_x) {
        int64_t new_x_cap = compute_cap_rows(x_rows_needed, x_cap_rows_);
        torch::Tensor new_x =
                allocate_ipc_buffer(num_slots_ * new_x_cap, max_feature_dim_, device_index);
        if (x_buffer.defined()) {
            pending_release_buffers_.push_back(std::move(x_buffer));
        }
        x_buffer = std::move(new_x);
        x_handle = export_ipc_handle(x_buffer);
        TORCH_CHECK(x_handle.size() == handle_size, "Mismatched x handle size");
        x_cap_rows_ = new_x_cap;
        ++x_alloc_count_;
        flags |= kReallocX;
    }

    if (realloc_grad) {
        int64_t new_grad_cap = compute_cap_rows(grad_rows_needed, grad_cap_rows_);
        torch::Tensor new_grad =
                allocate_ipc_buffer(num_slots_ * new_grad_cap, max_feature_dim_, device_index);
        if (grad_recv_buffer.defined()) {
            pending_release_buffers_.push_back(std::move(grad_recv_buffer));
        }
        grad_recv_buffer = std::move(new_grad);
        grad_handle = export_ipc_handle(grad_recv_buffer);
        TORCH_CHECK(grad_handle.size() == handle_size, "Mismatched grad handle size");
        grad_cap_rows_ = new_grad_cap;
        ++grad_alloc_count_;
        flags |= kReallocGrad;
    }

    // Record base pointers & slot strides AFTER realloc_x / realloc_grad complete.
    x_buf_ptr_ = x_buffer.data_ptr<float>();
    x_slot_stride_ = (x_buffer.size(0) / num_slots_) * x_buffer.size(1);
    g_buf_ptr_ = grad_recv_buffer.data_ptr<float>();
    g_slot_stride_ = (grad_recv_buffer.size(0) / num_slots_) * grad_recv_buffer.size(1);

    // Build deterministic CSR inverse map of send_local_indices_ for atomic-free backward reduce.
    if (total_send_ == 0) {
        num_bwd_unique_ = 0;
        bwd_unique_atoms_.reset();
        bwd_atom_offsets_.reset();
        bwd_src_rows_.reset();
    } else {
        auto cpu_send_idx =
                partition_info.send_local_indices.to(torch::kCPU, torch::kInt64).contiguous();
        const int64_t *send_ptr = cpu_send_idx.data_ptr<int64_t>();
        std::vector<std::pair<int64_t, int64_t>> pairs;
        pairs.reserve(static_cast<size_t>(total_send_));
        for (int64_t row = 0; row < total_send_; ++row) {
            const int64_t atom = send_ptr[row];
            TORCH_CHECK(atom >= 0 && atom < num_local_,
                        "send_local_indices[", row, "] = ", atom,
                        " out of bounds [0, ", num_local_, ")");
            pairs.emplace_back(atom, row);
        }
        std::sort(pairs.begin(), pairs.end());

        std::vector<int64_t> unique_atoms;
        std::vector<int64_t> atom_offsets;
        std::vector<int64_t> src_rows;
        unique_atoms.reserve(pairs.size());
        atom_offsets.reserve(pairs.size() + 1);
        src_rows.reserve(pairs.size());

        for (size_t i = 0; i < pairs.size(); ++i) {
            if (i == 0 || pairs[i].first != pairs[i - 1].first) {
                unique_atoms.push_back(pairs[i].first);
                atom_offsets.push_back(static_cast<int64_t>(i));
            }
            src_rows.push_back(pairs[i].second);
        }
        atom_offsets.push_back(static_cast<int64_t>(pairs.size()));

        num_bwd_unique_ = static_cast<int64_t>(unique_atoms.size());
        bwd_unique_atoms_ = torch::tensor(unique_atoms, torch::dtype(torch::kInt64)).to(dev);
        bwd_atom_offsets_ = torch::tensor(atom_offsets, torch::dtype(torch::kInt64)).to(dev);
        bwd_src_rows_ = torch::tensor(src_rows, torch::dtype(torch::kInt64)).to(dev);
    }

    if (realloc_sync) {
        sync_handle = create_and_export_sync_handle();
        TORCH_CHECK(sync_handle.size() == handle_size, "Mismatched sync handle size");
        ++sync_alloc_count_;
        flags |= kReallocSync;
    }

    IPCRankMetadataHeader hdr{};
    hdr.num_local = num_local_;
    hdr.max_feature_dim = max_feature_dim_;
    hdr.num_slots = num_slots_;
    hdr.x_cap_rows = x_cap_rows_;
    hdr.grad_cap_rows = grad_cap_rows_;
    hdr.handle_size = static_cast<uint64_t>(handle_size);
    hdr.flags = flags;
    hdr.reserved = 0;

    const size_t ro_bytes = static_cast<size_t>(world_size_ + 1) * sizeof(int64_t);
    const size_t total_meta_bytes =
            sizeof(IPCRankMetadataHeader) + 3 * handle_size + ro_bytes;

    std::vector<uint8_t> meta(total_meta_bytes);
    uint8_t *p = meta.data();
    std::memcpy(p, &hdr, sizeof(hdr));
    p += sizeof(hdr);
    std::memcpy(p, x_handle.data(), handle_size);
    p += handle_size;
    std::memcpy(p, grad_handle.data(), handle_size);
    p += handle_size;
    std::memcpy(p, sync_handle.data(), handle_size);
    p += handle_size;
    std::memcpy(p, cpu_recv_offsets_.data_ptr<int64_t>(), ro_bytes);

    return meta;
}

void IPCExchanger::connect(const std::vector<std::vector<uint8_t>> &all_rank_metadata)
{
    TORCH_CHECK(static_cast<int64_t>(all_rank_metadata.size()) == world_size_,
                "connect: expected metadata for ", world_size_, " ranks, got ",
                all_rank_metadata.size());

    CudaDeviceGuard dev_guard(device_id_);

    std::vector<int64_t> all_num_local(world_size_);
    std::vector<int64_t> all_max_f(world_size_);
    std::vector<int64_t> all_slots(world_size_);
    std::vector<int64_t> all_x_cap_rows(world_size_);
    std::vector<int64_t> all_grad_cap_rows(world_size_);
    std::vector<uint32_t> all_flags(world_size_, 0);
    std::vector<std::vector<uint8_t>> all_x_handles(world_size_);
    std::vector<std::vector<uint8_t>> all_grad_handles(world_size_);
    std::vector<std::vector<uint8_t>> all_sync_handles(world_size_);
    std::vector<int64_t> all_recv_offsets_flat(world_size_ * (world_size_ + 1));

    const size_t ro_bytes = static_cast<size_t>(world_size_ + 1) * sizeof(int64_t);
    bool any_realloc_sync = false;
    bool all_realloc_sync = true;
    bool any_peer_handle_realloc = false;

    for (int64_t r = 0; r < world_size_; ++r) {
        const auto &blob = all_rank_metadata[r];
        TORCH_CHECK(blob.size() >= sizeof(IPCRankMetadataHeader),
                    "Metadata blob from rank ", r, " is too small");

        IPCRankMetadataHeader hdr{};
        std::memcpy(&hdr, blob.data(), sizeof(hdr));

        size_t expected_size =
                sizeof(IPCRankMetadataHeader) + 3 * hdr.handle_size + ro_bytes;
        TORCH_CHECK(blob.size() == expected_size, "Metadata blob size mismatch from rank ", r,
                    ": expected ", expected_size, ", got ", blob.size());

        all_num_local[r] = hdr.num_local;
        all_max_f[r] = hdr.max_feature_dim;
        all_slots[r] = hdr.num_slots;
        all_x_cap_rows[r] = hdr.x_cap_rows;
        all_grad_cap_rows[r] = hdr.grad_cap_rows;
        all_flags[r] = hdr.flags;

        const bool r_sync = (hdr.flags & kReallocSync) != 0;
        any_realloc_sync = any_realloc_sync || r_sync;
        all_realloc_sync = all_realloc_sync && r_sync;
        if (r != rank_ && ((hdr.flags & (kReallocX | kReallocGrad)) != 0)) {
            any_peer_handle_realloc = true;
        }

        const uint8_t *p = blob.data() + sizeof(hdr);
        all_x_handles[r].assign(p, p + hdr.handle_size);
        p += hdr.handle_size;
        all_grad_handles[r].assign(p, p + hdr.handle_size);
        p += hdr.handle_size;
        all_sync_handles[r].assign(p, p + hdr.handle_size);
        p += hdr.handle_size;
        std::memcpy(&all_recv_offsets_flat[r * (world_size_ + 1)], p, ro_bytes);
    }

    TORCH_CHECK(any_realloc_sync == all_realloc_sync,
                "Inconsistent sync reallocation flags across ranks in IPCExchanger::connect");

    const int64_t *so = cpu_send_offsets_.data_ptr<int64_t>();
    const int64_t *ro = cpu_recv_offsets_.data_ptr<int64_t>();
    const int64_t *aro = all_recv_offsets_flat.data();

    if (static_cast<int64_t>(opened_x_ptrs_.size()) != world_size_) {
        opened_x_ptrs_.assign(world_size_, nullptr);
    }
    if (static_cast<int64_t>(opened_grad_ptrs_.size()) != world_size_) {
        opened_grad_ptrs_.assign(world_size_, nullptr);
    }

    if (any_peer_handle_realloc) {
#if defined(CUDA_VERSION) && (CUDA_VERSION >= 12030)
        if (use_fabric_) {
            if (static_cast<int64_t>(remote_x_mappings_.size()) != world_size_) {
                remote_x_mappings_.assign(world_size_, VmmMapping{});
            }
            if (static_cast<int64_t>(remote_grad_mappings_.size()) != world_size_) {
                remote_grad_mappings_.assign(world_size_, VmmMapping{});
            }

            CUmemAllocationProp prop = {};
            prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            prop.location.id = device_id_;
            prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_FABRIC;

            size_t granularity = 0;
            CUresult res = cuMemGetAllocationGranularity(&granularity, &prop,
                                                         CU_MEM_ALLOC_GRANULARITY_MINIMUM);
            check_cu_call(res, "cuMemGetAllocationGranularity failed");

            auto unmap_vmm = [](VmmMapping &mapping) {
                if (mapping.vaddr) {
                    cuMemUnmap(mapping.vaddr, mapping.padded_size);
                    cuMemRelease(mapping.handle);
                    cuMemAddressFree(mapping.vaddr, mapping.padded_size);
                    mapping = VmmMapping{};
                }
            };

            auto import_vmm = [&](const std::vector<uint8_t> &handle_bytes, size_t num_bytes,
                                  const char *tag, VmmMapping &out_mapping, void *&out_ptr) {
                size_t padded_size = ((num_bytes + granularity - 1) / granularity) * granularity;

                CUmemFabricHandle f_handle;
                TORCH_CHECK(handle_bytes.size() == sizeof(f_handle),
                            "Invalid fabric ", tag, " handle size");
                std::memcpy(&f_handle, handle_bytes.data(), sizeof(f_handle));

                CUmemGenericAllocationHandle imported_handle;
                CUresult r_cu = cuMemImportFromShareableHandle(&imported_handle, (void *)&f_handle,
                                                               CU_MEM_HANDLE_TYPE_FABRIC);
                check_cu_call(r_cu, "cuMemImportFromShareableHandle failed");

                CUdeviceptr remote_vaddr = 0;
                r_cu = cuMemAddressReserve(&remote_vaddr, padded_size, 0, 0, 0);
                check_cu_call(r_cu, "cuMemAddressReserve failed");

                r_cu = cuMemMap(remote_vaddr, padded_size, 0, imported_handle, 0);
                check_cu_call(r_cu, "cuMemMap failed");

                CUmemAccessDesc access_desc = {};
                access_desc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                access_desc.location.id = device_id_;
                access_desc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                r_cu = cuMemSetAccess(remote_vaddr, padded_size, &access_desc, 1);
                check_cu_call(r_cu, "cuMemSetAccess failed");

                out_ptr = reinterpret_cast<void *>(remote_vaddr);
                out_mapping = { remote_vaddr, padded_size, imported_handle };
            };

            for (int64_t r = 0; r < world_size_; ++r) {
                if (r == rank_)
                    continue;

                const int64_t slots_r = all_slots[r];
                const int64_t max_f_r = all_max_f[r];

                // 1. Selectively re-import x_buffer from rank r
                if (all_flags[r] & kReallocX) {
                    unmap_vmm(remote_x_mappings_[r]);
                    opened_x_ptrs_[r] = nullptr;

                    size_t num_bytes_x = static_cast<size_t>(slots_r) *
                            static_cast<size_t>(std::max<int64_t>(1, all_x_cap_rows[r])) *
                            static_cast<size_t>(max_f_r) * sizeof(float);
                    import_vmm(all_x_handles[r], num_bytes_x, "x", remote_x_mappings_[r],
                               opened_x_ptrs_[r]);
                }

                // 2. Selectively re-import grad_recv_buffer from rank r
                if (all_flags[r] & kReallocGrad) {
                    unmap_vmm(remote_grad_mappings_[r]);
                    opened_grad_ptrs_[r] = nullptr;

                    size_t num_bytes_grad = static_cast<size_t>(slots_r) *
                            static_cast<size_t>(std::max<int64_t>(1, all_grad_cap_rows[r])) *
                            static_cast<size_t>(max_f_r) * sizeof(float);
                    import_vmm(all_grad_handles[r], num_bytes_grad, "grad",
                               remote_grad_mappings_[r], opened_grad_ptrs_[r]);
                }
            }
        } else
#endif
        {
            for (int64_t r = 0; r < world_size_; ++r) {
                if (r == rank_)
                    continue;

                if (all_flags[r] & kReallocX) {
                    if (opened_x_ptrs_[r]) {
                        cudaIpcCloseMemHandle(opened_x_ptrs_[r]);
                        opened_x_ptrs_[r] = nullptr;
                    }

                    cudaIpcMemHandle_t h;
                    TORCH_CHECK(all_x_handles[r].size() == sizeof(h),
                                "Invalid IPC handle size from rank ", r);
                    std::memcpy(&h, all_x_handles[r].data(), sizeof(h));

                    void *ptr = nullptr;
                    auto err = cudaIpcOpenMemHandle(&ptr, h, cudaIpcMemLazyEnablePeerAccess);
                    TORCH_CHECK(err == cudaSuccess, "cudaIpcOpenMemHandle (x) for rank ", r,
                                " failed: ", cudaGetErrorString(err));
                    opened_x_ptrs_[r] = ptr;
                }

                if (all_flags[r] & kReallocGrad) {
                    if (opened_grad_ptrs_[r]) {
                        cudaIpcCloseMemHandle(opened_grad_ptrs_[r]);
                        opened_grad_ptrs_[r] = nullptr;
                    }

                    cudaIpcMemHandle_t h;
                    TORCH_CHECK(all_grad_handles[r].size() == sizeof(h),
                                "Invalid IPC grad handle size from rank ", r);
                    std::memcpy(&h, all_grad_handles[r].data(), sizeof(h));

                    void *ptr = nullptr;
                    auto err = cudaIpcOpenMemHandle(&ptr, h, cudaIpcMemLazyEnablePeerAccess);
                    TORCH_CHECK(err == cudaSuccess, "cudaIpcOpenMemHandle (grad) for rank ", r,
                                " failed: ", cudaGetErrorString(err));
                    opened_grad_ptrs_[r] = ptr;
                }
            }
        }
    }

    // Build forward push targets (with 2-slot stride on remote rank's allocated capacity)
    std::vector<PushTarget> fwd_targets_host(world_size_);
    for (int64_t r = 0; r < world_size_; ++r) {
        if (r == rank_) {
            fwd_targets_host[r] = { nullptr, 0, 0, so[r], 0 };
            continue;
        }

        int64_t recv_offset_on_r_from_us = aro[r * (world_size_ + 1) + rank_];
        int64_t n_local_r = all_num_local[r];
        int64_t x_rows_per_slot_r = std::max<int64_t>(1, all_x_cap_rows[r]);
        int64_t slot_stride_r = (all_slots[r] > 1) ? (x_rows_per_slot_r * all_max_f[r]) : 0;

        fwd_targets_host[r].remote_ptr = static_cast<float *>(opened_x_ptrs_[r]);
        fwd_targets_host[r].slot_stride = slot_stride_r;
        fwd_targets_host[r].remote_offset = n_local_r + recv_offset_on_r_from_us;
        fwd_targets_host[r].send_start = so[r];
        fwd_targets_host[r].send_count = so[r + 1] - so[r];
    }

    // Build backward push targets (with 2-slot stride on remote rank's allocated capacity)
    std::vector<PushTarget> bwd_targets_host(world_size_);
    for (int64_t r = 0; r < world_size_; ++r) {
        if (r == rank_) {
            bwd_targets_host[r] = { nullptr, 0, 0, ro[r], 0 };
            continue;
        }

        int64_t offset_in_peer_grad = 0;
        for (int64_t j = 0; j < rank_; ++j) {
            int64_t count_r_to_j =
                    aro[j * (world_size_ + 1) + r + 1] - aro[j * (world_size_ + 1) + r];
            offset_in_peer_grad += count_r_to_j;
        }
        int64_t grad_rows_per_slot_r = std::max<int64_t>(1, all_grad_cap_rows[r]);
        int64_t slot_stride_r = (all_slots[r] > 1) ? (grad_rows_per_slot_r * all_max_f[r]) : 0;

        bwd_targets_host[r].remote_ptr = static_cast<float *>(opened_grad_ptrs_[r]);
        bwd_targets_host[r].slot_stride = slot_stride_r;
        bwd_targets_host[r].remote_offset = offset_in_peer_grad;
        bwd_targets_host[r].send_start = ro[r];
        bwd_targets_host[r].send_count = ro[r + 1] - ro[r];
    }

    auto device = torch::Device(torch::kCUDA, device_id_);
    auto byte_opts = torch::TensorOptions().dtype(torch::kUInt8).device(device);
    const int64_t targets_bytes = static_cast<int64_t>(sizeof(PushTarget) * world_size_);

    if (!fwd_targets_.defined() || fwd_targets_.numel() != targets_bytes ||
        fwd_targets_.device() != device) {
        fwd_targets_ = torch::empty({ targets_bytes }, byte_opts);
    }
    {
        auto err_cpy = cudaMemcpy(fwd_targets_.data_ptr(), fwd_targets_host.data(),
                                  static_cast<size_t>(targets_bytes), cudaMemcpyHostToDevice);
        TORCH_CHECK(err_cpy == cudaSuccess,
                    "cudaMemcpy fwd_targets failed: ", cudaGetErrorString(err_cpy));
    }

    if (!bwd_targets_.defined() || bwd_targets_.numel() != targets_bytes ||
        bwd_targets_.device() != device) {
        bwd_targets_ = torch::empty({ targets_bytes }, byte_opts);
    }
    {
        auto err_cpy = cudaMemcpy(bwd_targets_.data_ptr(), bwd_targets_host.data(),
                                  static_cast<size_t>(targets_bytes), cudaMemcpyHostToDevice);
        TORCH_CHECK(err_cpy == cudaSuccess,
                    "cudaMemcpy bwd_targets failed: ", cudaGetErrorString(err_cpy));
    }

    if (total_send_ > 0) {
        if (!staging_buffer_.defined() || staging_buffer_.device() != device ||
            staging_buffer_.size(0) < total_send_ || staging_buffer_.size(1) < max_feature_dim_) {
            auto buf_opts = torch::TensorOptions().dtype(torch::kFloat).device(device);
            int64_t staging_rows = std::max(total_send_, grad_cap_rows_);
            staging_buffer_ = torch::empty({ staging_rows, max_feature_dim_ }, buf_opts);
        }
    }

    ce_fwd_targets_ = fwd_targets_host;
    is_setup_ = true;

    if (any_realloc_sync) {
        setup_sync(all_sync_handles);
    }

    // Unconditionally rebuild neighbor-only sync word pointers for the current topology.
    std::vector<int64_t> nbr_ptrs;
    if (sync_setup_) {
        nbr_ptrs.reserve(static_cast<size_t>(world_size_));
        for (int64_t r = 0; r < world_size_; ++r) {
            if (r == rank_)
                continue;
            const bool has_send = (so[r + 1] - so[r]) > 0;
            const bool has_recv = (ro[r + 1] - ro[r]) > 0;
            if ((has_send || has_recv) && remote_counters_[r] != 0) {
                nbr_ptrs.push_back(static_cast<int64_t>(remote_counters_[r]));
            }
        }
    }
    num_neighbors_ = static_cast<int64_t>(nbr_ptrs.size());
    if (num_neighbors_ > 0) {
        neighbor_word_ptrs_ = torch::tensor(nbr_ptrs, torch::dtype(torch::kInt64)).to(device);
    } else {
        neighbor_word_ptrs_.reset();
    }

    pending_release_buffers_.clear();

    if (graph_capture_mode_) {
        refresh_dev_meta();
    } else {
        dev_meta_ready_ = false;
    }
}

// ---------------------------------------------------------------------------
// Direct / legacy setup (retained for standalone IPCExchanger tests)
// ---------------------------------------------------------------------------

void IPCExchanger::setup(torch::Tensor x_buffer, torch::Tensor grad_recv_buffer,
                         const std::vector<std::vector<uint8_t>> &all_x_handles,
                         const std::vector<std::vector<uint8_t>> &all_grad_handles,
                         torch::Tensor send_offsets, torch::Tensor send_local_indices,
                         torch::Tensor recv_offsets, torch::Tensor all_recv_offsets,
                         torch::Tensor all_num_local, int64_t num_local, int64_t feature_dim,
                         int64_t rank, int64_t world_size)
{
    if (is_setup_)
        teardown();

    dev_meta_ready_ = false;
    rank_ = rank;
    world_size_ = world_size;
    max_feature_dim_ = feature_dim;
    num_local_ = num_local;
    num_slots_ = 1;

    device_id_ = x_buffer.device().index();
    use_fabric_ = supports_fabric_handles(device_id_);

    auto cpu_send_offsets = send_offsets.to(torch::kCPU).contiguous();
    auto cpu_recv_offsets = recv_offsets.to(torch::kCPU).contiguous();
    auto cpu_all_recv_offsets = all_recv_offsets.to(torch::kCPU).contiguous();
    auto cpu_all_num_local = all_num_local.to(torch::kCPU).contiguous();

    send_offsets_ = send_offsets.to(x_buffer.device()).contiguous();
    send_local_indices_ = send_local_indices.to(x_buffer.device()).contiguous();
    recv_offsets_ = recv_offsets.to(x_buffer.device()).contiguous();

    auto *so = cpu_send_offsets.data_ptr<int64_t>();
    auto *ro = cpu_recv_offsets.data_ptr<int64_t>();
    auto *aro = cpu_all_recv_offsets.data_ptr<int64_t>();
    auto *anl = cpu_all_num_local.data_ptr<int64_t>();

    total_send_ = so[world_size];
    total_recv_ = ro[world_size];

    opened_x_ptrs_.assign(world_size, nullptr);
    opened_grad_ptrs_.assign(world_size, nullptr);

#if defined(CUDA_VERSION) && (CUDA_VERSION >= 12030)
    if (use_fabric_) {
        remote_x_mappings_.assign(world_size, VmmMapping{});
        remote_grad_mappings_.assign(world_size, VmmMapping{});

        CUmemAllocationProp prop = {};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = device_id_;
        prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_FABRIC;

        size_t granularity = 0;
        CUresult res = cuMemGetAllocationGranularity(&granularity, &prop,
                                                     CU_MEM_ALLOC_GRANULARITY_MINIMUM);
        check_cu_call(res, "cuMemGetAllocationGranularity failed");

        for (int64_t r = 0; r < world_size; ++r) {
            if (r == rank)
                continue;

            {
                int64_t n_local_r = anl[r];
                int64_t total_recv_r = aro[r * (world_size + 1) + world_size];
                size_t num_bytes_x =
                        static_cast<size_t>(std::max<int64_t>(1, n_local_r + total_recv_r)) *
                        max_feature_dim_ * sizeof(float);
                size_t padded_size_x =
                        ((num_bytes_x + granularity - 1) / granularity) * granularity;

                CUmemFabricHandle f_handle;
                TORCH_CHECK(all_x_handles[r].size() == sizeof(f_handle),
                            "Invalid fabric handle size from rank ", r);
                std::memcpy(&f_handle, all_x_handles[r].data(), sizeof(f_handle));

                CUmemGenericAllocationHandle imported_handle;
                res = cuMemImportFromShareableHandle(&imported_handle, (void *)&f_handle,
                                                     CU_MEM_HANDLE_TYPE_FABRIC);
                check_cu_call(res, "cuMemImportFromShareableHandle (x) failed");

                CUdeviceptr remote_vaddr = 0;
                res = cuMemAddressReserve(&remote_vaddr, padded_size_x, 0, 0, 0);
                check_cu_call(res, "cuMemAddressReserve (x) failed");

                res = cuMemMap(remote_vaddr, padded_size_x, 0, imported_handle, 0);
                check_cu_call(res, "cuMemMap (x) failed");

                CUmemAccessDesc access_desc = {};
                access_desc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                access_desc.location.id = device_id_;
                access_desc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                res = cuMemSetAccess(remote_vaddr, padded_size_x, &access_desc, 1);
                check_cu_call(res, "cuMemSetAccess (x) failed");

                opened_x_ptrs_[r] = reinterpret_cast<void *>(remote_vaddr);
                remote_x_mappings_[r] = { remote_vaddr, padded_size_x, imported_handle };
            }

            {
                int64_t total_send_r = 0;
                for (int64_t j = 0; j < world_size; ++j) {
                    int64_t count_r_to_j =
                            aro[j * (world_size + 1) + r + 1] - aro[j * (world_size + 1) + r];
                    total_send_r += count_r_to_j;
                }
                size_t num_bytes_grad = static_cast<size_t>(std::max<int64_t>(1, total_send_r)) *
                        max_feature_dim_ * sizeof(float);
                size_t padded_size_grad =
                        ((num_bytes_grad + granularity - 1) / granularity) * granularity;

                CUmemFabricHandle f_handle;
                TORCH_CHECK(all_grad_handles[r].size() == sizeof(f_handle),
                            "Invalid fabric grad handle size from rank ", r);
                std::memcpy(&f_handle, all_grad_handles[r].data(), sizeof(f_handle));

                CUmemGenericAllocationHandle imported_handle;
                res = cuMemImportFromShareableHandle(&imported_handle, (void *)&f_handle,
                                                     CU_MEM_HANDLE_TYPE_FABRIC);
                check_cu_call(res, "cuMemImportFromShareableHandle (grad) failed");

                CUdeviceptr remote_vaddr = 0;
                res = cuMemAddressReserve(&remote_vaddr, padded_size_grad, 0, 0, 0);
                check_cu_call(res, "cuMemAddressReserve (grad) failed");

                res = cuMemMap(remote_vaddr, padded_size_grad, 0, imported_handle, 0);
                check_cu_call(res, "cuMemMap (grad) failed");

                CUmemAccessDesc access_desc = {};
                access_desc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                access_desc.location.id = device_id_;
                access_desc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                res = cuMemSetAccess(remote_vaddr, padded_size_grad, &access_desc, 1);
                check_cu_call(res, "cuMemSetAccess (grad) failed");

                opened_grad_ptrs_[r] = reinterpret_cast<void *>(remote_vaddr);
                remote_grad_mappings_[r] = { remote_vaddr, padded_size_grad, imported_handle };
            }
        }
    } else
#endif
    {
        for (int64_t r = 0; r < world_size; ++r) {
            if (r == rank)
                continue;

            {
                cudaIpcMemHandle_t h;
                TORCH_CHECK(all_x_handles[r].size() == sizeof(h),
                            "Invalid IPC handle size from rank ", r);
                std::memcpy(&h, all_x_handles[r].data(), sizeof(h));

                void *ptr = nullptr;
                auto err = cudaIpcOpenMemHandle(&ptr, h, cudaIpcMemLazyEnablePeerAccess);
                TORCH_CHECK(err == cudaSuccess, "cudaIpcOpenMemHandle (x) for rank ", r,
                            " failed: ", cudaGetErrorString(err));
                opened_x_ptrs_[r] = ptr;
            }

            {
                cudaIpcMemHandle_t h;
                TORCH_CHECK(all_grad_handles[r].size() == sizeof(h),
                            "Invalid IPC grad handle size from rank ", r);
                std::memcpy(&h, all_grad_handles[r].data(), sizeof(h));

                void *ptr = nullptr;
                auto err = cudaIpcOpenMemHandle(&ptr, h, cudaIpcMemLazyEnablePeerAccess);
                TORCH_CHECK(err == cudaSuccess, "cudaIpcOpenMemHandle (grad) for rank ", r,
                            " failed: ", cudaGetErrorString(err));
                opened_grad_ptrs_[r] = ptr;
            }
        }
    }

    std::vector<PushTarget> fwd_targets_host(world_size);
    for (int64_t r = 0; r < world_size; ++r) {
        if (r == rank) {
            fwd_targets_host[r] = { nullptr, 0, 0, so[r], 0 };
            continue;
        }

        int64_t recv_offset_on_r_from_us = aro[r * (world_size + 1) + rank];
        int64_t n_local_r = anl[r];

        fwd_targets_host[r].remote_ptr = static_cast<float *>(opened_x_ptrs_[r]);
        fwd_targets_host[r].slot_stride = 0;
        fwd_targets_host[r].remote_offset = n_local_r + recv_offset_on_r_from_us;
        fwd_targets_host[r].send_start = so[r];
        fwd_targets_host[r].send_count = so[r + 1] - so[r];
    }

    std::vector<PushTarget> bwd_targets_host(world_size);
    for (int64_t r = 0; r < world_size; ++r) {
        if (r == rank) {
            bwd_targets_host[r] = { nullptr, 0, 0, ro[r], 0 };
            continue;
        }

        int64_t offset_in_peer_grad = 0;
        for (int64_t j = 0; j < rank_; ++j) {
            int64_t count_r_to_j =
                    aro[j * (world_size + 1) + r + 1] - aro[j * (world_size + 1) + r];
            offset_in_peer_grad += count_r_to_j;
        }

        bwd_targets_host[r].remote_ptr = static_cast<float *>(opened_grad_ptrs_[r]);
        bwd_targets_host[r].slot_stride = 0;
        bwd_targets_host[r].remote_offset = offset_in_peer_grad;
        bwd_targets_host[r].send_start = ro[r];
        bwd_targets_host[r].send_count = ro[r + 1] - ro[r];
    }

    auto device = x_buffer.device();
    auto byte_opts = torch::TensorOptions().dtype(torch::kUInt8).device(device);

    fwd_targets_ =
            torch::empty({ static_cast<int64_t>(sizeof(PushTarget) * world_size) }, byte_opts);
    {
        auto err_cpy = cudaMemcpy(fwd_targets_.data_ptr(), fwd_targets_host.data(),
                                  sizeof(PushTarget) * world_size, cudaMemcpyHostToDevice);
        TORCH_CHECK(err_cpy == cudaSuccess,
                    "cudaMemcpy fwd_targets failed: ", cudaGetErrorString(err_cpy));
    }

    bwd_targets_ =
            torch::empty({ static_cast<int64_t>(sizeof(PushTarget) * world_size) }, byte_opts);
    {
        auto err_cpy = cudaMemcpy(bwd_targets_.data_ptr(), bwd_targets_host.data(),
                                  sizeof(PushTarget) * world_size, cudaMemcpyHostToDevice);
        TORCH_CHECK(err_cpy == cudaSuccess,
                    "cudaMemcpy bwd_targets failed: ", cudaGetErrorString(err_cpy));
    }

    if (total_send_ > 0) {
        auto buf_opts = torch::TensorOptions().dtype(torch::kFloat).device(device);
        staging_buffer_ = torch::empty({ total_send_, max_feature_dim_ }, buf_opts);
    }

    ce_fwd_targets_ = fwd_targets_host;
    is_setup_ = true;
}

// ---------------------------------------------------------------------------
// Push Forward / Backward
// ---------------------------------------------------------------------------

void IPCExchanger::launch_forward_impl(torch::Tensor x_slot_view, int64_t feature_dim,
                                       int64_t slot, cudaStream_t stream,
                                       int64_t ce_threshold_bytes)
{
    TORCH_CHECK(is_setup_, "IPCExchanger::push_forward: not set up");
    TORCH_CHECK(x_slot_view.is_cuda() && x_slot_view.is_contiguous(),
                "x_buffer must be contiguous CUDA tensor");
    TORCH_CHECK(feature_dim > 0 && feature_dim <= max_feature_dim_,
                "feature_dim (", feature_dim, ") must be in [1, ", max_feature_dim_, "]");

    if (total_send_ == 0)
        return;

    if (ce_threshold_bytes <= 0) {
        launch_gather_and_push(x_slot_view, send_offsets_, send_local_indices_, fwd_targets_,
                               total_send_, feature_dim, world_size_, slot, stream);
        return;
    }

    bool use_ce = false;
    for (int64_t r = 0; r < world_size_; ++r) {
        if (r == rank_)
            continue;
        int64_t bytes = ce_fwd_targets_[r].send_count * feature_dim * sizeof(float);
        if (bytes >= ce_threshold_bytes) {
            use_ce = true;
            break;
        }
    }

    if (!use_ce) {
        launch_gather_and_push(x_slot_view, send_offsets_, send_local_indices_, fwd_targets_,
                               total_send_, feature_dim, world_size_, slot, stream);
        return;
    }

    launch_gather_to_staging(x_slot_view, send_local_indices_, staging_buffer_, total_send_,
                             feature_dim, stream);

    for (int64_t r = 0; r < world_size_; ++r) {
        if (r == rank_)
            continue;

        const auto &tgt = ce_fwd_targets_[r];
        if (tgt.send_count == 0)
            continue;

        int64_t bytes = tgt.send_count * feature_dim * sizeof(float);
        float *src = staging_buffer_.data_ptr<float>() + tgt.send_start * feature_dim;
        float *dst = (tgt.remote_ptr + slot * tgt.slot_stride) + tgt.remote_offset * feature_dim;

        cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDefault, stream);
    }
}

void IPCExchanger::push_forward_slot(torch::Tensor x_slot_view, int64_t feature_dim, int64_t slot,
                                     cudaStream_t stream, int64_t ce_threshold_bytes)
{
    launch_forward_impl(x_slot_view, feature_dim, slot, stream, ce_threshold_bytes);
    record_push_complete(stream);
    wait_for_pushes(stream);
}

void IPCExchanger::push_backward_slot(torch::Tensor grad_output, int64_t feature_dim, int64_t slot,
                                      cudaStream_t stream)
{
    TORCH_CHECK(is_setup_, "IPCExchanger::push_backward: not set up");
    TORCH_CHECK(grad_output.is_cuda() && grad_output.is_contiguous(),
                "grad tensor must be contiguous CUDA tensor");
    TORCH_CHECK(feature_dim > 0 && feature_dim <= max_feature_dim_,
                "feature_dim (", feature_dim, ") must be in [1, ", max_feature_dim_, "]");

    launch_gather_ghost_grad_and_push(grad_output, recv_offsets_, bwd_targets_, num_local_,
                                      total_recv_, feature_dim, world_size_, slot, stream);
    record_push_complete(stream);
    wait_for_pushes(stream);
}

void IPCExchanger::push_forward(torch::Tensor x_buffer, cudaStream_t stream,
                                int64_t ce_threshold_bytes)
{
    int64_t f = x_buffer.dim() >= 2 ? x_buffer.size(1) : max_feature_dim_;
    launch_forward_impl(x_buffer, f, 0, stream, ce_threshold_bytes);
}

void IPCExchanger::push_backward(torch::Tensor grad_at_ghost, cudaStream_t stream)
{
    TORCH_CHECK(is_setup_, "IPCExchanger::push_backward: not set up");
    TORCH_CHECK(grad_at_ghost.is_cuda() && grad_at_ghost.is_contiguous(),
                "grad tensor must be contiguous CUDA tensor");
    int64_t f = grad_at_ghost.dim() >= 2 ? grad_at_ghost.size(1) : max_feature_dim_;
    launch_gather_ghost_grad_and_push(grad_at_ghost, recv_offsets_, bwd_targets_, num_local_,
                                      total_recv_, f, world_size_, 0, stream);
}

// --- IPC / Fabric push synchronization (generation counter) ---

std::vector<uint8_t> IPCExchanger::create_and_export_sync_handle()
{
    if (local_counter_ || local_counter_vaddr_) {
        if (sync_use_fabric_) {
#if defined(CUDA_VERSION) && (CUDA_VERSION >= 12030)
            if (local_counter_vaddr_) {
                cuMemUnmap(local_counter_vaddr_, local_counter_padded_size_);
                cuMemRelease(local_counter_handle_);
                cuMemAddressFree(local_counter_vaddr_, local_counter_padded_size_);
                local_counter_vaddr_ = 0;
                local_counter_padded_size_ = 0;
                local_counter_handle_ = 0;
            }
#endif
        } else {
            if (local_counter_) {
                cudaFree(local_counter_);
            }
        }
        local_counter_ = nullptr;
    }
    call_counter_ = 0;
    sync_word_ptrs_.reset();

    int device_id = 0;
    auto err_dev = cudaGetDevice(&device_id);
    TORCH_CHECK(err_dev == cudaSuccess, "cudaGetDevice failed: ", cudaGetErrorString(err_dev));
    sync_use_fabric_ = supports_fabric_handles(device_id);

#if defined(CUDA_VERSION) && (CUDA_VERSION >= 12030)
    if (sync_use_fabric_) {
        CUmemAllocationProp prop = {};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = device_id;
        prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_FABRIC;

        size_t granularity = 0;
        CUresult res = cuMemGetAllocationGranularity(&granularity, &prop,
                                                     CU_MEM_ALLOC_GRANULARITY_MINIMUM);
        check_cu_call(res, "cuMemGetAllocationGranularity (sync) failed");

        size_t padded_size = ((kSyncBytes + granularity - 1) / granularity) * granularity;
        local_counter_padded_size_ = padded_size;

        res = cuMemCreate(&local_counter_handle_, padded_size, &prop, 0);
        check_cu_call(res, "cuMemCreate (sync) failed");

        CUmemFabricHandle fabric_handle;
        std::memset(&fabric_handle, 0, sizeof(fabric_handle));
        res = cuMemExportToShareableHandle(&fabric_handle, local_counter_handle_,
                                           CU_MEM_HANDLE_TYPE_FABRIC, 0);
        check_cu_call(res, "cuMemExportToShareableHandle (sync) failed");

        res = cuMemAddressReserve(&local_counter_vaddr_, padded_size, 0, 0, 0);
        check_cu_call(res, "cuMemAddressReserve (sync) failed");

        res = cuMemMap(local_counter_vaddr_, padded_size, 0, local_counter_handle_, 0);
        check_cu_call(res, "cuMemMap (sync) failed");

        CUmemAccessDesc access_desc = {};
        access_desc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        access_desc.location.id = device_id;
        access_desc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        res = cuMemSetAccess(local_counter_vaddr_, padded_size, &access_desc, 1);
        check_cu_call(res, "cuMemSetAccess (sync) failed");

        local_counter_ = reinterpret_cast<uint32_t *>(local_counter_vaddr_);
        auto err_set = cudaMemset(local_counter_, 0, kSyncBytes);
        TORCH_CHECK(err_set == cudaSuccess,
                    "cudaMemset (sync) failed: ", cudaGetErrorString(err_set));

        std::vector<uint8_t> bytes(sizeof(CUmemFabricHandle));
        std::memcpy(bytes.data(), &fabric_handle, sizeof(CUmemFabricHandle));
        return bytes;
    }
#endif

    auto err = cudaMalloc(&local_counter_, kSyncBytes);
    TORCH_CHECK(err == cudaSuccess, "cudaMalloc (counter) failed: ", cudaGetErrorString(err));
    err = cudaMemset(local_counter_, 0, kSyncBytes);
    TORCH_CHECK(err == cudaSuccess, "cudaMemset (counter) failed: ", cudaGetErrorString(err));

    cudaIpcMemHandle_t handle;
    err = cudaIpcGetMemHandle(&handle, local_counter_);
    TORCH_CHECK(err == cudaSuccess,
                "cudaIpcGetMemHandle (counter) failed: ", cudaGetErrorString(err));

    std::vector<uint8_t> bytes(sizeof(handle));
    std::memcpy(bytes.data(), &handle, sizeof(handle));
    return bytes;
}

void IPCExchanger::setup_sync(const std::vector<std::vector<uint8_t>> &all_sync_handles)
{
    TORCH_CHECK(is_setup_, "setup_sync: must call setup() first");
    TORCH_CHECK(local_counter_ != nullptr || local_counter_vaddr_ != 0,
                "setup_sync: must call create_and_export_sync_handle() first");

    if (sync_use_fabric_) {
#if defined(CUDA_VERSION) && (CUDA_VERSION >= 12030)
        for (auto &mapping : remote_sync_mappings_) {
            if (mapping.vaddr) {
                cuMemUnmap(mapping.vaddr, mapping.padded_size);
                cuMemRelease(mapping.handle);
                cuMemAddressFree(mapping.vaddr, mapping.padded_size);
            }
        }
        remote_sync_mappings_.clear();
#endif
    } else {
        for (auto &p : remote_counters_) {
            if (p)
                cudaIpcCloseMemHandle(reinterpret_cast<void *>(p));
        }
    }
    remote_counters_.assign(world_size_, 0);

    int device_id = 0;
    cudaGetDevice(&device_id);

#if defined(CUDA_VERSION) && (CUDA_VERSION >= 12030)
    if (sync_use_fabric_) {
        remote_sync_mappings_.assign(world_size_, VmmMapping{});

        CUmemAllocationProp prop = {};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = device_id;
        prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_FABRIC;

        size_t granularity = 0;
        CUresult res = cuMemGetAllocationGranularity(&granularity, &prop,
                                                     CU_MEM_ALLOC_GRANULARITY_MINIMUM);
        check_cu_call(res, "cuMemGetAllocationGranularity (sync) failed");

        size_t padded_size = ((kSyncBytes + granularity - 1) / granularity) * granularity;

        for (int64_t r = 0; r < world_size_; ++r) {
            if (r == rank_)
                continue;

            CUmemFabricHandle f_handle;
            TORCH_CHECK(all_sync_handles[r].size() == sizeof(f_handle),
                        "Invalid fabric counter handle size from rank ", r);
            std::memcpy(&f_handle, all_sync_handles[r].data(), sizeof(f_handle));

            CUmemGenericAllocationHandle imported_handle;
            res = cuMemImportFromShareableHandle(&imported_handle, (void *)&f_handle,
                                                 CU_MEM_HANDLE_TYPE_FABRIC);
            check_cu_call(res, "cuMemImportFromShareableHandle (counter) failed");

            CUdeviceptr remote_vaddr = 0;
            res = cuMemAddressReserve(&remote_vaddr, padded_size, 0, 0, 0);
            check_cu_call(res, "cuMemAddressReserve (counter) failed");

            res = cuMemMap(remote_vaddr, padded_size, 0, imported_handle, 0);
            check_cu_call(res, "cuMemMap (counter) failed");

            CUmemAccessDesc access_desc = {};
            access_desc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            access_desc.location.id = device_id;
            access_desc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            res = cuMemSetAccess(remote_vaddr, padded_size, &access_desc, 1);
            check_cu_call(res, "cuMemSetAccess (counter) failed");

            remote_counters_[r] = remote_vaddr;
            remote_sync_mappings_[r] = { remote_vaddr, padded_size, imported_handle };
        }

        build_sync_word_ptrs();
        sync_setup_ = true;
        return;
    }
#endif

    for (int64_t r = 0; r < world_size_; ++r) {
        if (r == rank_)
            continue;

        cudaIpcMemHandle_t h;
        TORCH_CHECK(all_sync_handles[r].size() == sizeof(h),
                    "Invalid IPC counter handle size from rank ", r);
        std::memcpy(&h, all_sync_handles[r].data(), sizeof(h));

        void *ptr = nullptr;
        auto err = cudaIpcOpenMemHandle(&ptr, h, cudaIpcMemLazyEnablePeerAccess);
        TORCH_CHECK(err == cudaSuccess, "cudaIpcOpenMemHandle (counter) for rank ", r,
                    " failed: ", cudaGetErrorString(err));
        remote_counters_[r] = reinterpret_cast<CUdeviceptr>(ptr);
    }

    build_sync_word_ptrs();
    sync_setup_ = true;
}

void IPCExchanger::record_push_complete(cudaStream_t stream)
{
    TORCH_CHECK(sync_setup_, "record_push_complete: counter not set up");
    ++call_counter_;
    if (watchdog_local_.defined()) {
        uint32_t *slot = local_counter_ + 1 + (call_counter_ & 1u);
        auto err = cudaMemcpyAsync(slot, watchdog_local_.data_ptr(), sizeof(uint32_t),
                                   cudaMemcpyDeviceToDevice, stream);
        TORCH_CHECK(err == cudaSuccess, "watchdog flag write failed: ", cudaGetErrorString(err));
    }
    CUresult err =
            cuStreamWriteValue32(reinterpret_cast<CUstream>(stream),
                                 reinterpret_cast<CUdeviceptr>(local_counter_), call_counter_, 0);
    if (err != CUDA_SUCCESS) {
        const char *msg = nullptr;
        cuGetErrorString(err, &msg);
        TORCH_CHECK(false, "cuStreamWriteValue32 failed: ", (msg ? msg : "(unknown)"));
    }
}

void IPCExchanger::wait_for_pushes(cudaStream_t stream)
{
    TORCH_CHECK(sync_setup_, "wait_for_pushes: counter not set up");
    for (int64_t r = 0; r < world_size_; ++r) {
        if (r == rank_ || !remote_counters_[r])
            continue;
        CUresult err = cuStreamWaitValue32(reinterpret_cast<CUstream>(stream), remote_counters_[r],
                                           call_counter_, CU_STREAM_WAIT_VALUE_GEQ);
        if (err != CUDA_SUCCESS) {
            const char *msg = nullptr;
            cuGetErrorString(err, &msg);
            TORCH_CHECK(false, "cuStreamWaitValue32 for rank ", r,
                        " failed: ", (msg ? msg : "(unknown)"));
        }
    }
    if (watchdog_global_.defined() && sync_word_ptrs_.defined())
        launch_watchdog_or(sync_word_ptrs_, world_size_, call_counter_ & 1u, watchdog_global_,
                           stream);
}

void IPCExchanger::set_watchdog_flags(torch::Tensor local_flag, torch::Tensor global_flag)
{
    for (const auto *t : { &local_flag, &global_flag }) {
        TORCH_CHECK(t->is_cuda(), "set_watchdog_flags: flags must be CUDA tensors");
        TORCH_CHECK(t->scalar_type() == torch::kInt32 && t->numel() == 1 && t->is_contiguous(),
                    "set_watchdog_flags: flags must be contiguous int32 tensors with one element");
    }
    watchdog_local_ = local_flag;
    watchdog_global_ = global_flag;
    if (is_setup_ && graph_capture_mode_) {
        refresh_dev_meta();
    }
}

void IPCExchanger::clear_watchdog_flags()
{
    watchdog_local_.reset();
    watchdog_global_.reset();
    if (is_setup_ && graph_capture_mode_) {
        refresh_dev_meta();
    }
}

void IPCExchanger::sync_device_counter_to_host()
{
    if (!sync_setup_ || local_counter_ == nullptr)
        return;
    CudaDeviceGuard dev_guard(device_id_);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(device_id_).stream();
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    auto err = cudaStreamIsCapturing(stream, &cap);
    TORCH_CHECK(err == cudaSuccess, "cudaStreamIsCapturing failed: ", cudaGetErrorString(err));
    TORCH_CHECK(cap == cudaStreamCaptureStatusNone,
                "IPCExchanger: cannot sync device counter during a CUDA-graph capture");
    uint32_t host_counter = 0;
    err = cudaMemcpyAsync(&host_counter, local_counter_, sizeof(uint32_t), cudaMemcpyDeviceToHost,
                          stream);
    TORCH_CHECK(err == cudaSuccess,
                "sync_device_counter_to_host memcpy failed: ", cudaGetErrorString(err));
    err = cudaStreamSynchronize(stream);
    TORCH_CHECK(err == cudaSuccess,
                "sync_device_counter_to_host sync failed: ", cudaGetErrorString(err));
    call_counter_ = host_counter;
}

void IPCExchanger::refresh_dev_meta()
{
    dev_meta_ready_ = false;
    if (!graph_capture_mode_ || num_slots_ < 2 || !is_setup_ || !sync_setup_ ||
        local_counter_ == nullptr || !sync_word_ptrs_.defined() || x_buf_ptr_ == nullptr ||
        g_buf_ptr_ == nullptr) {
        return;
    }

    CudaDeviceGuard dev_guard(device_id_);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(device_id_).stream();
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    auto err = cudaStreamIsCapturing(stream, &cap);
    TORCH_CHECK(err == cudaSuccess, "cudaStreamIsCapturing failed: ", cudaGetErrorString(err));
    TORCH_CHECK(cap == cudaStreamCaptureStatusNone,
                "IPCExchanger: halo push state changed during a CUDA-graph capture (setup / "
                "drift-flag wiring / graph_capture_mode change must happen outside the capture)");

    DevPushMeta h{};
    h.x_buf = x_buf_ptr_;
    h.x_slot_stride = x_slot_stride_;
    h.g_buf = g_buf_ptr_;
    h.g_slot_stride = g_slot_stride_;
    h.send_idx = (send_local_indices_.defined() && send_local_indices_.numel() > 0)
            ? send_local_indices_.data_ptr<int64_t>()
            : nullptr;
    h.send_off = send_offsets_.data_ptr<int64_t>();
    h.recv_off = recv_offsets_.data_ptr<int64_t>();
    h.bwd_unique_atoms = (num_bwd_unique_ > 0 && bwd_unique_atoms_.defined())
            ? bwd_unique_atoms_.data_ptr<int64_t>()
            : nullptr;
    h.bwd_atom_offsets = (num_bwd_unique_ > 0 && bwd_atom_offsets_.defined())
            ? bwd_atom_offsets_.data_ptr<int64_t>()
            : nullptr;
    h.bwd_src_rows = (total_send_ > 0 && bwd_src_rows_.defined())
            ? bwd_src_rows_.data_ptr<int64_t>()
            : nullptr;
    h.fwd = reinterpret_cast<const PushTarget *>(fwd_targets_.data_ptr());
    h.bwd = reinterpret_cast<const PushTarget *>(bwd_targets_.data_ptr());
    h.my_counter = local_counter_;
    h.peer_words = sync_word_ptrs_.data_ptr<int64_t>();
    h.neighbor_words = (num_neighbors_ > 0 && neighbor_word_ptrs_.defined())
            ? neighbor_word_ptrs_.data_ptr<int64_t>()
            : nullptr;
    h.wd_local = (watchdog_local_.defined() && sync_word_ptrs_.defined())
            ? watchdog_local_.data_ptr<int32_t>()
            : nullptr;
    h.wd_global = (watchdog_global_.defined() && sync_word_ptrs_.defined())
            ? watchdog_global_.data_ptr<int32_t>()
            : nullptr;
    h.num_local = num_local_;
    h.total_send = total_send_;
    h.total_recv = total_recv_;
    h.num_bwd_unique = num_bwd_unique_;
    h.world_size = world_size_;
    h.rank = rank_;
    h.num_neighbors = num_neighbors_;

    if (dev_meta_ == nullptr) {
        err = cudaMalloc(reinterpret_cast<void **>(&dev_meta_), sizeof(DevPushMeta));
        TORCH_CHECK(err == cudaSuccess,
                    "cudaMalloc(DevPushMeta) failed: ", cudaGetErrorString(err));
    }
    err = cudaMemcpyAsync(dev_meta_, &h, sizeof(h), cudaMemcpyHostToDevice, stream);
    TORCH_CHECK(err == cudaSuccess, "DevPushMeta upload failed: ", cudaGetErrorString(err));
    err = cudaStreamSynchronize(stream);
    TORCH_CHECK(err == cudaSuccess, "DevPushMeta upload sync failed: ", cudaGetErrorString(err));
    dev_meta_ready_ = true;
}

void IPCExchanger::set_graph_capture_mode(bool enabled)
{
    if (!(is_setup_ || sync_setup_)) {
        graph_capture_mode_ = enabled;
        if (!enabled)
            dev_meta_ready_ = false;
        return;
    }

    {
        CudaDeviceGuard dev_guard(device_id_);
        cudaStream_t stream = c10::cuda::getCurrentCUDAStream(device_id_).stream();
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        auto err = cudaStreamIsCapturing(stream, &cap);
        TORCH_CHECK(err == cudaSuccess,
                    "cudaStreamIsCapturing failed: ", cudaGetErrorString(err));
        TORCH_CHECK(cap == cudaStreamCaptureStatusNone,
                    "IPCExchanger: cannot change graph_capture_mode during CUDA-graph capture");
    }

    if (sync_setup_ && local_counter_ != nullptr) {
        sync_device_counter_to_host();
    }

    graph_capture_mode_ = enabled;
    if (enabled && is_setup_) {
        refresh_dev_meta();
    } else if (!enabled) {
        dev_meta_ready_ = false;
    }
}

torch::Tensor IPCExchanger::exchange_forward(const torch::Tensor &local_features, int64_t n_out,
                                             cudaStream_t stream,
                                             int64_t /*ce_threshold_bytes*/)
{
    if (!graph_capture_mode_ || !dev_meta_ready_) {
        return {};
    }

    if (n_out < 0)
        n_out = num_local_ + total_recv_;

    TORCH_CHECK(local_features.dim() == 2 && local_features.is_cuda(),
                "local_features must be 2-D CUDA tensor [num_local=", num_local_, ", F], got ",
                local_features.sizes());
    TORCH_CHECK(local_features.device().index() == device_id_,
                "local_features device (", local_features.device().index(),
                ") != IPCExchanger device (", device_id_, ")");
    TORCH_CHECK(local_features.scalar_type() == torch::kFloat,
                "local_features must be float32 CUDA tensor");
    TORCH_CHECK(local_features.size(0) == num_local_,
                "local_features num_local mismatch: expected ", num_local_,
                ", got ", local_features.size(0));
    const int64_t F = local_features.size(1);
    TORCH_CHECK(F > 0 && F <= max_feature_dim_,
                "feature_dim ", F, " not in [1, ", max_feature_dim_, "]");
    TORCH_CHECK(n_out >= num_local_ + total_recv_,
                "n_out (", n_out, ") < num_local + total_recv (", num_local_ + total_recv_, ")");
    TORCH_CHECK(num_local_ > 0 || n_out == total_recv_, "padding rows need a local row 0");

    CudaDeviceGuard dev_guard(device_id_);
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    auto err = cudaStreamIsCapturing(stream, &cap);
    TORCH_CHECK(err == cudaSuccess, "cudaStreamIsCapturing failed: ", cudaGetErrorString(err));
    const bool capturing = (cap != cudaStreamCaptureStatusNone);
    const bool sync_watchdog = !capturing && watchdog_local_.defined() &&
            watchdog_global_.defined() && sync_word_ptrs_.defined();

    auto x = local_features.contiguous();
    auto out = torch::empty({ n_out, F }, x.options());
    if (num_local_ > 0)
        out.narrow(0, 0, num_local_).copy_(x);
    launch_dev_push(true, x.data_ptr<float>(), dev_meta_, F, grad_cap_rows_, stream);
    launch_dev_sync(dev_meta_, world_size_, sync_watchdog, stream);
    launch_dev_gather_ghosts(out.data_ptr<float>(), x.data_ptr<float>(), dev_meta_, num_local_,
                             n_out, F, stream);
    if (!capturing)
        ++call_counter_;
    return out;
}

torch::Tensor IPCExchanger::exchange_backward(const torch::Tensor &grad_output,
                                              cudaStream_t stream)
{
    if (!graph_capture_mode_ || !dev_meta_ready_) {
        return {};
    }

    TORCH_CHECK(grad_output.dim() == 2 && grad_output.is_cuda(),
                "grad_output must be 2-D CUDA tensor [>= num_local + total_recv = ",
                num_local_ + total_recv_, ", F], got ", grad_output.sizes());
    TORCH_CHECK(grad_output.device().index() == device_id_,
                "grad_output device (", grad_output.device().index(),
                ") != IPCExchanger device (", device_id_, ")");
    TORCH_CHECK(grad_output.scalar_type() == torch::kFloat,
                "grad_output must be float32 CUDA tensor");
    TORCH_CHECK(grad_output.size(0) >= num_local_ + total_recv_,
                "grad_output row mismatch: expected >= ", num_local_ + total_recv_,
                ", got ", grad_output.size(0));
    const int64_t F = grad_output.size(1);
    TORCH_CHECK(F > 0 && F <= max_feature_dim_,
                "feature_dim ", F, " not in [1, ", max_feature_dim_, "]");

    CudaDeviceGuard dev_guard(device_id_);
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    auto err = cudaStreamIsCapturing(stream, &cap);
    TORCH_CHECK(err == cudaSuccess, "cudaStreamIsCapturing failed: ", cudaGetErrorString(err));
    const bool capturing = (cap != cudaStreamCaptureStatusNone);
    const bool sync_watchdog = !capturing && watchdog_local_.defined() &&
            watchdog_global_.defined() && sync_word_ptrs_.defined();

    auto g = grad_output.contiguous();
    launch_dev_push(false, g.data_ptr<float>(), dev_meta_, F, x_cap_rows_, stream);
    auto grad_input = g.narrow(0, 0, num_local_).clone();
    launch_dev_sync(dev_meta_, world_size_, sync_watchdog, stream);
    launch_dev_bwd_reduce(grad_input.data_ptr<float>(), dev_meta_, F, grad_cap_rows_, stream);
    if (!capturing)
        ++call_counter_;
    return grad_input;
}

void IPCExchanger::build_sync_word_ptrs()
{
    std::vector<int64_t> ptrs(world_size_, 0);
    for (int64_t r = 0; r < world_size_; ++r)
        ptrs[r] = (r == rank_) ? reinterpret_cast<int64_t>(local_counter_)
                               : static_cast<int64_t>(remote_counters_[r]);
    int device_id = 0;
    cudaGetDevice(&device_id);
    sync_word_ptrs_ = torch::tensor(ptrs, torch::dtype(torch::kInt64))
                              .to(torch::Device(torch::kCUDA, device_id));
}

void IPCExchanger::teardown()
{
    dev_meta_ready_ = false;
    x_buf_ptr_ = nullptr;
    x_slot_stride_ = 0;
    g_buf_ptr_ = nullptr;
    g_slot_stride_ = 0;
    bwd_unique_atoms_.reset();
    bwd_atom_offsets_.reset();
    bwd_src_rows_.reset();
    num_bwd_unique_ = 0;
    neighbor_word_ptrs_.reset();
    num_neighbors_ = 0;

    if (sync_use_fabric_) {
#if defined(CUDA_VERSION) && (CUDA_VERSION >= 12030)
        for (auto &mapping : remote_sync_mappings_) {
            if (mapping.vaddr) {
                cuMemUnmap(mapping.vaddr, mapping.padded_size);
                cuMemRelease(mapping.handle);
                cuMemAddressFree(mapping.vaddr, mapping.padded_size);
            }
        }
        remote_sync_mappings_.clear();

        if (local_counter_vaddr_) {
            cuMemUnmap(local_counter_vaddr_, local_counter_padded_size_);
            cuMemRelease(local_counter_handle_);
            cuMemAddressFree(local_counter_vaddr_, local_counter_padded_size_);
            local_counter_vaddr_ = 0;
            local_counter_padded_size_ = 0;
            local_counter_handle_ = 0;
        }
#endif
    } else {
        if (local_counter_) {
            cudaFree(local_counter_);
        }
        for (auto &p : remote_counters_) {
            if (p) {
                cudaIpcCloseMemHandle(reinterpret_cast<void *>(p));
                p = 0;
            }
        }
    }

    local_counter_ = nullptr;
    remote_counters_.clear();
    sync_word_ptrs_.reset();
    call_counter_ = 0;
    sync_setup_ = false;
    sync_use_fabric_ = false;

    if (!is_setup_)
        return;

    if (use_fabric_) {
#if defined(CUDA_VERSION) && (CUDA_VERSION >= 12030)
        for (auto &mapping : remote_x_mappings_) {
            if (mapping.vaddr) {
                cuMemUnmap(mapping.vaddr, mapping.padded_size);
                cuMemRelease(mapping.handle);
                cuMemAddressFree(mapping.vaddr, mapping.padded_size);
            }
        }
        remote_x_mappings_.clear();

        for (auto &mapping : remote_grad_mappings_) {
            if (mapping.vaddr) {
                cuMemUnmap(mapping.vaddr, mapping.padded_size);
                cuMemRelease(mapping.handle);
                cuMemAddressFree(mapping.vaddr, mapping.padded_size);
            }
        }
        remote_grad_mappings_.clear();
#endif
    } else {
        for (int64_t r = 0; r < world_size_; ++r) {
            if (r == rank_)
                continue;
            if (opened_x_ptrs_[r]) {
                cudaIpcCloseMemHandle(opened_x_ptrs_[r]);
                opened_x_ptrs_[r] = nullptr;
            }
            if (opened_grad_ptrs_[r]) {
                cudaIpcCloseMemHandle(opened_grad_ptrs_[r]);
                opened_grad_ptrs_[r] = nullptr;
            }
        }
    }

    opened_x_ptrs_.clear();
    opened_grad_ptrs_.clear();

    staging_buffer_.reset();
    ce_fwd_targets_.clear();
    fwd_targets_.reset();
    bwd_targets_.reset();
    cpu_send_offsets_.reset();
    cpu_recv_offsets_.reset();
    pending_release_buffers_.clear();

    x_cap_rows_ = 0;
    grad_cap_rows_ = 0;
    max_feature_dim_ = 0;

    is_setup_ = false;
    use_fabric_ = false;
}

} // namespace dynamis_model

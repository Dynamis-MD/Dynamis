// exchanger.cu — FeatureExchanger implementation.
// Manages double-buffered max_feature_dim halo buffers and delegates communication
// to a pluggable CommBackend (default: IPCExchanger for NVLink / Fabric one-sided push).

#include "dynamis_model/exchanger.hpp"
#include <c10/cuda/CUDAStream.h>
#include <cstdlib>
#include <cstring>

namespace dynamis_model
{

void launch_dev_push(bool forward, const float *src, const DevPushMeta *m, int64_t F,
                     int64_t rows_cap, cudaStream_t stream, int64_t slot = -1);
void launch_dev_sync(const DevPushMeta *m, int64_t world_size, cudaStream_t stream);
void launch_dev_gather_ghosts(float *out, const float *row0, const DevPushMeta *m,
                              int64_t num_local, int64_t n_out, int64_t F, cudaStream_t stream);
void launch_dev_index_add(float *gin, const DevPushMeta *m, int64_t F, int64_t rows_cap,
                          cudaStream_t stream);

FeatureExchanger::FeatureExchanger(const std::string &backend_type)
{
    const char *sync = std::getenv("DYNAMIS_PUSH_SYNC");
    dev_sync_ = !(sync != nullptr && std::strcmp(sync, "host") == 0);
    if (backend_type.empty() || backend_type == "ipc") {
        backend_ = std::make_unique<IPCExchanger>();
    } else {
        TORCH_CHECK(false, "Unsupported FeatureExchanger C++ backend: '", backend_type,
                    "'. Supported backends: 'ipc'.");
    }
}

FeatureExchanger::~FeatureExchanger()
{
    if (is_setup())
        teardown();
    if (dev_meta_)
        cudaFree(dev_meta_);
}

std::vector<uint8_t> FeatureExchanger::prepare_setup(
    const dynamis_state::PartitionMessagePassingInfo &partition_info,
    int64_t max_feature_dim,
    int64_t rank,
    int64_t world_size,
    int64_t device_index)
{
    TORCH_CHECK(backend_ != nullptr, "FeatureExchanger: backend is null");
    TORCH_CHECK(max_feature_dim > 0, "FeatureExchanger: max_feature_dim must be positive");

    auto cpu_so = partition_info.send_offsets.to(torch::kCPU, torch::kInt64).contiguous();
    auto cpu_ro = partition_info.recv_offsets.to(torch::kCPU, torch::kInt64).contiguous();

    num_local_ = partition_info.partition_indices.numel();
    world_size_ = world_size;
    total_send_ = cpu_so.data_ptr<int64_t>()[world_size];
    total_recv_ = cpu_ro.data_ptr<int64_t>()[world_size];
    num_slots_ = 2;

    send_local_indices_ =
            partition_info.send_local_indices
                    .to(torch::Device(torch::kCUDA, device_index), torch::kInt64)
                    .contiguous();

    auto meta = backend_->prepare_local_metadata(x_buffer_, grad_recv_buffer_, partition_info,
                                                 max_feature_dim, rank, world_size, device_index);
    max_feature_dim_ = backend_->max_feature_dim();
    return meta;
}

void FeatureExchanger::complete_setup(const std::vector<std::vector<uint8_t>> &all_rank_metadata)
{
    TORCH_CHECK(backend_ != nullptr, "FeatureExchanger: backend is null");
    backend_->connect(all_rank_metadata);
    refresh_dev_meta();
}

void FeatureExchanger::refresh_dev_meta()
{
    dev_meta_ready_ = false;
    if (!dev_sync_ || num_slots_ < 2)
        return;
    auto *ipc = dynamic_cast<IPCExchanger *>(backend_.get());
    if (ipc == nullptr || !ipc->is_setup() || !ipc->sync_ready() || !x_buffer_.defined() ||
        !grad_recv_buffer_.defined())
        return;
    auto dev = x_buffer_.device();
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev.index()).stream();
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(stream, &cap);
    TORCH_CHECK(cap == cudaStreamCaptureStatusNone,
                "FeatureExchanger: halo push state changed during a CUDA-graph capture (setup / "
                "drift-flag wiring "
                "must happen outside the capture)");
    DevPushMeta h{ };
    ipc->fill_dev_meta(h);
    h.x_buf = x_buffer_.data_ptr<float>();
    const int64_t x_rows = ipc->x_capacity_rows() > 0 ? ipc->x_capacity_rows()
                                                       : x_buffer_.size(0) / num_slots_;
    h.x_slot_stride = x_rows * x_buffer_.size(1);
    h.g_buf = grad_recv_buffer_.data_ptr<float>();
    h.g_slot_stride = (grad_recv_buffer_.size(0) / num_slots_) * grad_recv_buffer_.size(1);
    if (dev_meta_ == nullptr) {
        auto err = cudaMalloc(reinterpret_cast<void **>(&dev_meta_), sizeof(DevPushMeta));
        TORCH_CHECK(err == cudaSuccess,
                    "cudaMalloc(DevPushMeta) failed: ", cudaGetErrorString(err));
    }
    // stream-ordered after every earlier push / graph replay that still reads the old state
    auto err = cudaMemcpyAsync(dev_meta_, &h, sizeof(h), cudaMemcpyHostToDevice, stream);
    TORCH_CHECK(err == cudaSuccess, "DevPushMeta upload failed: ", cudaGetErrorString(err));
    err = cudaStreamSynchronize(stream);
    TORCH_CHECK(err == cudaSuccess, "DevPushMeta upload sync failed: ", cudaGetErrorString(err));
    dev_meta_ready_ = true;
}

torch::Tensor FeatureExchanger::feature_push_forward_dev(const torch::Tensor &local_features,
                                                         int64_t n_out)
{
    TORCH_CHECK(replay_safe(), "FeatureExchanger: device-sync push not set up");
    TORCH_CHECK(local_features.dim() == 2 && local_features.size(0) == num_local_ &&
                        local_features.scalar_type() == torch::kFloat && local_features.is_cuda(),
                "local_features must be float32 CUDA [num_local=", num_local_, ", F], got ",
                local_features.sizes());
    const int64_t F = local_features.size(1);
    TORCH_CHECK(F > 0 && F <= max_feature_dim_, "feature_dim ", F, " not in [1, ", max_feature_dim_,
                "]");
    if (n_out < 0)
        n_out = num_local_ + total_recv_;
    TORCH_CHECK(n_out >= num_local_ + total_recv_, "n_out (", n_out, ") < num_local + total_recv (",
                num_local_ + total_recv_, ")");
    TORCH_CHECK(num_local_ > 0 || n_out == total_recv_, "padding rows need a local row 0");
    auto *ipc = static_cast<IPCExchanger *>(backend_.get());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(local_features.device().index()).stream();
    auto x = local_features.contiguous();
    auto out = torch::empty({ n_out, F }, x.options());
    if (num_local_ > 0)
        out.narrow(0, 0, num_local_).copy_(x);
    launch_dev_push(true, x.data_ptr<float>(), dev_meta_, F, ipc->grad_capacity_rows(), stream);
    launch_dev_sync(dev_meta_, world_size_, stream);
    launch_dev_gather_ghosts(out.data_ptr<float>(), x.data_ptr<float>(), dev_meta_, num_local_,
                             n_out, F, stream);
    ipc->note_device_push();
    return out;
}

torch::Tensor FeatureExchanger::feature_push_forward_slot(const torch::Tensor &local_features,
                                                          int64_t n_out, int64_t slot)
{
    TORCH_CHECK(replay_safe(), "FeatureExchanger: device-sync push not set up");
    auto *ipc = static_cast<IPCExchanger *>(backend_.get());
    TORCH_CHECK(slot >= 2 && slot < ipc->x_slots(), "persistent slot ", slot, " not in [2, ",
                ipc->x_slots(), ")");
    TORCH_CHECK(local_features.dim() == 2 && local_features.size(0) == num_local_ &&
                        local_features.scalar_type() == torch::kFloat && local_features.is_cuda(),
                "local_features must be float32 CUDA [num_local=", num_local_, ", F], got ",
                local_features.sizes());
    const int64_t F = local_features.size(1);
    TORCH_CHECK(F > 0 && F <= max_feature_dim_, "feature_dim ", F, " not in [1, ", max_feature_dim_,
                "]");
    if (n_out < 0)
        n_out = num_local_ + total_recv_;
    TORCH_CHECK(n_out >= num_local_ + total_recv_, "n_out (", n_out, ") < num_local + total_recv (",
                num_local_ + total_recv_, ")");
    const int64_t cap = ipc->x_capacity_rows();
    TORCH_CHECK(n_out <= cap, "n_out (", n_out, ") exceeds the x slot capacity (", cap,
                "): set_x_layout(min_x_rows) before setup");
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(local_features.device().index()).stream();
    // rows are dense with stride F inside a slot (the peers' push kernels write ghost j at row
    // num_local + j)
    // A tensor of its own over the slot's memory, not a view of x_buffer_: views share the base's
    // autograd version counter, so writing slot k would invalidate the slots of earlier pushes
    // saved for backward. The deleter holds x_buffer_'s storage alive.
    float *slot_ptr = x_buffer_.data_ptr<float>() + slot * cap * x_buffer_.size(1);
    auto view = torch::from_blob(
            slot_ptr, { n_out, F }, [keep = x_buffer_](void *) mutable { keep.reset(); },
            x_buffer_.options());
    auto x = local_features.contiguous();
    if (num_local_ > 0)
        view.narrow(0, 0, num_local_).copy_(x);
    launch_dev_push(true, x.data_ptr<float>(), dev_meta_, F, ipc->grad_capacity_rows(), stream,
                    slot);
    launch_dev_sync(dev_meta_, world_size_, stream);
    ipc->note_device_push();
    return view;
}

torch::Tensor FeatureExchanger::feature_push_backward_dev(const torch::Tensor &grad_output)
{
    TORCH_CHECK(replay_safe(), "FeatureExchanger: device-sync push not set up");
    TORCH_CHECK(grad_output.dim() == 2 && grad_output.size(0) >= num_local_ + total_recv_ &&
                        grad_output.scalar_type() == torch::kFloat && grad_output.is_cuda(),
                "grad_output must be float32 CUDA [>= num_local + total_recv = ",
                num_local_ + total_recv_, ", F], got ", grad_output.sizes());
    const int64_t F = grad_output.size(1);
    TORCH_CHECK(F > 0 && F <= max_feature_dim_, "feature_dim ", F, " not in [1, ", max_feature_dim_,
                "]");
    auto *ipc = static_cast<IPCExchanger *>(backend_.get());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(grad_output.device().index()).stream();
    auto g = grad_output.contiguous();
    launch_dev_push(false, g.data_ptr<float>(), dev_meta_, F, ipc->x_capacity_rows(), stream);
    auto grad_input = g.narrow(0, 0, num_local_).clone();
    launch_dev_sync(dev_meta_, world_size_, stream);
    launch_dev_index_add(grad_input.data_ptr<float>(), dev_meta_, F, ipc->grad_capacity_rows(),
                         stream);
    ipc->note_device_push();
    return grad_input;
}

void FeatureExchanger::teardown()
{
    dev_meta_ready_ = false;
    if (backend_)
        backend_->teardown();
    x_buffer_.reset();
    grad_recv_buffer_.reset();
    send_local_indices_.reset();
}

torch::Tensor FeatureExchanger::feature_push_forward(const torch::Tensor &local_features)
{
    TORCH_CHECK(is_setup(),
                "FeatureExchanger: not set up. Call prepare_setup()/complete_setup() first.");
    if (replay_safe())
        return feature_push_forward_dev(local_features, -1);
    TORCH_CHECK(local_features.dim() == 2,
                "local_features must be 2-D [num_local, feature_dim], got dim=",
                local_features.dim());

    int64_t N_local = num_local_;
    int64_t F = local_features.size(1);

    TORCH_CHECK(local_features.size(0) == N_local,
                "local_features num_local mismatch: expected ", N_local,
                ", got ", local_features.size(0));
    TORCH_CHECK(F > 0 && F <= max_feature_dim_,
                "local_features feature_dim (", F, ") exceeds configured max_feature_dim (",
                max_feature_dim_, ")");

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(
        local_features.device().index()).stream();

    int64_t slot = (num_slots_ > 1) ? backend_->next_slot() : 0;
    // backends without a capacity (manually set-up buffers): the buffer holds num_slots_ equal slots
    int64_t x_rows_per_slot = backend_->x_capacity_rows() > 0 ? backend_->x_capacity_rows()
                                                              : x_buffer_.size(0) / num_slots_;
    int64_t total_atoms = N_local + total_recv_;
    TORCH_CHECK(total_atoms <= x_rows_per_slot,
                "FeatureExchanger: active atom count (", total_atoms,
                ") exceeds x_buffer slot capacity (", x_rows_per_slot, ")");
    auto x_slot = x_buffer_.narrow(0, slot * x_rows_per_slot, x_rows_per_slot);

    auto x_view = x_slot.reshape({ -1 }).slice(0, 0, total_atoms * F).view({ total_atoms, F });

    if (N_local > 0) {
        x_view.narrow(0, 0, N_local).copy_(local_features);
    }

    backend_->push_forward_slot(x_view, F, slot, stream, ce_threshold_bytes_);

    return x_view.clone();
}

torch::Tensor FeatureExchanger::feature_push_backward(const torch::Tensor &grad_output)
{
    TORCH_CHECK(is_setup(),
                "FeatureExchanger: not set up. Call prepare_setup()/complete_setup() first.");
    if (replay_safe()) {
        TORCH_CHECK(grad_output.dim() == 2 && grad_output.size(0) == num_local_ + total_recv_,
                    "grad_output row mismatch: expected ", num_local_ + total_recv_, ", got ",
                    grad_output.sizes());
        return feature_push_backward_dev(grad_output);
    }
    TORCH_CHECK(grad_output.dim() == 2,
                "grad_output must be 2-D [num_local + total_recv, feature_dim], got dim=",
                grad_output.dim());

    int64_t N_local = num_local_;
    int64_t F = grad_output.size(1);

    TORCH_CHECK(grad_output.size(0) == N_local + total_recv_,
                "grad_output row mismatch: expected ", N_local + total_recv_,
                ", got ", grad_output.size(0));
    TORCH_CHECK(F > 0 && F <= max_feature_dim_,
                "grad_output feature_dim (", F, ") exceeds configured max_feature_dim (",
                max_feature_dim_, ")");

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(
        grad_output.device().index()).stream();

    auto grad_contig = grad_output.is_contiguous() ? grad_output : grad_output.contiguous();
    int64_t slot = (num_slots_ > 1) ? backend_->next_slot() : 0;

    backend_->push_backward_slot(grad_contig, F, slot, stream);

    torch::Tensor grad_input = grad_output.narrow(0, 0, N_local).clone();

    if (total_send_ > 0) {
        int64_t grad_rows_per_slot = grad_recv_buffer_.size(0) / num_slots_;
        TORCH_CHECK(total_send_ <= grad_rows_per_slot,
                    "FeatureExchanger: total_send (", total_send_,
                    ") exceeds grad_recv_buffer slot capacity (", grad_rows_per_slot, ")");
        auto grad_slot = grad_recv_buffer_.narrow(0, slot * grad_rows_per_slot, grad_rows_per_slot);
        auto grad_view = grad_slot.reshape({ -1 }).slice(0, 0, total_send_ * F).view({ total_send_, F });
        grad_input.index_add_(0, send_local_indices_, grad_view);
    }

    return grad_input;
}

// --- Legacy IPC setup helpers ---

std::vector<uint8_t> FeatureExchanger::export_ipc_handle(torch::Tensor buffer)
{
    auto *ipc = dynamic_cast<IPCExchanger *>(backend_.get());
    TORCH_CHECK(ipc != nullptr, "export_ipc_handle is only supported on IPCExchanger backend");
    return ipc->export_ipc_handle(buffer);
}

void FeatureExchanger::setup_ipc(
    torch::Tensor x_buffer,
    torch::Tensor grad_recv_buffer,
    const std::vector<std::vector<uint8_t>> &all_x_handles,
    const std::vector<std::vector<uint8_t>> &all_grad_handles,
    torch::Tensor send_offsets,
    torch::Tensor send_local_indices,
    torch::Tensor recv_offsets,
    torch::Tensor all_recv_offsets,
    torch::Tensor all_num_local,
    int64_t num_local,
    int64_t feature_dim,
    int64_t rank,
    int64_t world_size)
{
    auto *ipc = dynamic_cast<IPCExchanger *>(backend_.get());
    TORCH_CHECK(ipc != nullptr, "setup_ipc is only supported on IPCExchanger backend");

    x_buffer_ = x_buffer;
    grad_recv_buffer_ = grad_recv_buffer;
    num_local_ = num_local;
    max_feature_dim_ = feature_dim;
    num_slots_ = 1;
    world_size_ = world_size;
    dev_meta_ready_ = false; // legacy single-slot setup: host-sync path
    send_local_indices_ = send_local_indices.to(x_buffer.device(), torch::kInt64).contiguous();

    ipc->setup(x_buffer, grad_recv_buffer,
               all_x_handles, all_grad_handles,
               send_offsets, send_local_indices,
               recv_offsets, all_recv_offsets, all_num_local,
               num_local, feature_dim, rank, world_size);

    total_send_ = ipc->total_send();
    total_recv_ = ipc->total_recv();
}

std::vector<uint8_t> FeatureExchanger::create_and_export_sync_handle()
{
    auto *ipc = dynamic_cast<IPCExchanger *>(backend_.get());
    TORCH_CHECK(ipc != nullptr,
                "create_and_export_sync_handle is only supported on IPCExchanger backend");
    return ipc->create_and_export_sync_handle();
}

void FeatureExchanger::setup_sync(const std::vector<std::vector<uint8_t>> &all_sync_handles)
{
    auto *ipc = dynamic_cast<IPCExchanger *>(backend_.get());
    TORCH_CHECK(ipc != nullptr, "setup_sync is only supported on IPCExchanger backend");
    ipc->setup_sync(all_sync_handles);
}

void FeatureExchanger::record_push_complete()
{
    auto *ipc = dynamic_cast<IPCExchanger *>(backend_.get());
    TORCH_CHECK(ipc != nullptr, "record_push_complete is only supported on IPCExchanger backend");
    ipc->record_push_complete(0);
}

void FeatureExchanger::wait_for_pushes()
{
    auto *ipc = dynamic_cast<IPCExchanger *>(backend_.get());
    TORCH_CHECK(ipc != nullptr, "wait_for_pushes is only supported on IPCExchanger backend");
    ipc->wait_for_pushes(0);
}

} // namespace dynamis_model

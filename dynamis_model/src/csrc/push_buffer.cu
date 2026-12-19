#include "dynamis_model/macros.hpp"
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstdint>

template <typename T>
__global__ void push_buffer_gather_kernel(
    const T* __restrict__ input,
    T* __restrict__ buffer,
    const int64_t* __restrict__ input_locs,
    int64_t num_indices,
    int64_t width)
{
    int64_t row = static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    int64_t col = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    if (row < num_indices && col < width) {
        int64_t src_row = input_locs[row];
        buffer[row * width + col] = input[src_row * width + col];
    }
}

static inline int64_t select_copy_width(int64_t row_bytes, uintptr_t align_bits)
{
    if ((row_bytes & 15) == 0 && (align_bits & 15) == 0) return 16;
    if ((row_bytes & 7) == 0 && (align_bits & 7) == 0) return 8;
    if ((row_bytes & 3) == 0 && (align_bits & 3) == 0) return 4;
    if ((row_bytes & 1) == 0 && (align_bits & 1) == 0) return 2;
    return 1;
}

namespace dynamis_model
{

at::Tensor push_buffer_create(at::Tensor input, at::Tensor buffer, at::Tensor input_locs) {
    // Base input checks
    CHECK_INPUT(input);
    CHECK_INPUT(buffer);
    CHECK_INPUT(input_locs);
    TORCH_CHECK(input.dim() == 2, "input must have 2 dimensions");
    TORCH_CHECK(buffer.dim() == 2, "buffer must have 2 dimensions");
    TORCH_CHECK(input_locs.dim() == 1, "input_locs must have 1 dimension");
    TORCH_CHECK(buffer.size(0) == input_locs.size(0), "buffer rows must match size of input_locs");
    TORCH_CHECK(buffer.size(1) == input.size(1), "input and buffer must have same number of columns");
    TORCH_CHECK(input.scalar_type() == buffer.scalar_type(),
                "input and buffer must have the same datatype, got ",
                input.scalar_type(), " and ", buffer.scalar_type());
    TORCH_CHECK(!input.is_quantized() && input.layout() == at::kStrided,
                "input must be a strided non-quantized tensor");
    TORCH_CHECK(input_locs.scalar_type() == at::kLong, "input_locs datatype must be int64");
    TORCH_CHECK(buffer.device() == input.device() && input_locs.device() == input.device(),
                "input, buffer, and input_locs must be on the same CUDA device");

    // Obtain dims
    int64_t num_indices = input_locs.size(0);
    int64_t feature_dim = input.size(1);
    int64_t elem_size = static_cast<int64_t>(input.element_size());
    TORCH_CHECK(elem_size == 1 || elem_size == 2 || elem_size == 4 || elem_size == 8 || elem_size == 16,
                "Unsupported element size for push_buffer_create: ", elem_size,
                " bytes (dtype=", input.scalar_type(), ")");

    // Check for early return
    if (num_indices == 0 || feature_dim == 0) {
        return buffer;
    }

    int64_t row_bytes = feature_dim * elem_size;
    uintptr_t align_bits = reinterpret_cast<uintptr_t>(input.data_ptr()) |
                           reinterpret_cast<uintptr_t>(buffer.data_ptr());
    int64_t copy_width = select_copy_width(row_bytes, align_bits);
    int64_t width = row_bytes / copy_width;

    // Grid dims capped at 65535 (CUDA hardware limit)
    TORCH_CHECK(num_indices <= 65535LL * 32, "num_indices exceeds max kernel coverage");
    TORCH_CHECK(width <= 65535LL * 32, "feature_dim exceeds max kernel coverage");

    // Claim CUDA device
    at::cuda::CUDAGuard device_guard(input.device());

    // Obtain CUDA stream
    auto stream = at::cuda::getCurrentCUDAStream();

    // Extract raw pointers
    const void* input_ptr = input.data_ptr();
    void* buffer_ptr = buffer.data_ptr();
    const int64_t* input_locs_ptr = input_locs.data_ptr<int64_t>();

    // 32x32 threads per block, enough blocks to cover all rows and word columns
    dim3 block_dims(32, 32, 1);
    dim3 grid_dims(
        static_cast<unsigned int>((width + block_dims.x - 1) / block_dims.x),
        static_cast<unsigned int>((num_indices + block_dims.y - 1) / block_dims.y),
        1);

    // Launch templated kernel using the widest alignment-safe copy width
    switch (copy_width) {
        case 16:
            push_buffer_gather_kernel<uint4><<<grid_dims, block_dims, 0, stream>>>(
                static_cast<const uint4*>(input_ptr),
                static_cast<uint4*>(buffer_ptr),
                input_locs_ptr, num_indices, width);
            break;
        case 8:
            push_buffer_gather_kernel<uint64_t><<<grid_dims, block_dims, 0, stream>>>(
                static_cast<const uint64_t*>(input_ptr),
                static_cast<uint64_t*>(buffer_ptr),
                input_locs_ptr, num_indices, width);
            break;
        case 4:
            push_buffer_gather_kernel<uint32_t><<<grid_dims, block_dims, 0, stream>>>(
                static_cast<const uint32_t*>(input_ptr),
                static_cast<uint32_t*>(buffer_ptr),
                input_locs_ptr, num_indices, width);
            break;
        case 2:
            push_buffer_gather_kernel<uint16_t><<<grid_dims, block_dims, 0, stream>>>(
                static_cast<const uint16_t*>(input_ptr),
                static_cast<uint16_t*>(buffer_ptr),
                input_locs_ptr, num_indices, width);
            break;
        default:
            push_buffer_gather_kernel<uint8_t><<<grid_dims, block_dims, 0, stream>>>(
                static_cast<const uint8_t*>(input_ptr),
                static_cast<uint8_t*>(buffer_ptr),
                input_locs_ptr, num_indices, width);
            break;
    }

    // Check for launch errors
    CUDACHECK(cudaGetLastError());

    // Return final buffer
    return buffer;
}

} // namespace dynamis_model

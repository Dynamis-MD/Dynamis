#include "dynamis_state/drift.hpp"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <algorithm>
#include <initializer_list>

namespace dynamis_state {

namespace {

__global__ void drift_flag_kernel(const float *__restrict__ cur, const float *__restrict__ ref,
                                  const float *__restrict__ vel, float *__restrict__ prev_vel,
                                  int *__restrict__ flag, float threshold, float dt, int64_t n)
{
    int word = 0;
    for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < n;
         i += (int64_t)gridDim.x * blockDim.x) {
        const int64_t k = 3 * i;
        float dx = cur[k] - ref[k], dy = cur[k + 1] - ref[k + 1], dz = cur[k + 2] - ref[k + 2];
        float vx = vel[k], vy = vel[k + 1], vz = vel[k + 2];
        float ax = vx - prev_vel[k], ay = vy - prev_vel[k + 1], az = vz - prev_vel[k + 2];
        float d = sqrtf(dx * dx + dy * dy + dz * dz);
        float reach = d + dt * (sqrtf(vx * vx + vy * vy + vz * vz) +
                                sqrtf(ax * ax + ay * ay + az * az));
        word |= (reach >= threshold ? 1 : 0) | (d > threshold ? 2 : 0);
        prev_vel[k] = vx;
        prev_vel[k + 1] = vy;
        prev_vel[k + 2] = vz;
    }
    // One atomic per warp, and only if some lane has a bit set (rare).
    for (int off = 16; off > 0; off >>= 1)
        word |= __shfl_xor_sync(0xffffffff, word, off);
    if (word && (threadIdx.x & 31) == 0)
        atomicOr(flag, word);
}

} // namespace

void write_drift_flag(const torch::Tensor &cur, const torch::Tensor &ref, const torch::Tensor &vel,
                      torch::Tensor &prev_vel, torch::Tensor &flag, double threshold, double dt)
{
    for (const torch::Tensor *t : std::initializer_list<const torch::Tensor *>{ &cur, &ref, &vel, &prev_vel }) {
        TORCH_CHECK(t->is_cuda() && t->scalar_type() == at::kFloat && t->is_contiguous() &&
                            t->dim() == 2 && t->size(1) == 3,
                    "write_drift_flag: positions/velocities must be contiguous [N, 3] float32 CUDA");
        TORCH_CHECK(t->size(0) == cur.size(0), "write_drift_flag: N mismatch");
    }
    TORCH_CHECK(flag.is_cuda() && flag.scalar_type() == at::kInt && flag.numel() == 1,
                "write_drift_flag: flag must be int32 [1] CUDA");
    c10::cuda::CUDAGuard guard(cur.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    C10_CUDA_CHECK(cudaMemsetAsync(flag.data_ptr<int>(), 0, sizeof(int), stream));
    const int64_t n = cur.size(0);
    if (n == 0)
        return;
    constexpr int block = 256;
    const int grid = (int)std::min<int64_t>((n + block - 1) / block, 1024);
    drift_flag_kernel<<<grid, block, 0, stream>>>(
            cur.data_ptr<float>(), ref.data_ptr<float>(), vel.data_ptr<float>(),
            prev_vel.data_ptr<float>(), flag.data_ptr<int>(), (float)threshold, (float)dt, n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace dynamis_state

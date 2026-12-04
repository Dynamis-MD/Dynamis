#pragma once
#include <torch/extension.h>

namespace dynamis_state {

// Drift-watchdog word for this rank, in one kernel (see SimState.write_local_drift_flag).
// With d_i = |cur_i - ref_i| and reach_i = d_i + dt * (|vel_i| + |vel_i - prev_vel_i|):
//   flag = (any reach_i >= threshold) * 1 | (any d_i > threshold) * 2
// and prev_vel <- vel. cur/ref/vel/prev_vel: [N, 3] float32 CUDA; flag: [1] int32 CUDA.
void write_drift_flag(const torch::Tensor &cur, const torch::Tensor &ref, const torch::Tensor &vel,
                      torch::Tensor &prev_vel, torch::Tensor &flag, double threshold, double dt);

} // namespace dynamis_state

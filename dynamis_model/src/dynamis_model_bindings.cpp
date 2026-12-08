#include "dynamis_model/exchanger.hpp"
#include <torch/extension.h>
#include "dynamis_model/push_buffer.hpp"

PYBIND11_MODULE(dynamis_model_impl, m)
{
    m.def("push_buffer_create", &dynamis_model::push_buffer_create,
          "Gather rows into buffer by index");
    m.def("supports_fabric_handles", &dynamis_model::supports_fabric_handles,
          "Check if fabric handles (multi-node NVLink / NVL72) are supported",
          py::arg("device_id") = -1);

    py::class_<dynamis_model::CommBackend>(m, "CommBackend");

    py::class_<dynamis_model::IPCExchanger, dynamis_model::CommBackend>(m, "IPCExchanger")
            .def(py::init<>())
            .def_static("supports_fabric_handles",
                        &dynamis_model::IPCExchanger::supports_fabric_handles,
                        "Check if fabric handles are supported on the device",
                        py::arg("device_id") = -1)
            .def_static("allocate_ipc_buffer", &dynamis_model::IPCExchanger::allocate_ipc_buffer,
                        py::arg("rows"), py::arg("cols"), py::arg("device_index"))
            .def("export_ipc_handle", &dynamis_model::IPCExchanger::export_ipc_handle,
                 py::arg("buffer"))
            .def("setup", &dynamis_model::IPCExchanger::setup, py::arg("x_buffer"),
                 py::arg("grad_recv_buffer"), py::arg("all_x_handles"), py::arg("all_grad_handles"),
                 py::arg("send_offsets"), py::arg("send_local_indices"), py::arg("recv_offsets"),
                 py::arg("all_recv_offsets"), py::arg("all_num_local"), py::arg("num_local"),
                 py::arg("feature_dim"), py::arg("rank"), py::arg("world_size"))
            .def(
                    "push_forward",
                    [](dynamis_model::IPCExchanger &self, torch::Tensor x) {
                        self.push_forward(x);
                    },
                    py::arg("x_buffer"))
            .def(
                    "push_backward",
                    [](dynamis_model::IPCExchanger &self, torch::Tensor g) {
                        self.push_backward(g);
                    },
                    py::arg("grad_at_ghost"))
            .def("create_and_export_sync_handle",
                 &dynamis_model::IPCExchanger::create_and_export_sync_handle)
            .def("setup_sync", &dynamis_model::IPCExchanger::setup_sync,
                 py::arg("all_sync_handles"))
            .def("record_push_complete",
                 [](dynamis_model::IPCExchanger &self) { self.record_push_complete(); })
            .def("wait_for_pushes",
                 [](dynamis_model::IPCExchanger &self) { self.wait_for_pushes(); })
            .def("set_watchdog_flags", &dynamis_model::IPCExchanger::set_watchdog_flags,
                 py::arg("local_flag"), py::arg("global_flag"))
            .def("clear_watchdog_flags", &dynamis_model::IPCExchanger::clear_watchdog_flags)
            .def("teardown", &dynamis_model::IPCExchanger::teardown)
            .def("is_setup", &dynamis_model::IPCExchanger::is_setup)
            .def("use_fabric", &dynamis_model::IPCExchanger::use_fabric)
            .def("buffer_growth_factor", &dynamis_model::IPCExchanger::buffer_growth_factor)
            .def("set_buffer_growth_factor",
                 &dynamis_model::IPCExchanger::set_buffer_growth_factor, py::arg("factor"))
            .def("x_capacity_rows", &dynamis_model::IPCExchanger::x_capacity_rows)
            .def("grad_capacity_rows", &dynamis_model::IPCExchanger::grad_capacity_rows)
            .def("x_alloc_count", &dynamis_model::IPCExchanger::x_alloc_count)
            .def("grad_alloc_count", &dynamis_model::IPCExchanger::grad_alloc_count)
            .def("sync_alloc_count", &dynamis_model::IPCExchanger::sync_alloc_count)
            .def("push_count", &dynamis_model::IPCExchanger::push_count)
            .def("set_counter_reset_threshold",
                 &dynamis_model::IPCExchanger::set_counter_reset_threshold, py::arg("threshold"));

    py::class_<dynamis_model::FeatureExchanger>(m, "FeatureExchanger")
            .def(py::init<const std::string &>(), py::arg("backend_type") = "ipc")
            // --- Unified 2-step backend-agnostic setup ---
            .def("prepare_setup", &dynamis_model::FeatureExchanger::prepare_setup,
                 "Allocate max_feature_dim buffers and return opaque local metadata bytes",
                 py::arg("partition_info"), py::arg("max_feature_dim"), py::arg("rank"),
                 py::arg("world_size"), py::arg("device_index"))
            .def("complete_setup", &dynamis_model::FeatureExchanger::complete_setup,
                 "Connect to peers using all-gathered metadata bytes from all ranks",
                 py::arg("all_rank_metadata"))
            // --- Public exchange interface (1-arg and legacy 2/3-arg overloads) ---
            .def("feature_push_forward",
                 py::overload_cast<const torch::Tensor &>(
                         &dynamis_model::FeatureExchanger::feature_push_forward),
                 "Push features forward to neighbors for any width F <= max_feature_dim",
                 py::arg("local_features"))
            .def("feature_push_forward",
                 py::overload_cast<const torch::Tensor &,
                                   const dynamis_state::PartitionMessagePassingInfo &>(
                         &dynamis_model::FeatureExchanger::feature_push_forward),
                 "Push features forward to neighbors", py::arg("local_features"),
                 py::arg("partition_info"))
            .def("feature_push_backward",
                 py::overload_cast<const torch::Tensor &>(
                         &dynamis_model::FeatureExchanger::feature_push_backward),
                 "Push feature gradients backward to neighbors for any width F <= max_feature_dim",
                 py::arg("grad_output"))
            .def("feature_push_backward",
                 py::overload_cast<const torch::Tensor &, const torch::IntArrayRef &,
                                   const dynamis_state::PartitionMessagePassingInfo &>(
                         &dynamis_model::FeatureExchanger::feature_push_backward),
                 "Push feature gradients backward to neighbors", py::arg("grad_output"),
                 py::arg("grad_input_shape"), py::arg("partition_info"))
            .def("feature_push_forward_dev",
                 &dynamis_model::FeatureExchanger::feature_push_forward_dev,
                 "Replay-safe push (device-side generation and halo state); n_out pads with copies "
                 "of row 0",
                 py::arg("local_features"), py::arg("n_out") = -1)
            .def("feature_push_forward_slot",
                 &dynamis_model::FeatureExchanger::feature_push_forward_slot,
                 "Replay-safe push received straight into persistent x slot `slot` (>= 2); returns "
                 "a [n_out, F] view of the slot",
                 py::arg("local_features"), py::arg("n_out"), py::arg("slot"))
            .def("set_x_layout", &dynamis_model::FeatureExchanger::set_x_layout,
                 "x buffer slots (>= 2; 2.. persistent) and minimum rows per slot, applied at the "
                 "next setup",
                 py::arg("x_slots"), py::arg("min_x_rows"))
            .def("x_slots", &dynamis_model::FeatureExchanger::x_slots)
            .def("feature_push_backward_dev",
                 &dynamis_model::FeatureExchanger::feature_push_backward_dev,
                 py::arg("grad_output"))
            .def("replay_safe", &dynamis_model::FeatureExchanger::replay_safe)
            .def("refresh_dev_meta", &dynamis_model::FeatureExchanger::refresh_dev_meta)
            // --- IPC configuration & legacy helpers ---
            .def_static("supports_fabric_handles",
                        &dynamis_model::FeatureExchanger::supports_fabric_handles,
                        "Check if fabric handles are supported on the device",
                        py::arg("device_id") = -1)
            .def_static(
                    "allocate_ipc_buffer", &dynamis_model::FeatureExchanger::allocate_ipc_buffer,
                    "Allocate a tensor via Fabric VMM or raw cudaMalloc (required for IPC/Fabric)",
                    py::arg("rows"), py::arg("cols"), py::arg("device_index"))
            .def("export_ipc_handle", &dynamis_model::FeatureExchanger::export_ipc_handle,
                 "Export CUDA IPC or Fabric handle for a buffer as bytes", py::arg("buffer"))
            .def("setup_ipc", &dynamis_model::FeatureExchanger::setup_ipc,
                 "Open remote IPC/Fabric handles and build push targets", py::arg("x_buffer"),
                 py::arg("grad_recv_buffer"), py::arg("all_x_handles"), py::arg("all_grad_handles"),
                 py::arg("send_offsets"), py::arg("send_local_indices"), py::arg("recv_offsets"),
                 py::arg("all_recv_offsets"), py::arg("all_num_local"), py::arg("num_local"),
                 py::arg("feature_dim"), py::arg("rank"), py::arg("world_size"))
            .def("create_and_export_sync_handle",
                 &dynamis_model::FeatureExchanger::create_and_export_sync_handle,
                 "Allocate IPC/Fabric sync counter and return its handle bytes")
            .def("setup_sync", &dynamis_model::FeatureExchanger::setup_sync,
                 "Open remote IPC/Fabric sync counters for stream-level push synchronization",
                 py::arg("all_sync_handles"))
            .def("record_push_complete", &dynamis_model::FeatureExchanger::record_push_complete,
                 "Bump sync counter on default stream after push completes")
            .def("wait_for_pushes", &dynamis_model::FeatureExchanger::wait_for_pushes,
                 "Wait on default stream until all peers' sync counters reach current step")
            .def("set_watchdog_flags", &dynamis_model::FeatureExchanger::set_watchdog_flags,
                 "Carry a drift-watchdog flag word on every push: local_flag (int32 [1]) is "
                 "written into this rank's sync word before each push completes, and the "
                 "bitwise OR over all ranks is written into global_flag (int32 [1]) after each "
                 "wait",
                 py::arg("local_flag"), py::arg("global_flag"))
            .def("clear_watchdog_flags", &dynamis_model::FeatureExchanger::clear_watchdog_flags,
                 "Stop carrying the drift-watchdog flag")
            .def("teardown", &dynamis_model::FeatureExchanger::teardown)
            .def("is_setup", &dynamis_model::FeatureExchanger::is_setup)
            .def("is_ipc_setup", &dynamis_model::FeatureExchanger::is_ipc_setup)
            .def("use_fabric", &dynamis_model::FeatureExchanger::use_fabric)
            .def("max_feature_dim", &dynamis_model::FeatureExchanger::max_feature_dim)
            .def("num_local", &dynamis_model::FeatureExchanger::num_local)
            .def("set_ce_threshold_bytes", &dynamis_model::FeatureExchanger::set_ce_threshold_bytes,
                 py::arg("threshold"))
            .def("ce_threshold_bytes", &dynamis_model::FeatureExchanger::ce_threshold_bytes)
            .def("buffer_growth_factor", &dynamis_model::FeatureExchanger::buffer_growth_factor)
            .def("set_buffer_growth_factor",
                 &dynamis_model::FeatureExchanger::set_buffer_growth_factor, py::arg("factor"))
            .def("x_capacity_rows", &dynamis_model::FeatureExchanger::x_capacity_rows)
            .def("grad_capacity_rows", &dynamis_model::FeatureExchanger::grad_capacity_rows)
            .def("x_alloc_count", &dynamis_model::FeatureExchanger::x_alloc_count)
            .def("grad_alloc_count", &dynamis_model::FeatureExchanger::grad_alloc_count)
            .def("sync_alloc_count", &dynamis_model::FeatureExchanger::sync_alloc_count)
            .def("push_count", &dynamis_model::FeatureExchanger::push_count)
            .def("set_counter_reset_threshold",
                 &dynamis_model::FeatureExchanger::set_counter_reset_threshold,
                 py::arg("threshold"));
}

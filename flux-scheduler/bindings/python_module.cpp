// Copyright (c) 2026 FLUX-OSS
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/unordered_map.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include "scheduler/outside_events/inc.h"
#include "scheduler/operations/inc.h"
#include "scheduler/execution_event.h"
#include "scheduler/kv_cache_events.h"
#include "scheduler/request.h"
#include "scheduler/scheduler.h"
#include "scheduler/types.h"

/*
Writable types:
1. SchedulerConfig
2. RequestSpec
3. ForwardEvent
4. AbortEvent
5. cache::*DoneEvent

All other types are produced by the scheduler and consumed by Python, so they do
not need writable properties.
*/

namespace nb = nanobind;

namespace {

template <typename Op, typename Cls>
void BindForwardCommonFields(Cls& cls) {
    cls.def_prop_ro(
           "request_ids", [](const Op& op) -> const std::vector<std::string>& { return op.request_ids; },
           nb::rv_policy::reference_internal)
        .def_prop_ro(
            "request_pool_indices",
            [](const Op& op) -> const std::vector<std::int32_t>& { return op.request_pool_indices; },
            nb::rv_policy::reference_internal)
        .def_prop_ro(
            "input_lengths", [](const Op& op) -> const std::vector<std::int32_t>& { return op.input_lengths; },
            nb::rv_policy::reference_internal)
        .def_prop_ro(
            "occupied_pages",
            [](const Op& op) -> const std::vector<std::vector<std::int32_t>>& { return op.occupied_pages; },
            nb::rv_policy::reference_internal)
        .def_prop_ro(
            "begins", [](const Op& op) -> const std::vector<std::int32_t>& { return op.begins; },
            nb::rv_policy::reference_internal)
        .def_prop_ro(
            "sizes", [](const Op& op) -> const std::vector<std::int32_t>& { return op.sizes; },
            nb::rv_policy::reference_internal)
        .def_prop_ro(
            "new_occupied_pages",
            [](const Op& op) {
                std::vector<std::vector<std::int32_t>> result;
                result.reserve(op.occupied_pages.size());
                for (std::size_t i = 0; i < op.occupied_pages.size(); ++i) {
                    const auto& pages = op.occupied_pages[i];
                    std::int32_t b = op.begins[i];
                    std::int32_t s = op.sizes[i];
                    result.emplace_back(pages.begin() + b, pages.begin() + b + s);
                }
                return result;
            },
            nb::rv_policy::copy);
}

}  // namespace

NB_MODULE(flux_scheduler_ext, m) {
    m.doc() = "Flux scheduler bindings";

    nb::module_ kv_event = m.def_submodule("KVEvent");
    nb::class_<flux::KvBlockStoredEvent>(kv_event, "BlockStored")
        .def_prop_ro("kind", [](const flux::KvBlockStoredEvent&) { return "BlockStored"; })
        .def_ro("block_hashes", &flux::KvBlockStoredEvent::block_hashes)
        .def_ro("parent_block_hash", &flux::KvBlockStoredEvent::parent_block_hash)
        .def_ro("token_ids", &flux::KvBlockStoredEvent::token_ids)
        .def_ro("block_size", &flux::KvBlockStoredEvent::block_size);

    nb::class_<flux::KvBlockRemovedEvent>(kv_event, "BlockRemoved")
        .def_prop_ro("kind", [](const flux::KvBlockRemovedEvent&) { return "BlockRemoved"; })
        .def_ro("block_hashes", &flux::KvBlockRemovedEvent::block_hashes);

    auto scheduler_config = nb::class_<flux::SchedulerConfig>(m, "SchedulerConfig");

    scheduler_config.def(nb::init<>())
        .def_rw("page_size", &flux::SchedulerConfig::page_size)
        .def_rw("max_scheduled_tokens", &flux::SchedulerConfig::max_scheduled_tokens)
        .def_rw("max_batch_size", &flux::SchedulerConfig::max_batch_size)
        .def_rw("max_resident_requests", &flux::SchedulerConfig::max_resident_requests)
        .def_rw("decode_input_tokens", &flux::SchedulerConfig::decode_input_tokens)
        .def_prop_rw(
            "num_device_pages", [](const flux::SchedulerConfig& c) { return c.device_allocator.total_pages; },
            [](flux::SchedulerConfig& c, std::int32_t v) { c.device_allocator.total_pages = v; })
        .def_prop_rw(
            "num_host_pages", [](const flux::SchedulerConfig& c) { return c.host_allocator.total_pages; },
            [](flux::SchedulerConfig& c, std::int32_t v) { c.host_allocator.total_pages = v; })
        .def_rw("disable_l2_cache", &flux::SchedulerConfig::disable_l2_cache)
        .def_rw("enable_kv_cache_events", &flux::SchedulerConfig::enable_kv_cache_events)
        .def_rw("enable_mixed_prefill_decode", &flux::SchedulerConfig::enable_mixed_prefill_decode)
        .def_rw("decode_with_prefill", &flux::SchedulerConfig::decode_with_prefill)
        .def_rw("disable_prefix_cache", &flux::SchedulerConfig::disable_prefix_cache)
        .def_rw("retract_by_priority", &flux::SchedulerConfig::retract_by_priority)
        .def_rw("pinned_priority_below", &flux::SchedulerConfig::pinned_priority_below)
        .def_rw("keep_device_after_write_back", &flux::SchedulerConfig::keep_device_after_write_back);

    nb::class_<flux::RequestSpec>(m, "RequestSpec")
        .def(nb::init<>())
        .def_rw("request_id", &flux::RequestSpec::request_id)
        .def_rw("tokens", &flux::RequestSpec::tokens)
        .def_rw("prefill_length", &flux::RequestSpec::prefill_length)
        .def_rw("arrival_seq", &flux::RequestSpec::arrival_seq);

    nb::module_ forward_event = m.def_submodule("ForwardEvent");
    nb::class_<flux::forward::ExtendResult>(forward_event, "ExtendResult")
        .def(nb::init<>())
        .def_rw("request_id", &flux::forward::ExtendResult::request_id)
        .def_rw("tokens", &flux::forward::ExtendResult::tokens);

    nb::class_<flux::forward::Finish>(forward_event, "Finish")
        .def(nb::init<>())
        .def_rw("request_id", &flux::forward::Finish::request_id);

    nb::class_<flux::forward::Abort>(forward_event, "Abort")
        .def(nb::init<>())
        .def_rw("request_id", &flux::forward::Abort::request_id);

    nb::class_<flux::forward::UpdateReserveNumTokens>(forward_event, "UpdateReserveNumTokens")
        .def(nb::init<>())
        .def_rw("request_id", &flux::forward::UpdateReserveNumTokens::request_id)
        .def_rw("reserve_num_tokens_in_next_schedule_event",
                &flux::forward::UpdateReserveNumTokens::reserve_num_tokens_in_next_schedule_event);

    nb::class_<flux::forward::UpdatePriority>(forward_event, "UpdatePriority")
        .def(nb::init<>())
        .def_rw("request_id", &flux::forward::UpdatePriority::request_id)
        .def_rw("priority", &flux::forward::UpdatePriority::priority);

    // ─── ExecutionEvent ─────────────────────────────────────────────

    nb::module_ cache = m.def_submodule("Cache");

    nb::class_<flux::cache::WriteBackDone>(cache, "WriteBackDoneEvent")
        .def(nb::init<>())
        .def_rw("op_id", &flux::cache::WriteBackDone::op_id)
        .def_rw("success", &flux::cache::WriteBackDone::success);

    nb::class_<flux::ExecutionEvent>(m, "ExecutionEvent")
        .def(nb::init<>())
        .def(
            "add_event",
            [](flux::ExecutionEvent& self, flux::Event e) -> flux::ExecutionEvent& {
                return self.With(std::move(e));
            },
            nb::arg("event"), nb::rv_policy::reference);

    nb::module_ forward = m.def_submodule("Forward");

    auto flat_fwd_op = nb::class_<flux::FlatForwardOperation>(forward, "FlatForwardOp");
    BindForwardCommonFields<flux::FlatForwardOperation>(flat_fwd_op);
    flat_fwd_op.def_ro("input_ids", &flux::FlatForwardOperation::input_ids)
        .def_ro("shifted_input_ids", &flux::FlatForwardOperation::shifted_input_ids)
        .def_ro("extend_prefix_lens", &flux::FlatForwardOperation::extend_prefix_lens)
        .def_prop_ro(
            "prefill_lengths",
            [](const flux::FlatForwardOperation& op) -> const std::vector<std::int32_t>& {
                return op.prefill_lengths;
            },
            nb::rv_policy::reference_internal)
        .def_ro("decode_input_ids", &flux::FlatForwardOperation::decode_input_ids)
        .def_rw("hist_token_lens", &flux::FlatForwardOperation::hist_token_lens)
        .def("num_extends", &flux::FlatForwardOperation::num_extends);

    // ─── CacheOperation (attached to the Cache submodule) ──────────
    nb::class_<flux::FlatLoadBackOperation>(cache, "LoadBackOp")
        .def_ro("op_ids", &flux::FlatLoadBackOperation::op_ids)
        .def_ro("src_pages", &flux::FlatLoadBackOperation::src_pages)
        .def_ro("dst_pages", &flux::FlatLoadBackOperation::dst_pages);

    nb::class_<flux::FlatWriteBackOperation>(cache, "WriteBackOp")
        .def_ro("op_ids", &flux::FlatWriteBackOperation::op_ids)
        .def_ro("src_pages", &flux::FlatWriteBackOperation::src_pages)
        .def_ro("dst_pages", &flux::FlatWriteBackOperation::dst_pages)
        .def_ro("is_retract", &flux::FlatWriteBackOperation::is_retract);

    // A plan's operations, as views into the plan (which they keep alive): the engine reads a plan's forward ops
    // several times, and a copy each time copied every row's pages and input ids.
    auto collect_forward = [](const flux::ExecutionPlan& plan) -> nb::list {
        nb::handle owner = nb::find(&plan);
        nb::list result;
        for (const auto& op : plan.Operations()) {
            if (auto* f = std::get_if<flux::FlatForwardOperation>(&op)) {
                result.append(nb::cast(f, nb::rv_policy::reference_internal, owner));
            }
        }
        return result;
    };

    auto collect_cache = [](const flux::ExecutionPlan& plan) -> nb::list {
        nb::handle owner = nb::find(&plan);
        nb::list result;
        for (const auto& op : plan.Operations()) {
            if (auto* c = std::get_if<flux::CacheOperation>(&op)) {
                std::visit([&](const auto& inner) {
                    result.append(nb::cast(&inner, nb::rv_policy::reference_internal, owner));
                }, *c);
            }
        }
        return result;
    };

    nb::class_<flux::ExecutionPlan>(m, "ExecutionPlan")
        .def(nb::init<>())
        .def_prop_ro("forward", collect_forward)
        .def_prop_ro("cache", collect_cache);

    nb::class_<flux::Scheduler>(m, "Scheduler")
        .def(nb::init<flux::SchedulerConfig>(), nb::arg("config") = flux::SchedulerConfig{})
        .def("submit_requests",
             nb::overload_cast<const std::vector<flux::RequestSpec>&>(&flux::Scheduler::SubmitRequests),
             nb::arg("request_specs"))
        .def("next_execution_plan", [](flux::Scheduler& s) { return s.NextExecutionPlan(); })
        .def("advance", &flux::Scheduler::Advance, nb::arg("event"))
        .def(
            "drain_kv_events",
            [](flux::Scheduler& s) {
                nb::list result;
                for (auto& event : s.DrainKvEvents()) {
                    std::visit([&result](auto& inner) { result.append(nb::cast(inner, nb::rv_policy::copy)); }, event);
                }
                return result;
            },
            nb::rv_policy::move)
        .def("waiting_size", &flux::Scheduler::WaitingSize)
        .def("decoding_size", &flux::Scheduler::DecodingSize)
        .def("prefilling_size", &flux::Scheduler::PrefillSize)
        .def("retracted_size", &flux::Scheduler::RetractedSize)
        .def("take_dropped", &flux::Scheduler::TakeDropped)
        .def("available_kv_pages", &flux::Scheduler::AvailableKvPages)
        .def("active_kv_pages", &flux::Scheduler::ActiveKvPages)
        .def("held_kv_pages", &flux::Scheduler::HeldKvPages)
        .def("retracted_return_pages", &flux::Scheduler::RetractedReturnPages)
        .def("get_request_token_size", &flux::Scheduler::GetRequestTokenSize, nb::arg("id"))
        .def("pin_prefix", &flux::Scheduler::PinPrefix, nb::arg("key"), nb::arg("tokens"))
        .def("unpin_prefix", &flux::Scheduler::UnpinPrefix, nb::arg("key"))
        .def("pinned_prefixes", &flux::Scheduler::PinnedPrefixes);
}

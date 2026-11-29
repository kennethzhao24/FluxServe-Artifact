// Copyright (c) 2026 LightSeek Foundation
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


#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include <spdlog/spdlog.h>

#include "fsm/forward_events.h"
#include "fsm/forward_states.h"
#include "resource/allocator/owned_pages.h"
#include "resource/allocator/req_pool_allocator.h"
#include "resource/radix_tree/node_range.h"
#include "resource/kv_prefix_cache/kv_prefix_cache.h"
#include "resource/radix_tree/tree_node.h"
#include "resource/types.h"
#include "scheduler/operations/cache.h"
#include "scheduler/operations/forward.h"
#include "scheduler/request.h"
#include "scheduler/request_spec.h"
#include "scheduler/scheduler.h"
#include "scheduler/types.h"
#include "utils.h"

namespace flux {

std::optional<fsm::SchedulePrefillFirstChunkEvent> Scheduler::schedulePrefillFirstChunk(
    Request* request, std::int32_t remaining, std::int32_t decode_input_tokens, bool disable_l2_cache) {
    if (req_pool_allocator_.AvailableSlots() == 0) return {};
    MatchResult match_result = kv_prefix_cache_.Match(request->GetFullPagedTokens(true));
    std::int32_t loadback_tokens = 0;
    std::int32_t unscheduled = 0;
    std::vector<TreeNode*> loadback_diff;

    const std::int32_t device_matched = match_result.device.DepthInPage();
    const std::int32_t host_matched = match_result.host.DepthInPage();
    if (disable_l2_cache) {
        unscheduled = request->PrefillSize() - device_matched * config_.page_size;
    } else {
        loadback_diff = match_result.NodesWithout<ResourceType::Device>();
        if (host_matched > device_matched) {
            loadback_tokens = config_.page_size * (host_matched - device_matched);
        }
        unscheduled = request->PrefillSize() - std::max(device_matched, host_matched) * config_.page_size;
    }

    std::int32_t tokens_this_round = std::min(remaining, unscheduled);

    std::int32_t num_tokens = loadback_tokens + tokens_this_round + decode_input_tokens;
    std::int32_t device_pages_needed = (num_tokens + config_.page_size - 1) / config_.page_size;

    std::unique_ptr<DeviceNodeRef> temp_lock = std::make_unique<DeviceNodeRef>(match_result.device.last_node);

    // Evict unlocked prefix-cache nodes before allocating request-local pages.
    if (!(kv_prefix_cache_.EnsureCapacityByEvict<ResourceType::Device>(device_pages_needed))) {
        return {};
    }

    return fsm::SchedulePrefillFirstChunkEvent{
        tokens_this_round,
        decode_input_tokens,
        &device_allocator_,
        &req_pool_allocator_,
        match_result,
        &kv_prefix_cache_,
        disable_l2_cache,
        std::move(loadback_diff),
    };
}

std::optional<fsm::SchedulePrefillEvent> Scheduler::schedulePrefill(
    Request* request, std::int32_t remaining, std::int32_t reserve_num_tokens_in_next_schedule_event) {
    std::int32_t unscheduled = request->UnScheduledPrefillSize();
    std::int32_t tokens_this_round = std::min(remaining, unscheduled);

    std::int32_t pages_needed = (tokens_this_round + config_.page_size - 1) / config_.page_size;

    if (!kv_prefix_cache_.EnsureCapacityByEvict<ResourceType::Device>(pages_needed)) {
        return {};
    }

    return fsm::SchedulePrefillEvent{tokens_this_round, reserve_num_tokens_in_next_schedule_event};
}

std::optional<fsm::ScheduleDecodeEvent> Scheduler::scheduleDecode(Request* request) {
    std::int32_t tail_available = request->TailPageAvailableTokens();
    std::int32_t extra_tokens = std::max(0, request->GetReserveNumTokensInNextScheduleEvent() - tail_available);
    std::int32_t pages_needed = (extra_tokens + config_.page_size - 1) / config_.page_size;

    if (!kv_prefix_cache_.EnsureCapacityByEvict<ResourceType::Device>(pages_needed)) {
        return {};
    }

    return fsm::ScheduleDecodeEvent{config_.decode_input_tokens};
}

std::optional<fsm::ScheduleDecodeFromRetractedEvent> Scheduler::scheduleDecodeFromRetracted(Request* request) {
    if (req_pool_allocator_.AvailableSlots() == 0) return {};

    MatchResult match_result = kv_prefix_cache_.Match(request->GetFullPagedTokens(true), MatchIntent::StateRecovery);
    std::vector<TreeNode*> loadback_diff = match_result.NodesWithout<ResourceType::Device>();

    const std::int32_t device_matched2 = match_result.device.DepthInPage();
    const std::int32_t host_matched2 = match_result.host.DepthInPage();
    // Pages needed: LoadBack nodes (host→device) + pages for decode step itself.
    std::int32_t num_tokens = 0;
    if (host_matched2 > device_matched2) {
        num_tokens += (config_.page_size * (host_matched2 - device_matched2)) + config_.decode_input_tokens;
    } else {
        num_tokens += config_.decode_input_tokens;
    }
    std::int32_t device_pages_needed = (num_tokens + config_.page_size - 1) / config_.page_size;

    std::unique_ptr<DeviceNodeRef> temp_lock = std::make_unique<DeviceNodeRef>(match_result.device.last_node);
    if (!kv_prefix_cache_.EnsureCapacityByEvict<ResourceType::Device>(device_pages_needed)) {
        return {};
    }
    return fsm::ScheduleDecodeFromRetractedEvent{
        config_.decode_input_tokens,
        &device_allocator_,
        &req_pool_allocator_,
        &kv_prefix_cache_,
        std::move(match_result),
        loadback_diff,
    };
}

std::vector<std::span<const std::int32_t>> Scheduler::insertFullPages(Request* request) {
    auto full_paged_tokens = request->GetFullPagedTokens(true);
    std::vector<std::int32_t> prefix_pages = DevicePagesFromRoot(request->GetDeviceNode());
    std::int32_t total_available = static_cast<std::int32_t>(request->GetOccupiedPages().size());

    // Overlap scheduling: ExtendResult may grow the token container before the
    // next Acquire runs. Clamp to the pages we actually have.
    if (total_available < static_cast<std::int32_t>(full_paged_tokens.size())) {
        full_paged_tokens.resize(total_available);
    }

    std::int32_t alloc_count = std::max<std::int32_t>(
        0, static_cast<std::int32_t>(full_paged_tokens.size()) - static_cast<std::int32_t>(prefix_pages.size()));

    OwnedPages alloc_pages = request->TakeFirstPages(alloc_count);

    kv_prefix_cache_.Insert<ResourceType::Device>(full_paged_tokens, prefix_pages, std::move(alloc_pages));
    return full_paged_tokens;
}

std::optional<fsm::ScheduleRetractEvent> Scheduler::scheduleRetract(Request* request) {
    auto full_paged_tokens = insertFullPages(request);

    MatchResult match_result = kv_prefix_cache_.Match(full_paged_tokens, MatchIntent::StateRecovery);

    std::unique_ptr<HostNodeRef> temp_lock = std::make_unique<HostNodeRef>(match_result.host.last_node);
    const std::int32_t device_matched3 = match_result.device.DepthInPage();
    const std::int32_t host_matched3 = match_result.host.DepthInPage();
    std::int32_t host_pages_needed = 0;
    if (device_matched3 > host_matched3) {
        host_pages_needed = device_matched3 - host_matched3;
    }

    if (!kv_prefix_cache_.EnsureCapacityByEvict<ResourceType::Host>(host_pages_needed)) {
        return {};
    }
    return fsm::ScheduleRetractEvent{&kv_prefix_cache_, &host_allocator_, match_result};
}

LoadBackOperation GenerateLoadBackOp(const std::vector<TreeNode*>& diff, cache_op_id op_id) {
    std::vector<TransferPair> transfers;

    for (TreeNode* node : diff) {
        const auto& host_pages = node->Host().Pages();
        const auto& device_pages = node->Device().Pages();
        for (std::size_t i = 0; i < host_pages.size(); ++i) {
            transfers.push_back(TransferPair{host_pages[i], device_pages[i]});
        }
    }
    return LoadBackOperation{op_id, std::move(transfers)};
}

std::optional<WriteBackOperation> Scheduler::applyEventAndGenerateOp(Request* request,
                                                                     fsm::ScheduleRetractEvent event) {
    // Event applier builds the (device_page, host_page) pairs.
    request->Apply(std::move(event));

    const auto& pages_to_transfer = request->GetPagesToTransfer<fsm::Retracting>();
    if (pages_to_transfer.empty()) {
        // No copy needed; advance Retracting to Retracted without an op_id.
        request->Apply(fsm::WriteBackDoneEvent{&kv_prefix_cache_, !config_.keep_device_after_write_back});
        return std::nullopt;
    }
    // Register op_id so WriteBackDone can route back.
    cache_op_id op_id = kv_prefix_cache_.AllocateCacheOpId();
    CacheOpSpec spec;
    spec.request_id = request->Id();
    cache_op_tracker_[op_id] = std::move(spec);
    return WriteBackOperation{op_id, std::vector<TransferPair>(pages_to_transfer.begin(), pages_to_transfer.end()),
                              true};
}

std::optional<WriteBackOperation> Scheduler::newRetractOperation(Request* retract_request) {
    if (auto event = scheduleRetract(retract_request)) {
        if (auto op = applyEventAndGenerateOp(retract_request, std::move(*event))) {
            return std::move(*op);
        }
    } else {
        spdlog::warn("[Scheduler] dropping request {}: its retraction found no room in the host tier",
                     retract_request->Id());
        dropped_.insert(retract_request->Id());
        retract_request->Apply(fsm::AbortEvent{});
    }
    return std::nullopt;
}

// Apply event: state transfer + resource allocation
template <typename Event>
    requires(std::same_as<Event, fsm::SchedulePrefillFirstChunkEvent> || std::same_as<Event, fsm::SchedulePrefillEvent>)
static PrefillOperation applyPrefillEvent(Request* request, Event event) {
    std::int32_t begin = static_cast<std::int32_t>(request->GetOccupiedPages().size());
    request->Apply(event);
    std::vector<std::int32_t> all_pages = request->GetOccupiedPages();
    std::int32_t sz = static_cast<std::int32_t>(all_pages.size()) - begin;

    auto info = request->GetPrefillInfo();
    auto op = PrefillOperation{{
        .request_id = request->Id(),
        .request_pool_index = request->GetReqPoolIndex(),
        .input_length = info.extend_len,
        .occupied_pages = std::move(all_pages),
        .begin = begin,
        .size = sz,
        .prefill_length = request->PrefillSize(),
    }};
    op.input_ids = std::vector<std::int32_t>(info.input_ids.begin(), info.input_ids.end());
    op.shifted_input_ids = std::move(info.shifted_input_ids);
    op.extend_prefix_len = info.already_scheduled_len;

    return op;
}

PrefillOperation Scheduler::applyEventAndGenerateOp(Request* request, fsm::SchedulePrefillFirstChunkEvent event) {
    return applyPrefillEvent(request, std::move(event));
}

PrefillOperation Scheduler::applyEventAndGenerateOp(Request* request, fsm::SchedulePrefillEvent event) {
    return applyPrefillEvent(request, std::move(event));
}

// The decode row of a request that the event has just moved to Decoding: every page it holds, the new ones from
// `begin`.
static DecodeOperation makeDecodeOp(const Request* request, std::int32_t begin, std::int32_t input_length) {
    std::vector<std::int32_t> all_pages = request->GetOccupiedPages();
    const auto size = static_cast<std::int32_t>(all_pages.size()) - begin;
    return DecodeOperation{{
        .request_id = request->Id(),
        .request_pool_index = request->GetReqPoolIndex(),
        .input_length = input_length,
        .occupied_pages = std::move(all_pages),
        .begin = begin,
        .size = size,
        .prefill_length = request->PrefillSize(),
    }};
}

DecodeOperation Scheduler::applyEventAndGenerateOp(Request* request, fsm::ScheduleDecodeEvent event) {
    const auto begin = static_cast<std::int32_t>(request->GetOccupiedPages().size());
    request->Apply(std::move(event));
    return makeDecodeOp(request, begin, config_.decode_input_tokens);
}

DecodeOperation Scheduler::applyEventAndGenerateOp(Request* request, fsm::ScheduleDecodeFromRetractedEvent event) {
    request->Apply(std::move(event));
    if (!request->Is<fsm::Decoding>()) {
        throw std::logic_error(
            "Scheduler::applyEventAndGenerateOp: expected state=Decoding after loadback recovery; got state=" +
            request->StateName());
    }
    // All of its pages are new to the runner, which lost the request's row at the retraction; the last token and the
    // history length mark the row as a recovery.
    DecodeOperation op = makeDecodeOp(request, 0, config_.decode_input_tokens);
    op.decode_input_id = request->GetLastToken();
    op.hist_token_len = request->TokenSize() - 1;
    return op;
}

Scheduler::ForwardRound Scheduler::newForwardOperation(std::vector<Request*> candidates) {
    const bool rows_by_policy = config_.max_resident_requests > config_.max_batch_size;
    auto priority = [&](const Request* req) -> int {
        // a kept row (SchedulerConfig::pinned_priority_below) first: nothing else may take its decode row
        if ((req->Is<fsm::Decoding>() || req->Is<fsm::PrefillDone>()) &&
            priorityOf(req) < config_.pinned_priority_below) {
            return -1;
        }
        if (req->Is<fsm::Prefilling>()) return 1;
        if (req->Is<fsm::Submitted>()) return 2;
        // Decode-first if mixed-batch is enabled; prefill-first otherwise.
        const int decode_class = config_.enable_mixed_prefill_decode ? 0 : 3;
        if (req->Is<fsm::Decoding>() || req->Is<fsm::PrefillDone>()) return decode_class;
        if (req->Is<fsm::Retracted>()) {
            // With more residents than rows, the rows are the request policy's choice: a retracted request (its KV on
            // the host) competes for them by priority with the requests in decode, as a paused one does, instead of
            // waiting until fewer requests than rows can decode. With a row for every resident, it comes back once
            // the running requests have their pages, as vLLM's preempted requests wait behind its running ones.
            return rows_by_policy ? decode_class : 4;
        }
        return 9;
    };
    // A total order: within a class, the request priority (forward::UpdatePriority, default 0), then arrival order
    // (FCFS), then Id(). The plan then does not depend on the iteration order of requests_ (an unordered_map), which
    // keeps the ranks of a tensor-parallel group on the same plan (diverging plans deadlock the next collective).
    std::sort(candidates.begin(), candidates.end(), [&](const auto& a, const auto& b) {
        int pa = priority(a), pb = priority(b);
        if (pa != pb) return pa < pb;
        double qa = priorityOf(a), qb = priorityOf(b);
        if (qa != qb) return qa < qb;
        if (a->ArrivalSeq() != b->ArrivalSeq()) return a->ArrivalSeq() < b->ArrivalSeq();
        return a->Id() < b->Id();
    });

    std::vector<ForwardOperation> ops;
    std::int32_t token_budget = config_.max_scheduled_tokens;
    bool pushed_prefill = false;
    // decode_with_prefill: decode rows have a row count and a token budget of their own, so the prefills
    // of a round (scheduled first) cannot use up the decode batch.
    const bool split = config_.decode_with_prefill;
    std::int32_t decode_token_budget = config_.max_scheduled_tokens;
    std::size_t num_prefill_ops = 0, num_decode_ops = 0;
    auto push_op = [&](auto op) {
        if constexpr (std::is_same_v<std::decay_t<decltype(op)>, PrefillOperation>) {
            token_budget -= op.input_length;
            pushed_prefill = true;
            ++num_prefill_ops;
        } else {
            (split ? decode_token_budget : token_budget) -= op.input_length;
            ++num_decode_ops;
        }
        ops.push_back(std::move(op));
    };
    const std::size_t max_rows = static_cast<std::size_t>(config_.max_batch_size);
    auto prefill_full = [&] { return token_budget <= 0 || (split ? num_prefill_ops : ops.size()) >= max_rows; };
    auto decode_full = [&] {
        return split ? (decode_token_budget <= 0 || num_decode_ops >= max_rows) : prefill_full();
    };
    std::vector<LoadBackOperation> loadback_ops;
    // Requests whose pages this plan loads back from the host: they hold nothing a retraction could write back yet.
    std::vector<const Request*> loaded_back;
    for (Request* request : candidates) {
        if (!split && prefill_full()) break;
        if (split && prefill_full() && decode_full()) break;

        if (request->Is<fsm::Prefilling>()) {
            if (prefill_full()) continue;
            if (auto ev = schedulePrefill(request, token_budget, config_.decode_input_tokens)) {
                push_op(applyEventAndGenerateOp(request, *ev));
            }
        } else if (request->Is<fsm::Submitted>()) {
            // (split: a fully cached prompt would become a decode row, so both must have room.)
            if (prefill_full() || decode_full()) continue;
            if (auto ev = schedulePrefillFirstChunk(request, token_budget, config_.decode_input_tokens,
                                                    config_.disable_l2_cache)) {
                std::vector<TreeNode*> loadback_diff = ev->GetLoadbackDiff();
                auto prefill_op = applyEventAndGenerateOp(request, std::move(*ev));
                if (prefill_op.input_length > 0) {
                    push_op(std::move(prefill_op));
                } else {
                    // A fully cached prompt has no query rows for paged
                    // prefill. Transition directly to block decode so the
                    // executor never receives a zero-length prefill row.
                    if (auto decode_ev = scheduleDecode(request)) {
                        push_op(applyEventAndGenerateOp(request, std::move(*decode_ev)));
                    }
                }
                // will be empty when disable_l2_cache
                if (!loadback_diff.empty()) {
                    cache_op_id op_id = kv_prefix_cache_.AllocateCacheOpId();
                    loadback_ops.push_back(GenerateLoadBackOp(loadback_diff, op_id));
                    loaded_back.push_back(request);
                }
            }
        } else if (request->Is<fsm::PrefillDone>() || request->Is<fsm::Decoding>()) {
            // If mixed-batch is disabled, skip ALL decode if any prefill was scheduled this round.
            // If mixed-batch is enabled, the priority sort puts decodes first, so this
            // branch is reached before any prefill push.
            if (!config_.enable_mixed_prefill_decode && !split && pushed_prefill) break;
            if (decode_full()) continue;

            if (auto ev = scheduleDecode(request)) {
                push_op(applyEventAndGenerateOp(request, *ev));
            }
        } else if (request->Is<fsm::Retracted>()) {
            if (!config_.enable_mixed_prefill_decode && !split && pushed_prefill) break;
            if (decode_full()) continue;

            if (auto ev = scheduleDecodeFromRetracted(request)) {
                std::vector<TreeNode*> loadback_diff = ev->GetLoadbackDiff();
                push_op(applyEventAndGenerateOp(request, std::move(*ev)));
                if (!loadback_diff.empty()) {
                    cache_op_id op_id = kv_prefix_cache_.AllocateCacheOpId();
                    loadback_ops.push_back(GenerateLoadBackOp(loadback_diff, op_id));
                    loaded_back.push_back(request);
                }
            }
        }
    }

    // No row fits: the device pool is exhausted. Retract a request (see newRetractOrDrop).
    std::vector<WriteBackOperation> wb_ops;
    if (ops.empty() && !candidates.empty()) {
        if (auto op = newRetractOrDrop(candidates, loaded_back, !loadback_ops.empty())) {
            wb_ops.push_back(std::move(*op));
        }
    }
    loaded_back_last_plan_.clear();
    for (const Request* req : loaded_back) loaded_back_last_plan_.insert(req->Id());

    return ForwardRound{std::move(ops), std::move(loadback_ops), std::move(wb_ops)};
}

bool Scheduler::hostTierEnabled() const {
    return !config_.disable_l2_cache && config_.host_allocator.total_pages > 1;
}

std::int32_t Scheduler::retractionFreedPages(const Request* request) const {
    // The prefix pages that no other request and no pin holds: the request's lock is their only one.
    std::int32_t alone = 0;
    for (const TreeNode* node = request->GetDeviceNode(); node != nullptr && !node->IsRoot(); node = node->Parent()) {
        if (!node->OnDevice() || node->Device().RefCount() > 1) break;
        alone += node->Device().NumPages();
    }
    if (!hostTierEnabled()) {
        return alone + static_cast<std::int32_t>(request->GetLocalAllocatorPages().size());
    }
    // With the host tier, the full pages it holds itself go to the host and leave the device; its tail stays.
    const auto prefix = static_cast<std::int32_t>(DevicePagesFromRoot(request->GetDeviceNode()).size());
    const auto full = std::min(static_cast<std::int32_t>(request->GetFullPagedTokens(true).size()),
                               static_cast<std::int32_t>(request->GetOccupiedPages().size()));
    return alone + std::max(0, full - prefix);
}

Request* Scheduler::chooseVictim(const std::vector<Request*>& requests) const {
    // retract_by_priority: the worst priority leaves first, the most tokens among equals; otherwise the most tokens,
    // which frees the most pages.
    const bool by_priority = config_.retract_by_priority;
    return *std::max_element(requests.begin(), requests.end(), [&](const Request* a, const Request* b) {
        if (by_priority) {
            double qa = priorityOf(a), qb = priorityOf(b);
            if (qa != qb) return qa < qb;
        }
        return a->TokenSize() < b->TokenSize();
    });
}

void Scheduler::dropRequest(Request* request, const char* why) {
    // The request leaves the native scheduler; the adapter reports it (take_dropped), and the engine fails it or, with
    // recompute preemption, submits it again. Its tail pages go back at once; a running request's full pages go to the
    // prefix tree first, as a finished request's do, where an allocation may evict them (or a prefix hit reuse them).
    if (hostTierEnabled()) {
        spdlog::warn("[Scheduler] dropping request {}: {}", request->Id(), why);
    } else {
        spdlog::debug("[Scheduler] dropping request {}: {}", request->Id(), why);
    }
    if (request->Is<fsm::Decoding>() || request->Is<fsm::PrefillDone>()) {
        insertFullPages(request);
    }
    dropped_.insert(request->Id());
    request->Apply(fsm::AbortEvent{});
}

std::optional<WriteBackOperation> Scheduler::newRetractOrDrop(const std::vector<Request*>& candidates,
                                                              const std::vector<const Request*>& loaded_back,
                                                              bool loads_back) {
    // Running requests (in decode, or with their prefill done), less those whose pages this plan loads back. A request
    // loaded back in the last plan is retracted only if no other retraction frees pages: its pages just came over.
    std::vector<Request*> running, freeing, freeing_recovered;
    for (Request* req : candidates) {
        if ((req->Is<fsm::Decoding>() || req->Is<fsm::PrefillDone>()) &&
            std::find(loaded_back.begin(), loaded_back.end(), req) == loaded_back.end()) {
            running.push_back(req);
            if (retractionFreedPages(req) > 0) {
                (loaded_back_last_plan_.count(req->Id()) ? freeing_recovered : freeing).push_back(req);
            }
        }
    }
    if (freeing.empty()) freeing.swap(freeing_recovered);
    if (!running.empty()) {
        if (!hostTierEnabled()) {
            // Nothing can be written back: the victim is dropped, which frees every page it holds alone.
            dropRequest(chooseVictim(running), "the device pool is full and there is no host tier");
            return std::nullopt;
        }
        if (freeing.empty()) {
            // A retraction would free nothing (each request holds only its tail and a prefix that others share), and a
            // retracted request keeps its tail: drop one instead, which frees its tail too.
            dropRequest(chooseVictim(running), "the device pool is full and no retraction would free a page");
            return std::nullopt;
        }
        return newRetractOperation(chooseVictim(freeing));
    }
    // No request can run or be retracted. While a copy is in flight, a pin is held, or this plan loads pages back, the
    // next plan has pages to work with; otherwise the pages are held by requests that cannot go on (retracted requests'
    // tails, prefills short of their next chunk), or a request needs more than the pool holds: without a drop every
    // later plan would be empty too.
    if (loads_back || !pinned_prefixes_.empty()) return std::nullopt;
    std::vector<Request*> holding, waiting;
    for (const auto& [id, req] : requests_) {
        if (req->Is<fsm::Draining>() || req->Is<fsm::WritingBack>() || req->Is<fsm::Retracting>()) {
            return std::nullopt;
        }
    }
    for (Request* req : candidates) {
        if (req->Is<fsm::Retracted>() || req->Is<fsm::Prefilling>()) {
            holding.push_back(req);
        } else if (req->Is<fsm::Submitted>()) {
            waiting.push_back(req);
        }
    }
    if (!holding.empty()) {
        // The last in plan order: the worst priority, the latest arrival among equals.
        dropRequest(holding.back(), "no request can run and it holds device pages without running");
    } else if (!waiting.empty()) {
        // Nothing is resident and the first request in order still does not fit: it needs more than the whole pool.
        dropRequest(waiting.front(), "it needs more device pages than the pool holds");
    }
    return std::nullopt;
}

}  // namespace flux

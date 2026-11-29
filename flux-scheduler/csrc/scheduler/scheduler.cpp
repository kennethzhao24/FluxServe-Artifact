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


#include "scheduler/scheduler.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iterator>
#include <memory>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

#include <spdlog/spdlog.h>

#include "fsm/forward_events.h"
#include "fsm/forward_states.h"
#include "resource/kv_prefix_cache/kv_prefix_cache.h"
#include "resource/radix_tree/radix_tree.h"
#include "resource/radix_tree/tree_node.h"
#include "scheduler/execution_event.h"
#include "scheduler/operations/cache.h"
#include "scheduler/request.h"
#include "scheduler/request_spec.h"
#include "scheduler/types.h"
#include "utils.h"

namespace flux {

Scheduler::Scheduler(SchedulerConfig config)
    : config_{std::move(config)},
      device_allocator_{config_.page_size, config_.device_allocator.total_pages},
      host_allocator_{config_.page_size, config_.host_allocator.total_pages},
      kv_prefix_cache_{&device_allocator_, &host_allocator_, config_.disable_prefix_cache},
      req_pool_allocator_{config_.max_resident_requests > 0 ? config_.max_resident_requests : config_.max_batch_size} {
    if (auto* env = std::getenv("SPDLOG_LEVEL")) {
        std::string level_str{env};
        spdlog::level::level_enum level = spdlog::level::from_str(level_str);
        spdlog::set_level(level);
    }

    if (config_.enable_kv_cache_events) {
        kv_prefix_cache_.SetKvEventSink([this](KvCacheEvent event) { kv_events_.push_back(std::move(event)); });
    }
}

std::vector<KvCacheEvent> Scheduler::DrainKvEvents() {
    std::vector<KvCacheEvent> events;
    events.swap(kv_events_);
    return events;
}

std::int32_t Scheduler::PinPrefix(const std::string& key, const std::vector<std::int32_t>& tokens) {
    pinned_prefixes_.erase(key);
    const std::int32_t page_size = config_.page_size;
    const std::size_t num_pages = tokens.size() / page_size;
    std::vector<std::span<const std::int32_t>> token_pages;
    token_pages.reserve(num_pages);
    for (std::size_t i = 0; i < num_pages; ++i) {
        token_pages.emplace_back(tokens.data() + i * page_size, page_size);
    }
    if (token_pages.empty()) {
        return 0;
    }
    MatchResult result = kv_prefix_cache_.Match(token_pages);
    TreeNode* node = result.device.last_node;
    if (node == nullptr || node->IsRoot()) {
        return 0;
    }
    const std::int32_t pages = result.device.DepthInPage();
    pinned_prefixes_.emplace(key, std::make_unique<DeviceNodeRef>(node));
    return pages * page_size;
}

bool Scheduler::UnpinPrefix(const std::string& key) { return pinned_prefixes_.erase(key) > 0; }

void Scheduler::SubmitRequests(const std::vector<RequestSpec>& request_specs) {
    for (RequestSpec spec : request_specs) {
        if (auto it = requests_.find(spec.request_id); it != requests_.end()) {
            // A request that ended (finished or aborted) leaves at the next plan; one submitted again under its id
            // before then replaces it. Its finished copy's bookkeeping goes with it, so that a late WriteBackDone of
            // the old request cannot reach the new one. A live request's id cannot be reused.
            if (!it->second->Is<fsm::Finished>()) {
                throw std::invalid_argument("SubmitRequests: request id " + spec.request_id + " is already in state " +
                                            it->second->StateName());
            }
            std::erase_if(cache_op_tracker_, [&](const auto& kv) { return kv.second.request_id == spec.request_id; });
            priorities_.erase(spec.request_id);
            loaded_back_last_plan_.erase(spec.request_id);
            dropped_.erase(spec.request_id);
            requests_.erase(it);
        }
        if (spec.arrival_seq < 0) {
            spec.arrival_seq = next_arrival_seq_;
        }
        next_arrival_seq_ = std::max(next_arrival_seq_, spec.arrival_seq + 1);
        auto req = std::make_unique<Request>(spec, config_.page_size);
        requests_.emplace(spec.request_id, std::move(req));
    }
}

std::size_t Scheduler::WaitingSize() const {
    std::size_t count = 0;
    for (const auto& [id, req] : requests_) {
        if (req->Is<fsm::Submitted>()) {
            count++;
        }
    }
    return count;
}

std::size_t Scheduler::DecodingSize() const {
    std::size_t count = 0;
    for (const auto& [id, req] : requests_) {
        if (req->Is<fsm::Decoding>()) {
            count++;
        }
    }
    return count;
}

std::size_t Scheduler::PrefillSize() const {
    std::size_t count = 0;
    for (const auto& [id, req] : requests_) {
        if (req->Is<fsm::Prefilling>() || req->Is<fsm::PrefillDone>()) {
            count++;
        }
    }
    return count;
}

std::size_t Scheduler::RetractedSize() const {
    std::size_t count = 0;
    for (const auto& [id, req] : requests_) {
        if (req->Is<fsm::Retracting>() || req->Is<fsm::Retracted>()) {
            count++;
        }
    }
    return count;
}

std::size_t Scheduler::AvailableKvPages() const {
    return device_allocator_.AvailablePages();
}

std::size_t Scheduler::ActiveKvPages() const {
    // Each request's prefix nodes (shared prefixes once: a walk stops at a node already counted) and its own pages.
    std::unordered_set<const TreeNode*> seen;
    std::size_t pages = 0;
    for (const auto& [_, req] : requests_) {
        if (req->Is<fsm::Prefilling>() || req->Is<fsm::PrefillDone>() || req->Is<fsm::Decoding>()) {
            for (const TreeNode* node = req->GetDeviceNode(); node != nullptr && !node->IsRoot(); node = node->Parent()) {
                if (!seen.insert(node).second) break;
                pages += static_cast<std::size_t>(node->Device().NumPages());
            }
            pages += req->GetLocalAllocatorPages().size();
        }
    }
    return pages;
}

std::size_t Scheduler::HeldKvPages() const {
    // A lock on a node locks its whole path to the root, so the locked nodes are reached from the root through
    // locked nodes only.
    std::size_t held = 0;
    std::vector<const TreeNode*> stack{kv_prefix_cache_.GetRadixTree().Root()};
    while (!stack.empty()) {
        const TreeNode* node = stack.back();
        stack.pop_back();
        for (const auto& [_, child] : node->Children()) {
            if (child != nullptr && child->OnDevice() && child->Device().RefCount() > 0) {
                held += static_cast<std::size_t>(child->Device().NumPages());
                stack.push_back(child.get());
            }
        }
    }
    for (const auto& [_, req] : requests_) {
        held += req->GetLocalAllocatorPages().size();
    }
    return held;
}

std::size_t Scheduler::RetractedReturnPages() const {
    const std::int32_t page = config_.page_size;
    const std::size_t reserve = static_cast<std::size_t>((config_.decode_input_tokens + page - 1) / page);
    std::size_t need = 0;
    for (const auto& [_, req] : requests_) {
        if (req->Is<fsm::Retracting>() || req->Is<fsm::Retracted>()) {
            need += req->GetFullPagedTokens(true).size() + reserve;
        }
    }
    return need;
}

std::vector<std::string> Scheduler::TakeDropped() {
    std::vector<std::string> out;
    out.swap(dropped_reported_);
    return out;
}

std::int32_t Scheduler::GetRequestTokenSize(const std::string& id) const {
    auto it = requests_.find(id);
    if (it == requests_.end()) {
        return -1;
    }
    return it->second->TokenSize();
}

std::vector<WriteBackOperation> Scheduler::newWriteBackOperation(
    std::unordered_map<std::string, std::unique_ptr<Request>>& requests) {
    std::vector<WriteBackOperation> ops;
    if (config_.disable_l2_cache) {
        return ops;
    }
    for (auto& [id, req] : requests) {
        if (!req->Is<fsm::Draining>()) continue;
        const auto& pages_to_transfer = req->GetPagesToTransfer<fsm::Draining>();

        if (!pages_to_transfer.empty()) {
            cache_op_id op_id = kv_prefix_cache_.AllocateCacheOpId();
            CacheOpSpec spec;
            spec.request_id = id;
            cache_op_tracker_[op_id] = std::move(spec);
            ops.push_back(WriteBackOperation{
                op_id, std::vector<TransferPair>(pages_to_transfer.begin(), pages_to_transfer.end())});
            req->Apply(fsm::CommitDrainingEvent{});
        } else {
            req->Apply(fsm::AbortEvent{});
        }
    }
    return ops;
}

ExecutionPlan Scheduler::NextExecutionPlan() {
    ExecutionPlan plan;

    std::vector<WriteBackOperation> write_back_ops;
    write_back_ops = std::move(newWriteBackOperation(requests_));

    for (const auto& [id, req] : requests_) {
        if (req->Is<fsm::Finished>()) {
            priorities_.erase(id);
            if (dropped_.erase(id) > 0) dropped_reported_.push_back(id);
        }
    }
    std::erase_if(requests_, [](const auto& req) { return req.second->template Is<fsm::Finished>(); });

    std::vector<Request*> candidates;
    for (auto& [id, req] : requests_) {
        if (!req->Is<fsm::Draining>() && !req->Is<fsm::Retracting>() && !req->Is<fsm::WritingBack>()) {
            candidates.push_back(req.get());
        }
    }

    ForwardRound round = newForwardOperation(candidates);
    plan.With(FlatForwardOperation{std::move(round.ops)});

    // Merge retract write-backs (if any) into the Draining write-back list, then emit once. The engine copies the
    // write-backs before the load-backs.
    write_back_ops.insert(write_back_ops.end(), std::make_move_iterator(round.write_backs.begin()),
                          std::make_move_iterator(round.write_backs.end()));
    if (!write_back_ops.empty()) {
        plan.With(CacheOperation{FlatWriteBackOperation{write_back_ops}});
    }
    if (!round.load_backs.empty()) {
        plan.With(CacheOperation{FlatLoadBackOperation{round.load_backs}});
    }
    if (DebugMem()) {
        check_device_mem();
    }
    return plan;
}

void Scheduler::check_device_mem() {
    bool ok = true;
    const std::int32_t total_device = device_allocator_.TotalPages() - 1;
    std::unordered_map<std::string, std::vector<std::int32_t>> req_pages_map;
    // page_id → (owner_req_id, state_name) for duplicate tail-page reporting
    std::unordered_map<std::int32_t, std::pair<std::string, std::string>> page_owner;

    for (auto& [id, req] : requests_) {
        std::string state = req->StateName();
        std::vector<std::int32_t> pages = req->GetLocalAllocatorPages();
        if (pages.empty()) continue;
        req_pages_map[id] = pages;

        for (std::int32_t p : pages) {
            auto [it, inserted] = page_owner.emplace(p, std::make_pair(id, state));
            if (!inserted) {
                spdlog::error("[check_mem] DEVICE TAIL PAGE OVERLAP: page={}  req1={}({})  req2={}({})", p,
                              it->second.first, it->second.second, id, state);
                ok = false;
            }
        }
    }

    // ── 2. Collect pages in radix tree ───────────────────────────────────────
    auto tree_device_pages = kv_prefix_cache_.CollectAllPages<ResourceType::Device>();

    // 2a. Check for duplicate page_ids inside the tree itself
    for (auto& [page, cnt] : tree_device_pages) {
        if (cnt > 1) {
            spdlog::error("[check_mem] DEVICE TREE DUPLICATE: page={} appears {} times in radix tree", page, cnt);
            ok = false;
        }
    }

    std::int32_t tree_device_total = static_cast<std::int32_t>(tree_device_pages.size());

    std::int32_t req_device_total = 0;
    for (auto& [id, pages] : req_pages_map) req_device_total += static_cast<std::int32_t>(pages.size());

    std::int32_t free_device = device_allocator_.AvailablePages();

    if (tree_device_total + req_device_total + free_device != total_device) {
        spdlog::error("[check_mem] DEVICE PAGE ACCOUNTING MISMATCH: tree={} req={} free={} sum={} total={}",
                      tree_device_total, req_device_total, free_device,
                      tree_device_total + req_device_total + free_device, total_device);
        ok = false;
    }

    // ── 4. Per-request: page ids must be in [1, total] ────────────────────
    // PageAllocator starts from page id 1 (0 is reserved as invalid/null).
    for (auto& [id, pages] : req_pages_map) {
        for (std::int32_t p : pages) {
            if (p <= 0 || p > total_device) {
                spdlog::error("[check_mem] INVALID DEVICE PAGE id={} for req={} (valid range [1,{}])", p, id,
                              total_device);
                ok = false;
            }
        }
    }
    for (auto& [p, cnt] : tree_device_pages) {
        if (p <= 0 || p > total_device) {
            spdlog::error("[check_mem] INVALID DEVICE PAGE id={} in radix tree (valid range [1,{}])", p, total_device);
            ok = false;
        }
    }

    // ── 5. Summary ────────────────────────────────────────────────────────────
    if (!ok) {
        throw std::runtime_error("Scheduler::CheckMem: device page accounting check failed");
    }
}

void Scheduler::Advance(const ExecutionEvent& event) {
    auto dispatch = [this](const auto& inner) { handleEvent(inner); };
    for (const auto& item : event.Events()) {
        std::visit([&](const auto& outer) { std::visit(dispatch, outer); }, item);
    }
}

}  // namespace flux

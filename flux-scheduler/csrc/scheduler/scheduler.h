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


#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "resource/types.h"
#include "scheduler/types.h"
#include "scheduler/request.h"
#include "scheduler/execution_plan.h"
#include "scheduler/execution_event.h"
#include "scheduler/kv_cache_events.h"

#include "resource/allocator/page_allocator.h"
#include "resource/kv_prefix_cache/kv_prefix_cache.h"
#include "resource/allocator/req_pool_allocator.h"

#include "fsm/forward_events.h"
namespace flux {

class Scheduler {
public:
    explicit Scheduler(SchedulerConfig config);

    void SubmitRequests(const std::vector<RequestSpec>& request_specs);

    ExecutionPlan NextExecutionPlan();

    void Advance(const ExecutionEvent& event);
    std::vector<KvCacheEvent> DrainKvEvents();

    std::size_t WaitingSize() const;
    std::size_t DecodingSize() const;
    std::size_t RetractedSize() const;
    std::size_t AvailableKvPages() const;
    std::size_t ActiveKvPages() const;
    // Device pages that no allocation can take: those of the prefix tree's locked nodes (a request's prefix, a pin, a
    // copy in flight) and those requests hold themselves (tails and reserves, retracted requests' tails included). The
    // pool less these is what admission can count on; the tree's other pages go to the next allocation that needs them.
    std::size_t HeldKvPages() const;
    // Device pages the retracted requests need to come back: each one's full pages (at most; some may still be on the
    // device) and its first decode's reserve.
    std::size_t RetractedReturnPages() const;
    std::size_t PrefillSize() const;
    std::int32_t GetRequestTokenSize(const std::string& id) const;
    // Requests the scheduler ended on its own (a drop: no host tier, no page a retraction could free, a retraction
    // the host tier could not take), each reported once, in the plan that removes it (from then on its token size is
    // -1). Requests the engine finished or aborted are not reported.
    std::vector<std::string> TakeDropped();
    // Holds the device pages of a token prefix in the prefix cache, so that eviction passes them over until
    // UnpinPrefix(key): an agent session's KV kept on the device during its tool call. The prefix is matched in whole
    // pages; returns the tokens held (0: nothing of it on the device). A pin under a key that has one replaces it.
    std::int32_t PinPrefix(const std::string& key, const std::vector<std::int32_t>& tokens);
    bool UnpinPrefix(const std::string& key);
    std::size_t PinnedPrefixes() const { return pinned_prefixes_.size(); }

private:
    // What a plan's forward pass schedules: its rows, the host-to-device copies of the pages its rows attached, and
    // the device-to-host copy of a retraction (a plan in which no row fits). A plan can hold all three: a request whose
    // prompt is fully cached attaches its pages (and queues their load-back) before its decode row is refused.
    struct ForwardRound {
        std::vector<ForwardOperation> ops;
        std::vector<LoadBackOperation> load_backs;
        std::vector<WriteBackOperation> write_backs;
    };
    ForwardRound newForwardOperation(std::vector<Request*> candidates);
    std::vector<WriteBackOperation> newWriteBackOperation(
        std::unordered_map<std::string, std::unique_ptr<Request>>& requests);
    std::optional<WriteBackOperation> newRetractOperation(Request* retract_request);
    // A plan in which no row fits: retract a running request whose retraction frees device pages (the worst priority
    // with retract_by_priority, else the most tokens), drop one when none would, and when nothing can run or be
    // retracted and nothing in flight will free pages, drop a request that holds pages without running (or that needs
    // more than the pool) so that the next plans are not all empty. Returns the retraction's write-back, if any.
    std::optional<WriteBackOperation> newRetractOrDrop(const std::vector<Request*>& candidates,
                                                       const std::vector<const Request*>& loaded_back,
                                                       bool loads_back);
    // Device pages a retraction of the request gives back, or a drop without the host tier (see newRetractOrDrop).
    std::int32_t retractionFreedPages(const Request* request) const;
    Request* chooseVictim(const std::vector<Request*>& requests) const;
    void dropRequest(Request* request, const char* why);
    bool hostTierEnabled() const;

    PrefillOperation applyEventAndGenerateOp(Request* request, fsm::SchedulePrefillFirstChunkEvent event);
    PrefillOperation applyEventAndGenerateOp(Request* request, fsm::SchedulePrefillEvent event);
    DecodeOperation applyEventAndGenerateOp(Request* request, fsm::ScheduleDecodeEvent event);
    DecodeOperation applyEventAndGenerateOp(Request* request, fsm::ScheduleDecodeFromRetractedEvent event);
    std::optional<WriteBackOperation> applyEventAndGenerateOp(Request* request, fsm::ScheduleRetractEvent event);

    std::optional<fsm::SchedulePrefillFirstChunkEvent> schedulePrefillFirstChunk(
        Request* request, std::int32_t remaining, std::int32_t reserve_num_tokens_in_next_schedule_event,
        bool disable_l2_cache);
    std::optional<fsm::SchedulePrefillEvent> schedulePrefill(Request* request, std::int32_t remaining,
                                                             std::int32_t reserve_num_tokens_in_next_schedule_event);
    std::optional<fsm::ScheduleDecodeEvent> scheduleDecode(Request* request);
    std::optional<fsm::ScheduleDecodeFromRetractedEvent> scheduleDecodeFromRetracted(Request* request);
    std::optional<fsm::ScheduleRetractEvent> scheduleRetract(Request* request);
    // Moves the full pages a running request holds itself into the device prefix tree (its tail stays with it);
    // returns its full pages' tokens, clamped to the pages it holds.
    std::vector<std::span<const std::int32_t>> insertFullPages(Request* request);

    void check_device_mem();

private:
    void handleEvent(const cache::WriteBackDone& event);
    void handleEvent(const forward::ExtendResult& event);
    void handleEvent(const forward::Abort& event);
    void handleEvent(const forward::Finish& event);
    void handleEvent(const forward::UpdateReserveNumTokens& event);
    void handleEvent(const forward::UpdatePriority& event);

private:
    Request* find_request(std::string rid) {
        auto it = requests_.find(rid);
        return it != requests_.end() ? it->second.get() : nullptr;
    }

private:
    SchedulerConfig config_;

private:
    PageAllocator device_allocator_;
    PageAllocator host_allocator_;
    KVPrefixCache kv_prefix_cache_;
    ReqPoolAllocator req_pool_allocator_;

private:
    std::unordered_map<std::string, std::unique_ptr<Request>> requests_;
    std::int64_t next_arrival_seq_{0};
    // Set by forward::UpdatePriority; requests without an entry have priority 0.
    std::unordered_map<std::string, double> priorities_;
    // PinPrefix's locks; declared after kv_prefix_cache_, so they are released before the tree is destroyed
    std::unordered_map<std::string, std::unique_ptr<DeviceNodeRef>> pinned_prefixes_;
    // Requests whose pages the last plan loaded back (newRetractOrDrop retracts them last).
    std::unordered_set<std::string> loaded_back_last_plan_;
    // Requests the scheduler dropped (dropRequest, a failed retraction), until the plan that removes them; then in
    // dropped_reported_ until TakeDropped.
    std::unordered_set<std::string> dropped_;
    std::vector<std::string> dropped_reported_;
    double priorityOf(const Request* req) const {
        auto it = priorities_.find(req->Id());
        return it != priorities_.end() ? it->second : 0.0;
    }
    std::unordered_map<cache_op_id, CacheOpSpec> cache_op_tracker_;
    std::vector<KvCacheEvent> kv_events_;
};

}  // namespace flux

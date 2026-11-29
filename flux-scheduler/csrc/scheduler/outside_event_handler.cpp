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


#include <cmath>
#include <stdexcept>

#include "fsm/states.h"
#include "scheduler/outside_events/inc.h"
#include "scheduler/scheduler.h"

#include "fsm/forward_events.h"

namespace flux {

void Scheduler::handleEvent(const forward::Finish& event) {
    if (auto req = find_request(event.request_id)) {
        req->Apply(fsm::FinishEvent{&kv_prefix_cache_, &host_allocator_, config_.disable_l2_cache});
    }
}

void Scheduler::handleEvent(const forward::UpdateReserveNumTokens& event) {
    if (auto req = find_request(event.request_id)) {
        req->Apply(fsm::UpdateReserveNumTokensEvent{event.reserve_num_tokens_in_next_schedule_event});
    }
}
void Scheduler::handleEvent(const forward::UpdatePriority& event) {
    // A NaN would break the strict weak ordering the plan's sort needs (newForwardOperation).
    if (std::isnan(event.priority)) {
        throw std::invalid_argument("UpdatePriority: priority of request " + event.request_id + " is NaN");
    }
    if (find_request(event.request_id)) {
        priorities_[event.request_id] = event.priority;
    }
}

void Scheduler::handleEvent(const forward::ExtendResult& event) {
    if (auto req = find_request(event.request_id)) {
        req->Apply(fsm::ExtendResultEvent{event.request_id, event.tokens});
    }
}

void Scheduler::handleEvent(const forward::Abort& event) {
    auto iter = requests_.find(event.request_id);
    if (iter == requests_.end()) {
        return;
    }

    Request* req = iter->second.get();
    req->Apply(fsm::AbortEvent{});
}

void Scheduler::handleEvent(const cache::WriteBackDone& event) {
    auto it = cache_op_tracker_.find(event.op_id);
    if (it == cache_op_tracker_.end()) {
        return;
    }

    auto spec = std::move(it->second);
    cache_op_tracker_.erase(it);

    if (!spec.request_id.empty()) {
        if (auto* req = find_request(spec.request_id)) {
            req->Apply(fsm::WriteBackDoneEvent{&kv_prefix_cache_, !config_.keep_device_after_write_back});
        }
    }
}

}  // namespace flux

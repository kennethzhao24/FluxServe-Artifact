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

// Put transitions and resource ownership transfer into each particular event
// Put resource allocation into function call operators of events

#include <algorithm>
#include <concepts>
#include <cstdint>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "fsm/base_event.h"
#include "fsm/forward_states.h"
#include "resource/types.h"
#include "resource/radix_tree/node_range.h"
#include "utils.h"

namespace flux {
class PageAllocator;
class KVPrefixCache;
class ReqPoolAllocator;
class TreeNode;
}  // namespace flux

namespace flux::fsm {

struct SchedulePrefillFirstChunkEvent : InvalidTransitionHandler<SchedulePrefillFirstChunkEvent> {
    using InvalidTransitionHandler<SchedulePrefillFirstChunkEvent>::operator();
    SchedulePrefillFirstChunkEvent(std::int32_t tokens_this_round, std::int32_t decode_input_tokens,
                                   PageAllocator* device_allocator, ReqPoolAllocator* req_pool_allocator,
                                   MatchResult match_result, KVPrefixCache* kv_prefix_cache,
                                   bool disable_l2_cache, std::vector<TreeNode*> loadback_diff)
        : tokens_this_round_(tokens_this_round),
          decode_input_tokens_(decode_input_tokens),
          device_allocator_(device_allocator),
          req_pool_allocator_(req_pool_allocator),
          match_result_(match_result),
          disable_l2_cache_{disable_l2_cache},
          loadback_diff_(std::move(loadback_diff)),
          kv_prefix_cache_(kv_prefix_cache) {}

    // Returns PrefillDone (single-chunk or last chunk) or Prefilling (more chunks remain).
    std::variant<PrefillDone, Prefilling> operator()(Submitted&& state);

    const MatchResult GetMatchResult() const { return match_result_; }

    const std::vector<TreeNode*>& GetLoadbackDiff() const { return loadback_diff_; }

private:
    std::int32_t tokens_this_round_{};
    std::int32_t decode_input_tokens_{};
    PageAllocator* device_allocator_{};
    ReqPoolAllocator* req_pool_allocator_{};
    const MatchResult match_result_{};
    bool disable_l2_cache_{};
    std::vector<TreeNode*> loadback_diff_;
    KVPrefixCache* kv_prefix_cache_;
};

struct SchedulePrefillEvent : InvalidTransitionHandler<SchedulePrefillEvent> {
    using InvalidTransitionHandler<SchedulePrefillEvent>::operator();
    SchedulePrefillEvent(std::int32_t tokens_this_round, std::int32_t reserve_num_tokens_in_next_schedule_event)
        : tokens_this_round_(tokens_this_round),
          reserve_num_tokens_in_next_schedule_event_(reserve_num_tokens_in_next_schedule_event) {}

    // Returns PrefillDone (last chunk) or Prefilling (more chunks remain).
    std::variant<PrefillDone, Prefilling> operator()(Prefilling&& state);

private:
    std::int32_t tokens_this_round_{};
    std::int32_t reserve_num_tokens_in_next_schedule_event_{};
};

struct ScheduleDecodeEvent : InvalidTransitionHandler<ScheduleDecodeEvent> {
    using InvalidTransitionHandler<ScheduleDecodeEvent>::operator();

    explicit ScheduleDecodeEvent(std::int32_t decode_input_tokens) : decode_input_tokens_(decode_input_tokens) {}

    Decoding operator()(PrefillDone&& state);
    Decoding operator()(Decoding&& state);

private:
    std::int32_t decode_input_tokens_;
};

struct ScheduleDecodeFromRetractedEvent : InvalidTransitionHandler<ScheduleDecodeFromRetractedEvent> {
    using InvalidTransitionHandler<ScheduleDecodeFromRetractedEvent>::operator();

    // Constructor for Retracted → Decoding recovery (LoadBack from host).
    ScheduleDecodeFromRetractedEvent(std::int32_t decode_input_tokens, PageAllocator* device_allocator,
                                     ReqPoolAllocator* req_pool_allocator, KVPrefixCache* kv_prefix_cache,
                                     MatchResult match_result, std::vector<TreeNode*> loadback_diff)
        : decode_input_tokens_(decode_input_tokens),
          device_allocator_(device_allocator),
          req_pool_allocator_(req_pool_allocator),
          kv_prefix_cache_(kv_prefix_cache),
          match_result_(std::move(match_result)),
          loadback_diff_(std::move(loadback_diff)) {}

    Decoding operator()(Retracted&& state);

    const MatchResult& GetMatchResult() const { return match_result_; }

    const std::vector<TreeNode*>& GetLoadbackDiff() const { return loadback_diff_; }

private:
    std::int32_t decode_input_tokens_{};
    PageAllocator* device_allocator_{};
    ReqPoolAllocator* req_pool_allocator_{};
    KVPrefixCache* kv_prefix_cache_{};
    MatchResult match_result_{};
    std::vector<TreeNode*> loadback_diff_;
};

struct FinishEvent : InvalidTransitionHandler<FinishEvent> {
    using InvalidTransitionHandler<FinishEvent>::operator();
    explicit FinishEvent(KVPrefixCache* kv_prefix_cache, PageAllocator* host_allocator, bool disable_l2_cache = false)
        : kv_prefix_cache_(kv_prefix_cache), host_allocator_(host_allocator), disable_l2_cache_(disable_l2_cache) {}

    // Returns Draining (needs device→host writeback) or Finished.
    std::variant<Draining, Finished> operator()(Decoding&& state);
    std::variant<Draining, Finished> operator()(PrefillDone&& state);

    // Retracting: writeback already in-flight.
    WritingBack operator()(Retracting&& state);
    Finished operator()(Retracted&& state) { return Finished{}; };
    // A request that finishes before its prefill completed keeps nothing: its pages are not yet a prefix to cache.
    Finished operator()(Submitted&&) { return Finished{}; }
    Finished operator()(Prefilling&&) { return Finished{}; }
    // A second finish while the first one's write-back is pending or in flight changes nothing.
    Draining operator()(Draining&& state) { return std::move(state); }
    WritingBack operator()(WritingBack&& state) { return std::move(state); }
    // Defensive: late forward finish after terminalization, stay Finished.
    Finished operator()(Finished&& state) { return std::move(state); }

private:
    KVPrefixCache* kv_prefix_cache_{};
    PageAllocator* host_allocator_;
    bool disable_l2_cache_;

    template <typename ForwardStateT>
    std::variant<Draining, Finished> apply(ForwardStateT&& state);
};

struct AbortEvent : InvalidTransitionHandler<AbortEvent> {
    using InvalidTransitionHandler<AbortEvent>::operator();

    Finished operator()(Submitted&& state);
    Finished operator()(Prefilling&&);
    Finished operator()(PrefillDone&&);
    Finished operator()(Decoding&&);
    Finished operator()(Retracting&&);
    Finished operator()(Retracted&&);
    Finished operator()(Draining&&);
    // A finished request whose write-back is in flight: the copy completes and its WriteBackDone ends it.
    WritingBack operator()(WritingBack&& state) { return std::move(state); }
    // Defensive: late or duplicate abort after terminalization, stay Finished.
    Finished operator()(Finished&& state) { return std::move(state); }
};

struct ScheduleRetractEvent : InvalidTransitionHandler<ScheduleRetractEvent> {
    using InvalidTransitionHandler<ScheduleRetractEvent>::operator();
    ScheduleRetractEvent(KVPrefixCache* kv_prefix_cache, PageAllocator* host_allocator, MatchResult match_result)
        : kv_prefix_cache_(kv_prefix_cache), host_allocator_(host_allocator), match_result_(match_result) {}

    Retracting operator()(Decoding&& state);
    Retracting operator()(PrefillDone&& state);

    MatchResult GetMatchResult() { return match_result_; }

private:
    template <typename ForwardStateT>
    Retracting applyRetract(ForwardStateT&& state);

    KVPrefixCache* kv_prefix_cache_{};
    PageAllocator* host_allocator_{};
    const MatchResult match_result_{};
};

// Draining → WritingBack: WriteBack op has been generated this round; transfer
// RAII locks from Draining into WritingBack so pages stay pinned during transfer.
struct CommitDrainingEvent : InvalidTransitionHandler<CommitDrainingEvent> {
    using InvalidTransitionHandler<CommitDrainingEvent>::operator();
    WritingBack operator()(Draining&& state);
};

// WritingBack → Finished:  async Device→Host transfer complete; node-ref locks released.
// Retracting  → Retracted: same transfer path for preempted requests;
//                          device_node_ref drops (frees GPU pages), host_node_ref moves into Retracted.
struct WriteBackDoneEvent : InvalidTransitionHandler<WriteBackDoneEvent> {
    // demote_finished: a finished request's write-back drops its device copy (SchedulerConfig::
    // keep_device_after_write_back unset); a retraction's always does.
    explicit WriteBackDoneEvent(KVPrefixCache* kv_prefix_cache = nullptr, bool demote_finished = true)
        : kv_prefix_cache_(kv_prefix_cache), demote_finished_(demote_finished) {}

    using InvalidTransitionHandler<WriteBackDoneEvent>::operator();
    Finished operator()(WritingBack&& state);
    Retracted operator()(Retracting&& state);
    // The request was aborted while its retraction's copy ran (the engine awaits that copy off the event loop, and a
    // client that disconnects meanwhile aborts it): nothing is left to move on.
    Finished operator()(Finished&& state) { return std::move(state); }

private:
    KVPrefixCache* kv_prefix_cache_{};
    bool demote_finished_{true};
};

struct UpdateReserveNumTokensEvent : InvalidTransitionHandler<UpdateReserveNumTokensEvent> {
    using InvalidTransitionHandler<UpdateReserveNumTokensEvent>::operator();

    explicit UpdateReserveNumTokensEvent(std::int32_t new_value) : new_value_(new_value) {}

    Decoding operator()(Decoding&& state) {
        state.SetReserveNumTokensInNextScheduleEvent(new_value_);
        return std::move(state);
    }

    Retracting operator()(Retracting&& state) { return std::move(state); }

    Retracted operator()(Retracted&& state) { return std::move(state); }

    // Before its first decode a request's reserve is fixed (the prefill reserves decode_input_tokens, and PrefillDone
    // does not take a new value), and after its finish the hint is stale: both keep their state.
    Submitted operator()(Submitted&& state) { return std::move(state); }
    Prefilling operator()(Prefilling&& state) { return std::move(state); }
    PrefillDone operator()(PrefillDone&& state) { return std::move(state); }
    Draining operator()(Draining&& state) { return std::move(state); }
    WritingBack operator()(WritingBack&& state) { return std::move(state); }

    // Overlap scheduling can commit an already-dispatched decode result after
    // this request was terminalized (for example retract failure -> AbortEvent).
    // The reserve hint only affects a future schedule round, so it is stale
    // once Finished.
    Finished operator()(Finished&& state) { return std::move(state); }

private:
    std::int32_t new_value_;
};

struct ExtendResultEvent : InvalidTransitionHandler<ExtendResultEvent> {
    using InvalidTransitionHandler<ExtendResultEvent>::operator();
    ExtendResultEvent() = delete;

    ExtendResultEvent(std::string request_id, std::vector<std::int32_t> result_tokens)
        : request_id_(std::move(request_id)), result_tokens_(std::move(result_tokens)) {}

public:
    template <typename S>
        requires CanExtendTokenContainer<S>
    std::remove_cvref_t<S> operator()(S&& state) {
        state.ExtendResultTokens(result_tokens_);
        return std::move(state);
    }

    // Overlap scheduling can commit an already-dispatched forward result after
    // this request was terminalized (for example retract failure -> AbortEvent).
    // The result tokens are stale and must not mutate TokenContainer or revive
    // the request.
    Finished operator()(Finished&& state) { return std::move(state); }
    Draining operator()(Draining&& state) { return std::move(state); }
    WritingBack operator()(WritingBack&& state) { return std::move(state); }

    // Tokens for a request that has no decode row yet: they cannot extend a prompt whose prefill is not done, so they
    // are dropped, with a warning (a runner that reports tokens for a prefill row is wrong, not the request).
    Submitted operator()(Submitted&& state) {
        warnIgnored("Submitted");
        return std::move(state);
    }
    Prefilling operator()(Prefilling&& state) {
        warnIgnored("Prefilling");
        return std::move(state);
    }

private:
    void warnIgnored(const char* state_name) const;

    std::string request_id_;
    std::vector<std::int32_t> result_tokens_;
};

}  // namespace flux::fsm

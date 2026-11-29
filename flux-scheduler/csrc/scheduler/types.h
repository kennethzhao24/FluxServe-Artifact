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

#include <unordered_map>
#include <variant>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>
#include <memory>

#include "fsm/forward_events.h"
#include "resource/types.h"
#include "scheduler/operations/inc.h"

namespace flux {

class TreeNode;

template <ResourceType>
class NodeRef;
using HostNodeRef = NodeRef<ResourceType::Host>;
using DeviceNodeRef = NodeRef<ResourceType::Device>;

struct SchedulerConfig {
    std::int32_t page_size{};
    struct {
        std::int32_t total_pages{};
    } host_allocator;

    struct {
        std::int32_t total_pages{};
    } device_allocator;

    std::int32_t max_scheduled_tokens{};
    std::int32_t max_batch_size{};
    // Request pool slots, i.e. requests holding KV at once; 0 = max_batch_size. Larger values let a
    // priority policy keep paused requests resident while a plan takes at most max_batch_size rows.
    std::int32_t max_resident_requests{0};
    std::int32_t decode_input_tokens{1};
    bool disable_l2_cache{false};
    bool enable_kv_cache_events{false};
    bool enable_mixed_prefill_decode{false};
    // Prefill-first order kept, but a round that schedules prefills still fills its decode rows: prefills
    // and decodes are counted separately (max_batch_size rows and max_scheduled_tokens each). The executor
    // runs the prefill rows in a forward of their own, then the decode rows. Without it (default) a round
    // with a prefill holds no decode of a started request.
    bool decode_with_prefill{false};

    bool disable_prefix_cache{false};
    // When the device pool is exhausted, retract the request of the worst priority (the largest
    // forward::UpdatePriority value), the most tokens among equals, instead of the most tokens alone:
    // vLLM's priority preemption and SGLang's --retraction-policy priority.
    bool retract_by_priority{false};
    // A request in decode whose priority (forward::UpdatePriority) is below this value takes the plan's decode
    // rows before every other request, new ones without a prefill row included: a policy that keeps a row until
    // its block ends sends such a value. The default never applies.
    double pinned_priority_below{-std::numeric_limits<double>::infinity()};
    // With the host tier, a finished request's pages are copied to the host and, by default, dropped from the device
    // once the copy is done. Set, the device copy stays as an evictable leaf of the prefix tree: a later request
    // that extends it hits it on the device, and evicting it later leaves the host copy to load back. A retracted
    // request still leaves the device: its retraction exists to free the pages.
    bool keep_device_after_write_back{false};
};

}  // namespace flux

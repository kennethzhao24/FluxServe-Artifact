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


#include "scheduler/request.h"

#include <stdexcept>


namespace flux {

Request::Request(const RequestSpec& spec, std::int32_t page_size)
    : id_{spec.request_id},
      arrival_seq_{spec.arrival_seq},
      token_container_{spec.tokens, spec.prefill_length},
      page_size_{page_size},
      state_{fsm::State{fsm::Submitted{&token_container_, page_size}}} {
    if (spec.prefill_length < -1 || spec.prefill_length > static_cast<std::int32_t>(spec.tokens.size())) {
        throw std::invalid_argument("RequestSpec.prefill_length must be -1 or within the prompt token range");
    }
}

PrefillInfo Request::GetPrefillInfo() const {
    return std::visit(Overloaded{
        []<typename T>(const T& s) -> PrefillInfo
            requires(std::same_as<T, fsm::Prefilling> || std::same_as<T, fsm::PrefillDone>)
        { return s.GetPrefillInfo(); },
        [this](const auto&) -> PrefillInfo {
            throw std::logic_error("Request::GetPrefillInfo: expected state=Prefilling or PrefillDone; got state=" +
                                   StateName());
        },
        },
        state_);
}

}  // namespace flux

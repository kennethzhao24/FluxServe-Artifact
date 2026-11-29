# Copyright (c) 2026 FLUX-OSS

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""The native scheduler's KV space per request, as a runner mirrors it to ask for the right reserve."""

from __future__ import annotations


class KVSpaceLedger:
    """The space the native scheduler has handed a request, kept by the runners whose blocks do not start on a page
    boundary (Nemotron's follow the prompt, Diffusion-Gemma's canvases too).

    The scheduler hands out space incrementally (``LocalKVAllocator::Acquire``): a request's first prefill chunk takes
    the prompt up to its end and ``decode_input_tokens`` (the adapter sets it to a page), a later chunk the prompt up to
    its end, the request's first decode schedule that page once more, and every later decode schedule the reserve its
    last result sent; a request loaded back from the host tier takes ``decode_input_tokens`` instead of the reserve it
    was sent before its retraction (``ScheduleDecodeFromRetractedEvent``). Pages follow the space taken, and the unused
    tail of a request's last page is space the scheduler already counts as taken, so a plan asks for the space its next
    blocks lack relative to the space taken, not to the pages held (a reserve from the pages held ran a page short).

    The state lives in the runner (``_kv_acquired``, ``_kv_pending``: rid -> tokens); a runner forgets a request when it
    gives back its slot."""

    def _kv_ledger(self):
        return self.__dict__.setdefault("_kv_acquired", {}), self.__dict__.setdefault("_kv_pending", {})

    def _ledger_prefill(self, rid: str, end: int, page_size: int) -> None:
        """A prefill chunk that ends at position ``end``: the space taken is the prompt up to there (a cached prefix and
        the earlier chunks of a prompt longer than the step budget included) and the first chunk's
        ``decode_input_tokens``, which the first decode schedule takes once more."""
        acquired, pending = self._kv_ledger()
        acquired[rid] = int(end) + int(page_size)
        pending[rid] = int(page_size)

    def _ledger_scheduled(self, rid: str, *, loadback: bool = False, page_size: int = 0) -> None:
        """The request is in a decode op: the scheduler took the reserve it was last sent, or, for a request loaded back
        from the host tier (the op's ``hist_token_lens`` row is set), the page. A request the ledger does not know (none
        in the normal flow) is left to ``_plan_reserve``'s fallback."""
        acquired, pending = self._kv_ledger()
        if rid in acquired:
            taken = pending.pop(rid, 0)
            acquired[rid] += int(page_size) if loadback else taken

    def _ledger_plan(self, request_ids, num_prefill: int, prefill_ends, hist_token_lens, page_size: int) -> None:
        """One plan's rows: the first ``num_prefill`` requests prefill a chunk that ends at the position
        ``prefill_ends`` gives for each of them (read in order, one at a time), and the others are decode rows; a decode
        row whose ``hist_token_lens`` value (one per decode row, the list None when there is none) is set (>= 0) was
        loaded back from the host tier."""
        for rid, end in zip(request_ids[:num_prefill], prefill_ends):
            self._ledger_prefill(str(rid), end, page_size)
        hist = [int(value) for value in (hist_token_lens or [])]
        for k, rid in enumerate(request_ids[num_prefill:]):
            self._ledger_scheduled(str(rid), loadback=k < len(hist) and hist[k] >= 0, page_size=page_size)

    def _ledger_forget(self, rid: str) -> None:
        acquired, pending = self._kv_ledger()
        acquired.pop(rid, None)
        pending.pop(rid, None)

    def _plan_reserve(self, rid: str, need: int, cover: int, page_size: int) -> int:
        """The reserve that makes the space taken reach ``need`` at the next decode schedule. A request the ledger does
        not know is asked for one page more than its pages (``cover`` positions) lack, which is never short."""
        acquired, pending = self._kv_ledger()
        if rid in acquired:
            reserve = max(0, int(need) - acquired[rid])
        else:
            reserve = max(0, int(need) - int(cover) + int(page_size))
        pending[rid] = reserve
        return reserve


__all__ = ["KVSpaceLedger"]

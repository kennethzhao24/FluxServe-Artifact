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

"""Opt-in per-step decode trace for profiling.

Enabled only when ``FLUX_DECODE_TRACE`` is set to an output path prefix; the tracer then writes
``<prefix>.<pid>.jsonl`` with one line per (request, decode block), one line per prefill and one
``prefill_emb`` line per prefilled request (final-layer hidden state: prompt mean and last token).
Tracing synchronizes the device once per denoising step, so it is for profiling runs only.

Each decode-block line records, for every forward of that block:
    ms            forward latency (CUDA events, through logits)
    rows          number of rows in that forward (batch size)
    masks         masked positions in the block before the step
    committed     masked positions committed by the step
    conf_mean     mean top-1 probability over masked positions
    conf_min      min top-1 probability over masked positions
    eos_max       max P(EOS) over masked positions
    eos_mass      sum of P(EOS) over masked positions (expected EOS count)
    ent_mean      mean predictive entropy (nats) over masked positions
    ent_max       max predictive entropy over masked positions
The last step of a block has ``masks == 0``: it is the KV-refresh forward.

With ``FLUX_TRACE_COMMITS=1`` each decode-block line also records, per position of the block:
    commit        the step that first committed the position (-1: never masked or never committed)
    change        the last step that changed its token (a commit or an edit; -1: never changed)
    edits         how many times a committed token was changed again (editing decoders, LLaDA2.1 / 2.2)
    tokens        the block's tokens after its last traced step
so that an analysis can tell when a span of the output (a tool call) became final.
"""

from __future__ import annotations

import base64
import json
import os
import time
from typing import Optional

import torch

from fluxserve.backend.metrics.block_stats import step_stats

_TRACER: Optional["DecodeTracer"] = None
_INITIALIZED = False


def get_decode_tracer() -> Optional["DecodeTracer"]:
    global _TRACER, _INITIALIZED
    if not _INITIALIZED:
        _INITIALIZED = True
        prefix = os.environ.get("FLUX_DECODE_TRACE")
        if prefix:
            _TRACER = DecodeTracer(f"{prefix}.{os.getpid()}.jsonl")
    return _TRACER


class DecodeTracer:
    def __init__(self, path: str):
        self.path = path
        self._file = open(path, "a", buffering=1)
        self._slots: dict[int, dict] = {}
        self._steps: dict[int, list] = {}
        self._pending = None
        # FLUX_TRACE_LAYERS=1: per-layer residual-stream means (needs eager decode: hooks do not fire
        # inside CUDA-graph replay)
        self.layers_enabled = os.environ.get("FLUX_TRACE_LAYERS") == "1"
        self._hooked = False
        self._layer_out: list = []
        # FLUX_TRACE_COMMITS=1: per-position commit and edit steps of every traced block
        self.commits_enabled = os.environ.get("FLUX_TRACE_COMMITS") == "1"
        self._pos: dict[int, dict] = {}

    # ---- plan bookkeeping -------------------------------------------------
    def begin_plan(self, rows: dict[int, dict]) -> None:
        """``rows`` maps slot index -> {rid, block, prompt_len, block_start}."""
        self._slots = rows
        self._steps = {slot: [] for slot in rows}
        self._pending = None
        self._pos = {}

    def end_plan(self) -> None:
        for slot, info in self._slots.items():
            steps = self._steps.get(slot) or []
            if steps:
                line = {"kind": "block", **info, "steps": steps}
                if slot in self._pos:
                    line.update(self._pos[slot])
                self._file.write(json.dumps(line) + "\n")
        self._slots, self._steps, self._pending, self._pos = {}, {}, None, {}

    def record_steps(self, slot: int, records) -> None:
        """Per-step records a runner computed itself (Diffusion-Gemma: the decoder's own statistics, every
        canvas position live), written with the slot's block at ``end_plan`` as the LLaDA steps are."""
        if slot in self._steps:
            self._steps[slot].extend(records)

    def record_prefill(self, rids, lengths, ms: float) -> None:
        self._file.write(json.dumps({"kind": "prefill", "rids": list(rids),
                                     "lengths": list(lengths), "ms": round(ms, 4),
                                     "t": time.time()}) + "\n")

    # ---- per-layer capture (FLUX_TRACE_LAYERS=1) ---------------------------
    def ensure_layer_hooks(self, model) -> None:
        """Hook the embedding and every decoder layer of an LLaDA2 or Nemotron-Labs-Diffusion model once; each
        hook keeps the latest forward's residual stream as [rows, q_len, H]. An LLaDA2 layer returns
        (hidden, residual) and the stream is their sum; a model with ``layer_output_is_stream`` returns the
        stream first (Nemotron: (hidden, present key values))."""
        if not self.layers_enabled or self._hooked:
            return
        inner = model.model
        layers = list(inner.layers)
        self._layer_out = [None] * (len(layers) + 1)
        stream_first = bool(getattr(inner, "layer_output_is_stream", False))

        def keep(idx):
            def hook(_module, _inputs, output):
                if isinstance(output, tuple):
                    h, res = output[0], output[1]
                    output = h if (stream_first or res is None) else h + res
                self._layer_out[idx] = output.detach()
            return hook

        embeddings = getattr(inner, "word_embeddings", None)
        (embeddings if embeddings is not None else inner.embed_tokens).register_forward_hook(keep(0))
        for i, layer in enumerate(layers):
            layer.register_forward_hook(keep(i + 1))
        self._hooked = True

    def _layer_stack(self, rows: int):
        if not self._hooked or any(t is None for t in self._layer_out):
            return None
        return [t.view(rows, -1, t.shape[-1]) if t.dim() == 2 else t for t in self._layer_out]

    @staticmethod
    def _enc(t) -> str:
        return base64.b64encode(t.to(torch.float16).cpu().numpy().tobytes()).decode()

    @torch.no_grad()
    def _write_layer_means(self, kind, rid, stack, row, masks: dict) -> None:
        rec = {"kind": kind, "rids": [rid], "layers": len(stack), "dim": int(stack[0].shape[-1])}
        for name, m in masks.items():
            m = m.to(stack[0].device)               # Diffusion-Gemma keeps its canvas on the host between plans
            n = int(m.sum())
            rec[f"n_{name}"] = n
            if n:
                means = torch.stack([(t[row].float() * m[:, None]).sum(0) / n for t in stack])
                rec[name] = self._enc(means)
        self._file.write(json.dumps(rec) + "\n")

    @torch.no_grad()
    def record_prefill_embedding(self, rids, hidden, lengths, offsets) -> None:
        """Final-layer hidden states of a prefill forward (``hidden``: [rows, max_len, H]). Per request,
        stores the mean over its prompt tokens and the last token's vector (float16, base64) together
        with the chunk offset; only the chunk with offset 0 covers the whole prompt when it is not split."""
        if hidden.dim() == 2:                       # flattened [rows * max_len, H]
            hidden = hidden.view(len(rids), -1, hidden.shape[-1])
        lengths_t = torch.tensor(list(lengths), device=hidden.device)
        valid = torch.arange(hidden.shape[1], device=hidden.device)[None, :] < lengths_t[:, None]
        h = hidden.float()
        mean = (h * valid[..., None]).sum(1) / lengths_t.clamp_min(1)[:, None]
        last = h[torch.arange(h.shape[0], device=h.device), (lengths_t - 1).clamp_min(0)]
        enc = self._enc
        for i, rid in enumerate(rids):
            self._file.write(json.dumps({"kind": "prefill_emb", "rids": [rid], "offset": int(offsets[i]),
                                         "length": int(lengths[i]), "dim": int(h.shape[-1]),
                                         "mean": enc(mean[i]), "last": enc(last[i])}) + "\n")
        stack = self._layer_stack(len(rids)) if self.layers_enabled else None
        if stack is not None:
            for i, rid in enumerate(rids):
                self._write_layer_means("prefill_layers", rid, stack, i, {"prompt": valid[i].float()})

    # ---- timing helpers ---------------------------------------------------
    @staticmethod
    def event() -> torch.cuda.Event:
        ev = torch.cuda.Event(enable_timing=True)
        ev.record()
        return ev

    # ---- per-step hooks ---------------------------------------------------
    @torch.no_grad()
    def on_logits(self, seq_ids, block, logits, start_event, mask_id: int, eos_ids) -> None:
        end_event = self.event()
        if self.layers_enabled:
            self._block0_layers(seq_ids, block, mask_id)
        n_mask, stats = step_stats(block, logits[: block.shape[0]], mask_id, eos_ids)
        before = block.detach().clone() if self.commits_enabled else None   # the decoder may update block in place
        self._pending = (seq_ids.detach().clone(), n_mask, stats, start_event, end_event, before)

    @torch.no_grad()
    def _block0_layers(self, seq_ids, block, mask_id: int, rows=None) -> None:
        """First denoising step of output block 0: per-layer means over the prompt tail inside the block
        and over its masked positions (prompts shorter than a block have no prefill at all). ``rows``
        restricts the write to those rows of the forward: a runner that records its steps only at the end
        of a plan (Nemotron) names the rows at their first step itself."""
        stack = self._layer_stack(block.shape[0])
        if stack is None:
            return
        for i, slot in enumerate(seq_ids.tolist()):
            if rows is not None and i not in rows:
                continue
            info = self._slots.get(slot)
            if info is None or info.get("block") != 0 or self._steps.get(slot):
                continue
            is_mask = (block[i] == mask_id).float()
            self._write_layer_means("block0_layers", info["rid"], stack, i,
                                    {"prompt": 1.0 - is_mask, "mask": is_mask})

    def block0_layer_means(self, seq_ids, block, mask_id: int, rows) -> None:
        """``_block0_layers`` for the given rows of the last (eager) forward; the Nemotron runner's entry."""
        if self.layers_enabled:
            self._block0_layers(seq_ids, block, mask_id, rows=set(rows))

    @torch.no_grad()
    def on_step_end(self, block_after, mask_id: int) -> None:
        if self._pending is None:
            return
        seq_ids, n_mask, stats, start_event, end_event, before = self._pending
        self._pending = None
        torch.cuda.synchronize()
        ms = start_event.elapsed_time(end_event)
        masks_after = (block_after == mask_id).sum(dim=1)
        rows = int(seq_ids.numel())
        seq_list = seq_ids.tolist()
        n_list = n_mask.tolist()
        after_list = masks_after.tolist()
        stat_list = stats.tolist()
        if before is not None:
            before_rows = before[: len(seq_list)].tolist()
            after_rows = block_after[: len(seq_list)].tolist()
        for i, slot in enumerate(seq_list):
            if slot not in self._steps:
                continue
            if before is not None:
                self._record_positions(slot, len(self._steps[slot]), before_rows[i], after_rows[i], mask_id)
            masks = int(n_list[i])
            self._steps[slot].append({
                "ms": round(ms, 4),
                "rows": rows,
                "masks": masks,
                "committed": masks - int(after_list[i]),
                "conf_mean": round(stat_list[i][0], 5) if masks else None,
                "conf_min": round(stat_list[i][1], 5) if masks else None,
                "eos_max": round(stat_list[i][2], 5) if masks else None,
                "eos_mass": round(stat_list[i][3], 4) if masks else None,
                "ent_mean": round(stat_list[i][4], 4) if masks else None,
                "ent_max": round(stat_list[i][5], 4) if masks else None,
            })

    def _record_positions(self, slot: int, step: int, before: list, after: list, mask_id: int) -> None:
        """FLUX_TRACE_COMMITS: per position, the step that first committed it, the last step that changed it and
        how often a committed token changed again (a remasked token counts as a change)."""
        pos = self._pos.get(slot)
        if pos is None:
            n = len(after)
            pos = self._pos[slot] = {"commit": [-1] * n, "change": [-1] * n, "edits": [0] * n, "tokens": list(after)}
        for j, (b, a) in enumerate(zip(before, after)):
            if a == b:
                continue
            if b == mask_id:
                if pos["commit"][j] < 0:
                    pos["commit"][j] = step
            else:
                pos["edits"][j] += 1
            pos["change"][j] = step
        pos["tokens"] = list(after)


def plan_rows(request_ids, slot_indices, states_by_id, start_row: int, block_length: int) -> dict[int, dict]:
    """Slot -> request metadata for the decode rows of one plan op."""
    rows = {}
    for row in range(start_row, len(request_ids)):
        rid = request_ids[row]
        state = states_by_id.get(rid)
        if state is None or state.finished:
            continue
        rows[int(slot_indices[row])] = {
            "rid": rid,
            "block": int(state.current_decode_block),
            "prompt_len": len(state.input_ids),
            "block_start": int(state.aligned_prefill_length(block_length)
                               + state.current_decode_block * block_length),
        }
    return rows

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

"""Continuous batching for Diffusion-Gemma on the paged native scheduler (``--scheduler-policy paged``).

Without it the server runs FluxServe's static request batches: up to ``max_num_seqs`` requests are generated to
the end together, and the next batch waits for the slowest of them. Here the native scheduler plans the
requests as it does for the LLaDA and Nemotron runners: a request is admitted when a slot is free, its prompt
is prefilled (the whole prompt, ``full_prompt_prefill``, because a canvas starts after it), and every plan
advances each of its decode rows by one canvas. A request's place in the queue and its preemption at canvas
boundaries are then the scheduler's (and the request policy's) to decide.

One canvas (``_serving_decode``) is what one iteration of the static loop does for a row
(``DiffusionGemmaFlashInferRunner._generate_flashinfer_batch``): a new random canvas, denoising forwards
(bidirectional over the prefix and the canvas, self-conditioning) until the decoder converges, then one causal
commit forward that writes the canvas's KV. A row that converges leaves the denoising forwards of the plan
(the static loop keeps it in the batch until every row has converged). This follows vLLM's DiffusionGemma
(model runner v2's ``DiffusionGemmaModelState``: requests at different stages share forwards, a canvas is
rescheduled until it commits; vllm.ai/blog/2026-06-10-diffusion-gemma) and the Nemotron paged runner of this
tree (``runners/nemotron/fa4.py``: one canvas per plan and request, full-prompt prefill).

Statistics: with ``--collect-block-stats`` (a request policy) or a decode trace, the decoder reports per row and
denoising step the decode-trace fields of the LLaDA block statistics, over every canvas position (a Gemma canvas
has no masks): top-1 probability mean and min, EOS probability max and sum, entropy mean and max, and the
accepted samples as ``committed``. The commit forward is the block's last step with no live position, as the
LLaDA refresh forward is. A finished canvas then reports ``(steps, block_features(...))``, the format the
policy and ``tools/sched`` read for LLaDA.

Randomness: every request draws from its own ``torch.Generator``, seeded with the request's ``seed`` sampling
parameter (or, without one, from the global RNG when the request first decodes), and only while its canvas is
denoising (``DiffusionGemmaDecoder.step_batch(generators=...)``). A request therefore decodes the same whoever
it shares forwards with. The static path does the same when the requests carry seeds, which is how the two are
compared (test_diffusion_gemma_serving.py).

KV: the Gemma cache gives each sequence id a fixed range of ``max_length`` positions. Slot i of the
``max_num_seqs`` resident slots is sequence id i; one more sequence id is the spare that the decode graphs'
padding rows write to, so that a padding row never touches a resident request that is not in the forward.
The scheduler's page ids are not used: the scheduler is given ``max_num_seqs`` sequences' worth of pages, so
it never admits more than the slots hold. It still hands out its pages by the space each request asks for, so the
runner keeps the same ledger as with the page pool below and asks only for the space the next plan's canvases
lack: a request then holds the pages its prompt and canvases fill. Sending one canvas with every result instead
took a page per plan once a plan was a few forwards rather than a whole canvas, and the scheduler dropped
requests whose slots still had room.

With ``--gemma-paged-kv`` the cache is instead a pool of
``--scheduler-num-device-pages`` pages (page = canvas = 256 tokens) that the native scheduler hands out by
length: each plan sets its rows' pages from ``op.occupied_pages``, a slot is only a row of the page table, and
the spare row reads a dummy page. A committed canvas then reports its raw tokens (``kv_token_ids``, pads
included), which is what its KV holds, so that the scheduler counts the pages the KV fills. A request that the
scheduler preempts (``preempt_paged_requests``, the engine's ``--preempt-recompute``) gives back its slot only:
its open canvas, generator and seed stay here, so that after the scheduler has prefilled its prompt and raw
canvases again the canvas goes on at the step it reached, drawing what an uninterrupted run draws.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from types import SimpleNamespace

import torch

from fluxserve.backend.execution.decoders.diffusion_gemma import select_rows, step_record
from fluxserve.backend.execution.plan_loop import block_completion
from fluxserve.backend.execution.runners.kv_ledger import KVSpaceLedger
from fluxserve.backend.execution.runners.paged_plan import PagedPlanRunner
from fluxserve.backend.metrics.block_stats import block_summary, commit_record
from fluxserve.backend.metrics.decode_trace import get_decode_tracer
from fluxserve.backend.metrics.step_profile import get_step_profile

logger = logging.getLogger(__name__)


@dataclass
class _Canvas:
    """One request's canvas between the forwards and the plans of ``_serving_decode_fixed`` (what vLLM's
    ``DiffusionGemmaModelState`` keeps per request: the canvas, its argmax, the step, the self-conditioning
    embeddings, the acceptance history, and whether the canvas waits for its commit)."""

    rid: str
    slot: int
    block: int                                  # the request's canvas index
    prefix: int                                 # the position of the canvas' first token
    canvas: torch.Tensor                        # [L]; once converged, the tokens to commit
    argmax: torch.Tensor                        # [L]
    steps: int = 0
    soft: torch.Tensor | None = None            # [L, hidden] from the last denoising step
    history: list = field(default_factory=list)  # the last argmax canvases (stability_threshold of them)
    phase: str = "denoise"                      # denoise, commit (converged), done
    records: list | None = None                 # per-step statistics of this canvas (request policy)
    eos: bool = False                           # converged with an EOS in it (--decode-fuse-commit: no next step)


def _kv_element(runner) -> int:
    """Bytes of one KV element in the cache's dtype (runners built without __init__, the tests', keep BF16)."""
    return torch.empty(0, dtype=getattr(runner, "kv_cache_dtype", torch.bfloat16)).element_size()


def _page_size(runner) -> int:
    """The KV page in tokens: the runner's configured page size, or its block (a canvas) when none is set."""
    return int(runner.runner_config.page_size or runner.block_length)


def _k_from_v_dim(attn) -> int | None:
    """128, the K width of a full layer whose K comes from V (its rotated pairs); None for a layer with a full K."""
    return 128 if getattr(getattr(attn, "paged_attention", None), "k_from_v", None) is not None else None


def _key_dim(attn) -> int:
    """A layer's K width: 128 for a full layer whose K comes from V, else its head_dim."""
    return _k_from_v_dim(attn) or int(attn.head_dim)


class DiffusionGemmaServingMixin(PagedPlanRunner, KVSpaceLedger):
    """``execute_paged_forward_plan`` for the Diffusion-Gemma FlashInfer runner (module docstring)."""

    supports_request_sampling = True    # the executor passes each request's sampling parameters (its seed)
    gemma_row_chunk = 4                 # rows whose vocabulary-wide float32 temporaries exist at once

    # -- slots and generators -------------------------------------------------------------------------

    def _serving_slots(self) -> int:
        return int(self.server_args.max_num_seqs)

    def _gemma_paged_kv(self) -> bool:
        return bool(getattr(self.server_args, "gemma_paged_kv", False))

    def _serving_cache(self):
        pool = int(self.server_args.scheduler_num_device_pages) if self._gemma_paged_kv() else None
        return self._paged_cache(self.max_length, batch_size=self._serving_slots() + 1, num_pages=pool,
                                 window_pages=self._window_pages() or None)

    def kv_bytes_per_page(self, page_size: int, plain: bool = False) -> int:
        """Bytes of one KV page over every layer, each with its own geometry (26B-A4B: 25 sliding-window layers
        of 8 KV heads x 256, 5 full layers of 2 x 512), in the cache's dtype (BF16; E4M3, half, with
        --kv-cache-dtype fp8_e4m3): the unit of the page pool (``--gemma-paged-kv``). With window pages
        (--gemma-window-kv) the sliding-window layers are in a pool of their own and not counted. ``plain``: every
        layer's K and V at its head_dim, in one pool (the cache without --gemma-window-kv and --gemma-full-k-from-v,
        whose pages --gemma-kv-budget-pages counts)."""
        window = bool(getattr(getattr(self, "server_args", None), "gemma_window_kv", False)) and not plain
        per_token = 0
        for layer in self.model.model.layers:
            attn = layer.self_attn
            if window and getattr(attn, "sliding_window", None) is not None:
                continue
            per_token += int(attn.num_kv_heads) * (int(attn.head_dim) + (int(attn.head_dim) if plain else _key_dim(attn)))
        return per_token * int(page_size) * _kv_element(self)

    def _kv_element(self) -> int:
        return _kv_element(self)

    # -- window pages (--gemma-window-kv) -------------------------------------------------------------
    #
    # The sliding-window layers keep only their window, in a pool of their own (DiffusionGemmaPagedKVCache's window
    # pages, held by request): the scheduler's pages hold the full layers alone. A plan binds its rows' requests to their
    # slots, a prefill chunk's pages left of the next window go back after its forward, and a request's window goes when
    # the request finishes, fails or is recomputed; it stays when the host tier retracts the request.

    def _window_kv(self) -> bool:
        return bool(getattr(self.server_args, "gemma_window_kv", False))

    def _sliding_window(self) -> int:
        windows = {int(layer.self_attn.sliding_window) for layer in self.model.model.layers
                   if getattr(layer.self_attn, "sliding_window", None) is not None}
        if len(windows) != 1:
            raise ValueError(f"--gemma-window-kv needs one sliding window, got {sorted(windows)}")
        return windows.pop()

    def _window_pages(self) -> int:
        """--gemma-window-pages, or what every slot's window and canvas cover (ceil((W - 1 + canvas) / page) + 1 pages
        each) and a step's prefill chunks beyond that (the step budget in pages): the pool is not short while every
        request with a window holds a slot. 0: no window pages."""
        if not self._window_kv():
            return 0
        explicit = int(getattr(self.server_args, "gemma_window_pages", 0) or 0)
        if explicit > 0:
            return explicit
        page = _page_size(self)
        canvas = int(self.decoder.config.canvas_length)
        per_row = -(-(self._sliding_window() - 1 + canvas) // page) + 1
        return self._serving_slots() * per_row + -(-int(self.server_args.max_scheduled_tokens) // page)

    def window_pool_bytes(self, page_size: int) -> int:
        """Bytes of the window pool and its dummy page (0 without window pages), which the scheduler's pool is sized
        after."""
        pages = self._window_pages()
        if not pages:
            return 0
        per_token = sum(2 * int(layer.self_attn.num_kv_heads) * int(layer.self_attn.head_dim)
                        for layer in self.model.model.layers
                        if getattr(layer.self_attn, "sliding_window", None) is not None)
        return (pages + 1) * per_token * int(page_size) * self._kv_element()

    def _window_host_pages(self) -> int:
        """--gemma-window-host-pages, or with the host tier (--kv-host-pages) as many as the window pool's."""
        explicit = int(getattr(self.server_args, "gemma_window_host_pages", 0) or 0)
        if explicit > 0:
            return explicit
        return self._window_pages() if self._host_tier() > 0 else 0

    def _window_cache(self):
        cache = getattr(self, "_persistent_gemma_paged_cache", None)
        return cache if getattr(cache, "window", None) is not None else None

    def _host_tier(self) -> int:
        """--kv-host-pages: the host pages (0 without the tier)."""
        return int(getattr(self.server_args, "kv_host_pages", 0) or 0)

    def _paged_slot(self, request_id: str, keep=()) -> int:
        slots = self.__dict__.setdefault("_paged_request_slots", {})
        if self._host_tier() > 0:
            # With the host tier a retracted request keeps its slot here while the native scheduler admits others in
            # its place: when every slot is taken, the slot of the request used longest ago that is not in
            # this plan (``keep``) goes to the new one (LLaDA's plan_decode.take_slot). Its canvas, generator, seed and
            # ledger stay by request, and the next plan that holds it gives it a slot and its pages again.
            from fluxserve.backend.execution.runners.llada.plan_decode import take_slot

            return take_slot(self, slots, self.__dict__.setdefault("_paged_slot_used", {}), request_id,
                             self._serving_slots(), keep)
        existing = slots.get(request_id)
        if existing is not None:
            return existing
        used = set(slots.values())
        for slot in range(self._serving_slots()):
            if slot not in used:
                slots[request_id] = slot
                return slot
        raise RuntimeError(f"paged scheduled more concurrent requests than max_num_seqs={self._serving_slots()}")

    def _give_back_slot(self, request_id: str) -> None:
        self._ledger_forget(request_id)
        self.__dict__.setdefault("_paged_slot_used", {}).pop(request_id, None)
        slot = self.__dict__.setdefault("_paged_request_slots", {}).pop(request_id, None)
        cache = getattr(self, "_persistent_gemma_paged_cache", None)
        if slot is not None and cache is not None and getattr(cache, "paged_by_scheduler", False):
            cache.clear_page_table(slot)

    def _release_paged_slot(self, request_id: str) -> None:
        self._give_back_slot(request_id)
        if (cache := self._window_cache()) is not None:
            cache.release_window(request_id)        # window pages
        self.__dict__.setdefault("_gemma_generators", {}).pop(request_id, None)
        self.__dict__.setdefault("_gemma_seeds", {}).pop(request_id, None)
        self.__dict__.setdefault("_gemma_canvases", {}).pop(request_id, None)

    def release_paged_requests(self, request_ids) -> None:
        for request_id in request_ids:
            self._release_paged_slot(str(request_id))

    def preempt_paged_requests(self, request_ids) -> int:
        """Recompute preemption (module docstring): the slot goes back, the open canvas, generator and seed
        stay for the request's return. With ``--preempt-discard-canvas`` (an ablation: what vLLM's Diffusion-Gemma
        does) the open canvas is dropped as well and drawn anew on return. Returns the denoising steps of the open
        canvases, which the return keeps, or, discarded, decodes again."""
        if not self._gemma_paged_kv():
            raise RuntimeError("recompute preemption needs the page pool (--gemma-paged-kv)")
        discard = bool(getattr(self.server_args, "preempt_discard_canvas", False))
        held = self.__dict__.setdefault("_gemma_canvases", {})
        steps = 0
        cache = self._window_cache()
        for request_id in request_ids:
            self._give_back_slot(str(request_id))
            if cache is not None:                   # the prefill rebuilds the window
                cache.release_window(str(request_id))
            canvas = held.pop(str(request_id), None) if discard else held.get(str(request_id))
            steps += int(canvas.steps) if canvas is not None else 0
        return steps

    # -- cross-GPU preemption (the engine's migrate_out / migrate_in) ---------------------------------
    #
    # A request preempted for recompute keeps nothing on the device that its return cannot rebuild: its KV is
    # prefilled again from its prompt and committed tokens. What it keeps here is its token state: the open canvas
    # (tokens, argmax, step, self-conditioning embeddings, acceptance history, phase, statistics), its generator (each
    # new canvas's noise is drawn from it) and its seed (the fused sampler's key). Carried to another GPU's runner,
    # that state lets the request go on there at the step it reached, drawing what an uninterrupted run draws.

    def export_paged_request(self, request_id: str) -> dict:
        """The token state of a request this runner holds, on the host: its open canvas (None without one), its
        generator's state and its seed. The caller then releases the request (``release_paged_requests``)."""
        rid = str(request_id)
        canvas = self.__dict__.setdefault("_gemma_canvases", {}).get(rid)
        generator = self.__dict__.setdefault("_gemma_generators", {}).get(rid)
        seed = self.__dict__.setdefault("_gemma_seeds", {}).get(rid)
        out = {"canvas": None, "generator": None if generator is None else generator.get_state().cpu(),
               "seed": None if seed is None else int(seed)}
        if canvas is not None:
            out["canvas"] = {
                "block": int(canvas.block), "prefix": int(canvas.prefix), "steps": int(canvas.steps),
                "phase": str(canvas.phase), "eos": bool(canvas.eos),
                "canvas": canvas.canvas.detach().cpu(), "argmax": canvas.argmax.detach().cpu(),
                "soft": None if canvas.soft is None else canvas.soft.detach().cpu(),
                "history": [h.detach().cpu() for h in canvas.history],
                "records": None if canvas.records is None else list(canvas.records),
            }
        return out

    def import_paged_request(self, request_id: str, state: dict) -> None:
        """Takes a request's token state from another runner (``export_paged_request``): its open canvas waits here
        for the request's first plan, which finds it as it finds a canvas kept across a preemption, and its
        generator and seed are this runner's from now on."""
        rid = str(request_id)
        dev = self.device
        if state.get("generator") is not None:
            generator = torch.Generator(device=dev)
            generator.set_state(state["generator"])
            self.__dict__.setdefault("_gemma_generators", {})[rid] = generator
        if state.get("seed") is not None:
            self.__dict__.setdefault("_gemma_seeds", {})[rid] = int(state["seed"])
        c = state.get("canvas")
        if c is None:
            return
        self.__dict__.setdefault("_gemma_canvases", {})[rid] = _Canvas(
            rid=rid, slot=-1, block=int(c["block"]), prefix=int(c["prefix"]),
            canvas=c["canvas"].to(dev, non_blocking=True), argmax=c["argmax"].to(dev, non_blocking=True),
            steps=int(c["steps"]), soft=None if c["soft"] is None else c["soft"].to(dev, non_blocking=True),
            history=[h.to(dev, non_blocking=True) for h in c["history"]], phase=str(c["phase"]),
            records=None if c["records"] is None else list(c["records"]), eos=bool(c["eos"]))

    # -- the host tier of the KV cache (--kv-host-pages with --gemma-paged-kv)
    #
    # The native scheduler writes a retracted request's full pages back to host pages through its radix tree and keeps
    # its tail pages on the device; the runner keeps the request's open canvas, generator, seed and ledger, and copies the
    # pages (DiffusionGemmaPagedKVCache's host pages, every layer of a page in one host page).

    def _ensure_host_tier(self, cache) -> None:
        """The host pages and the copies' staging at the first plan (8 pages: 230 MB at FP8 for 26B-A4B)."""
        num_host = self._host_tier()
        window_host = self._window_host_pages() if getattr(cache, "window", None) is not None else 0
        if (num_host <= 0 and window_host <= 0) or getattr(cache, "_host_ready", False):
            return
        if num_host > 0:
            if not getattr(cache, "paged_by_scheduler", False):
                raise RuntimeError("the host tier needs the page pool (--gemma-paged-kv)")
            cache.ensure_host_pages(num_host)
            cache.ensure_host_staging()
        if window_host > 0:                             # the window pages' own host area
            cache.ensure_window_host_pages(window_host)
        cache._host_ready = True

    def copy_kv_pages(self, src_pages, dst_pages, *, to_host: bool) -> None:
        """The host tier's copies (the executor's copy_kv_pages): ``to_host`` writes device pages to host pages,
        otherwise host pages are loaded into device pages; on a GPU on a stream of their own (the cache's)."""
        num_host = self._host_tier()
        if num_host <= 0:
            raise RuntimeError("the KV cache has no host tier (--kv-host-pages)")
        cache = self._serving_cache()
        self._ensure_host_tier(cache)
        if to_host:
            cache.copy_pages_to_host(src_pages, dst_pages)
        else:
            cache.copy_pages_to_device(src_pages, dst_pages)

    def kv_host_copy_ms(self) -> tuple[float, int]:
        cache = getattr(self, "_persistent_gemma_paged_cache", None)
        if cache is None or not hasattr(cache, "host_copy_ms") or getattr(cache, "host_bytes", None) is None:
            return 0.0, 0
        return cache.host_copy_ms()

    def _table_rows(self, request_ids, occupied_pages, states_by_id, cache) -> list[list[int]]:
        """The page rows for the table. With the host tier a load-back takes a page beyond the reserves, so a request
        retracted again and again near its window can hold pages past its row; those lie past every position its
        canvases can reach (prompt + max_new_tokens rounded up to canvases, which the context margin keeps inside
        max_model_len) and are left out. A request whose canvases would reach past the row keeps every page, and
        ``set_page_tables`` raises on its row."""
        cap, page = int(cache.pages_per_sequence), int(cache.page_size)
        canvas = int(self.decoder.config.canvas_length)
        rows = []
        for rid, pages in zip(request_ids, occupied_pages):
            row = [int(p) for p in pages]
            if len(row) > cap and self._host_tier() > 0:
                state = states_by_id.get(rid)
                reach = (None if state is None
                         else len(state.input_ids) + -(-int(state.max_new_tokens) // canvas) * canvas)
                if reach is not None and reach <= cap * page:
                    row = row[:cap]
            rows.append(row)
        return rows

    def _seeded_generator(self, seed):
        if seed is None:                                # a private stream, drawn once from the global RNG
            seed = int(torch.randint(0, 2**62, (1,)).item())
        return torch.Generator(device=self.device).manual_seed(int(seed))

    def _request_generator(self, state) -> torch.Generator:
        generators = self.__dict__.setdefault("_gemma_generators", {})
        generator = generators.get(state.rid)
        if generator is None:
            seed = (getattr(state, "sampling_params", None) or {}).get("seed")
            if seed is None:                            # a private stream, drawn once from the global RNG
                seed = int(torch.randint(0, 2**62, (1,)).item())
            self.__dict__.setdefault("_gemma_seeds", {})[state.rid] = int(seed) % (1 << 63)   # the fused sampler's key
            generator = generators[state.rid] = self._seeded_generator(seed)
        return generator

    # -- the plan ---------------------------------------------------------------------------------------

    def _plan_cache(self, op):
        cache = self._serving_cache()
        self._ensure_host_tier(cache)
        return cache

    def _plan_tables(self, op, request_ids, slots, states_by_id, cache) -> None:
        cache.bind_windows(request_ids, slots)          # window pages by request
        num_prefill = int(op.num_extends())
        if cache.paged_by_scheduler:                # --gemma-paged-kv: the rows' pages as the scheduler gave them
            cache.set_page_tables(slots, self._table_rows(request_ids, op.occupied_pages, states_by_id, cache))
        ends = (int(offset) + int(length)
                for offset, length in zip(op.extend_prefix_lens, op.input_lengths[:num_prefill]))
        self._ledger_plan(request_ids, num_prefill, ends, getattr(op, "hist_token_lens", None), cache.page_size)

    def _plan_prefill(self, op, num_prefill, slots, states_by_id, cache) -> None:
        tracer = get_decode_tracer()
        started = time.perf_counter()
        self._serving_prefill(op, num_prefill, slots, cache)
        if tracer is not None:
            if torch.device(self.device).type == "cuda":   # the runners keep the device as a string
                torch.cuda.synchronize(self.device)
            tracer.record_prefill(list(op.request_ids[:num_prefill]), [int(x) for x in op.input_lengths[:num_prefill]],
                                  (time.perf_counter() - started) * 1000.0)

    def _plan_decode(self, op, num_prefill, slots, states_by_id, cache):
        if num_prefill >= len(op.request_ids):
            return []
        plan = int(getattr(self.server_args, "decode_plan_forwards", 0) or 0)
        if plan > 0:
            from fluxserve.backend.execution.plan_loop import plan_forwards
            plan = plan_forwards(self.server_args, len(op.request_ids) - num_prefill,   # --decode-plan-forwards-idle,
                                 getattr(self, "plan_queue", None),                     # -busy
                                 getattr(self, "plan_waiting", None),                   # -queued
                                 num_prefill)                                           # and -prefill
            return self._serving_decode_fixed(op, num_prefill, slots, states_by_id, cache, plan)
        return self._serving_decode(op, num_prefill, slots, states_by_id, cache)

    def _plan_done(self, cache) -> None:
        self._log_windows(cache)

    def _log_windows(self, cache) -> None:
        """Window pages: the pool's peak and, at most once a minute, its use and moves."""
        if getattr(cache, "window", None) is None:
            return
        held, host, out, back = cache.window_held()
        self.window_peak = max(getattr(self, "window_peak", 0), held)
        now = time.monotonic()
        if now - getattr(self, "_window_logged", 0.0) >= 60.0:
            self._window_logged = now
            logger.info("Diffusion-Gemma window pages: %d of %d on the device (peak %d), %d on the host, %d moved out "
                        "and %d back", held, cache.window_pages, self.window_peak, host, out, back)

    @torch.no_grad()
    def _serving_prefill(self, op, num_prefill, slots, cache) -> None:
        """Causal prefill of the prompts (or of a chunk of each, at ``extend_prefix_lens``)."""
        lengths = [int(v) for v in op.input_lengths[:num_prefill]]
        offsets = [int(v) for v in op.extend_prefix_lens]
        if len(offsets) != num_prefill or not lengths or min(lengths) <= 0:
            raise RuntimeError("Diffusion-Gemma paged prefill metadata does not match num_extends")
        ids = list(map(int, op.input_ids))
        if sum(lengths) != len(ids):
            raise RuntimeError("Diffusion-Gemma paged prefill input_ids length mismatch")
        width = max(lengths)
        tokens = torch.full((num_prefill, width), int(self.decoder.pad_id), dtype=torch.long)
        cursor = 0
        for row, length in enumerate(lengths):
            tokens[row, :length] = torch.tensor(ids[cursor: cursor + length], dtype=torch.long)
            cursor += length
        tokens = tokens.to(self.device)
        positions = (torch.tensor(offsets, dtype=torch.long).unsqueeze(1)
                     + torch.arange(width, dtype=torch.long)).to(self.device)
        metadata = cache.build_metadata(
            phase="prefill", seq_ids=slots[:num_prefill], q_offsets=offsets, q_lens=lengths,
            kv_lens=[o + n for o, n in zip(offsets, lengths)], max_q_len=width,
        )
        # The backbone only: the prefill writes the prompts' KV, and nothing reads its logits. They are
        # float32 rows x padded prompt x 262k (4.9 GiB for one burst's prefills, which then
        # ran out of memory beside the decode's); the static path's prefill still computes them.
        self.num_forwards += 1
        from fluxserve.backend.metrics.prefill_profile import prefill_profile

        with prefill_profile():                         # FLUX_PREFILL_PROFILE: the host's work, by function
            self.model.model(
                tokens, positions, past_key_values=cache, use_cache=True, attention_mask=None,
                forward_batch=self._paged_batch(metadata, prefill=True),
            )
        # window pages: the chunks' pages left of their rows' next window go back
        cache.trim_windows(slots[:num_prefill], [o + n for o, n in zip(offsets, lengths)])

    def _first_canvas_vectors(self, output, firsts, canvas, rows, vectors, tracer) -> None:
        """The first denoising forward of the plan, every row live: for the rows at their request's first
        canvas (``firsts``), the mean of the tapped layer over the canvas' positions (``vectors``: row -> [hidden]
        float32), and with FLUX_TRACE_LAYERS the per-layer means of this forward if it ran eagerly."""
        replayed = hasattr(output, "tap")               # a graph replay returns its own tap buffer (or None)
        if int(getattr(self, "mask_vector_layer", 0) or 0):
            tap = output.tap if replayed else self.model.model.tap
            hidden = tap.reshape(-1, canvas, tap.shape[-1])
            index = torch.tensor(firsts, dtype=torch.long, device=hidden.device)
            means = hidden.index_select(0, index).float().mean(1).cpu().numpy()
            for k, i in enumerate(firsts):
                vectors[i] = means[k]
        if tracer is not None and not replayed:         # hooks do not fire in a graph replay
            seq_ids = torch.tensor([slot for _, _, slot, _ in rows], dtype=torch.long)
            every = torch.full((len(rows), canvas), int(self.decoder.mask_id), dtype=torch.long)
            tracer.block0_layer_means(seq_ids, every, int(self.decoder.mask_id), rows=firsts)

    @torch.no_grad()
    def _serving_decode(self, op, start_row, slots, states_by_id, cache):
        """One canvas for every decode row of the plan (module docstring)."""
        from fluxserve.backend.engine.executor import ForwardStepResult

        canvas = int(self.decoder.config.canvas_length)
        request_ids = list(op.request_ids)
        rows = []                                       # (rid, state, slot, prefix length)
        for row in range(start_row, len(request_ids)):
            state = states_by_id.get(request_ids[row])
            if state is None or state.finished:
                continue
            rows.append((request_ids[row], state, slots[row],
                         len(state.input_ids) + state.current_decode_block * canvas))
        if not rows:
            return []
        n = len(rows)
        profile = get_step_profile()                # FLUX_STEP_PROFILE (metrics/step_profile.py)
        if profile is not None:
            profile.begin_plan()
        tracer = get_decode_tracer()
        collect = bool(getattr(self.server_args, "collect_block_stats", False)) or tracer is not None
        records = [[] for _ in range(n)]
        if tracer is not None:
            tracer.begin_plan({slot: {"rid": rid, "block": int(state.current_decode_block),
                                      "prompt_len": len(state.input_ids), "block_start": prefix}
                               for rid, state, slot, prefix in rows})
        generators = [self._request_generator(state) for _, state, _, _ in rows]
        sampling = self.decoder.new_batch_state(n, self.device, generators=generators)
        fused = {}                                      # --gemma-fused-sampler
        if getattr(self, "gemma_fused_sampler", False):
            seeds = self.__dict__["_gemma_seeds"]
            fused = dict(
                seeds=torch.tensor([seeds[state.rid] for _, state, _, _ in rows], dtype=torch.int64,
                                   device=self.device),
                canvases=torch.tensor([int(state.current_decode_block) for _, state, _, _ in rows],
                                      dtype=torch.int32, device=self.device) * 256,
            )
        final = sampling.canvas.clone()
        steps = [0] * n
        live = list(range(n))
        # The request policy's canvas vector: Diffusion-Gemma's canvas starts as uniform noise
        # and has no mask token, so a request's vector is the mean of the tapped layer over every position of its
        # first canvas at that canvas' first denoising forward (Nemotron and LLaDA: over the masked positions).
        firsts = [i for i in range(n) if int(rows[i][1].current_decode_block) == 0]
        vectors: dict[int, object] = {}
        tap_layer = int(getattr(self, "mask_vector_layer", 0) or 0)
        layers = tracer is not None and getattr(tracer, "layers_enabled", False)
        if layers:
            tracer.ensure_layer_hooks(self.model)   # FLUX_TRACE_LAYERS: needs eager decode (no graph replay)
        embed = self.model.model.embed_tokens
        shard = embed.shard_indices
        offsets = torch.arange(canvas, dtype=torch.long, device=self.device)
        spare = self._serving_slots()
        for _ in range(int(self.decoder.config.max_denoising_steps)):
            if profile is not None:
                profile.begin()
                profile.count("denoise_forwards")
                profile.count("denoise_rows", len(live))
            started = time.perf_counter()
            prefixes = [rows[i][3] for i in live]
            metadata = cache.build_metadata(
                phase="denoise", seq_ids=[rows[i][2] for i in live], q_offsets=prefixes,
                q_lens=[canvas] * len(live), kv_lens=[p + canvas for p in prefixes], max_q_len=canvas,
            )
            positions = torch.tensor(prefixes, dtype=torch.long, device=self.device).unsqueeze(1) + offsets
            if profile is not None:
                profile.mark("prep")
            output = self._gemma_decode_forward(
                phase="denoise", input_ids=sampling.canvas,
                inputs_embeds=self.model.embed_with_self_conditioning(sampling.canvas, sampling.soft_embeds),
                position_ids=positions, cache=cache, metadata=metadata, dummy_seq_id=spare,
            )
            if profile is not None:
                profile.mark("denoise_forward")
            if firsts and len(live) == n and (tap_layer or layers):
                self._first_canvas_vectors(output, firsts, canvas, rows, vectors, tracer if layers else None)
                firsts = []
            converged = self.decoder.step_batch(
                output.logits, sampling, embed.weight, shard.org_vocab_start_index, shard.org_vocab_end_index,
                self.model.model.normalizer, generators=[generators[i] for i in live],
                row_chunk=self.gemma_row_chunk, stats=collect, softcap=self._sampler_softcap(),
                **({"seeds": fused["seeds"], "counters": fused["canvases"] + sampling.steps} if fused else {}),
            )
            if profile is not None:
                profile.mark("decode_step")
            if collect:                                 # the step's statistics with the same device copy
                host = torch.cat((converged.float().unsqueeze(1), sampling.last_stats), dim=1).cpu().tolist()
                done = [bool(row[0]) for row in host]
                ms = round((time.perf_counter() - started) * 1000.0, 4)
                for local, row in enumerate(host):
                    records[live[local]].append(step_record(row[1:], ms=ms, rows=len(live), masks=canvas))
            else:
                done = converged.tolist()
            if profile is not None:
                profile.mark("records")
            if True not in done:
                continue
            for local, finished in enumerate(done):
                if finished:
                    final[live[local]] = sampling.argmax_canvas[local]
                    steps[live[local]] = int(sampling.steps[local])
            keep = [local for local, finished in enumerate(done) if not finished]
            if not keep:
                break
            sampling = select_rows(sampling, keep)
            live = [live[local] for local in keep]
            if fused:
                index = torch.as_tensor(keep, dtype=torch.long, device=self.device)
                fused = {key: value.index_select(0, index) for key, value in fused.items()}
            if profile is not None:
                profile.mark("select")
        else:
            raise RuntimeError("Diffusion-Gemma canvas did not converge within max_denoising_steps")

        prefixes = [prefix for _, _, _, prefix in rows]
        metadata = cache.build_metadata(
            phase="commit", seq_ids=[slot for _, _, slot, _ in rows], q_offsets=prefixes, q_lens=[canvas] * n,
            kv_lens=[p + canvas for p in prefixes], max_q_len=canvas,
        )
        positions = torch.tensor(prefixes, dtype=torch.long, device=self.device).unsqueeze(1) + offsets
        if profile is not None:
            profile.begin()
            profile.count("commit_forwards")
            profile.count("commit_rows", n)
        started = time.perf_counter()
        self._gemma_decode_forward(phase="commit", input_ids=final, inputs_embeds=None, position_ids=positions,
                                   cache=cache, metadata=metadata, dummy_seq_id=spare)
        if profile is not None:
            profile.mark("commit_forward")
        stats = [None] * n
        if collect:
            blocks_cpu = final.cpu()                    # the copy below would wait for the commit as well
            ms = round((time.perf_counter() - started) * 1000.0, 4)
            for i in range(n):                          # the commit forward: the step without live positions
                records[i].append(commit_record(ms, n))
                stats[i] = block_summary(records[i])
            if tracer is not None:
                for i, (_, _, slot, _) in enumerate(rows):
                    tracer.record_steps(slot, records[i])
                tracer.end_plan()

        blocks = (blocks_cpu if collect else final.cpu()).tolist()
        eos_ids = frozenset(int(t) for t in self.decoder.eos_ids)
        pad_id = int(self.decoder.pad_id)
        results = []
        for (rid, state, slot, _), block, forwards, block_stats in zip(rows, blocks, steps, stats, strict=True):
            emitted = state.current_decode_block * canvas
            take = max(0, min(canvas, state.max_new_tokens - emitted))
            generated, reason = block_completion(block[:take], ignore_eos=state.ignore_eos, eos_ids=eos_ids,
                                                 drop_id=pad_id)
            finished = reason == "stop" or emitted + take >= state.max_new_tokens
            if finished and reason is None:
                reason = "length"
            results.append(ForwardStepResult(
                rid=rid, token_ids=generated,
                finished=finished, finish_reason=reason if finished else None,
                reserve_tokens=0 if finished else self._reserve_tokens(
                    state, 1, SimpleNamespace(prefix=len(state.input_ids) + (state.current_decode_block + 1) * canvas,
                                              phase="denoise", slot=slot), 1),
                update_reserve=not finished,            # a reserve of 0 too: the scheduler's default is a page
                decode_block_completed=True,
                block_stats=block_stats, forwards=forwards + 1, mask_vector=vectors.get(len(results)),
                kv_token_ids=list(block) if self._gemma_paged_kv() else None,
            ))
        if profile is not None:
            profile.end_plan(model="gemma", rows=n)
        return results


    # -- plans of a fixed number of forwards -------------------------------------------------
    #
    # ``--decode-plan-forwards T``: a plan runs at most T forwards. A converged canvas is committed in the next
    # forward, next to the other rows' denoising steps (one forward whose attention mask is causal for the
    # committing rows: ``build_metadata(phase="mixed", phases=...)``), and its request goes on with its next
    # canvas in the same plan; a canvas still denoising (or waiting for its commit) when the plan ends keeps its
    # state (``_gemma_canvases``) for the next plan that holds the request; rows join and leave between plans.
    # A forward whose rows share a phase is the canvas loop's forward (the denoising one with its decode graph),
    # and a request draws from its own generator (or its Philox stream) only, so a request alone decodes
    # exactly as ``_serving_decode`` decodes it.

    @staticmethod
    def _covered_positions(cache, slot: int) -> int:
        """Positions the slot's KV pages hold: its scheduler pages with --gemma-paged-kv, else the whole slot."""
        if not getattr(cache, "paged_by_scheduler", False):
            return int(cache.max_length)
        return len(cache._page_rows[int(slot)]) * int(cache.page_size)

    # -- the native scheduler's KV space (KVSpaceLedger): with fixed slots the pages only count (the KV is in the
    # slot), but the scheduler drops a request when they run out, so they are counted the same way.

    def _reserve_tokens(self, state, blocks: int, held: _Canvas | None, max_forwards: int) -> int:
        """The reserve for the next plan (``reserve_num_tokens_in_next_schedule_event``), with the page pool and
        with fixed slots alike: the space the next plan's canvases lack (the ledger above): the open canvas and,
        when the next plan can reach it, the next one. A page is a whole canvas here, so pages are not reserved
        blindly ahead (LLaDA's --decode-plan-lookahead): with plans of at most two forwards only a canvas that waits
        for its commit reaches the next one (commit, then a denoising step); longer plans reserve the lookahead."""
        canvas = int(self.decoder.config.canvas_length)
        if held is None:
            return 0
        left = -(-(int(state.max_new_tokens) - (int(state.current_decode_block) + int(blocks)) * canvas) // canvas)
        if max_forwards <= 2:
            ahead = 1 if held.phase == "commit" else 0
        else:
            ahead = int(getattr(self.server_args, "decode_plan_lookahead", 2) or 0)
        need = held.prefix + canvas * (1 + max(0, min(ahead, left - 1)))
        cache = self._serving_cache()
        return self._plan_reserve(state.rid, need, self._covered_positions(cache, held.slot), cache.page_size)

    def _start_canvas(self, rid, slot, block, prefix, generator, collect) -> _Canvas:
        """A new canvas of uniform noise from the request's generator, as ``_serving_decode`` draws one."""
        fresh = self.decoder.new_batch_state(1, self.device, generators=[generator])
        return _Canvas(rid=str(rid), slot=int(slot), block=int(block), prefix=int(prefix),
                       canvas=fresh.canvas[0], argmax=fresh.argmax_canvas[0], records=[] if collect else None)

    def _serving_decode_fixed(self, op, start_row, slots, states_by_id, cache, max_forwards):
        """The plan loop every model family shares (``plan_loop.run_plan``) with
        Diffusion-Gemma's part (``runners/diffusion_gemma/plan.py``)."""
        from fluxserve.backend.execution.plan_loop import run_plan
        from fluxserve.backend.execution.runners.diffusion_gemma.plan import GemmaPlanModel

        collect = bool(getattr(self.server_args, "collect_block_stats", False))
        return run_plan(GemmaPlanModel(self, cache, collect), op, start_row, slots, states_by_id, None,
                        max_forwards=max_forwards)

"""Window pages for Diffusion-Gemma's sliding-window layers (--gemma-window-kv), on the CPU.

The sliding layers keep only their window, in a pool of their own held by request; the scheduler's pages hold the full
layers. Checked here:
  * the page sets: a forward takes the pages it writes and gives back those wholly left of its rows' windows (their
    entries read the dummy page), a prefill chunk's go back after its forward, a request's go back when it is released;
    a page a forward needs but no earlier forward kept raises;
  * the metadata against a full table: a reference paged attention over the sliding layer's window pages equals the
    same attention over a one-pool cache that keeps every page, forward after forward, prefill chunks included;
  * the host area: when the pool is short, the window of the request used longest ago that is not in the forward goes
    to the host and comes back intact before that request's next forward; without host pages the shortage raises;
  * the sizes: the scheduler's page counts the full layers only, the window pool by default every slot's window and
    canvas and a step's chunks, and --gemma-kv-budget-pages converts a one-pool page count;
  * end to end: AsyncLLM, the real native scheduler and the Gemma runner with test_diffusion_gemma_serving.py's stand-in
    model, which also writes every token into the sliding layer's window pages and checks every window position a
    forward reads against the full pages: with recompute preemption, with the host tier (window pages going to the host
    and back), with prompts prefilled in chunks and with the decode graphs' padding, every request decodes as the
    static reference and every window page is given back."""

import math
from types import SimpleNamespace

import pytest
import torch

import test_diffusion_gemma_serving as gs
from fluxserve.backend.layers.attention.diffusion_gemma_flashinfer import (
    DiffusionGemmaLayerGeometry,
    DiffusionGemmaPagedKVCache,
    _scatter_kv,
)

P = 4                                                       # page size


def _cache(window_pages, window=6, pages=40, slots=3, max_length=64):
    geometries = [DiffusionGemmaLayerGeometry(1, 8), DiffusionGemmaLayerGeometry(2, 4, sliding_window=window)]
    cache = DiffusionGemmaPagedKVCache(layer_geometries=geometries, max_length=max_length, page_size=P,
                                       dtype=torch.bfloat16, device="cpu", batch_size=slots, num_pages=pages,
                                       window_pages=window_pages)
    return cache


def _md(cache, slot, phase, start, length):
    return cache.build_metadata(phase=phase, seq_ids=(slot,), q_offsets=(start,), q_lens=(length,),
                                kv_lens=(start + length,), max_q_len=length)


def _set_pages(cache, slot, n):
    cache.set_page_tables((slot,), ([10 * slot + j for j in range(n)],))


def test_a_forward_keeps_only_its_window():
    cache = _cache(window_pages=12, window=6)                # a window reads 5 positions back
    _set_pages(cache, 0, 8)
    cache.bind_windows(["a"], [0])
    md = _md(cache, 0, "prefill", 0, 13)                    # 4 pages, all written
    first = md.sliding.kv_indices.tolist()
    assert len(first) == 4 and cache.window_dummy_page not in first and len(set(first)) == 4
    assert md.kv_indices.tolist() == [0, 1, 2, 3]           # the full layers keep the scheduler's pages
    cache.trim_windows([0], [13])                           # next queries at 13: the window from 8, pages 2 and 3
    assert sorted(cache._win.device["a"]) == [2, 3]
    md = _md(cache, 0, "denoise", 13, 4)                    # positions 13..16: page 4 is new
    ids = md.sliding.kv_indices.tolist()
    d = cache.window_dummy_page
    assert ids[:2] == [d, d] and ids[2:4] == first[2:4] and ids[4] not in ids[2:4]   # pages 0, 1 went back: reused
    assert _md(cache, 0, "commit", 13, 4).sliding.kv_indices.tolist() == ids
    md = _md(cache, 0, "denoise", 17, 4)                    # the window from 12: page 2 goes back
    assert md.sliding.kv_indices.tolist()[:3] == [d, d, d] and cache.window_held()[0] == 3
    cache.release_window("a")
    assert cache.window_held()[0] == 0 and cache._win.slot_rid == {}


def test_requests_hold_their_own_pages_and_a_row_without_one_reads_the_dummy_page():
    cache = _cache(window_pages=12, window=6)
    _set_pages(cache, 0, 4)
    _set_pages(cache, 1, 4)
    cache.bind_windows(["a", "b"], [0, 1])
    md = cache.build_metadata(phase="prefill", seq_ids=(0, 1, 2), q_offsets=(0, 0, 0), q_lens=(7, 5, 4),
                              kv_lens=(7, 5, 4), max_q_len=7)
    a, b, spare = md.sliding.kv_indices.tolist()[:2], md.sliding.kv_indices.tolist()[2:4], md.sliding.kv_indices.tolist()[4:]
    assert not set(a) & set(b) and spare == [cache.window_dummy_page]
    cache.clear_page_table(0)                               # the slot goes, the window stays with its request
    assert "a" in cache._win.device and 0 not in cache._win.slot_rid


def test_a_page_no_forward_kept_raises():
    cache = _cache(window_pages=12, window=6)
    _set_pages(cache, 0, 6)
    cache.bind_windows(["a"], [0])
    with pytest.raises(RuntimeError, match="no longer has"):
        _md(cache, 0, "denoise", 9, 4)                      # positions 4..8 were never written here


def _fill(cache, md, layer, seed):
    k_cache, v_cache = cache.layer_paged_kv(layer)
    g = torch.Generator().manual_seed(seed)
    n = int(md.append_positions.numel())
    k = torch.randn(n, *k_cache.shape[2:], generator=g).to(torch.bfloat16)
    v = torch.randn(n, *v_cache.shape[2:], generator=g).to(torch.bfloat16)
    _scatter_kv(k, v, k_cache, v_cache, md)


def _reference_attention(q, cache, md, layer, window):
    """Paged attention by gathering: row r's keys 0 .. kv_len through its page index, |q - k| < W, causal rows k <= q."""
    k_cache, v_cache = cache.layer_paged_kv(layer)
    out, at = [], 0
    indptr, index = md.kv_indptr.tolist(), md.kv_indices.tolist()
    for r, (o, ql, kl) in enumerate(zip(md.q_offsets, md.q_lens, md.kv_lens)):
        pages = index[indptr[r]:indptr[r + 1]]
        keys = torch.stack([k_cache[pages[p // P], p % P] for p in range(kl)]).float()      # [kl, hkv, d]
        vals = torch.stack([v_cache[pages[p // P], p % P] for p in range(kl)]).float()
        qr = q[at:at + ql].float()                                                         # [ql, hq, d]
        group = qr.shape[1] // keys.shape[1]
        keys, vals = keys.repeat_interleave(group, 1), vals.repeat_interleave(group, 1)
        qp, kp = torch.arange(ql) + o, torch.arange(kl)
        mask = (qp[:, None] - kp[None, :]).abs() < window
        if md.row_phase(r) in ("prefill", "commit"):
            mask &= kp[None, :] <= qp[:, None]
        scores = torch.einsum("qhd,khd->hqk", qr, keys).masked_fill(~mask[None], float("-inf"))
        out.append(torch.einsum("hqk,khd->qhd", torch.softmax(scores, -1), vals))
        at += ql
    return torch.cat(out)


@pytest.mark.parametrize("window", [5, 9])
def test_the_window_pages_attend_as_a_full_table(window):
    """Two requests, prompts prefilled in chunks (the second chunk reads its window from the first), then canvases
    denoised and committed: after every forward the sliding layer's attention over the window pages equals the one over
    a one-pool cache that keeps every page."""
    win = _cache(window_pages=16, window=window, slots=3)
    full = DiffusionGemmaPagedKVCache(layer_geometries=[DiffusionGemmaLayerGeometry(1, 8),
                                                        DiffusionGemmaLayerGeometry(2, 4, sliding_window=window)],
                                      max_length=64, page_size=P, dtype=torch.bfloat16, device="cpu", batch_size=3,
                                      num_pages=40)
    for cache in (win, full):
        _set_pages(cache, 0, 10)
        _set_pages(cache, 1, 10)
    win.bind_windows(["a", "b"], [0, 1])
    forwards = [("prefill", (0, 1), (0, 0), (6, 9)), ("prefill", (0, 1), (6, 9), (5, 3)), ("denoise", (0, 1), (11, 12), (4, 4)),
                ("denoise", (0, 1), (11, 12), (4, 4)), ("commit", (0, 1), (11, 12), (4, 4)),
                ("denoise", (0, 1), (15, 16), (4, 4)), ("commit", (0,), (15,), (4,)), ("denoise", (0, 1), (19, 16), (4, 4)),
                ("commit", (0, 1), (19, 16), (4, 4)), ("denoise", (0, 1), (23, 20), (4, 4))]
    for step, (phase, slots, starts, lengths) in enumerate(forwards):
        args = dict(phase=phase, seq_ids=slots, q_offsets=starts, q_lens=lengths,
                    kv_lens=tuple(s + n for s, n in zip(starts, lengths)), max_q_len=max(lengths))
        md_win, md_full = win.build_metadata(**args), full.build_metadata(**args)
        _fill(win, md_win.sliding, 1, step)
        _fill(full, md_full, 1, step)
        q = torch.randn(sum(lengths), 4, 4, generator=torch.Generator().manual_seed(100 + step)).to(torch.bfloat16)
        got = _reference_attention(q, win, md_win.sliding, 1, window)
        want = _reference_attention(q, full, md_full, 1, window)
        assert torch.equal(got, want), (step, (got - want).abs().max())
        if phase == "prefill":
            win.trim_windows(slots, [s + n for s, n in zip(starts, lengths)])
    held = win.window_held()[0]
    assert held <= 2 * (math.ceil((window - 1 + 4) / P) + 1)


def test_a_short_pool_sends_the_oldest_window_to_the_host_and_brings_it_back():
    cache = _cache(window_pages=6, window=6)
    cache.ensure_window_host_pages(8)
    for slot in range(3):
        _set_pages(cache, slot, 8)
    cache.bind_windows(["a", "b", "c"], [0, 1, 2])
    k_slide = cache.layer_paged_kv(1)[0]
    md = _md(cache, 0, "prefill", 0, 9)                     # a: 3 pages
    for p in range(9):
        k_slide[md.sliding.kv_indices[p // P], p % P] = float(p + 1)
    _md(cache, 1, "prefill", 0, 9)                          # b: 3 pages; the pool is full
    assert cache.window_held()[:2] == (6, 0)
    _md(cache, 2, "prefill", 0, 5)                          # c needs 2: a (used longest ago) goes to the host
    assert "a" in cache._win.host and "a" not in cache._win.device and cache.window_held()[2] == 3
    cache.trim_windows([1], [9])                            # b keeps pages 1 and 2: one page back
    md = _md(cache, 0, "denoise", 9, 4)                     # a comes back (its page 0 stays behind: left of the window)
    assert cache.window_held()[3] == 2 and "a" not in cache._win.host
    for p in range(4, 9):
        assert float(k_slide[md.sliding.kv_indices[p // P], p % P][0, 0]) == float(p + 1)


def test_a_short_pool_without_host_pages_raises():
    cache = _cache(window_pages=4, window=6)
    for slot in range(2):
        _set_pages(cache, slot, 8)
    cache.bind_windows(["a", "b"], [0, 1])
    _md(cache, 0, "prefill", 0, 9)
    with pytest.raises(RuntimeError, match="raise --gemma-window-pages"):
        _md(cache, 1, "prefill", 0, 9)


def test_the_scheduler_page_counts_the_full_layers_and_the_budget_converts_pages():
    from fluxserve.backend.execution.runners.diffusion_gemma.serving import DiffusionGemmaServingMixin as M

    def attn(heads, dim, window=None):
        return SimpleNamespace(self_attn=SimpleNamespace(num_kv_heads=heads, head_dim=dim, sliding_window=window,
                                                         paged_attention=SimpleNamespace(k_from_v=None)))

    layers = [attn(8, 256, 1024) for _ in range(25)] + [attn(2, 512) for _ in range(5)]
    runner = SimpleNamespace(model=SimpleNamespace(model=SimpleNamespace(layers=layers)), kv_cache_dtype=torch.float8_e4m3fn,
                             server_args=SimpleNamespace(gemma_window_kv=True, gemma_window_pages=0, max_num_seqs=128,
                                                         max_scheduled_tokens=8192, kv_host_pages=0),
                             runner_config=SimpleNamespace(page_size=256), block_length=256,
                             decoder=SimpleNamespace(config=SimpleNamespace(canvas_length=256)))
    for name in ("_window_kv", "_sliding_window", "_window_pages", "window_pool_bytes", "_kv_element", "_host_tier",
                 "_window_host_pages", "_serving_slots"):
        setattr(runner, name, getattr(M, name).__get__(runner))
    assert M._window_pages(runner) == 128 * 6 + 32                       # 6 pages a slot, 32 a step
    assert M.kv_bytes_per_page(runner, 256) == 5 * 2 * 1024 * 256         # the full layers only
    assert M.kv_bytes_per_page(runner, 256, plain=True) == (25 * 8 * 512 + 5 * 2 * 1024) * 256
    assert M.window_pool_bytes(runner, 256) == 801 * 25 * 8 * 512 * 256
    assert M._window_host_pages(runner) == 0
    runner.server_args.kv_host_pages = 1100
    assert M._window_host_pages(runner) == 800                           # as many as the pool's
    for layer in layers[25:]:                                            # K from V: 128-wide K
        layer.self_attn.paged_attention.k_from_v = 0.06
    assert M.kv_bytes_per_page(runner, 256) == 5 * 2 * (512 + 128) * 256


def test_the_cli_checks_the_window_flags():
    from fluxserve.cli.launch import build_parser

    args = build_parser().parse_args(["launch", "--model", "m", "--gemma-window-kv", "--gemma-window-pages", "64",
                                      "--gemma-window-host-pages", "32", "--gemma-kv-budget-pages", "1088"])
    assert (args.gemma_window_kv, args.gemma_window_pages, args.gemma_window_host_pages,
            args.gemma_kv_budget_pages) == (True, 64, 32, 1088)


# -- end to end ---------------------------------------------------------------------------------------------------------


class _WindowModel(gs._Model):
    """test_diffusion_gemma_serving's stand-in with a sliding-window layer: every token a forward writes also goes into
    that layer's window pages (the cache's tensor, which the window pool's host copies move), and every position of a
    row's window must hold there the token the full pages hold; a page wholly left of the window must read the dummy
    page."""

    def __init__(self, window, cache_of):
        super().__init__()
        self.window = int(window)
        self.cache_of = cache_of
        self.model.layers = [SimpleNamespace(self_attn=SimpleNamespace(num_kv_heads=1, head_dim=2)),
                             SimpleNamespace(self_attn=SimpleNamespace(num_kv_heads=1, head_dim=2,
                                                                       sliding_window=self.window))]
        self.window_reads = 0

    def __call__(self, input_ids=None, inputs_embeds=None, position_ids=None, past_key_values=None,
                 use_cache=True, attention_mask=None, forward_batch=None, head=True):
        md = forward_batch.diffusion_gemma_attention_metadata
        cache = self.cache_of()
        if md.sliding is None:                              # the static path (the reference) has no window pages
            raise AssertionError("a forward without window pages")
        k_slide = cache.layer_paged_kv(1)[0]
        indptr, size = md.kv_indptr.tolist(), md.page_size
        full, slide = md.kv_indices.tolist(), md.sliding.kv_indices.tolist()
        for row, (seq, offset, q_len) in enumerate(zip(md.seq_ids, md.q_offsets, md.q_lens)):
            pages, mains = slide[indptr[row]:indptr[row + 1]], full[indptr[row]:indptr[row + 1]]
            if offset > 0:                                  # the base keeps prompt lengths by slot; a request may
                head = self.kv[(mains[0], 0)]               # change slots (take_slot): name it by its first token
                self.prompt_len[seq] = len(next(p for p in self.prompts if p[0] == head))
            first = max(0, offset - (self.window - 1))
            for j, page in enumerate(pages):
                if (j + 1) * size <= first:
                    assert page == cache.window_dummy_page, (row, j, pages)
            if offset > 0:                                  # a padding row of a decode graph has no prefix
                for p in range(first, offset):
                    assert float(k_slide[pages[p // size], p % size, 0, 0]) == float(self.kv[(mains[p // size],
                                                                                            p % size)]), (row, p)
                    self.window_reads += 1
            for j, token in enumerate(input_ids[row, :q_len].tolist()):
                k_slide[pages[(offset + j) // size], (offset + j) % size, 0, 0] = float(token)
        return super().__call__(input_ids=input_ids, inputs_embeds=inputs_embeds, position_ids=position_ids,
                                past_key_values=past_key_values, use_cache=use_cache, attention_mask=attention_mask,
                                forward_batch=forward_batch, head=head)


def _window_runner(base, window, window_pages=0, window_host=0, budget=4096, graphs=False):
    def make(num_slots=8, graphs_unused=False):
        runner = base(num_slots, graphs)
        prompts = runner.model.prompts
        runner.model = _WindowModel(window, lambda: runner._persistent_gemma_paged_cache)
        runner.model.prompt_len = {}
        runner.model.prompts = prompts
        runner.server_args.gemma_window_kv = True
        runner.server_args.gemma_window_pages = window_pages
        runner.server_args.gemma_window_host_pages = window_host
        runner.server_args.max_scheduled_tokens = budget
        made.append(runner)
        return runner

    made = []
    return make, made


def _window_clean(runner):
    cache = runner._persistent_gemma_paged_cache
    held = cache.window_held()
    assert held[:2] == (0, 0) and cache._win.device == {} and cache._win.host == {}, held
    assert len(cache._win.free) == cache.window_pages and runner.model.window_reads > 0
    return held


@pytest.mark.parametrize("graphs", [False, True])
@pytest.mark.parametrize("window", [5, 9])
@pytest.mark.parametrize("forwards", [1, 2])
def test_window_pages_with_recompute_preemption_decode_as_the_reference(monkeypatch, window, forwards, graphs):
    import test_gemma_paged_preemption as gp

    gs._ref()                                               # the static reference with the plain stand-in
    make, made = _window_runner(gs._runner, window, graphs=graphs)
    monkeypatch.setattr(gs, "_runner", make)
    o = gp.run(pool=14, forwards=forwards)                  # the preemption test's small pool
    gp._check_clean(o)
    assert o["adapter"].preemptions >= 1
    _window_clean(made[0])


@pytest.mark.parametrize("budget, forwards", [(4, 2), (8, 0), (8, 2)])
def test_window_pages_with_prompts_prefilled_in_chunks(monkeypatch, budget, forwards):
    import test_gemma_paged_preemption as gp

    gs._ref()
    make, made = _window_runner(gs._runner, 6, budget=budget)
    monkeypatch.setattr(gs, "_runner", make)
    o = gp.run(pool=4 * 24, forwards=forwards, budget=budget)
    gp._check_clean(o)
    _window_clean(made[0])


def test_window_pages_with_the_host_tier_decode_as_the_reference(monkeypatch):
    """The host tier's run (test_gemma_host_tier: a pool of 9 pages, the memory admission): the scheduler retracts
    requests to host pages and loads them back, their windows stay with them, and every request decodes as the
    reference."""
    import test_gemma_host_tier as gh

    gs._ref()
    make, made = _window_runner(gs._runner, 6, window_host=64)
    monkeypatch.setattr(gs, "_runner", make)
    o = gh._run_host(pool=9, forwards=2, admission=True)
    assert o["out"] == o["ref"]
    assert o["counts"].get("retracts", 0) >= 1
    _window_clean(made[0])


@pytest.mark.parametrize("window_pages", [9, 10])
def test_windows_of_requests_without_a_slot_go_to_the_host_and_come_back(window_pages):
    """Six requests in three slots, plans of one new request and two others in turn (as the host tier's retractions give
    them): a request's slot goes to another while it waits (take_slot), its window stays, and when the pool is short the
    window of the request used longest ago goes to the host and comes back before its next canvas. Every window position
    a forward reads is checked against the full pages, and every request decodes as the reference."""
    import asyncio

    from fluxserve.backend.engine.request import RequestState

    ref, _ = gs._ref()
    make, made = _window_runner(gs._runner, 6, window_pages=window_pages, window_host=64)
    runner = make(3)
    runner.server_args.gemma_paged_kv = True
    runner.server_args.kv_host_pages = 8                    # the host tier: slots go to new requests (take_slot)
    runner.server_args.scheduler_num_device_pages = 7 * 24
    runner.server_args.collect_block_stats = False
    spec = {rid: v for rid, v in gs._spec().items() if rid != "g"}
    pages = {rid: list(range(24 * i, 24 * (i + 1))) for i, rid in enumerate(spec)}   # each its whole row, never moved
    states = {rid: RequestState(rid=rid, input_ids=gs._prompt(rid), max_new_tokens=spec[rid][2],
                                sampling_params={"seed": spec[rid][3]}) for rid in spec}
    tokenizer = SimpleNamespace(decode=lambda ids, skip_special_tokens=True: " ".join(map(str, ids)))
    waiting, active, out, turn = list(spec), [], {}, 0
    while waiting or active:
        new = [waiting.pop(0)] if waiting else []
        decode = (active[turn % len(active):] + active[:turn % len(active)])[:2] if active else []
        turn += 1
        op = SimpleNamespace(request_ids=new + decode, num_extends=lambda n=len(new): n,
                             input_lengths=[len(states[r].input_ids) for r in new], extend_prefix_lens=[0] * len(new),
                             input_ids=[t for r in new for t in states[r].input_ids],
                             occupied_pages=[pages[r] for r in new + decode])
        results = asyncio.run(runner.execute_paged_forward_plan(op, {r: states[r] for r in new + decode}, tokenizer))
        active += new
        for r in results:
            st = states[r.rid]
            st.output_ids.extend(r.token_ids)
            if r.decode_block_completed:
                st.mark_decode_block_done()
            if r.finished:
                out[r.rid] = (st.output_ids, r.finish_reason)
                active.remove(r.rid)
        assert turn < 400
    assert out == {rid: ref[rid] for rid in spec}
    held = _window_clean(runner)
    assert held[2] >= 1 and held[3] >= 1, held             # windows went to the host and came back

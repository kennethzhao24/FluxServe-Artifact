"""Diffusion-Gemma's decode graphs at every row count, captured at start-up (2026-11-01).

Each graph used to keep its own logits (the fused sampler's raw output, 256 x 262k BF16: 134 MB a row, 8.4 GB over the
six buckets 1, 2, 4, 8, 16, 32) and its own pool, and captured lazily at the first forward of its bucket; a forward of n
rows ran the next power of two (4.7% of the decode time on the short workload). The graphs now share a pool and one logits buffer as wide as
the largest bucket (``FlashInferCudaGraphRunner._gemma_shared_logits``, through ``_get_logits(out=...)``), and every
bucket is captured at start-up (``DiffusionGemmaFlashInferRunner._capture_gemma_buckets``). Checked on the CPU: the head
written into the shared buffer equals the model's own; start-up captures every bucket, largest first, on the spare
sequence, without counting forwards; a serving forward of any row count then asks for a graph start-up captured; without
the shared logits nothing is captured early. The captures themselves are GPU work."""

from types import SimpleNamespace

import torch

import test_diffusion_gemma_serving as gs
from fluxserve.backend.models.diffusion_gemma import DiffusionGemmaForConditionalGeneration

H, V, V_PAD = 8, 30, 32


def _model(raw=True):
    g = torch.Generator().manual_seed(0)
    return SimpleNamespace(lm_head=SimpleNamespace(weight=torch.randn(V_PAD, H, generator=g).to(torch.bfloat16)),
                           text_config=SimpleNamespace(vocab_size=V), sampler_raw_logits=raw,
                           final_logit_softcapping=30.0, _sharded_to_full_index=torch.zeros(0, dtype=torch.long))


def test_the_shared_output_holds_the_heads_raw_logits():
    model = _model()
    hidden = torch.randn(3, gs.C, H).to(torch.bfloat16)
    own = DiffusionGemmaForConditionalGeneration._get_logits(model, hidden)
    shared = torch.full((5, gs.C, V_PAD), float("nan"), dtype=torch.bfloat16)
    got = DiffusionGemmaForConditionalGeneration._get_logits(model, hidden, out=shared[:3])
    assert got.shape == own.shape == (3, gs.C, V) and torch.equal(got, own)
    assert got.data_ptr() == shared.data_ptr() and torch.isnan(shared[3:].float()).all()


def test_without_the_raw_output_the_head_ignores_out():
    model = _model(raw=False)                              # float32 with the softcap: not written into a BF16 buffer
    hidden = torch.randn(2, gs.C, H).to(torch.bfloat16)
    shared = torch.zeros((2, gs.C, V_PAD), dtype=torch.bfloat16)
    got = DiffusionGemmaForConditionalGeneration._get_logits(model, hidden, out=shared)
    assert got.dtype == torch.float32 and not shared.any()


class _Graphs:
    """The graph runner's interface as ``_capture_gemma_buckets`` and ``_gemma_decode_forward`` use it: a key asked for
    the first time is a capture."""

    def __init__(self, buckets, shared=True):
        self.decode_capture_batch_sizes = tuple(buckets)
        self.shared = shared
        self.captured, self.asked = [], []
        self.gemma_capture_enabled = True

    def _gemma_shared_logits(self, runner, rows, canvas):
        return torch.empty(0) if self.shared else None

    def run_gemma_decode(self, *, key, input_ids, inputs_embeds, position_ids, cache, metadata):
        self.asked.append(key)
        if key not in self.captured:
            self.captured.append(key)
        assert set(metadata.seq_ids) <= set(metadata.seq_ids)
        return SimpleNamespace(logits=torch.zeros(input_ids.shape[0], input_ids.shape[1], gs.V), tap=None)

    def invalidate_gemma(self, reason):
        pass

    def log(self, *args):
        pass


def _runner(buckets, shared=True):
    runner = gs._runner(4)
    runner.server_args.gemma_paged_kv = True
    runner.server_args.scheduler_num_device_pages = 64
    runner.flashinfer_graph_runner = _Graphs(buckets, shared)
    runner.supported_batch_sizes = list(buckets)
    return runner


def _serving_forward(runner, rows):
    """A denoising forward of ``rows`` resident requests, as the plan loop asks for it."""
    cache = runner._serving_cache()
    cache.set_page_tables(tuple(range(rows)), [[3 * r, 3 * r + 1, 3 * r + 2] for r in range(rows)])
    ids = torch.zeros(rows, gs.C, dtype=torch.long)
    metadata = cache.build_metadata(phase="denoise", seq_ids=tuple(range(rows)), q_offsets=(4,) * rows,
                                    q_lens=(gs.C,) * rows, kv_lens=(4 + gs.C,) * rows, max_q_len=gs.C)
    runner._gemma_decode_forward(phase="denoise", input_ids=ids,
                                 inputs_embeds=runner.model.embed_with_self_conditioning(ids, None),
                                 position_ids=torch.arange(gs.C).repeat(rows, 1) + 4, cache=cache,
                                 metadata=metadata, dummy_seq_id=runner._serving_slots())


def test_start_up_captures_every_bucket_largest_first_and_serving_hits_them():
    for buckets in ((1, 2, 3, 4), (1, 2, 4)):
        runner = _runner(buckets)
        graphs = runner.flashinfer_graph_runner
        forwards = runner.num_forwards
        runner._capture_gemma_buckets(graphs, buckets)
        assert [key[1][0] for key in graphs.captured] == sorted(buckets, reverse=True)
        assert runner.num_forwards == forwards              # start-up forwards are not counted
        captured = list(graphs.captured)
        for rows in range(1, 5):
            _serving_forward(runner, rows)
        assert graphs.captured == captured                  # serving captured nothing new
        if buckets == (1, 2, 3, 4):
            assert [key[1][0] for key in graphs.asked[-4:]] == [1, 2, 3, 4]   # no padding: each row count its graph


def test_without_the_shared_logits_graphs_stay_lazy():
    runner = _runner((1, 2, 4), shared=False)
    runner._capture_gemma_buckets(runner.flashinfer_graph_runner, (1, 2, 4))
    assert runner.flashinfer_graph_runner.captured == []


def test_a_mixed_forward_without_a_graph_runs_eagerly():
    """A mixed forward whose graph cannot be captured (the capture is off, or the graphs' count is at its cap) runs
    the model directly on its own rows, each with its phase."""
    from fluxserve.backend.execution.runners.diffusion_gemma import flashinfer as gf

    runner = _runner((1, 2, 4))
    runner.gemma_mixed_graphs = True
    runner.flashinfer_graph_runner.run_gemma_decode = lambda **kwargs: None
    cache = runner._serving_cache()
    seen = []
    runner.model = lambda **kwargs: seen.append(kwargs) or SimpleNamespace(logits=torch.zeros(3, gs.C, gs.V))
    runner._paged_batch = lambda metadata, prefill: metadata
    cache.set_page_tables((0, 1, 2), [[3 * r, 3 * r + 1, 3 * r + 2] for r in range(3)])
    phases = ("commit", "denoise", "denoise")
    metadata = cache.build_metadata(phase="mixed", phases=phases, seq_ids=(0, 1, 2), q_offsets=(4,) * 3,
                                    q_lens=(gs.C,) * 3, kv_lens=(4 + gs.C,) * 3, max_q_len=gs.C)
    ids = torch.zeros(3, gs.C, dtype=torch.long)
    ok = gf.gemma_mixed_graph_ok
    gf.gemma_mixed_graph_ok = lambda metadata: True
    try:
        runner._gemma_decode_forward(phase="mixed", input_ids=ids, inputs_embeds=None,
                                     position_ids=torch.arange(gs.C).repeat(3, 1) + 4, cache=cache,
                                     metadata=metadata, dummy_seq_id=runner._serving_slots())
    finally:
        gf.gemma_mixed_graph_ok = ok
    (call,) = seen                                         # padded to the bucket of 4 for the graph, run on its 3 rows
    assert call["input_ids"].shape[0] == 3
    assert tuple(call["forward_batch"].phases) == phases and call["forward_batch"].seq_ids == (0, 1, 2)

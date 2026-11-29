"""Nemotron's decode graphs at every row count (the padding of buckets every 8 rows; 2026-11-01).

A captured graph used to keep its own logits (rows x block x vocab: 8.4 MB a row for the 131k vocabulary, 7.7 GB over
33 graphs), so the buckets stayed every 8 rows and a forward of n rows ran the next bucket's rows (3.5% of the
decode time on the short workload). The graphs of one variant now write their rows into one shared buffer as wide as the largest bucket
(``NemotronCudaGraphRunner._shared_logits``, through ``NemotronLabsDiffusionLLM._get_logits(out=...)``), so every row
count can have its graph. Checked on the CPU: the product written into the shared buffer equals the model's own; the
buffer is one per variant and as wide as the largest bucket; self-speculation's runners and models without ``out``
keep their own; buckets of every row count pad nothing. The captures themselves are GPU work."""

from types import SimpleNamespace

import pytest
import torch

import fluxserve.backend.execution.runners.nemotron.fa4  # noqa: F401  (the runners first, as the engine imports them)
from fluxserve.backend.execution.fa4_cuda_graph_runner import (
    NEMOTRON_COMMIT,
    NEMOTRON_DENOISE,
    NEMOTRON_MIXED,
    NemotronCudaGraphRunner,
)
from fluxserve.backend.models.nemotron_diffusion import NemotronLabsDiffusionLLM

H, V, V_PAD, L = 16, 50, 56, 4


def _model():
    g = torch.Generator().manual_seed(0)
    return SimpleNamespace(lm_head=SimpleNamespace(weight=torch.randn(V_PAD, H, generator=g).to(torch.bfloat16)),
                           config=SimpleNamespace(vocab_size=V), _lm_head_sharded_to_full_mapping=None)


def test_the_shared_output_holds_the_models_own_logits():
    model = _model()
    hidden = torch.randn(3, L, H).to(torch.bfloat16)
    own = NemotronLabsDiffusionLLM._get_logits(model, hidden)
    shared = torch.full((8, L, V_PAD), float("nan"), dtype=torch.bfloat16)
    got = NemotronLabsDiffusionLLM._get_logits(model, hidden, out=shared[:3])
    assert got.shape == own.shape == (3, L, V)
    assert torch.equal(got, own)
    assert got.data_ptr() == shared.data_ptr()             # written in place, a view of the shared rows
    assert torch.isnan(shared[3:].float()).all()            # the other rows untouched


class _Runner(SimpleNamespace):
    pass


def _runner(model, capture_context=None):
    runner = _Runner(model=SimpleNamespace(lm_head=model.lm_head, config=model.config,
                                           _get_logits=lambda hidden, out=None: None))
    if capture_context is not None:
        runner.graph_capture_context = capture_context
    return runner


def test_one_buffer_a_variant_as_wide_as_the_largest_bucket():
    graphs = NemotronCudaGraphRunner(range(1, 65), variants=(NEMOTRON_DENOISE, NEMOTRON_COMMIT, NEMOTRON_MIXED))
    runner = _runner(_model())
    denoise = graphs._shared_logits(runner, NEMOTRON_DENOISE, L)
    assert denoise.shape == (64, L, V_PAD) and denoise.dtype == torch.bfloat16
    assert graphs._shared_logits(runner, NEMOTRON_DENOISE, L) is denoise
    commit = graphs._shared_logits(runner, NEMOTRON_COMMIT, L)
    mixed = graphs._shared_logits(runner, NEMOTRON_MIXED, L)
    assert len({denoise.data_ptr(), commit.data_ptr(), mixed.data_ptr()}) == 3


def test_self_speculation_and_models_without_out_keep_their_own():
    graphs = NemotronCudaGraphRunner((1, 2, 4))
    assert graphs._shared_logits(_runner(_model(), capture_context=lambda causal: None), NEMOTRON_DENOISE, L) is None
    plain = _Runner(model=SimpleNamespace(lm_head=_model().lm_head, _get_logits=lambda hidden: None))
    assert graphs._shared_logits(plain, NEMOTRON_DENOISE, L) is None


def test_buckets_of_every_row_count_pad_nothing():
    graphs = NemotronCudaGraphRunner(range(1, 65))
    assert all(graphs.bucket_for(n) == n for n in range(1, 65))
    with pytest.raises(ValueError, match="no Nemotron decode graph bucket"):
        graphs.bucket_for(65)


def test_the_runner_config_takes_every_row_count():
    """Capture sizes 1,...,64 (Nemotron) and 1,...,32 (Diffusion-Gemma) reach RunnerConfig and the FlashInfer graph runner,
    which took only 1 and even sizes before: servers with a graph at every row count would have refused to start."""
    from fluxserve.backend.execution.flashinfer_cuda_graph_runner import FlashInferCudaGraphRunner
    from fluxserve.backend.execution.forward_batch_info import RunnerConfig

    every = tuple(range(1, 65))
    assert RunnerConfig(cuda_graph_capture_batch_sizes=every).cuda_graph_capture_batch_sizes == every
    assert FlashInferCudaGraphRunner.capture_batch_sizes(8) == (1, 2, 4, 6, 8)      # the default is unchanged
    # (the graph runner's own check is the same; its constructor needs a GPU, and the server starts it on one)
    for bad in ((), (0, 1), (-2,)):
        with pytest.raises(ValueError, match="positive"):
            RunnerConfig(cuda_graph_capture_batch_sizes=bad)

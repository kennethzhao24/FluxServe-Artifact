"""A request that runs to the window keeps its pages inside the page table.

Without an output cap the processor lets a request generate up to max_model_len minus its prompt, rounded down to
blocks. The native scheduler acquires one block with the prefill and one more at every decode it schedules (the spare
block of test_sched_reserve_lookahead.py), so a request whose last block ends near max_model_len asks for one page more
than the page table holds: an eager trace engine failed four forwards with "page table row exceeds sequence capacity:
got 513 pages, capacity=512", each taking its 32 rows with it. IDLM keeps two pages of margin inside max_model_len for
the same reason (cli/launch.py); the LLaDA and Nemotron runners now do as well."""
import math

import pytest


def _usable(max_model_len, prompt_len, block, margin):
    """processor.py's clamp of max_tokens without a cap."""
    return (max_model_len - prompt_len - margin) // block * block


def _most_pages(prompt_len, max_new, *, page=64, max_model_len=1024, full_prompt_prefill=False):
    """Drive the real scheduler as the LLaDA runner does without fixed-length plans (one block committed a decode,
    no reserve updates) until ``max_new`` tokens are out; the most pages any plan gave the request."""
    from fluxserve.backend.engine.request import RequestState
    from fluxserve.backend.engine.scheduler_adapter import PagedSchedulerAdapter

    adapter = PagedSchedulerAdapter(
        max_batch_size=1, max_scheduled_tokens=4096, page_size=page,
        num_device_pages=4 * math.ceil(max_model_len / page), max_model_len=max_model_len,
        full_prompt_prefill=full_prompt_prefill,
    )
    adapter.submit([RequestState(rid="r0", input_ids=list(range(1, prompt_len + 1)), max_new_tokens=max_new)])
    most, emitted, steps = 0, 0, 0
    while steps < 10 * max_model_len // page:
        steps += 1
        plan = adapter.next_plan()
        ops = list(plan.forward)
        if not ops:
            continue
        (op,) = ops
        most = max(most, len(op.occupied_pages[0]))
        if op.num_extends():
            adapter.advance_forward()
            continue
        emitted += page
        if emitted >= max_new:
            adapter.advance_forward(token_results={"r0": [5] * page}, finished_ids=["r0"])
            break
        adapter.advance_forward(token_results={"r0": [5] * page})
    return most


@pytest.mark.parametrize("prompt_len", [64, 128, 320])
def test_without_the_margin_the_spare_block_passes_the_window(prompt_len):
    """Reproduced here with whole-page prompts (this driver commits whole blocks; the failing requests had prompts of 30-141
    tokens, whose first block the runner also commits with the rest of the prompt)."""
    pytest.importorskip("flux_scheduler")
    page, window = 64, 1024
    most = _most_pages(prompt_len, _usable(window, prompt_len, page, 0), page=page, max_model_len=window)
    assert most == math.ceil(window / page) + 1        # the failure at 32,768: 513 pages against 512


@pytest.mark.parametrize("prompt_len", [25, 64, 116, 300, 1024 - 3 * 64])
def test_two_pages_of_margin_keep_every_plan_inside_the_page_table(prompt_len):
    pytest.importorskip("flux_scheduler")
    page, window = 64, 1024
    max_new = _usable(window, prompt_len, page, 2 * page)
    assert max_new >= page
    assert _most_pages(prompt_len, max_new, page=page, max_model_len=window) <= math.ceil(window / page)


def test_the_launcher_gives_llada_and_nemotron_two_pages_of_margin():
    from fluxserve.cli.launch import context_margin

    assert context_margin("llada", page_size=None, block_length=64) == 128
    assert context_margin("llada", page_size=64, block_length=64, paged=False) == 0       # no page table
    assert context_margin("nemotron", page_size=None, block_length=32) == 64
    assert context_margin("nemotron", page_size=None, block_length=64, self_speculation=True) == 64   # as before
    assert context_margin("idlm", page_size=16, block_length=4) == 32                                 # as before
    # Diffusion-Gemma's page pool: one page; fixed slots have no page row
    assert context_margin("gemma", page_size=256, block_length=256) == 256
    assert context_margin("gemma", page_size=256, block_length=256, paged=False) == 0

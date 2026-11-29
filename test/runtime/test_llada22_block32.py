"""LLaDA2.2 in blocks of 32 (its checkpoint's block_size and its card's block_length; LLaDA2.0 and 2.1 keep 64).

The LLaDA path takes its block from --block-length and its page from the block (FA4 needs page == block), so blocks of
32 need no other setting. Checked here at a block of 32:
- the editing decoders' plans against the block-synchronous loop (``test_plan_decode_editing``'s stand-in, its block
  length set to 32), with the decoder's step eager and inside the decode graph;
- plans of the real native scheduler with pages and blocks of 32 (``test_plan_decode_scheduler``'s driver);
- the per-forward fp8 kernel table, whose LLaDA entry was measured at pages of 64: an entry measured at pages of 32
  ("llada@32") serves a model with pages of 32, and the family's own entry still serves pages of 64;
- the MoE routing check: --block-length must tile LLaDA2.2's routing windows of 32."""

from types import SimpleNamespace

import pytest

import test_plan_decode_editing as editing
import test_plan_decode_scheduler as native
from fluxserve.backend.layers.attention.fi8 import fp8_table_entry
from fluxserve.cli.common import check_block_routing_alignment


@pytest.fixture
def block32(monkeypatch):
    monkeypatch.setattr(editing, "L", 32)
    monkeypatch.setattr(native, "L", 32)


@pytest.mark.parametrize("plan_forwards", [1, 2, 5, 32])
@pytest.mark.parametrize("rows_per_plan,num_slots", [(None, None), (2, 3)])
def test_levenshtein_plans_at_block_32_match_the_block_synchronous_loop(block32, plan_forwards, rows_per_plan,
                                                                        num_slots):
    ref, ref_runner = editing._reference("levenshtein")
    assert ref_runner.block_length == 32
    out, runner = editing._serve("levenshtein", plan_forwards, rows_per_plan, num_slots)
    editing._assert_same(out, runner, ref, ref_runner)


@pytest.mark.parametrize("plan_forwards", [0, 2, 32])
def test_the_levenshtein_step_inside_the_decode_graph_at_block_32_changes_nothing(block32, plan_forwards):
    ref, ref_runner = editing._reference("levenshtein")
    out, runner = editing._serve("levenshtein", plan_forwards, 2, 3, graphs=True)
    editing._assert_same(out, runner, ref, ref_runner)


def test_the_stand_in_edits_at_block_32(block32):
    out, runner = editing._reference("levenshtein")
    t2t, gained = editing._edits(runner)
    assert t2t > 0 and gained > 0


@pytest.mark.parametrize("max_forwards", [1, 2, 7])
@pytest.mark.parametrize("batch,resident,rotate", [(8, 8, False), (3, 8, True)])
def test_native_plans_with_pages_and_blocks_of_32(block32, max_forwards, batch, resident, rotate):
    states, info = native._serve(max_forwards, 2, batch, resident, rotate)
    native._check_outputs(states)
    assert info["max_rows"] <= batch


def test_the_fp8_table_takes_an_entry_measured_at_the_page():
    tables = {"llada": {"page": 64}, "llada@32": {"page": 32}, "nemotron": {"page": 32}}
    assert fp8_table_entry(tables, "llada", 32) == ("llada@32", {"page": 32})
    assert fp8_table_entry(tables, "llada", 64) == ("llada", {"page": 64})       # LLaDA2.0 / 2.1 as before
    assert fp8_table_entry({"llada": {"page": 64}}, "llada", 32) == ("llada", {"page": 64})   # the runner refuses it
    assert fp8_table_entry(tables, "gemma", 32) == (None, None)


def test_the_repository_table_has_a_page_32_entry_for_llada():
    import json
    from pathlib import Path

    from fluxserve.backend.layers.attention.fi8 import load_fp8_attention_table

    table = Path(__file__).resolve().parents[2] / "python/fluxserve/backend/layers/attention/tables" \
        / "fp8_attention_rtx_pro_6000.json"
    entries = load_fp8_attention_table(json.loads(table.read_text()))
    assert entries["llada"]["page"] == 64
    key, entry = fp8_table_entry(entries, "llada", 32)                 # measured on the GPU, rows up to B_f 256
    assert key == "llada@32" and entry["heads"] == entries["llada"]["heads"]
    assert (entry["page"], entry["block"], entry["rows"][-1]) == (32, 32, 256)


@pytest.mark.parametrize("block,ok", [(32, True), (64, True), (16, False), (48, False)])
def test_llada22_blocks_must_tile_its_routing_windows(block, ok):
    config = SimpleNamespace(expert_capacity=48, block_size=32)
    if ok:
        check_block_routing_alignment(config, block)
    else:
        with pytest.raises(ValueError):
            check_block_routing_alignment(config, block)


def test_without_block_length_llada_takes_32_on_fa4_and_64_elsewhere():
    """LLaDA2.x's cards recommend block_length 32 (LLaDA2.2's checkpoint names it as block_size), so that is the
    block on FA4 when --block-length is not given. FlashInfer's decode graphs replay blocks of 64 only, so LLaDA
    keeps 64 there; I-DLM keeps its page of 64; a given value stands; FA4's page follows."""
    from fluxserve.backend.models.idlm import IDLM_ARCHITECTURE
    from fluxserve.cli.family import resolve_block_length

    llada = SimpleNamespace(architectures=["LLaDA2MoeModelLM"], model_type="llada2_moe")
    args = SimpleNamespace(block_length=None, attention_backend="fa4", page_size=None)
    resolve_block_length(args, llada)
    assert (args.block_length, args.page_size) == (32, 32)
    given = SimpleNamespace(block_length=64, attention_backend="fa4", page_size=None)
    resolve_block_length(given, llada)
    assert (given.block_length, given.page_size) == (64, 64)
    on_flashinfer = SimpleNamespace(block_length=None, attention_backend="flashinfer", page_size=None)
    resolve_block_length(on_flashinfer, llada)
    assert (on_flashinfer.block_length, on_flashinfer.page_size) == (64, None)
    idlm = SimpleNamespace(block_length=None, attention_backend="flashinfer", page_size=None)
    resolve_block_length(idlm, SimpleNamespace(architectures=[IDLM_ARCHITECTURE]))
    assert idlm.block_length == 64

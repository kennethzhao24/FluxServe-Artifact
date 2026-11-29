"""FLUX_TRACE_COMMITS: the decode trace records, per position of a block, the step that first committed it, the last
step that changed it and how often a committed token changed again (it tells when a tool call
becomes final inside a block). CPU only: the CUDA events and the device synchronisation are replaced."""
import json

import torch

from fluxserve.backend.metrics import decode_trace as dt

M = 9  # the mask token of the test


class _Event:
    def elapsed_time(self, _other):
        return 1.5


def _tracer(tmp_path, monkeypatch, commits=True):
    monkeypatch.setattr(dt.DecodeTracer, "event", staticmethod(lambda: _Event()))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    if commits:
        monkeypatch.setenv("FLUX_TRACE_COMMITS", "1")
    else:
        monkeypatch.delenv("FLUX_TRACE_COMMITS", raising=False)
    return dt.DecodeTracer(str(tmp_path / "trace.jsonl"))


def _step(tr, before, after, decoder_in_place=False):
    block = torch.tensor([before])
    logits = torch.zeros(1, len(before), 12)
    tr.on_logits(torch.tensor([3]), block, logits, _Event(), M, [11])
    if decoder_in_place:                       # a decoder that updates the block tensor itself
        block.copy_(torch.tensor([after]))
        tr.on_step_end(block, M)
    else:
        tr.on_step_end(torch.tensor([after]), M)


def _lines(tmp_path):
    return [json.loads(l) for l in open(tmp_path / "trace.jsonl")]


def test_commit_change_and_edits_per_position(tmp_path, monkeypatch):
    tr = _tracer(tmp_path, monkeypatch)
    tr.begin_plan({3: {"rid": "r1", "block": 0, "prompt_len": 1, "block_start": 0}})
    _step(tr, [5, M, M, M], [5, 7, M, M])          # step 0 commits position 1
    _step(tr, [5, 7, M, M], [5, 7, 8, 6])          # step 1 commits positions 2 and 3
    _step(tr, [5, 7, 8, 6], [5, 7, 4, 6])          # step 2 edits position 2
    _step(tr, [5, 7, 4, 6], [5, 7, 4, 6])          # step 3: the KV refresh, nothing changes
    tr.end_plan()
    (line,) = _lines(tmp_path)
    assert line["commit"] == [-1, 0, 1, 1]
    assert line["change"] == [-1, 0, 2, 1]
    assert line["edits"] == [0, 0, 1, 0]
    assert line["tokens"] == [5, 7, 4, 6]
    assert [s["committed"] for s in line["steps"]] == [1, 2, 0, 0]


def test_a_decoder_that_updates_the_block_in_place_is_seen(tmp_path, monkeypatch):
    tr = _tracer(tmp_path, monkeypatch)
    tr.begin_plan({3: {"rid": "r1", "block": 1, "prompt_len": 1, "block_start": 64}})
    _step(tr, [M, M], [7, M], decoder_in_place=True)
    _step(tr, [7, M], [7, 8], decoder_in_place=True)
    tr.end_plan()
    (line,) = _lines(tmp_path)
    assert line["commit"] == [0, 1] and line["change"] == [0, 1] and line["edits"] == [0, 0]


def test_a_remasked_token_counts_as_a_change(tmp_path, monkeypatch):
    tr = _tracer(tmp_path, monkeypatch)
    tr.begin_plan({3: {"rid": "r1", "block": 0, "prompt_len": 0, "block_start": 0}})
    _step(tr, [M, M], [7, 8])
    _step(tr, [7, 8], [M, 8])                      # remasked
    _step(tr, [M, 8], [6, 8])                      # committed again: the first commit stays step 0
    tr.end_plan()
    (line,) = _lines(tmp_path)
    assert line["commit"] == [0, 0] and line["change"] == [2, 0] and line["edits"] == [1, 0]


def test_without_the_switch_the_lines_are_unchanged(tmp_path, monkeypatch):
    tr = _tracer(tmp_path, monkeypatch, commits=False)
    tr.begin_plan({3: {"rid": "r1", "block": 0, "prompt_len": 1, "block_start": 0}})
    _step(tr, [5, M], [5, 7])
    tr.end_plan()
    (line,) = _lines(tmp_path)
    assert "commit" not in line and "tokens" not in line
    assert line["steps"][0]["committed"] == 1

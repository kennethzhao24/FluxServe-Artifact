"""A request's text is detokenized incrementally over its whole output, never chunk by chunk.

A runner hands over a request's tokens a block (or a plan) at a time, and a character that byte-level BPE or byte
fallback splits into several tokens can straddle two chunks; decoding each chunk on its own turned both halves into
U+FFFD. ``IncrementalDetokenizer`` must give, for any cut of the tokens into chunks, chunk texts that join into the
decode of all the tokens at once. Checked on stub tokenizers with the three behaviours that matter (byte-level BPE,
byte fallback that turns an invalid run of byte tokens into U+FFFD throughout, a leading space dropped at the start of
a decode), on the cached checkpoints' tokenizers when present, and end to end through the engine's stream."""

import asyncio
import glob
import os
import random
from types import SimpleNamespace

import pytest

from fluxserve.backend.engine.async_llm import AsyncLLM
from fluxserve.backend.engine.detokenizer import IncrementalDetokenizer
from fluxserve.backend.engine.executor import ForwardStepResult
from fluxserve.backend.engine.io_struct import GenerateReqInput
from fluxserve.backend.utils.server_args import ServerArgs

TEXTS = ["温度是25°C，🙂好的", "龘靐齉 𠀀 鱻 👍🏽 🧑‍💻 ∮ ⊕ ㄅㄆ ไทย עברית", "plain ascii, then é and ü",
         "鱻鱻鱻 𠀀𠀀 done"]
SPECIAL = 1 << 20


class ByteLevel:
    """Byte-level BPE at its simplest: a token is one byte; ids from SPECIAL on are special tokens."""

    def encode(self, text):
        return list(text.encode("utf-8"))

    def decode(self, ids, skip_special_tokens=True):
        return bytes(i for i in ids if i < 256).decode("utf-8", errors="replace")


class ByteFallback:
    """SentencePiece with byte fallback: ASCII letters are tokens of their own, every other character becomes byte
    tokens, and a run of byte tokens that is not valid UTF-8 as a whole decodes to one U+FFFD per byte."""

    def encode(self, text):
        out = []
        for ch in text:
            out.extend([1000 + ord(ch)] if ch.isascii() else list(ch.encode("utf-8")))
        return out

    def decode(self, ids, skip_special_tokens=True):
        text, run = [], bytearray()

        def flush():
            if run:
                try:
                    text.append(run.decode("utf-8"))
                except UnicodeDecodeError:
                    text.append("�" * len(run))
                run.clear()

        for i in ids:
            if i >= SPECIAL:
                continue
            if i < 256:
                run.append(i)
            else:
                flush()
                text.append(chr(i - 1000))
        flush()
        return "".join(text)


class LeadingSpace(ByteFallback):
    """As ByteFallback, but a decode drops the space it starts with (SentencePiece's dummy-prefix strip)."""

    def decode(self, ids, skip_special_tokens=True):
        text = super().decode(ids, skip_special_tokens)
        return text[1:] if text.startswith(" ") else text


def _chunked(tok, ids, cuts):
    detok, bounds = IncrementalDetokenizer(tok), [0, *cuts, len(ids)]
    return [detok.step(ids[a:b], final=(b == len(ids))) for a, b in zip(bounds, bounds[1:])]


@pytest.mark.parametrize("tok", [ByteLevel(), ByteFallback(), LeadingSpace()], ids=lambda t: type(t).__name__)
def test_any_cut_into_chunks_joins_into_the_whole_decode(tok):
    rng = random.Random(0)
    for text in TEXTS:
        ids = tok.encode(text)
        full = tok.decode(ids)
        for _ in range(300):
            cuts = sorted(rng.sample(range(1, len(ids)), rng.randint(0, min(8, len(ids) - 1))))
            pieces = _chunked(tok, ids, cuts)
            assert "".join(pieces) == full, (text, cuts, pieces)
            if "�" not in full:
                assert not any("�" in p for p in pieces), (text, cuts, pieces)


def test_a_split_character_waits_for_its_last_byte():
    tok = ByteLevel()
    ids = tok.encode("a鱻b")                      # 'a', three bytes of 鱻, 'b'
    detok = IncrementalDetokenizer(tok)
    assert detok.step(ids[:2]) == ""             # 'a' and the first byte: held back with the open character
    assert detok.step(ids[2:4]) == "a鱻"
    assert detok.step(ids[4:], final=True) == "b"


def test_special_tokens_are_skipped_and_the_last_chunk_flushes_an_open_character():
    tok = ByteLevel()
    detok = IncrementalDetokenizer(tok)
    assert detok.step([ord("x"), SPECIAL, ord("y")]) == "xy"
    assert detok.step(list("鱻".encode())[:2], final=True) == "�"   # the request ended inside a character
    assert detok.step([], final=True) == ""


def _snapshot(org, name):
    for root in (os.environ.get("HF_HOME", ""), os.path.expanduser("~/.cache/huggingface")):
        found = sorted(glob.glob(os.path.join(root, "hub", f"models--{org}--{name}", "snapshots", "*")))
        if found and os.path.exists(os.path.join(found[0], "tokenizer_config.json")):
            return found[0]
    return None


@pytest.mark.parametrize("org,name", [("inclusionAI", "LLaDA2.0-mini"), ("google", "diffusiongemma-26B-A4B-it"),
                                      ("nvidia", "Nemotron-Labs-Diffusion-8B")])
def test_the_checkpoints_tokenizers(org, name):
    path = _snapshot(org, name)
    if path is None:
        pytest.skip(f"{name} is not in the local HF cache")
    os.environ.setdefault("RAYON_NUM_THREADS", "1")         # the login node's thread cap
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    rng = random.Random(1)
    for text in TEXTS:
        ids = tok.encode(text, add_special_tokens=False)
        full = tok.decode(ids, skip_special_tokens=True)
        for _ in range(100):
            cuts = sorted(rng.sample(range(1, len(ids)), rng.randint(0, min(8, len(ids) - 1))))
            assert "".join(_chunked(tok, ids, cuts)) == full, (name, text, cuts)


class _Scheduler:
    """A plan scheduler that serves every request in one forward op per plan."""

    uses_execution_plans = True

    def __init__(self):
        self.pending = []

    def submit(self, states):
        self.pending.extend(state.rid for state in states)

    def next_plan(self):
        forward = [SimpleNamespace(request_ids=list(self.pending), num_extends=lambda: 0, input_lengths=[],
                                   extend_prefix_lens=[])] if self.pending else []
        return SimpleNamespace(cache=[], forward=forward)

    def advance_forward(self, *, finished_ids, **_):
        self.pending = [rid for rid in self.pending if rid not in finished_ids]

    def abort(self, rid):
        self.pending = [r for r in self.pending if r != rid]

    def finish(self, rid):
        self.abort(rid)


def test_the_stream_never_splits_a_character_across_two_blocks():
    tok = ByteLevel()
    ids = tok.encode("答案是：鱻")
    blocks = [ids[:4], ids[4:11], ids[11:]]      # both cuts inside a character
    steps = [ForwardStepResult(rid="a", token_ids=b, reserve_tokens=4) for b in blocks[:-1]]
    steps.append(ForwardStepResult(rid="a", token_ids=blocks[-1], finished=True, finish_reason="stop"))

    class Executor:
        async def execute_forward_plan(self, op, states_by_id):
            return [steps.pop(0)]

    engine = AsyncLLM(ServerArgs(max_num_seqs=2, max_model_len=256), Executor(), tokenizer=tok,
                      scheduler=_Scheduler())

    async def run():
        try:
            request = GenerateReqInput(input_ids=[1, 2], rid="a", sampling_params={"max_tokens": 64})
            return [o async for o in engine.generate_request(request)]
        finally:
            await engine.shutdown()

    out = asyncio.run(asyncio.wait_for(run(), timeout=5))
    assert [o.token_ids for o in out] == blocks
    assert "".join(o.text for o in out) == "答案是：鱻"
    assert not any("�" in o.text for o in out)

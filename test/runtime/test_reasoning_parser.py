"""--reasoning-parser gemma4: a chat answer's thinking apart from its content.

- The split is made on token ids (the channel markers are special tokens, which the detokenizer drops from the text):
  the tokens between <|channel> and <channel|> are the reasoning, the others the content.
- vLLM's gemma4 rules: the "thought" label is dropped; an output that starts with the label or closes a channel it
  never opened starts inside one; an unclosed channel is reasoning to its end; the reasoning's trailing whitespace is
  dropped.
- Chunked (streaming) parsing gives the same two texts as parsing the whole output, wherever the chunks are cut.
- The chat endpoint returns message.reasoning and message.content with the parser, and is unchanged without it."""

import json
from types import SimpleNamespace

import pytest

from fluxserve.backend.engine.io_struct import GenerateReqOutput
from fluxserve.backend.entrypoints.reasoning_parser import Gemma4ReasoningParser, make_reasoning_parser

START, END, TURN_END = 100, 101, 106


class CharTokenizer:
    """One token a character (id = 1000 + code point), with Gemma's three markers as special tokens."""

    special = {"<|channel>": START, "<channel|>": END, "<turn|>": TURN_END}
    unk_token_id = 3

    def convert_tokens_to_ids(self, token):
        return self.special.get(token, self.unk_token_id)

    def encode(self, text):
        ids, i = [], 0
        while i < len(text):
            for marker, token_id in self.special.items():
                if text.startswith(marker, i):
                    ids.append(token_id)
                    i += len(marker)
                    break
            else:
                ids.append(1000 + ord(text[i]))
                i += 1
        return ids

    def decode(self, ids, skip_special_tokens=True):
        names = {v: k for k, v in self.special.items()}
        return "".join(chr(t - 1000) if t >= 1000 else ("" if skip_special_tokens else names[t]) for t in ids)


TOK = CharTokenizer()
PARSER = Gemma4ReasoningParser(TOK)


def split(text):
    return PARSER.split(TOK.encode(text))


def test_a_channel_is_the_reasoning_and_the_rest_the_content():
    assert split("<|channel>thought\nAdd 2 and 3.<channel|>The answer is 5.") == ("Add 2 and 3.", "The answer is 5.")
    # the detokenizer alone glues the two (the markers are special tokens)
    assert TOK.decode(TOK.encode("<|channel>thought\nAdd.<channel|>5")) == "thought\nAdd.5"


def test_an_output_without_a_channel_is_all_content():
    assert split("The answer is 5.") == ("", "The answer is 5.")
    assert split("I thought\nso.") == ("", "I thought\nso.")       # the label only counts at the very start
    assert split("") == ("", "")


def test_a_missing_opening_marker():
    assert split("thought\nAdd.<channel|>5") == ("Add.", "5")
    assert split("Add.<channel|>5") == ("Add.", "5")                # a channel's end without its start
    assert split("thought\nAdd, and no end") == ("Add, and no end", "")


def test_an_unclosed_channel_is_reasoning_to_its_end():
    assert split("<|channel>thought\nStill thinking when the limit") == ("Still thinking when the limit", "")


def test_the_label_alone_is_no_reasoning():
    assert split("<|channel>thought\n<channel|>5") == ("", "5")
    assert split("<|channel>thought<channel|>5") == ("", "5")
    assert split("<|channel>though") == ("", "")                    # cut inside the label: still only the label
    assert split("<|channel>thoughtful<channel|>5") == ("thoughtful", "5")


def test_whitespace_at_the_reasoning_end_is_dropped_and_inside_it_kept():
    assert split("<|channel>thought\nline 1\n\nline 2\n \n<channel|>\n5\n") == ("line 1\n\nline 2", "\n5\n")


def test_content_around_a_channel_and_a_second_channel():
    assert split("Hi.<|channel>thought\nA.<channel|>B<|channel>C<channel|>D") == ("A.C", "Hi.BD")
    assert split("<|channel><|channel>thought\nA.<channel|><channel|>B") == ("A.", "B")     # repeated markers


def test_other_special_tokens_stay_out_of_both_parts():
    assert split("<|channel>thought\nA.<channel|>B<turn|>") == ("A.", "B")


@pytest.mark.parametrize("text", [
    "<|channel>thought\nline 1\n\nline 2 \n<channel|>\nThe answer is 5.",
    "thought\nAdd.\n<channel|>5",
    "Add.<channel|>5",
    "<|channel>thought\nno end \n",
    "<|channel>thought",
    "Plain answer, thought\nor not.",
    "Hi.<|channel>thought\nA. <channel|>B<|channel> C <channel|>D",
])
def test_chunks_give_the_whole_outputs_split(text):
    ids = TOK.encode(text)
    # every cut into two chunks, plus one token a chunk. A chunk's first-chunk rule looks at the first chunk only, so
    # an output without the opening marker needs its label (or the closing marker) in that chunk: cuts after it.
    need = 0
    if START not in ids and (END in ids or text.startswith("thought\n")):
        need = (ids.index(END) + 1) if not text.startswith("thought\n") else len("thought\n")
    whole = PARSER.split(ids)
    cuts = [[ids[:k], ids[k:]] for k in range(max(need, 1), len(ids) + 1)]
    if need <= 1:
        cuts.append([[t] for t in ids])
    for chunks in cuts:
        stream = PARSER.stream()
        reasoning = content = ""
        for index, chunk in enumerate(chunks):
            r, c = stream.feed(chunk, final=index == len(chunks) - 1)
            reasoning, content = reasoning + r, content + c
        assert (reasoning, content) == whole, chunks


def test_a_last_chunk_without_tokens_flushes():
    stream = PARSER.stream()
    assert stream.feed(TOK.encode("<|channel>thought\nA. ")) == ("A.", "")
    assert stream.feed(TOK.encode("B \n")) == (" B", "")           # the held blank is returned once reasoning follows
    assert stream.feed([], final=True) == ("", "")


def test_unknown_parsers_and_tokenizers_without_the_markers_are_refused():
    assert make_reasoning_parser(None, TOK) is None
    assert isinstance(make_reasoning_parser("gemma4", TOK), Gemma4ReasoningParser)
    with pytest.raises(ValueError, match="unknown"):
        make_reasoning_parser("gemma3", TOK)
    plain = SimpleNamespace(convert_tokens_to_ids=lambda token: 3, unk_token_id=3)
    with pytest.raises(ValueError, match=r"no <\|channel> token"):
        make_reasoning_parser("gemma4", plain)
    none = SimpleNamespace(convert_tokens_to_ids=lambda token: None)
    with pytest.raises(ValueError, match=r"no <\|channel> token"):
        make_reasoning_parser("gemma4", none)


def _app(chunks, reasoning_parser):
    pytest.importorskip("fastapi")
    from fluxserve.backend.entrypoints.http_server import create_app

    async def generate(req):
        for index, chunk in enumerate(chunks):
            yield GenerateReqOutput(rid="r", text=TOK.decode(chunk), token_ids=list(chunk),
                                    finish_reason="stop" if index == len(chunks) - 1 else None)

    server_args = SimpleNamespace(model_name="m", apply_template=False, reasoning_parser=reasoning_parser)
    return create_app(SimpleNamespace(server_args=server_args, tokenizer=TOK, generate_request=generate, dead=None))


CHUNKS = [TOK.encode("<|channel>thought\nAdd 2 "), TOK.encode("and 3.\n<channel|>The answer"), TOK.encode(" is 5.")]
BODY = {"messages": [{"role": "user", "content": "2+3?"}], "chat_template_kwargs": {"enable_thinking": True}}


def _message(chunks, reasoning_parser):
    from fastapi.testclient import TestClient

    response = TestClient(_app(chunks, reasoning_parser)).post("/v1/chat/completions", json=BODY)
    return response.json()["choices"][0]["message"]


def test_the_chat_endpoint_returns_reasoning_and_content():
    assert _message(CHUNKS, "gemma4") == {"role": "assistant", "content": "The answer is 5.",
                                          "reasoning": "Add 2 and 3."}
    # all thinking, no answer: the content is null
    thinking = [TOK.encode("<|channel>thought\nStill thinking")]
    assert _message(thinking, "gemma4") == {"role": "assistant", "content": None, "reasoning": "Still thinking"}
    # no thinking: the reasoning is null
    assert _message([TOK.encode("5.")], "gemma4") == {"role": "assistant", "content": "5.", "reasoning": None}


def test_the_chat_endpoint_without_a_parser_is_unchanged():
    assert _message(CHUNKS, None) == {"role": "assistant", "content": "thought\nAdd 2 and 3.\nThe answer is 5."}


def test_a_streamed_chat_carries_each_chunks_reasoning_and_content():
    from fastapi.testclient import TestClient

    response = TestClient(_app(CHUNKS, "gemma4")).post("/v1/chat/completions", json={**BODY, "stream": True})
    events = [json.loads(line[len("data: "):]) for line in response.text.splitlines()
              if line.startswith("data: {")]
    messages = [e["choices"][0]["message"] for e in events if e.get("object") == "chat.completion"]
    assert [(m["reasoning"], m["content"]) for m in messages] == [("Add 2", None), (" and 3.", "The answer"),
                                                                  (None, " is 5.")]
    assert "".join(m["reasoning"] or "" for m in messages) == "Add 2 and 3."
    assert "".join(m["content"] or "" for m in messages) == "The answer is 5."


def test_the_launch_flag():
    launch = pytest.importorskip("fluxserve.cli.launch")
    args = launch.build_parser().parse_args(["launch", "--model", "m", "--reasoning-parser", "gemma4"])
    assert args.reasoning_parser == "gemma4"
    assert launch.build_parser().parse_args(["launch", "--model", "m"]).reasoning_parser is None
    with pytest.raises(SystemExit):
        launch.build_parser().parse_args(["launch", "--model", "m", "--reasoning-parser", "qwen3"])

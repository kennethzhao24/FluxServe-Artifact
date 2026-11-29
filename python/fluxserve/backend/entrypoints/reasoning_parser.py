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

"""
    Reasoning parsers: a chat answer's thinking, split from its content (--reasoning-parser).

A model that thinks before it answers writes both into one output. With a reasoning parser the chat endpoint returns
them apart, the thinking as ``message.reasoning`` and the answer as ``message.content`` (the fields of vLLM's chat
completions, whose parser names are used here).

``gemma4`` (Gemma 4 and Diffusion-Gemma): the thinking is a channel,

    <|channel>thought
    ...thinking...<channel|>answer

and the request asks for it with ``chat_template_kwargs = {"enable_thinking": true}``. The two channel markers are
special tokens, which the server's detokenizer leaves out of the text, so the split is made on the output's token ids:
the tokens inside a channel are decoded as the reasoning and the others as the content, each part on its own. The
rules are those of vLLM's ``gemma4`` parser:

- the ``thought`` label and its newline at the start of the reasoning are dropped;
- an output that starts with that label, or that holds a channel's end without its start, is taken to start inside a
  channel (some checkpoints leave the opening marker out);
- a channel the output never closes (the token limit fell inside the thinking) is reasoning to its end, and the
  content is then empty;
- whitespace at the end of the reasoning is dropped.
"""

from __future__ import annotations

from fluxserve.backend.engine.detokenizer import IncrementalDetokenizer


class Gemma4ReasoningParser:
    """The ``gemma4`` parser of one server. ``stream()`` gives a request's state; ``split`` parses a whole output."""

    name = "gemma4"
    start_token = "<|channel>"
    end_token = "<channel|>"
    label = "thought\n"

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.start_id = self._token_id(tokenizer, self.start_token)
        self.end_id = self._token_id(tokenizer, self.end_token)

    @staticmethod
    def _token_id(tokenizer, token: str) -> int:
        token_id = tokenizer.convert_tokens_to_ids(token)
        if not isinstance(token_id, int) or token_id < 0 or token_id == getattr(tokenizer, "unk_token_id", None):
            raise ValueError(f"--reasoning-parser gemma4: the tokenizer has no {token} token")
        return token_id

    def stream(self) -> "Gemma4ReasoningStream":
        return Gemma4ReasoningStream(self)

    def split(self, token_ids) -> tuple[str, str]:
        """A whole output's (reasoning, content)."""
        return self.stream().feed(token_ids, final=True)


class Gemma4ReasoningStream:
    """One request's output, a chunk of tokens at a time: ``feed`` returns the reasoning text and the content text
    that the chunk adds. A chunk may end inside a character or inside the ``thought`` label; that text is returned
    with the chunk that completes it, or with the last chunk."""

    def __init__(self, parser: Gemma4ReasoningParser):
        self.parser = parser
        self.reasoning = IncrementalDetokenizer(parser.tokenizer)
        self.content = IncrementalDetokenizer(parser.tokenizer)
        self.in_channel = False
        self.started = False
        self.label_held: str | None = ""    # reasoning text that may still be the label; None once that is settled
        self.space_held = ""                # whitespace at the reasoning's end, returned only if more reasoning follows

    def feed(self, token_ids, *, final: bool = False) -> tuple[str, str]:
        parser = self.parser
        token_ids = [int(t) for t in token_ids]
        if not self.started and token_ids:
            self.started = True
            if parser.start_id not in token_ids:
                # no opening marker: a channel all the same when the output starts with the label or closes a channel
                text = parser.tokenizer.decode(token_ids, skip_special_tokens=True)
                self.in_channel = (parser.end_id in token_ids or text.startswith(parser.label)
                                   or text == parser.label.rstrip())
        reasoning, content = [], []
        run: list[int] = []

        def flush(close: bool):
            """The tokens since the last marker, decoded into the part they belong to."""
            if self.in_channel:
                reasoning.append(self._reasoning_text(self.reasoning.step(run, final=close), close))
            else:
                content.append(self.content.step(run, final=close))
            run.clear()

        for token in token_ids:
            if token == parser.start_id:
                if not self.in_channel:
                    flush(False)
                    self.in_channel = True
            elif token == parser.end_id:
                if self.in_channel:
                    flush(True)
                    self.in_channel = False
            else:
                run.append(token)
        flush(final)
        if final and self.in_channel:
            content.append(self.content.step([], final=True))
        elif final:
            reasoning.append(self._reasoning_text(self.reasoning.step([], final=True), True))
        return "".join(reasoning), "".join(content)

    def _reasoning_text(self, text: str, close: bool) -> str:
        """``text`` without the label at the reasoning's start and without whitespace at its end (``close``: the
        channel ends here)."""
        if self.label_held is not None:
            held = self.label_held + text
            label = self.parser.label
            if held.startswith(label):
                text, self.label_held = held[len(label):], None
            elif label.startswith(held):                # still the label's beginning: wait for the rest
                self.label_held = None if close else held
                text = ""
            else:
                text, self.label_held = held, None
        text = self.space_held + text
        kept = text.rstrip()
        self.space_held = "" if close else text[len(kept):]
        return kept


REASONING_PARSERS = {Gemma4ReasoningParser.name: Gemma4ReasoningParser}


def make_reasoning_parser(name: str | None, tokenizer):
    """The server's parser for --reasoning-parser ``name`` (None without one). Raises ValueError for an unknown name
    and for a tokenizer that lacks the parser's marker tokens."""
    if not name:
        return None
    if name not in REASONING_PARSERS:
        raise ValueError(f"--reasoning-parser {name}: unknown (known: {', '.join(sorted(REASONING_PARSERS))})")
    return REASONING_PARSERS[name](tokenizer)

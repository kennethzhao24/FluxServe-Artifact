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
    Incremental detokenization of a request's output.

A diffusion runner hands over a request's tokens a block (or a plan) at a time. A character that byte-level BPE or
byte fallback splits into several tokens can straddle two such chunks, and decoding each chunk on its own turns both
halves into U+FFFD. Decoding instead a window that ends at the new tokens, against the same window without them,
gives exactly the text the new tokens add (vLLM's ``detokenize_incrementally``, with its prefix and read offsets).
"""

from __future__ import annotations


class IncrementalDetokenizer:
    """One request's text, a chunk of tokens at a time.

    The window starts where the text emitted before the last chunk ended (the prefix offset), so it never starts
    inside a character: byte fallback decodes a run of byte tokens that is not valid UTF-8 as a whole into U+FFFD
    throughout, its complete characters included. Both decodes start at the same token, so whatever depends on the left
    context (a dropped leading space) is the same in both, and their difference is the text the new tokens add. Text
    that ends inside a character (U+FFFD) is held back until the tokens that complete it arrive, or until the request's
    last chunk, when everything left is returned as it decodes."""

    def __init__(self, tokenizer, *, skip_special_tokens: bool = True):
        self.tokenizer = tokenizer
        self.skip_special_tokens = skip_special_tokens
        self.token_ids: list[int] = []
        self.prefix_offset = 0              # where the window starts
        self.read_offset = 0                # tokens already turned into text

    def step(self, token_ids, *, final: bool = False) -> str:
        """The text that ``token_ids``, the request's next tokens, add to its output."""
        self.token_ids.extend(int(t) for t in token_ids)
        if self.read_offset >= len(self.token_ids) and not final:
            return ""
        decode = self.tokenizer.decode
        prefix_text = decode(self.token_ids[self.prefix_offset:self.read_offset],
                             skip_special_tokens=self.skip_special_tokens)
        new_text = decode(self.token_ids[self.prefix_offset:], skip_special_tokens=self.skip_special_tokens)
        if len(new_text) > len(prefix_text) and (final or not new_text.endswith("\ufffd")):
            self.prefix_offset, self.read_offset = self.read_offset, len(self.token_ids)
            return new_text[len(prefix_text):]
        return ""

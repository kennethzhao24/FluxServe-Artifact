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

"""Where an eager forward's host time goes, by Python function: FLUX_PREFILL_PROFILE=<prefix> runs cProfile around
Diffusion-Gemma's eager prefill forwards SKIP + 1 .. SKIP + COUNT (FLUX_PREFILL_PROFILE_SKIP, default 20, past the
warm-up; FLUX_PREFILL_PROFILE_COUNT, default 20) and writes <prefix>.prof (pstats) and <prefix>.txt (the functions by
cumulative and by own time). The forward is launched asynchronously, so the times are the host's work, the GPU's
only where the host waits for it. Off unless the variable is set."""

from __future__ import annotations

import cProfile
import io
import os
import pstats


class _PrefillProfile:
    def __init__(self, prefix: str, skip: int, count: int):
        self.prefix, self.skip, self.count = prefix, skip, count
        self.seen = 0
        self.profile = cProfile.Profile()
        self.done = False

    def __enter__(self):
        self.seen += 1
        self.active = not self.done and self.skip < self.seen <= self.skip + self.count
        if self.active:
            self.profile.enable()
        return self

    def __exit__(self, *exc):
        if self.active:
            self.profile.disable()
            if self.seen == self.skip + self.count:
                self.write()
        return False

    def write(self) -> None:
        self.done = True
        self.profile.dump_stats(self.prefix + ".prof")
        text = io.StringIO()
        stats = pstats.Stats(self.profile, stream=text)
        text.write(f"{self.count} eager prefill forwards (after {self.skip})\n\n== by cumulative time\n")
        stats.sort_stats("cumulative").print_stats(60)
        text.write("\n== by own time\n")
        stats.sort_stats("tottime").print_stats(40)
        with open(self.prefix + ".txt", "w", encoding="utf-8") as f:
            f.write(text.getvalue())


class _Off:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


_PROFILE = None


def prefill_profile():
    """The process's prefill profiler (a context manager around one eager prefill forward); a no-op when off."""
    global _PROFILE
    if _PROFILE is None:
        prefix = os.environ.get("FLUX_PREFILL_PROFILE")
        _PROFILE = (_PrefillProfile(prefix, int(os.environ.get("FLUX_PREFILL_PROFILE_SKIP", "20")),
                                    int(os.environ.get("FLUX_PREFILL_PROFILE_COUNT", "20")))
                    if prefix else _Off())
    return _PROFILE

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

"""Attention kernels of FluxServe on SM120: the E4M3 casts that the FP8 KV cache and the E4M3
attention paths use (``e4m3``), and FlashInfer's SM120 FP8 FMHA adapted to the engines' caches (``sm120_fp8``: NHD pages
in place, pages of 16-256 tokens, a sliding window, per-row causality in one launch, split KV with device ranges; see
flux-kernel/third_party/sm120_fp8.SOURCE.txt). FA4 (flash-attention's CuTe DSL tree with PRs #2980 and #2954) is vendored
next to this package as ``flash_attn.cute`` (flux-kernel/python/flash_attn; flux-kernel/third_party/flash_attn.SOURCE.txt)."""

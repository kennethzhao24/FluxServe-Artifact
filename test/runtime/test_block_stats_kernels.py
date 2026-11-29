"""The vocabulary passes of the block statistics (metrics/block_stats.py) in Triton's interpreter: a lane whose
logits so far are all -inf (a masked vocabulary, or a block of -inf at the start of a row) adds nothing, as in the
float32 torch pass, instead of exp(-inf - -inf) = NaN for the rest of the row."""

import os
import subprocess
import sys

import pytest

_INTERPRETER = r"""
import torch
from fluxserve.backend.metrics import block_stats as bs

V, BLOCK = 4096, 2048
gen = torch.Generator().manual_seed(0)
flat = torch.randn(3, V, generator=gen) * 3
flat[0, :BLOCK] = float("-inf")                 # every lane's first values are -inf
flat[1, ::2] = float("-inf")                    # half the vocabulary masked
active = torch.ones(3, dtype=torch.int32)
out = torch.zeros(3, 3)
arg = torch.zeros(3, dtype=torch.int32)
bs._vocab_pass_kernel[(3,)](flat, flat.stride(0), active, out, arg, V, BLOCK_V=BLOCK, num_warps=8)
big, s, t, ref_arg = bs._vocab_pass_torch(flat, torch.ones(3, dtype=torch.bool))
assert torch.isfinite(out).all(), out
assert torch.allclose(out[:, 0], big) and torch.allclose(out[:, 1], s, rtol=1e-5)
assert torch.allclose(out[:, 2], t, rtol=1e-4, atol=1e-4) and torch.equal(arg.long(), ref_arg)
moments = torch.zeros(3, 3)
bs._softmax_moments_kernel[(3,)](flat, flat.stride(0), active, moments, V, BLOCK_V=BLOCK, num_warps=8)
assert torch.allclose(moments, out, rtol=1e-5, atol=1e-4), (moments, out)
print("INTERPRETER OK")
"""


def test_a_lane_of_minus_infinity_adds_nothing_in_the_interpreter():
    pytest.importorskip("triton")
    env = dict(os.environ, TRITON_INTERPRET="1")
    done = subprocess.run([sys.executable, "-c", _INTERPRETER], capture_output=True, text=True, env=env, timeout=600)
    if "INTERPRETER OK" not in done.stdout and "only 0-dimensional arrays can be converted" in done.stderr:
        pytest.skip("this Triton interpreter cannot take a runtime loop bound under this NumPy")
    assert "INTERPRETER OK" in done.stdout, done.stderr[-2000:]

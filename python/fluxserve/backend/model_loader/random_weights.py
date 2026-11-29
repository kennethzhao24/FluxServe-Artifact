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

"""Random weights in a checkpoint's shapes (``--random-weights``; LLaDA2, the synthetic benchmark).

The checkpoint's tensor names, dtypes and shapes come from its safetensors headers (the files' first bytes only), or from
a manifest file when the model directory holds no weights: ``{"tensors": {name: [dtype, shape, file]}}``, which
``fluxserve bench_synthetic --prepare-model`` writes from the Hugging Face hub's safetensors metadata without downloading
the weights. Each tensor is drawn when the loader asks for it, from a generator seeded by its name, so that every rank
of a tensor- or expert-parallel group draws the same values; the loader keeps only its rank's experts, so a rank draws
only those. The values follow vLLM's dummy weights (uniform in [-1e-3, 1e-3], ``initialize_dummy_weights``), with the
norms' weights at 1 and biases at 0, so that activations stay finite through the layers and the NVFP4 conversion
(``--moe-fp4``). Everything after loading (fusing the experts, quantizing them, the KV cache) is unchanged."""

from __future__ import annotations

import json
import zlib
from pathlib import Path
from typing import Callable, Iterator

import torch

_STATE = {"enabled": False, "manifest": None}

_DTYPES = {
    "BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "F64": torch.float64,
    "I64": torch.int64, "I32": torch.int32, "I16": torch.int16, "I8": torch.int8, "U8": torch.uint8,
    "BOOL": torch.bool, "F8_E4M3": torch.float8_e4m3fn, "F8_E5M2": torch.float8_e5m2,
}


def set_random_weights(enabled: bool, manifest: str | None = None) -> None:
    """Process-wide, before the model is loaded (every rank sets it from its server args)."""
    _STATE["enabled"] = bool(enabled)
    _STATE["manifest"] = manifest


def random_weights_enabled() -> bool:
    return bool(_STATE["enabled"])


def tensor_manifest(model_dir, manifest: str | None = None) -> dict[str, tuple[str, list[int], str]]:
    """name -> (safetensors dtype, shape, shard file)."""
    manifest = manifest or _STATE["manifest"]
    if manifest:
        data = json.load(open(manifest))
        return {name: (v[0], [int(x) for x in v[1]], v[2] if len(v) > 2 else "") for name, v in data["tensors"].items()}
    model_dir = Path(model_dir)
    index = json.load(open(model_dir / "model.safetensors.index.json"))
    out = {}
    for shard in sorted(set(index["weight_map"].values())):
        path = model_dir / shard
        if not path.exists():
            raise FileNotFoundError(f"--random-weights: {path} is missing; pass --random-weights-manifest (fluxserve "
                                    "bench_synthetic --prepare-model writes one)")
        with open(path, "rb") as handle:
            length = int.from_bytes(handle.read(8), "little")
            header = json.loads(handle.read(length))
        header.pop("__metadata__", None)
        for name, info in header.items():
            out[name] = (info["dtype"], [int(x) for x in info["shape"]], shard)
    return out


def random_tensor(name: str, dtype: str, shape: list[int], seed: int = 0) -> torch.Tensor:
    torch_dtype = _DTYPES[dtype]
    if not torch_dtype.is_floating_point:
        return torch.zeros(shape, dtype=torch_dtype)
    base = name.rsplit(".", 1)[-1]
    if "norm" in name and base == "weight" and len(shape) == 1:
        return torch.ones(shape, dtype=torch_dtype)
    if base in ("bias", "expert_bias"):
        return torch.zeros(shape, dtype=torch_dtype)
    gen = torch.Generator().manual_seed((zlib.crc32(name.encode()) + 1_000_003 * int(seed)) & 0x7FFFFFFF)
    work = torch.float32 if torch_dtype in (torch.float8_e4m3fn, torch.float8_e5m2) else torch_dtype
    out = torch.empty(shape, dtype=work)
    out.uniform_(-1e-3, 1e-3, generator=gen)
    return out.to(torch_dtype)


def iter_random_shards(model_dir, keep: Callable[[str], bool] = lambda name: True, manifest: str | None = None,
                       seed: int = 0) -> Iterator[tuple[str, dict[str, torch.Tensor]]]:
    """(shard, {name: tensor}) as ``weight_utils.iter_safetensors_shards`` yields them, for the names ``keep`` takes."""
    by_shard: dict[str, list[str]] = {}
    tensors = tensor_manifest(model_dir, manifest)
    for name, (_, _, shard) in tensors.items():
        if keep(name):
            by_shard.setdefault(shard, []).append(name)
    for shard in sorted(by_shard):
        yield shard, {name: random_tensor(name, tensors[name][0], tensors[name][1], seed) for name in by_shard[shard]}

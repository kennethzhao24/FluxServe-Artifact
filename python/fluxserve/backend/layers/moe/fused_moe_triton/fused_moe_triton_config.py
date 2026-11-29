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

from __future__ import annotations

import functools
import json
import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import torch
import triton

from fluxserve.backend.utils.runtime_utils import get_device_capability, get_device_name, is_hip

logger = logging.getLogger(__name__)
_is_hip = is_hip()

# The tuned tables under configs/ are SGLang's (configs/README.md). They are
# read only with --moe-tuned-configs, so that a tree holding them still runs the engine
# under test with Triton's default tiles. SGLANG_MOE_CONFIG_DIR, as before, always names a directory.
_tuned_configs = False

# A GPU without a table of its own takes one of another GPU of the same architecture, in this order. The targets are
# H100 and GH200 (sm_90), B200 (sm_100) and the RTX PRO 6000 (sm_120). For an H100 the GH200's
# table comes first: its memory is the closer one (HBM3 at 4.0 TB/s, against 3.35 for the H100 SXM and 4.8 for the
# H200; datasheets).
_SAME_ARCH_DEVICES = {
    (9, 0): ("NVIDIA_GH200_120GB", "NVIDIA_H200"),
    (10, 0): ("NVIDIA_B200",),
    (12, 0): ("NVIDIA_RTX_PRO_6000_Blackwell_Server_Edition",),
}
# Table keys that are no kernel arguments: SGLang's USE_TMA (down entries: A and B through TMA) and our USE_TMA_B
# (B alone through TMA). fused_experts_impl pops them.
TMA_KEYS = ("USE_TMA", "USE_TMA_B")


def set_moe_tuned_configs(enabled: bool) -> None:
    global _tuned_configs
    _tuned_configs = bool(enabled)
    get_moe_configs.cache_clear()


def moe_tuned_configs_enabled() -> bool:
    return _tuned_configs or "SGLANG_MOE_CONFIG_DIR" in os.environ


def get_config_file_name(
    E: int,
    N: int,
    dtype: Optional[str],
    block_shape: Optional[int] = None,
    down_moe: bool = False,
    device_name: Optional[str] = None,
) -> str:
    device_name = (device_name or get_device_name()).replace(" ", "_")
    dtype_selector = "" if not dtype else f",dtype={dtype}"
    block_shape_selector = (
        "" if not block_shape or not all(block_shape) else f",block_shape={block_shape}"
    )
    # SGLang tunes the down projection separately and stores it with this suffix.
    down_moe_selector = "_down" if down_moe else ""
    return f"E={E},N={N},device_name={device_name}{dtype_selector}{block_shape_selector}{down_moe_selector}.json"


def _warn_default_config(message: str, config_file_path: str) -> None:
    if os.environ.get("FLUXSERVE_SUPPRESS_DEFAULT_MOE_CONFIG_WARNING", "").lower() not in {
        "1",
        "true",
        "yes",
        "on",
    }:
        logger.warning(message, config_file_path)


@functools.lru_cache
def get_moe_configs(
    E: int,
    N: int,
    dtype: Optional[str],
    block_n: Optional[int] = 0,
    block_k: Optional[int] = 0,
    down_moe: bool = False,
) -> Optional[Dict[int, Any]]:
    """
    Return optimized configurations for the fused MoE kernel.

    The return value will be a dictionary that maps an irregular grid of
    batch sizes to configurations of the fused_moe kernel. To evaluate the
    kernel on a given batch size bs, the closest batch size in the grid should
    be picked and the associated configuration chosen to invoke the kernel.
    With down_moe, the table of the second (down) GEMM; without one, the
    first GEMM's table is reused, as SGLang does.
    """
    json_file_name = get_config_file_name(E, N, dtype, [block_n, block_k], down_moe=down_moe)

    # We found that using the fused_moe_kernel config from Triton 3.1.0 with Triton 3.2.0 results in negative performance gains,
    # so we also include the Triton version as a key for finding the fused_moe_kernel config to achieve the best performance.
    config_dir = os.environ.get(
        "SGLANG_MOE_CONFIG_DIR", os.path.dirname(os.path.realpath(__file__))
    )
    configs_root = os.path.join(config_dir, "configs")
    triton_version = triton.__version__
    config_file_path = os.path.join(
        configs_root, f"triton_{triton_version.replace('.', '_')}", json_file_name
    )
    if not moe_tuned_configs_enabled():
        if not down_moe:
            _warn_default_config(
                "Using default MoE kernel config (tuned tables are off, --moe-tuned-configs). "
                "Performance might be sub-optimal! Table for this GPU: %s",
                config_file_path,
            )
        return None

    # This GPU's table, then another GPU's of the same architecture (configs/README.md).
    found = _find_table(configs_root, json_file_name, triton_version)
    if found is None:
        for other in _same_arch_devices():
            other_name = get_config_file_name(
                E, N, dtype, [block_n, block_k], down_moe=down_moe, device_name=other
            )
            found = _find_table(configs_root, other_name, triton_version)
            if found is not None:
                logger.warning(
                    "No MoE kernel config for this GPU (%s); using %s's, a GPU of the same architecture: %s",
                    get_device_name(), other, found[0],
                )
                break
    if found is not None:
        path, version = found
        if version != triton_version:
            logger.warning(
                f"Config file not found at {config_file_path}. Fallback to triton version {version} and use MoE kernel config from {path}. Performance might be sub-optimal!",
            )
        else:
            # Please note that although we find the config files, performance might still be suboptimal.
            # This is because the tuning environment might differ from your current environment.
            # For example, updating the Triton version might cause all old configs to become suboptimal.
            # To achieve the best performance, consider re-tuning the Triton fused MOE kernel in your environment.
            # For the tuning method, refer to: https://github.com/sgl-project/sglang/tree/main/benchmark/kernels/fused_moe_triton
            logger.info(f"Using MoE kernel config from {path}.")
        with open(path) as f:
            return {int(key): val for key, val in json.load(f).items()}

    if down_moe:
        up_configs = get_moe_configs(E, N, dtype, block_n, block_k, down_moe=False)
        if up_configs is not None:
            logger.warning(
                "Down MoE config file not found at %s; reusing the tuned up-projection config.",
                config_file_path,
            )
        return up_configs

    # If no optimized configuration is available, we will use the default
    # configuration
    _warn_default_config(
        "Using default MoE kernel config. Performance might be sub-optimal! "
        "Config file not found at %s, you can create them with https://github.com/sgl-project/sglang/tree/main/benchmark/kernels/fused_moe_triton",
        config_file_path,
    )
    return None


def _find_table(configs_root: str, json_file_name: str, triton_version: str) -> Optional[Tuple[str, str]]:
    """(path, Triton version) of a table: the running Triton version's, else another version's on disk,
    newest first (as in SGLang)."""
    versions = sorted(
        (
            d.removeprefix("triton_").replace("_", ".")
            for d in (os.listdir(configs_root) if os.path.isdir(configs_root) else [])
            if d.startswith("triton_")
        ),
        key=lambda v: tuple(int(x) for x in v.split(".")),
        reverse=True,
    )
    for version in [triton_version] + [v for v in versions if v != triton_version]:
        path = os.path.join(configs_root, f"triton_{version.replace('.', '_')}", json_file_name)
        if os.path.exists(path):
            return path, version
    return None


def _same_arch_devices() -> Tuple[str, ...]:
    """Device names whose tables this GPU may use (_SAME_ARCH_DEVICES), without its own."""
    try:
        capability = tuple(get_device_capability())
    except Exception:  # no GPU (CPU tests)
        return ()
    own = get_device_name().replace(" ", "_")
    return tuple(d for d in _SAME_ARCH_DEVICES.get(capability, ()) if d != own)


def get_default_config(
    M: int,
    E: int,
    N: int,
    K: int,
    topk: int,
    dtype: Optional[str],
    is_marlin: bool,
    block_shape: Optional[List[int]] = None,
) -> Dict[str, int]:
    if dtype == "fp8_w8a8":
        if block_shape is None:
            config = {
                "BLOCK_SIZE_M": 128,
                "BLOCK_SIZE_N": 256,
                "BLOCK_SIZE_K": 128,
                "GROUP_SIZE_M": 32,
                "num_warps": 8,
                "num_stages": 2 if _is_hip else 4,
            }
            if M <= E:
                config = {
                    "BLOCK_SIZE_M": 64,
                    "BLOCK_SIZE_N": 128,
                    "BLOCK_SIZE_K": 128,
                    "GROUP_SIZE_M": 1,
                    "num_warps": 4,
                    "num_stages": 2 if _is_hip else 4,
                }
        else:
            # Block-wise quant: BLOCK_SIZE_K must be divisible by block_shape[1]
            config = {
                "BLOCK_SIZE_M": 64,
                "BLOCK_SIZE_N": block_shape[0],
                "BLOCK_SIZE_K": block_shape[1],
                "GROUP_SIZE_M": 32,
                "num_warps": 4,
                "num_stages": 2 if _is_hip else 3,
            }
    else:
        config = {
            "BLOCK_SIZE_M": 64,
            "BLOCK_SIZE_N": 64,
            "BLOCK_SIZE_K": 32,
            "GROUP_SIZE_M": 8,
        }
        # A heuristic: fused marlin works faster with this config for small M
        if M <= E or (is_marlin and M <= 32):
            config = {
                "BLOCK_SIZE_M": 16,
                "BLOCK_SIZE_N": 32,
                "BLOCK_SIZE_K": 64,
                "GROUP_SIZE_M": 1,
            }
    return config


def try_get_optimal_moe_config(
    w1_shape: Tuple[int, ...],
    w2_shape: Tuple[int, ...],
    top_k: int,
    dtype: Optional[str],
    M: int,
    is_marlin: bool = False,
    block_shape: Optional[List[int]] = None,
    return_down_config: bool = False,
):
    """The kernel config for M tokens; with return_down_config, (config, down_config), where
    down_config is the second GEMM's from its own table, or None to reuse config (SGLang's
    try_get_optimal_moe_config). With return_down_config the entries keep their TMA keys (TMA_KEYS) for the
    caller to pop (fused_experts_impl); config never has SGLang's USE_TMA. The single config has none."""
    from fluxserve.backend.layers.moe.fused_moe_triton import get_config

    down_config = None
    override_config = get_config()
    if override_config:
        config = dict(override_config)
    else:
        # First try to load optimal config from the file
        E, _, N = w2_shape
        block_n = block_shape[0] if block_shape else 0
        block_k = block_shape[1] if block_shape else 0
        configs = get_moe_configs(E, N, dtype, block_n, block_k)

        if configs:
            # If an optimal configuration map has been found, look up the
            # optimal config
            config = _kernel_config(configs[min(configs.keys(), key=lambda x: abs(x - M))])
            # SGLang's USE_TMA is the down GEMM's only; USE_TMA_B stays for the caller.
            config.pop("USE_TMA", None)
        else:
            # Else use the default config
            config = get_default_config(
                M, E, N, w1_shape[2], top_k, dtype, is_marlin, block_shape
            )
        if return_down_config:
            down_configs = get_moe_configs(E, N, dtype, block_n, block_k, down_moe=True)
            if down_configs:
                down_config = _kernel_config(
                    down_configs[min(down_configs.keys(), key=lambda x: abs(x - M))]
                )
                # Both GEMMs share one moe_align_block_size sort, so the down GEMM takes
                # the first GEMM's BLOCK_SIZE_M (SGLang overrides it the same way).
                down_config["BLOCK_SIZE_M"] = config["BLOCK_SIZE_M"]
    if return_down_config:
        return config, down_config
    for key in TMA_KEYS:  # callers of the single config have no TMA variant
        config.pop(key, None)
    return config


def _kernel_config(entry: Dict[str, Any]) -> Dict[str, Any]:
    """A copy of a table entry, so that callers can pop keys (TMA_KEYS) without changing the cached table."""
    return dict(entry)


def get_config_dtype_str(
    dtype: torch.dtype,
    use_int8_w8a16: Optional[bool] = False,
    use_int4_w4a16: Optional[bool] = False,
    use_fp8_w8a8: Optional[bool] = False,
    use_int8_w8a8: Optional[bool] = False,
):
    if use_fp8_w8a8:
        return "fp8_w8a8"
    elif use_int8_w8a8:
        return "int8_w8a8"
    elif use_int4_w4a16:
        return "int4_w4a16"
    elif use_int8_w8a16:
        return "int8_w8a16"
    elif dtype == torch.float:
        # avoiding cases where kernel fails when float32 MoE
        # use fp16/bfloat16 configs
        return "float32"
    return None

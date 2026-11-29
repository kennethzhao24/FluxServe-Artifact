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

import torch.nn as nn


def get_model(
    *,
    model_config,
    device: str,
    quant_config=None,
    max_positions: int | None = None,
) -> nn.Module:
    """``max_positions``: the positions the server can reach; Diffusion-Gemma sizes its RoPE tables to it (at the
    config's 262,144 positions they take 768 MiB). The other models' tables are small and keep their config's."""
    from fluxserve.backend.model_loader.loader import (
        DefaultModelLoader,
        DiffusionGemmaModelLoader,
    )
    from fluxserve.backend.models.idlm import is_idlm_config, is_qwen3_config
    from fluxserve.backend.models.nemotron_diffusion import (
        is_nemotron_diffusion_config,
    )

    architectures = set(getattr(model_config, "architectures", ()) or ())
    is_diffusion_gemma = (
        "DiffusionGemmaForBlockDiffusion" in architectures
        or getattr(model_config, "model_type", None) == "diffusion_gemma"
    )
    if is_nemotron_diffusion_config(model_config):
        from fluxserve.backend.model_loader.loader import NemotronModelLoader

        loader = NemotronModelLoader()
    elif is_idlm_config(model_config) or is_qwen3_config(model_config):
        # Qwen3 is served only as the AR base of an I-DLM gated LoRA (R-ISD).
        from fluxserve.backend.model_loader.loader import IDLMModelLoader

        loader = IDLMModelLoader()
    elif is_diffusion_gemma:
        loader = DiffusionGemmaModelLoader()
    else:
        loader = DefaultModelLoader()
    model = loader.load_model(
        model_config=model_config,
        device=device,
        quant_config=quant_config,
        **({"max_positions": max_positions} if is_diffusion_gemma else {}),
    )
    # --moe-fp4: the experts in NVFP4 before the KV cache takes the memory they free; --moe-bf16-backend cutlass: the
    # BF16 experts on FlashInfer's CUTLASS MoE
    from fluxserve.backend.layers.moe.fp4_b12x import convert_model_moe_fp4, converts_experts

    if converts_experts():
        convert_model_moe_fp4(model)
    # --linear-fp8 w8a8: the linear layers in E4M3, likewise before the KV cache is sized
    from fluxserve.backend.layers.quantization.fp8_linear import convert_model_linear_fp8, converts_linears

    if converts_linears():
        convert_model_linear_fp8(model)
    return model


def __getattr__(name: str):
    if name == "DefaultModelLoader":
        from fluxserve.backend.model_loader.loader import DefaultModelLoader

        return DefaultModelLoader
    raise AttributeError(name)


__all__ = ["DefaultModelLoader", "get_model"]

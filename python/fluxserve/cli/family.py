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
    Model families: what a checkpoint is, and the arguments every command derives from it.

``fluxserve launch`` and ``fluxserve bench_offline`` normalize a checkpoint's arguments through this one module, so
their blocks, pages, canvases, templates and checks cannot drift apart: Diffusion-Gemma's block is its canvas,
Nemotron-Labs-Diffusion decodes its checkpoint's blocks, I-DLM its strided ISD, LLaDA2.x blocks of 64 by default.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from fluxserve.backend.model_loader.loader import (
    nemotron_decoding_ids,
    resolve_end_think_token_id,
)
from fluxserve.backend.models.idlm import (
    IDLM_DEFAULT_MASK_ID,
    check_idlm_architecture,
    check_idlm_config,
    check_idlm_context_limit,
    is_idlm_config,
    is_qwen3_config,
)
from fluxserve.backend.models.nemotron_diffusion import (
    check_nemotron_context_limit,
    is_nemotron_diffusion_config,
    nemotron_block_length,
)
from fluxserve.cli.common import normalize_attention_backend_args

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Family:
    """The model family of a checkpoint: Diffusion-Gemma, Nemotron-Labs-Diffusion, I-DLM, else LLaDA2.x."""

    gemma: bool = False
    nemotron: bool = False
    idlm: bool = False

    @property
    def other(self) -> bool:
        """Not LLaDA2.x: a family with its own runners, template and prefill."""
        return self.gemma or self.nemotron or self.idlm

    @property
    def name(self) -> str:
        """nemotron, idlm, gemma, else llada (``launch.context_margin``'s family)."""
        if self.nemotron:
            return "nemotron"
        if self.idlm:
            return "idlm"
        if self.gemma:
            return "gemma"
        return "llada"


def normalize_family(args, model_config, *, serve: bool) -> Family:
    """Normalize ``args`` for the checkpoint's family, as the server (``serve``) or bench_offline needs them: Gemma's
    canvas, backend and caches, Nemotron's and I-DLM's options and blocks, then the block every other family defaults
    to and FA4's page."""
    gemma = (normalize_diffusion_gemma_serve_args if serve else normalize_diffusion_gemma_args)(args, model_config)
    nemotron = normalize_nemotron_args(args, model_config)
    resolve_block_length(args, model_config)
    idlm = normalize_idlm_args(args, model_config)
    return Family(gemma=gemma, nemotron=nemotron, idlm=idlm)


def is_llada22(model_config) -> bool:
    """LLaDA2.2: the LLaDA2.x checkpoint whose config carries the Levenshtein editing tokens (delete, split)."""
    return getattr(model_config, "delete_token_id", None) is not None and \
        getattr(model_config, "split_token_id", None) is not None


def uses_checkpoint_template(args, model_config, other_family: bool) -> bool:
    """Whether chat requests are rendered by the checkpoint's chat template instead of LLaDA2.0's HUMAN / ASSISTANT
    format (prompt_utils.render_openai_messages): with --apply-template, for the other model families, and for
    LLaDA2.2, whose template writes user / assistant role tags and no default system prompt. LLaDA2.0 and 2.1 keep
    the LLaDA2.0 format. The server and bench_offline decide alike."""
    return bool(getattr(args, "apply_template", False) or other_family or is_llada22(model_config))


# --block-length's value when it is not given and the checkpoint names no block: LLaDA2.x's block on FA4 is its model
# cards' block_length (and LLaDA2.2's checkpoint block_size), 32. On FlashInfer LLaDA2.x keeps 64, the only block its
# decode CUDA graphs replay (a block of 32 would decode eagerly there). I-DLM's page, and the last resort for a
# canvas, is 64
LLADA_BLOCK_LENGTH = 32
DEFAULT_BLOCK_LENGTH = 64


def is_diffusion_gemma_config(model_config) -> bool:
    architectures = set(getattr(model_config, "architectures", ()) or ())
    return ("DiffusionGemmaForBlockDiffusion" in architectures
            or getattr(model_config, "model_type", None) == "diffusion_gemma")


def gemma_block_length(args, model_config) -> int:
    """Diffusion-Gemma's block is its canvas (--canvas-length, else the checkpoint's): its runner works in canvases
    whatever --block-length says, so the scheduler's pages and the policy's blocks take the canvas too. A
    --block-length that differs is replaced, with a warning."""
    canvas = int(getattr(args, "canvas_length", None) or getattr(model_config, "canvas_length", None)
                 or getattr(args, "block_length", None) or DEFAULT_BLOCK_LENGTH)
    given = getattr(args, "block_length", None)
    if given is not None and int(given) != canvas:
        logger.warning("Diffusion-Gemma: --block-length %d replaced by the canvas length %d",
                                            int(given), canvas)
    return canvas


def resolve_block_length(args, model_config) -> None:
    """--block-length when it was not given: Nemotron-Labs-Diffusion's checkpoint block, Diffusion-Gemma's canvas,
    I-DLM's 64, else LLaDA2.x's 32 on FA4 and 64 on FlashInfer. FA4's paged KV then takes the block as its page when
    --page-size was not given."""
    if getattr(args, "block_length", None) is None:
        if is_diffusion_gemma_config(model_config):
            args.block_length = gemma_block_length(args, model_config)
        elif is_nemotron_diffusion_config(model_config):
            args.block_length = int(nemotron_block_length(model_config, None))
        elif is_idlm_config(model_config):
            args.block_length = DEFAULT_BLOCK_LENGTH
        elif getattr(args, "attention_backend", None) == "fa4":
            args.block_length = LLADA_BLOCK_LENGTH
        else:
            args.block_length = DEFAULT_BLOCK_LENGTH
    if getattr(args, "attention_backend", None) == "fa4" and getattr(args, "page_size", None) is None:
        args.page_size = int(args.block_length)


def _check_gemma_graphs(args) -> None:
    if args.use_cuda_graph or args.use_prefill_cuda_graph:
        raise ValueError(
            "Diffusion-Gemma supports decode CUDA graphs only; use "
            "--use-decode-cuda-graph."
        )


def normalize_diffusion_gemma_serve_args(args, model_config) -> bool:
    if not is_diffusion_gemma_config(model_config):
        return False
    if args.attention_backend == "fa4":
        raise ValueError("attention_backend='fa4' currently supports LLaDA 2.x only")
    if args.canvas_length is not None and int(args.canvas_length) <= 0:
        raise ValueError("--canvas-length must be positive")
    args.block_length = gemma_block_length(args, model_config)
    _check_gemma_graphs(args)
    if args.use_decode_cuda_graph:
        if not getattr(args, "attention_backend_explicit", False):
            args.attention_backend = "flashinfer"
        if not (
            args.attention_backend == "flashinfer"
            and args.flashinfer_prefill_mode == "paged"
            and args.flashinfer_cache_mode == "paged"
            and args.kv_cache_layout == "paged"
        ):
            raise ValueError(
                "Diffusion-Gemma decode CUDA graphs require FlashInfer paged "
                "prefill, paged cache mode, and paged KV layout."
            )
    elif not getattr(args, "attention_backend_explicit", False):
        args.attention_backend = "sdpa"
        normalize_attention_backend_args(args)
    return True


def normalize_diffusion_gemma_args(args, model_config) -> bool:
    if not is_diffusion_gemma_config(model_config):
        return False
    canvas_length = gemma_block_length(args, model_config)
    args.canvas_length = int(canvas_length)
    args.block_length = int(canvas_length)
    if not getattr(args, "attention_backend_explicit", False):
        args.attention_backend = "sdpa"
        normalize_attention_backend_args(args)
    if args.attention_backend == "fa4":
        raise ValueError("attention_backend='fa4' currently supports LLaDA 2.x only")
    if args.attention_backend != "flashinfer":
        args.kv_cache_layout = "dense"
        args.flashinfer_cache_mode = "dense"
        args.flashinfer_prefill_mode = "dense"
    _check_gemma_graphs(args)
    return True


# Selected through the existing --parallel-decoding flag rather than a new
# one; Nemotron overrides init_decoder, so the shared decoder factory never
# sees these values.
SELF_SPECULATION = "self_speculation"
NEMOTRON_DECODING_MODES = ("threshold", SELF_SPECULATION)


def apply_nemotron_runner_config(runner_config, model_config, args=None) -> None:
    """Point a ``RunnerConfig`` at this checkpoint's ids and options.

    ``RunnerConfig`` defaults to LLaDA's mask and EOS ids, which are outside
    this model's 131072-entry vocabulary. Both the primary id and the tuple are
    set so the shared decoder factory's ordering rule stays untouched.

    Thinking-budget settings are attached here rather than added to the shared
    schema; runners read them with ``getattr`` defaults, so a config built
    without them runs without a thinking budget.
    """
    ids = nemotron_decoding_ids(model_config)
    runner_config.mask_id = ids["mask_id"]
    runner_config.eos_id = ids["eos_id"]
    runner_config.eos_ids = ids["eos_ids"]
    runner_config.max_thinking_tokens = getattr(args, "max_thinking_tokens", None)
    runner_config.end_think_token_id = getattr(args, "end_think_token_id", None)
    runner_config.temperature = getattr(args, "temperature", 0.0)
    runner_config.seed = getattr(args, "seed", None)
    runner_config.nemotron_prefill_chunk_size = getattr(args, "nemotron_prefill_chunk_size", 1024)
    runner_config.nemotron_prefill_token_budget = getattr(args, "nemotron_prefill_token_budget", 8192)


def _check_paged_kv(args, model: str, backend: str, *, layout_default: str) -> None:
    """A paged backend ("fa4" or "flashinfer") of Nemotron-Labs-Diffusion or I-DLM: --kv-cache-layout paged (absent from
    ``args``: ``layout_default``), and for FlashInfer its cache and prefill modes paged too."""
    if getattr(args, "kv_cache_layout", layout_default) != "paged":
        raise ValueError(f"{model} {backend.upper()} serving requires --kv-cache-layout paged")
    if backend == "flashinfer":
        for name in ("flashinfer_cache_mode", "flashinfer_prefill_mode"):
            if getattr(args, name, "paged") != "paged":
                raise ValueError(f"{model} FlashInfer requires --{name.replace('_', '-')} paged")


def normalize_nemotron_args(args, model_config) -> bool:
    """Validate and default Nemotron-only serving arguments.

    Returns ``True`` when the checkpoint is a Nemotron one, so callers can use
    it as the dispatch predicate. Shared by the server and the offline bench so
    the two cannot drift apart.
    """
    if not is_nemotron_diffusion_config(model_config):
        return False

    from fluxserve.backend.execution.decoders.nemotron import validate_sampling_params

    validate_sampling_params({"temperature": getattr(args, "temperature", 0.0),
                              "seed": getattr(args, "seed", None)})
    if int(getattr(args, "nemotron_prefill_chunk_size", 1024)) <= 0:
        raise ValueError("--nemotron-prefill-chunk-size must be positive")

    backend = getattr(args, "attention_backend", "sdpa")
    if backend not in ("sdpa", "fa4", "flashinfer"):
        raise ValueError(
            "Nemotron-Labs-Diffusion supports attention_backend 'sdpa' "
            f"(dense), 'fa4' or 'flashinfer' (paged); got {backend!r}."
        )
    if backend in ("fa4", "flashinfer"):
        _check_paged_kv(args, "Nemotron", backend, layout_default="dense")
    elif hasattr(args, "kv_cache_layout"):
        # `--kv-cache-layout` defaults to paged, but the dense runner owns a
        # preallocated buffer and ignores the paged manager entirely. Normalize
        # it so the resolved configuration describes what actually runs instead
        # of advertising a cache the model never touches.
        args.kv_cache_layout = "dense"
    if getattr(args, "use_prefill_cuda_graph", False):
        raise ValueError(
            "Nemotron prefill is a single variable-length causal forward and "
            "is not captured; use --use-decode-cuda-graph."
        )
    wants_graph = getattr(args, "use_cuda_graph", False) or getattr(
        args, "use_decode_cuda_graph", False
    )
    if wants_graph and backend not in ("fa4", "flashinfer"):
        raise ValueError(
            "Nemotron decode CUDA graphs exist only on the paged FA4 or "
            "FlashInfer paths; use --attention-backend fa4 or flashinfer with "
            "--kv-cache-layout paged."
        )
    if getattr(args, "scheduler_policy", "") == "paged" and backend not in ("fa4", "flashinfer"):
        raise ValueError(
            "Nemotron continuously scheduled paged serving requires "
            "--attention-backend fa4 or flashinfer with --kv-cache-layout paged."
        )
    decoding = getattr(args, "parallel_decoding", "threshold")
    if decoding not in NEMOTRON_DECODING_MODES:
        raise ValueError(
            "Nemotron supports --parallel-decoding "
            f"{' or '.join(sorted(NEMOTRON_DECODING_MODES))}; got {decoding!r}."
        )
    if (
        decoding == SELF_SPECULATION
        and getattr(args, "scheduler_policy", "") == "paged"
        and backend not in ("fa4", "flashinfer")
    ):
        raise ValueError(
            "Continuously scheduled self-speculation requires paged FA4 or FlashInfer; "
            "the dense runner serves one request at a time."
        )

    block_length = nemotron_block_length(
        model_config, getattr(args, "block_length", None)
    )
    model_block = int(getattr(model_config, "block_size", 0) or 0)
    if model_block and block_length % model_block:
        raise ValueError(
            f"--block-length ({block_length}) must be a multiple of the "
            f"checkpoint's block_size ({model_block})"
        )
    args.block_length = block_length

    max_length = int(getattr(args, "max_model_len", 0) or 0)
    if max_length:
        check_nemotron_context_limit(max_length, model_config)

    budget = getattr(args, "max_thinking_tokens", None)
    if budget is not None:
        if int(budget) < 0:
            raise ValueError(
                f"--max-thinking-tokens must be non-negative, got {budget}"
            )
        marker = getattr(args, "end_think_token_id", None)
        if marker is None:
            marker = resolve_end_think_token_id(model_config)
        if marker is None:
            raise ValueError(
                "--max-thinking-tokens needs an end-of-thinking token; this "
                "checkpoint declares no '</think>', so pass "
                "--end-think-token-id explicitly"
            )
        if not 0 <= int(marker) < int(model_config.vocab_size):
            raise ValueError(
                f"--end-think-token-id {marker} is outside vocab_size="
                f"{int(model_config.vocab_size)}"
            )
        args.end_think_token_id = int(marker)
    elif getattr(args, "end_think_token_id", None) is not None:
        raise ValueError(
            "--end-think-token-id has no effect without --max-thinking-tokens"
        )
    return True


# I-DLM decodes with Introspective Strided Decoding only. The flag's parser
# default belongs to LLaDA, so an I-DLM checkpoint treats it as unset.
ISD = "isd"


def apply_idlm_runner_config(runner_config, model_config, args=None) -> None:
    """Point a ``RunnerConfig`` at this checkpoint's ids and ISD options.

    As for Nemotron, the I-DLM settings are attached rather than added to the
    shared schema, and runners read them with ``getattr`` defaults.
    """
    from fluxserve.backend.execution.runners.idlm.fa4 import DEFAULT_GEN_BLOCK_SIZE

    mask_id = getattr(args, "idlm_mask_id", None)
    runner_config.mask_id = int(model_config.mask_token_id if mask_id is None else mask_id)
    eos_ids = tuple(getattr(runner_config, "eos_ids", ()) or ())
    if not eos_ids:
        raw = getattr(model_config, "eos_token_id", None)
        eos_ids = (raw,) if isinstance(raw, int) else tuple(raw or ())
    if not eos_ids:
        raise ValueError("I-DLM checkpoint declares no EOS token id")
    vocab_size = int(model_config.vocab_size)
    for value in eos_ids:
        if not 0 <= int(value) < vocab_size:
            raise ValueError(f"I-DLM EOS id {value} is outside vocab_size={vocab_size}")
    runner_config.eos_ids = tuple(int(value) for value in eos_ids)
    runner_config.eos_id = runner_config.eos_ids[0]
    gen_block_size = getattr(args, "idlm_gen_block_size", None)
    runner_config.idlm_gen_block_size = int(
        DEFAULT_GEN_BLOCK_SIZE if gen_block_size is None else gen_block_size
    )
    runner_config.temperature = getattr(args, "temperature", 0.0)
    runner_config.seed = getattr(args, "seed", None)
    runner_config.top_k = getattr(args, "top_k", -1)
    runner_config.top_p = getattr(args, "top_p", 1.0)
    runner_config.nemotron_prefill_chunk_size = getattr(args, "nemotron_prefill_chunk_size", 1024)


def normalize_idlm_args(args, model_config) -> bool:
    """Validate and default I-DLM-only serving arguments.

    Returns ``True`` when the checkpoint is an I-DLM one, or a Qwen3 base for
    the gated LoRA (``--idlm-lora``, R-ISD). Shared by the server and the
    offline bench, like :func:`normalize_nemotron_args`.
    """
    lora = getattr(args, "idlm_lora", None)
    if is_idlm_config(model_config):
        check_idlm_config(model_config)
    elif is_qwen3_config(model_config):
        if not lora:
            raise ValueError(
                "FluxServe serves a Qwen3 checkpoint only as the AR base of an "
                "I-DLM gated LoRA (R-ISD); pass --idlm-lora"
            )
        check_idlm_architecture(model_config)
    else:
        if lora:
            raise ValueError("--idlm-lora needs an I-DLM or Qwen3 base checkpoint")
        return False
    vocab_size = int(model_config.vocab_size)
    config_mask = getattr(model_config, "mask_token_id", None)
    if lora:
        from fluxserve.backend.model_loader.loader import idlm_lora_mask_id

        if int(getattr(args, "tp_size", 1) or 1) != 1:
            raise ValueError("--idlm-lora supports --tp-size 1 only")
        mask_id = idlm_lora_mask_id(lora)
        if mask_id is None:
            mask_id = IDLM_DEFAULT_MASK_ID if config_mask is None else int(config_mask)
        if config_mask is not None and int(config_mask) != int(mask_id):
            raise ValueError(
                f"the adapter's MASK id {mask_id} differs from the checkpoint's "
                f"mask_token_id {config_mask}"
            )
        if not 0 <= int(mask_id) < vocab_size:
            raise ValueError(f"MASK id {mask_id} is outside vocab_size={vocab_size}")
        args.idlm_mask_id = int(mask_id)
    else:
        args.idlm_mask_id = int(config_mask)

    from fluxserve.backend.execution.decoders.idlm import validate_sampling_params
    from fluxserve.backend.execution.runners.idlm.fa4 import DEFAULT_GEN_BLOCK_SIZE

    validate_sampling_params({
        "temperature": getattr(args, "temperature", 0.0),
        "seed": getattr(args, "seed", None),
        "top_k": getattr(args, "top_k", -1),
        "top_p": getattr(args, "top_p", 1.0),
    })
    if int(getattr(args, "nemotron_prefill_chunk_size", 1024)) <= 0:
        raise ValueError("--nemotron-prefill-chunk-size must be positive")

    backend = getattr(args, "attention_backend", "flashinfer")
    if backend not in ("fa4", "flashinfer"):
        raise ValueError(
            "I-DLM serves on paged attention only: use --attention-backend fa4 "
            f"or flashinfer with --kv-cache-layout paged; got {backend!r}."
        )
    _check_paged_kv(args, "I-DLM", backend, layout_default="paged")
    if getattr(args, "use_prefill_cuda_graph", False) or getattr(args, "use_cuda_graph", False):
        raise ValueError(
            "I-DLM prefill is a single variable-length causal forward and is "
            "not captured; use --use-decode-cuda-graph."
        )

    decoding = getattr(args, "parallel_decoding", ISD)
    if not getattr(args, "parallel_decoding_explicit", False):
        decoding = ISD
    if decoding != ISD:
        raise ValueError(
            f"I-DLM supports --parallel-decoding {ISD}; got {decoding!r}."
        )
    args.parallel_decoding = ISD

    gen_block_size = getattr(args, "idlm_gen_block_size", None)
    gen_block_size = DEFAULT_GEN_BLOCK_SIZE if gen_block_size is None else int(gen_block_size)
    if gen_block_size < 1:
        raise ValueError(f"--idlm-gen-block-size must be >= 1, got {gen_block_size}")
    args.idlm_gen_block_size = gen_block_size
    width = 2 * gen_block_size - 1
    page_size = int(getattr(args, "page_size", None) or args.block_length)
    if page_size % 16:
        raise ValueError(f"I-DLM paged page_size must be a multiple of 16, got {page_size}")
    if width > page_size:
        raise ValueError(
            f"--idlm-gen-block-size {gen_block_size} needs a {width}-token "
            f"forward, wider than page_size={page_size}"
        )

    if getattr(args, "max_thinking_tokens", None) is not None or getattr(
        args, "end_think_token_id", None
    ) is not None:
        raise ValueError("I-DLM does not support --max-thinking-tokens yet")

    max_length = int(getattr(args, "max_model_len", 0) or 0)
    if max_length:
        check_idlm_context_limit(max_length, model_config)
    return True

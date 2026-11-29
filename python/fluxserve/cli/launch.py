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

import argparse
import asyncio
import logging
import os
import sys

import torch
from transformers import AutoConfig, AutoTokenizer

from fluxserve.backend.distributed.launch import (
    destroy_distributed,
    initialize_distributed,
    launch_local_workers,
    reject_external_distributed_launch,
    should_launch_local_workers,
)
from fluxserve.backend.engine import AsyncLLM
from fluxserve.backend.engine.distributed_executor import DistributedGenerationExecutor
from fluxserve.backend.engine.executor import BlockDiffusionExecutor
from fluxserve.backend.engine.scheduler_adapter import (
    PagedSchedulerAdapter,
    PolicySchedulerAdapter,
    TokenVectorizer,
    full_input_embedding_table,
)
from fluxserve.backend.entrypoints.http_server import run
from fluxserve.backend.entrypoints.reasoning_parser import REASONING_PARSERS, make_reasoning_parser
from fluxserve.backend.execution.decoders.common import resolve_checkpoint_eos_ids
from fluxserve.backend.execution.forward_batch_info import RunnerConfig
from fluxserve.backend.execution.runners import (
    BlockDiffusionRunner,
    DiffusionGemmaFlashInferRunner,
    DiffusionGemmaRunner,
    FA4DiffusionRunner,
    FlashInferDiffusionRunner,
    NemotronSelfSpecPagedRunner,
    NemotronSelfSpecRunner,
    get_idlm_runner,
    get_nemotron_runner,
)
from fluxserve.backend.layers.dp_attention import initialize_dp_attention
from fluxserve.backend.layers.moe.utils import initialize_moe_config
from fluxserve.backend.utils.runtime_utils import (
    profile_paged_kv_pages,
    require_nvidia_cuda,
)
from flux_policy.policy import (
    RequestPolicy, load_oracle, load_prior_base, load_prior_table, load_profile, load_session_profile, load_session_rounds,
    parse_aging,
    parse_boost, parse_context_cost, parse_prefill_cost, parse_row_contention)
from fluxserve.backend.utils.server_args import ServerArgs
from fluxserve.cli.bench import add_bench_subparser
from fluxserve.cli.bench_synthetic import add_bench_synthetic_subparser
from fluxserve.cli.bench_offline import add_bench_offline_subparser
from fluxserve.cli.common import (
    StoreExplicit,
    StoreOrNone,
    configure_logging,
    default_cuda_graph_capture_batch_sizes,
    normalize_attention_backend_args,
    raise_open_file_limit,
    set_process_title,
)
from fluxserve.cli.config_file import expand_config_args
from fluxserve.cli.launch_checks import (  # noqa: F401  (the session check is re-exported)
    check_session_args as _check_session_args,
    fused_graph_rows,
    normalize_fp8_kernel,
    prefill_graph_sizes,
    validate,
)
from fluxserve.cli.family import (  # noqa: F401  (is_llada22 and the Gemma normalization are re-exported)
    apply_idlm_runner_config,
    apply_nemotron_runner_config,
    is_llada22,
    normalize_diffusion_gemma_serve_args,
    normalize_family,
    uses_checkpoint_template,
)

logger = logging.getLogger(__name__)


def request_policy_config(args, max_forward_batch: int) -> dict | None:
    """The request policy and the scheduler adapter's settings as the server resolved them, for the start-up banner
    (the server's and runner's configs do not hold them)."""
    if args.scheduler_policy != "paged":
        return None
    config = {
        "request_policy": args.request_policy or "native",
        "max_resident_requests": int(args.max_num_seqs),
        "max_forward_batch": int(max_forward_batch),
        "decode_plan_forwards": int(args.decode_plan_forwards),
        "decode_plan_lookahead": int(args.decode_plan_lookahead),
        "decode_plan_forwards_idle": int(args.decode_plan_forwards_idle),
        "decode_plan_forwards_busy": int(args.decode_plan_forwards_busy),
        "decode_plan_busy_queue": int(args.decode_plan_busy_queue),
        "decode_plan_forwards_queued": int(args.decode_plan_forwards_queued),
        "decode_plan_forwards_prefill": int(args.decode_plan_forwards_prefill),
        "decode_plan_prefill_max": int(args.decode_plan_prefill_max),
        "decode_with_prefill": bool(args.scheduler_decode_with_prefill),
        "mixed_prefill_decode": bool(args.scheduler_mixed_prefill_decode),
        "block_boundary_rows": bool(args.block_boundary_rows),
        "kv_admission": args.kv_admission,
        "retract_by_priority": bool(args.retract_by_priority),
        "preempt_recompute": bool(args.preempt_recompute),
        "prefill_batch": int(args.prefill_batch),
        "prefill_batch_wait_ms": float(args.prefill_batch_wait_ms),
    }
    if args.kv_admission == "predictive":
        config.update(kv_admission_eps=float(args.kv_admission_eps), kv_admission_margin=int(args.kv_admission_margin))
    if args.request_policy is None:
        return config
    config.update(
        step_ms=None if args.policy_boost_step_ms is None else float(args.policy_boost_step_ms),
        profile=args.policy_profile, oracle=args.policy_oracle, prior=args.policy_prior,
        prior_table=args.policy_prior_table, prior_base=args.policy_prior_base, mask_profile=args.policy_mask_profile,
        first_block_first=bool(args.policy_first_block), aging=parse_aging(args.policy_aging),
        first_step_first=bool(args.policy_first_step), unmasked_factor=float(args.policy_unmasked_factor),
        boost=parse_boost(args.policy_boost), blend=bool(args.policy_blend), blend_weights=args.policy_blend_weights,
        estimate=args.policy_estimate, prefill_cost=parse_prefill_cost(args.policy_prefill_cost),
        context_cost=parse_context_cost(args.policy_context_cost),
        row_contention=parse_row_contention(args.policy_row_contention, max_forward_batch),
        block_tokens=int(args.block_length),
        policy_module=getattr(sys.modules.get("flux_policy.policy"), "__file__", None))
    if args.policy_estimate == "cvar":
        config["estimate_beta"] = float(args.policy_estimate_beta)
    if args.request_policy == "mlfq":
        config["mlfq_quantum"] = int(args.policy_mlfq_quantum)
    if args.policy_session is not None:
        config.update(session=args.policy_session, session_profile=args.policy_session_profile,
                      session_rounds=args.policy_session_rounds, session_round_ms=float(args.policy_session_round_ms))
    if float(args.policy_session_ttl) > 0:
        config["session_ttl_s"] = float(args.policy_session_ttl)
    return config


def _mask_vector_layer(args) -> int:
    """The layer whose mask vector the runner reports after a request's first denoising step (0: none): the session
    profile's (--policy-session srpt) or the mask profile's (--policy-mask-profile), read from the profile file."""
    from flux_policy.policy import profile_vector

    layer = 0
    if args.policy_session == "srpt":           # the runner reports each round's mask vector at the profile's layer
        kind, layer = profile_vector(args.policy_session_profile)
        if kind != "mask" or layer < 1:
            raise ValueError("--policy-session-profile needs mask vectors of a layer N >= 1")
    if args.policy_mask_profile:
        kind, layer = profile_vector(args.policy_mask_profile)
        if kind != "mask" or layer < 1:
            raise ValueError("--policy-mask-profile needs a profile built with --emb mask --emb-layer N, N >= 1")
    return layer


def _session_kwargs(args) -> dict:
    """RequestPolicy's session order from --policy-session*."""
    if args.policy_session is None:
        return {}
    model, prior = (load_session_profile(args.policy_session_profile) if args.policy_session_profile
                    else (None, 0.0))
    return dict(session=args.policy_session, session_model=model, session_prior=prior,
                session_rounds=load_session_rounds(args.policy_session_rounds) if args.policy_session_rounds else None,
                session_round_ms=float(args.policy_session_round_ms))


def _admission_vectors(args) -> bool:
    """Whether the scheduler adapter takes each request's admission vector from the input-embedding table: a
    --policy-profile with srpt, gittins or oracle, or with --kv-admission predictive."""
    return bool(args.policy_profile) and (args.request_policy not in (None, "fcfs", "mlfq", "spf")
                                          or args.kv_admission == "predictive")


def _request_policy(args, max_forward_batch: int, prior_eval, prior_calib):
    """The RequestPolicy of --request-policy and its --policy-* options, with their profiles and tables read
    (prior_eval, prior_calib: --policy-prior-table's estimates of the served and of the calibration requests)."""
    return RequestPolicy(
        args.request_policy,
        load_profile(args.policy_profile, priors=prior_calib)
        if args.policy_profile and args.request_policy not in ("mlfq", "spf") else None,
        aging=parse_aging(args.policy_aging),
        boost=parse_boost(args.policy_boost),
        **({} if args.policy_boost_step_ms is None
           else {"boost_step_ms": float(args.policy_boost_step_ms)}),
        oracle=load_oracle(args.policy_oracle) if args.policy_oracle else None,
        prior=args.policy_prior,
        first_block_first=args.policy_first_block,
        prior_base=load_prior_base(args.policy_prior_base),
        mlfq_quantum=args.policy_mlfq_quantum,
        model_mask=load_profile(args.policy_mask_profile) if args.policy_mask_profile else None,
        blend=bool(args.policy_blend),
        blend_fixed=(None if args.policy_blend_weights is None else
                     [float(w) for w in str(args.policy_blend_weights).split(",")]),
        prefill_cost=parse_prefill_cost(args.policy_prefill_cost),
        context_cost=parse_context_cost(args.policy_context_cost),
        block_tokens=int(args.block_length),
        prior_table=prior_eval,
        estimate=args.policy_estimate,
        estimate_beta=args.policy_estimate_beta,
        row_contention=parse_row_contention(args.policy_row_contention, max_forward_batch),
        first_step_first=bool(args.policy_first_step),
        unmasked_factor=float(args.policy_unmasked_factor),
        **_session_kwargs(args),
    )


# --help lists the launch flags by subject: (group title, option prefixes), the first match wins; the rest are the
# server's
_FLAG_GROUPS = (
    ("request policy", ("--request-policy", "--policy-", "--collect-block-stats", "--request-stats-file")),
    ("scheduling and plans", ("--max-num-seqs", "--max-forward-batch", "--scheduler-", "--decode-plan-",
                              "--block-boundary-rows", "--max-scheduled-tokens")),
    ("KV cache and memory", ("--kv-", "--enable-prefix-cache", "--retract-by-priority", "--preempt-",
                             "--gpu-memory-", "--page-size", "--gemma-paged-kv", "--gemma-window-",
                             "--gemma-kv-budget-pages")),
    ("kernels", ("--attention-backend", "--flashinfer-", "--fp8-", "--fa4-", "--fused-ops", "--moe-",
                 "--decode-fused-", "--decode-head-masked")),
    ("Diffusion-Gemma", ("--gemma-", "--canvas-length", "--max-denoising-steps")),
    ("Nemotron-Labs-Diffusion and I-DLM", ("--max-thinking-tokens", "--temperature", "--seed", "--top-k", "--top-p",
                                           "--idlm-", "--nemotron-", "--end-think-token-id")),
    ("LLaDA decoding", ("--parallel-decoding", "--threshold", "--low-threshold", "--editing-threshold",
                        "--max-post-steps", "--steps", "--max-steps-per-block", "--block-length")),
    ("parallelism", ("--tp-size", "--dp-size", "--ep-size", "--pp-size", "--enable-dp-attention",
                     "--distributed-backend", "--tp-allreduce")),
    ("CUDA graphs", ("--use-cuda-graph", "--use-prefill-cuda-graph", "--use-decode-cuda-graph", "--cuda-graph-")),
)


class _GroupedFlags:
    """``fluxserve launch``'s parser, whose flags go to the argument group of their subject; it parses as a plain
    parser does."""

    def __init__(self, parser: argparse.ArgumentParser):
        self.parser = parser
        self.groups = {title: parser.add_argument_group(title) for title, _ in _FLAG_GROUPS}

    def add_argument(self, *names, **kwargs):
        for title, prefixes in _FLAG_GROUPS:
            if any(name.startswith(prefix) for name in names for prefix in prefixes):
                return self.groups[title].add_argument(*names, **kwargs)
        return self.parser.add_argument(*names, **kwargs)

    def set_defaults(self, **kwargs) -> None:
        self.parser.set_defaults(**kwargs)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="fluxserve")
    sub = parser.add_subparsers(dest="command", required=True)

    launch = _GroupedFlags(sub.add_parser("launch", help='Launch the FluxServe server'))
    launch.add_argument(
        "--config",
        action="append",
        default=[],
        metavar="FILE",
        help="A YAML file of launch flags, each written without its dashes (max-num-seqs: 1024; true / false for a flag "
        "without a value, a list for several values), e.g. configs/llada2.0-mini.yaml. Several files apply in order; "
        "a flag on the command line replaces a file's value.",
    )
    launch.add_argument("--model", "--model-name", dest="model_name", required=True)
    launch.add_argument("--host", default="0.0.0.0")
    launch.add_argument("--port", type=int, default=8000)
    launch.add_argument(
        "--apply-template",
        action="store_true",
        help=(
            "Render chat requests with tokenizer.apply_chat_template(). Diffusion-Gemma, Nemotron-Labs-Diffusion, "
            "I-DLM and LLaDA2.2 always do; LLaDA2.0 and 2.1 otherwise use FluxServe's LLaDA-compatible renderer."
        ),
    )
    launch.add_argument(
        "--reasoning-parser",
        choices=sorted(REASONING_PARSERS),
        default=None,
        help=(
            "Split a chat answer's thinking from its content: /v1/chat/completions then returns the thinking as "
            "message.reasoning and the answer as message.content (vLLM's fields and parser names). gemma4: "
            "Diffusion-Gemma's <|channel>thought ... <channel|> channel, which a request turns on with "
            'chat_template_kwargs {"enable_thinking": true}. Default: none, the whole output is the content.'
        ),
    )
    launch.add_argument("--device", default="cuda", help='GPU device type')
    launch.add_argument("--max-model-len", type=int, default=2048)
    launch.add_argument(
        "--max-new-tokens",
        type=int,
        default=128,
        help="Output cap of a request that gives no max_tokens (and the offline runner's generation length).",
    )
    launch.add_argument("--prefilling-limit", type=int, default=128)
    launch.add_argument("--mini-batch-size", type=int, default=4)
    launch.add_argument(
        "--random-weights",
        action="store_true",
        help="Load random weights in the checkpoint's shapes instead of its values (LLaDA2; the synthetic benchmark). The "
        "shapes come from the model directory's safetensors headers, or from --random-weights-manifest when the "
        "directory holds no weights (fluxserve bench_synthetic --prepare-model writes one).",
    )
    launch.add_argument(
        "--random-weights-manifest",
        default=None,
        help="With --random-weights: a JSON manifest {\"tensors\": {name: [dtype, shape, file]}} of the checkpoint.",
    )
    launch.add_argument("--trust-remote-code", action=argparse.BooleanOptionalAction, default=True)
    launch.add_argument(
        "--process-name",
        default="fluxserve",
        help="Process title shown by ps/top for online serving.",
    )
    # request policy
    launch.add_argument(
        "--request-policy",
        choices=("fcfs", "srpt", "gittins", "oracle", "mlfq", "spf"),
        default=None,
        help="Request priority policy of the paged scheduler. Default: native FCFS "
        "without per-block statistics. mlfq is a baseline without a prediction (multi-level feedback queue); "
        "spf orders by the prompt's length (shortest prompt first).",
    )
    launch.add_argument(
        "--policy-profile",
        default=None,
        help="Calibration profile from flux-scheduler/tools/build_profile.py (needed by srpt and gittins).",
    )
    launch.add_argument(
        "--policy-mask-profile",
        default=None,
        help="With --request-policy srpt and --decode-plan-forwards: a second profile from "
        "flux-scheduler/tools/build_profile.py --emb mask --emb-layer 12. After a request's first denoising step the "
        "runner reports the mean of that layer over the step's mask positions, and the request is ranked by "
        "the neighbours of that vector instead of the admission vector. LLaDA with plans on FA4, Nemotron-Labs-Diffusion, "
        "Diffusion-Gemma's serving runner.",
    )
    launch.add_argument(
        "--policy-oracle",
        default=None,
        help="True per-block step table from flux-scheduler/tools/build_oracle.py (needed by oracle; evaluation only).",
    )
    launch.add_argument(
        "--policy-mlfq-quantum",
        type=int,
        default=64,
        help="First quantum of --request-policy mlfq in denoising forwards; the quanta double per queue.",
    )
    launch.add_argument(
        "--policy-prior",
        choices=("static", "grow"),
        default="static",
        help="Admission prior of srpt: static (calibration prompts only) or grow (completed requests join "
        "the retrieval base; kNN + ridge readout).",
    )
    launch.add_argument(
        "--policy-prior-base",
        default=None,
        help="With --policy-prior grow: .npz with arrays emb [n, d] and totals [n] of requests served "
        "earlier (warm start).",
    )
    launch.add_argument(
        "--policy-prior-table",
        default=None,
        help="srpt: JSON {\"eval\": {request id: estimated total forwards}, \"calib\": {calibration request id: "
        "out-of-fold estimate}} of an external predictor (e.g. DWS's trained predictor): a "
        "listed request's admission prior is the table's value instead of its prompt neighbours' (the mask vector, if "
        "given, still replaces it after the first forward), and the profile's calibration traces take the "
        "out-of-fold values, so that the retrieval and the blend are fitted on the same prior.",
    )
    launch.add_argument(
        "--policy-estimate",
        default="mean",
        choices=("mean", "gittins", "cvar"),
        help="srpt: how the neighbours' remaining forwards become the priority: their mean "
        "(FS), the Gittins index of their distribution (min over quanta D of E[min(X, D)] / P(X <= D)), or the mean "
        "plus --policy-estimate-beta times the mean of their upper 10%% (CVaR).",
    )
    launch.add_argument(
        "--policy-estimate-beta",
        type=float,
        default=0.3,
        help="--policy-estimate cvar: the weight of the upper tail's mean (default 0.3).",
    )
    launch.add_argument(
        "--policy-blend",
        action="store_true",
        help="srpt: after b blocks, weigh the prior estimate (prompt or mask vector) less the forwards spent and the "
        "retrieved estimate by 1 - w_b and w_b, with w_b chosen per block index (b >= 6 shared) on the profile's "
        "calibration traces: out-of-fold estimates, the grid weight with the highest Kendall tau.",
    )
    launch.add_argument(
        "--policy-blend-weights",
        default=None,
        help="srpt with --policy-blend: fix the weights instead of calibrating them, one value for every block "
        "boundary or up to six comma-separated values (b = 1..5, the last for every later boundary). 0 keeps the "
        "prior estimate less the forwards spent, i.e. no refresh at block boundaries.",
    )
    launch.add_argument(
        "--policy-boost-step-ms",
        type=float,
        default=None,
        help="delta: the time of one forward of a full batch divided by its rows, in ms, measured per model and "
        "workload. It converts estimated forwards into milliseconds and back: required with --policy-prefill-cost, "
        "--policy-context-cost and --policy-boost (without --policy-session, whose guard counts in rounds); "
        "no default.",
    )
    launch.add_argument(
        "--policy-prefill-cost",
        default=None,
        help="srpt / oracle, or spf with --policy-boost (its size for the guard): 'a,b': a waiting request also has its "
        "prefill to do, a * n + b * n * (p + n / 2) / 1000 "
        "ms for n prompt tokens the prefix cache does not hold after p it does, in forwards of one row of "
        "--policy-boost-step-ms each; dropped once the request is in a plan.",
    )
    launch.add_argument(
        "--policy-context-cost",
        default=None,
        help="srpt / oracle: B, ms per row-forward per 1000 tokens of context: a request's remaining forwards count "
        "1 + B * k / (1000 * --policy-boost-step-ms) forwards of one row each, k its context (prompt plus a block "
        "per finished block); fitted per workload from the plan timing.",
    )
    launch.add_argument(
        "--policy-row-contention",
        default=None,
        help="srpt / oracle with --policy-prefill-cost: 'theta,tau[,floor]': a request's priority is its prefill plus "
        "w times its remaining decode forwards, w = max(the share of recent plans with at least theta * "
        "--max-forward-batch rows, floor), weighted over time with time constant tau seconds (floor default 0.01). "
        "Free rows: shortest prefill first; full rows: the remaining work.",
    )
    launch.add_argument(
        "--policy-boost",
        default=None,
        metavar="C | gamma=G",
        help="Starvation guard for srpt / oracle: requests in order of arrival time minus gamma-Boost's boost of "
        "their estimated remaining work (arXiv 2404.08826). C: gamma = C / (estimated work in the system in "
        "seconds + 1), so the reordering window follows the queue (2 keeps the P99 near FCFS's, smaller values "
        "favour short requests more). gamma=G: a fixed gamma in 1/s. Excludes --policy-aging.",
    )
    launch.add_argument(
        "--policy-aging",
        default=None,
        metavar="RATE/PERIOD",
        help="DWS aging of positive priorities, e.g. 0.1/30: x0.9 per 30 s of sojourn.",
    )
    launch.add_argument(
        "--policy-first-block",
        action="store_true",
        help="A request that has not finished a block runs before every started request (first block first). "
        "New requests go in arrival order; with --policy-boost in the guard's order, which also orders admission.",
    )
    launch.add_argument(
        "--policy-first-step",
        action="store_true",
        help="srpt with --policy-mask-profile: a request in a plan runs its first denoising step before every other "
        "request, then is ranked by its mask vector (every resident compared on the mask estimate's scale).",
    )
    launch.add_argument(
        "--policy-unmasked-factor",
        type=float,
        default=1.0,
        help="srpt with --policy-mask-profile: the estimate of a request without its mask vector counts this many "
        "times (>= 1), so a new request passes a started one only when its estimate is that many times smaller.",
    )
    launch.add_argument(
        "--policy-session",
        choices=("fcfs", "plas", "srpt", "oracle"),
        default=None,
        help="with --request-policy fcfs: order agent rounds (request ids <session>/r<k>) by their session: fcfs = the "
        "session's start (Continuum), plas = its attained service, least first (Autellix), srpt = its estimated "
        "remaining rounds (--policy-session-profile; with --policy-boost the guard over sessions), oracle = the true "
        "remaining rounds (--policy-session-rounds).",
    )
    launch.add_argument(
        "--policy-session-profile",
        default=None,
        help="--policy-session srpt: the calibration rounds' mask vectors and their sessions' remaining rounds "
        "(flux-scheduler/tools/build_session_profile.py); its layer sets the runner's mask vector layer.",
    )
    launch.add_argument(
        "--policy-session-rounds",
        default=None,
        help="--policy-session oracle: {session: rounds} (flux-scheduler/tools/build_session_profile.py --rounds).",
    )
    launch.add_argument(
        "--policy-session-round-ms",
        type=float,
        default=98.0,
        help="--policy-session srpt / oracle: a round's work in ms of the whole server (the guard's unit; 1000 / the "
        "replay's capacity in rounds per second).",
    )
    launch.add_argument(
        "--policy-session-ttl",
        type=float,
        default=0.0,
        help="With --policy-session fcfs and --enable-prefix-cache: Continuum's time-to-live in seconds (its default "
        "2.0). When an agent round that is not its session's last finishes, the session's KV stays on the device for "
        "this long if the mean time of the tool it calls (the request's this_func_call), measured between the "
        "session's rounds, is at most this long; the next round of the session ends the pin. 0 (default): off.",
    )
    launch.add_argument(
        "--collect-block-stats",
        action="store_true",
        help="Collect per-block decode statistics even when the request policy does not need them "
        "(overhead measurement).",
    )
    launch.add_argument(
        "--request-stats-file",
        default=None,
        help="The synthetic benchmark (fluxserve bench_synthetic): write each finished request's block statistics (prompt "
        "and completion lengths, the forwards of every block, block end times) to this JSONL file. Collects the block "
        "statistics.",
    )
    # scheduling and plans; --decode-fuse-commit and --decode-fuse-rows extend the plans (--help lists these two with
    # the server's options)
    launch.add_argument(
        "--scheduler-policy",
        choices=("default", "paged"),
        default="default",
    )
    launch.add_argument(
        "--max-num-seqs",
        type=int,
        default=8,
        help="Requests resident at once (KV slots). With the paged scheduler this can exceed "
        "--max-forward-batch: a priority policy then keeps paused requests resident.",
    )
    launch.add_argument(
        "--max-forward-batch",
        type=int,
        default=None,
        help="Rows per forward plan (B_f; decode CUDA graph buckets go up to it). "
        "Defaults to --max-num-seqs.",
    )
    launch.add_argument("--max-scheduled-tokens", type=int, default=512)
    launch.add_argument("--scheduler-num-device-pages", type=int, default=0)
    launch.add_argument(
        "--scheduler-decode-with-prefill",
        action="store_true",
        help="Paged scheduler: a plan that prefills new requests also carries a full decode batch "
        "(prefill rows run in a forward of their own). Default: a plan with a prefill holds no decode "
        "of a started request.",
    )
    launch.add_argument(
        "--prefill-batch",
        type=int,
        default=0,
        help="Paged scheduler: new requests wait and go to the native scheduler together, once this many wait, the "
        "oldest has waited --prefill-batch-wait-ms, or fewer requests than forward rows are resident (0: at once). "
        "A prefill forward costs about the same for one prompt as for many.",
    )
    launch.add_argument(
        "--prefill-batch-wait-ms",
        type=float,
        default=200.0,
        help="With --prefill-batch: the longest a new request waits for the others (ms).",
    )
    launch.add_argument(
        "--scheduler-mixed-prefill-decode",
        action="store_true",
        help="Paged scheduler: the native mixed prefill / decode batches (enable_mixed_prefill_decode): "
        "started requests decode first and new requests take the rows that are left, so nothing is "
        "preempted. Control for --scheduler-decode-with-prefill.",
    )
    launch.add_argument(
        "--decode-plan-forwards",
        type=int,
        default=0,
        help="Paged runners (every model family): a plan is this many forwards long instead of one block per row. A row "
        "goes on with the next block of its request inside the plan and is paused mid-block when the plan "
        "ends. 1 = a scheduler round per forward: a freed row is refilled and an arrival "
        "admitted at the next forward. 0 = block-synchronous plans.",
    )
    launch.add_argument(
        "--decode-plan-lookahead",
        type=int,
        default=2,
        help="With --decode-plan-forwards: KV blocks reserved ahead for a request, i.e. how many blocks a "
        "row can run through in one plan.",
    )
    launch.add_argument(
        "--decode-plan-forwards-idle",
        type=int,
        default=0,
        help="With --decode-plan-forwards T (Diffusion-Gemma, Nemotron): a plan whose decode rows leave forward rows "
        "free (fewer than --max-forward-batch) runs this many forwards (more than T); a plan with every row taken runs "
        "T. With free rows no request waits for a row, so a longer plan delays no one and saves plan boundaries; with "
        "the rows full, a row freed inside a plan goes to a waiting request at the next boundary. 0 = every plan "
        "runs T.",
    )
    launch.add_argument(
        "--decode-plan-forwards-busy",
        type=int,
        default=0,
        help="With --decode-plan-forwards T (Diffusion-Gemma, Nemotron; one GPU a server): a plan with every forward "
        "row taken while at least --decode-plan-busy-queue requests wait outside it runs this many forwards (fewer than "
        "T), so that a row freed inside it goes to a waiting request sooner and the policy re-ranks more often. "
        "With --decode-plan-forwards-idle: free rows, full rows and a short queue, full rows and a long queue run "
        "T_idle, T and T_busy (e.g. 4, 2, 1). 0 = off.",
    )
    launch.add_argument(
        "--decode-plan-busy-queue",
        type=int,
        default=0,
        help="With --decode-plan-forwards-busy: the requests outside a full plan (waiting for a row or for their "
        "prefill) from which it runs T_busy forwards. 0 = --max-forward-batch.",
    )
    launch.add_argument(
        "--decode-plan-forwards-queued",
        type=int,
        default=0,
        help="With --decode-plan-forwards T (Diffusion-Gemma, Nemotron; one GPU a server): while more requests are "
        "live than --max-num-seqs, so that some wait for a resident place, every plan runs this many forwards (more "
        "than T). Each plan boundary then admits the few requests whose places freed, each admission an eager "
        "prefill; a longer plan admits them in fewer, larger prefills. It comes before --decode-plan-forwards-idle "
        "and -busy. 0 = off.",
    )
    launch.add_argument(
        "--decode-plan-forwards-prefill",
        type=int,
        default=0,
        help="With --decode-plan-forwards T and --scheduler-decode-with-prefill (Diffusion-Gemma, Nemotron): a plan "
        "that admits requests (prefill rows at the head of its operation) runs this many forwards (more than T). An "
        "admission is an eager prefill whose cost hardly depends on how many prompts it holds; after a longer plan the "
        "next one gathers the arrivals of more forwards. It comes after --decode-plan-forwards-queued and before "
        "-idle and -busy. 0 = off.",
    )
    launch.add_argument(
        "--decode-plan-prefill-max",
        type=int,
        default=0,
        help="With --decode-plan-forwards-prefill: only a plan that admits fewer than this many requests runs the "
        "longer length. A small admission means admissions are piecemeal (a few freed places, or sparse arrivals), "
        "and a longer plan lets the next one gather more; a large one is already a batch. 0 = any admission.",
    )
    launch.add_argument(
        "--block-boundary-rows",
        action="store_true",
        help="With --decode-plan-forwards and a --request-policy: preemption at block boundaries only. A request that "
        "a plan leaves inside a block keeps its row until that block ends, so with --max-num-seqs above "
        "--max-forward-batch the policy re-chooses rows only where blocks end or requests finish. Off: the policy "
        "re-chooses every row at every plan (intra-block preemption).",
    )
    launch.add_argument(
        "--decode-fuse-commit",
        action="store_true",
        help="With --decode-plan-forwards (LLaDA2.x on FA4, Diffusion-Gemma): the forward that commits a converged block "
        "(writes its KV from the final tokens) also runs the request's next block's first denoising step, as a second "
        "row of the request's KV slot, so a block's commit costs no forward of its own on the request's path. LLaDA2.1 "
        "and 2.2 take that step speculatively and drop it when the forward still edits the block. A request's last "
        "block, a block with an EOS, a next block without a KV page yet and a forward without a free row commit as "
        "before; so does a forward while a request with a forced block plan (bench_synthetic) holds a slot. Not for "
        "Nemotron-Labs-Diffusion, whose next block starts from a token sampled in the commit's forward.",
    )
    launch.add_argument(
        "--decode-fuse-rows",
        type=int,
        default=0,
        help="With --decode-fuse-commit: rows a forward may hold above --max-forward-batch for the next blocks' first "
        "steps, so that a full forward can carry them (LLaDA's decode graphs are captured up to --max-forward-batch "
        "plus these rows; Diffusion-Gemma's commit forwards run eagerly). 0: only a forward with free rows does.",
    )
    # KV cache and memory
    launch.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    launch.add_argument("--gpu-memory-safety-reserve", type=float, default=0.05)
    launch.add_argument(
        "--kv-cache-layout",
        choices=("dense", "paged"),
        default="paged",
    )
    launch.add_argument(
        "--kv-cache-dtype",
        choices=("auto", "fp8_e4m3"),
        default="auto",
        help="The paged KV cache: fp8_e4m3 stores K and V in E4M3 (scale 1, saturated at 448), twice the tokens per GiB. "
        "The FA4 path (LLaDA2.x, Nemotron, I-DLM) on SM120 runs every attention call in FP8 through flash-attention "
        "PR #2980 (vendored in flux-kernel/python/flash_attn), with the KV host tier too; Diffusion-Gemma's FlashInfer "
        "path keeps BF16 queries and FlashInfer's prefill reads the E4M3 pages. Changes outputs; check accuracy.",
    )
    launch.add_argument("--page-size", type=int, default=None)
    launch.add_argument(
        "--enable-prefix-cache",
        action="store_true",
        help="Paged scheduler, LLaDA2.x, page = block: reuse the KV pages of prompt blocks that a finished request "
        "left in the native radix cache (its device pages, and with --kv-host-pages the host pages it evicts them "
        "to). Only complete blocks are cached, and a block's KV is that of its final tokens.",
    )
    launch.add_argument(
        "--kv-admission",
        choices=["native", "predictive", "memory"],
        default="native",
        help="predictive (a request policy with --policy-profile): admit a waiting request only while the "
        "probability that the residents' KV footprints at their ends exceed the pool stays at most "
        "--kv-admission-eps, each footprint from the policy's kNN distribution of the remaining blocks. "
        "memory (paged scheduler, any policy): a new request waits outside the native "
        "scheduler, in arrival order or the request policy's, until the free device pages cover its prefill, its "
        "first block and one page per resident's next block, and no retracted request waits in the host tier "
        "(vLLM's and SGLang's order: preempted requests come back before new ones). "
        "native: the native scheduler's check of the first chunk.",
    )
    launch.add_argument("--kv-admission-eps", type=float, default=0.05)
    launch.add_argument("--kv-admission-margin", type=int, default=-1,
                        help="pages kept free for the next plan's new blocks (-1: the forward batch)")
    launch.add_argument(
        "--kv-host-pages",
        type=int,
        default=0,
        help="Paged scheduler with --kv-admission memory; LLaDA2.x and Nemotron on FA4, Diffusion-Gemma with "
        "--gemma-paged-kv: a host tier of N KV pages (pinned, the device layout). The native "
        "scheduler writes a request it cannot keep on the device back to host pages and loads it back later, "
        "instead of dropping it, and keeps evicted cache pages there; the engine runs the copies. "
        "0: no host tier.",
    )
    launch.add_argument(
        "--kv-host-keep-device",
        action="store_true",
        help="With --kv-host-pages: a finished request's pages stay on the device after their host copy is written "
        "(an inclusive two-tier cache), so a next request that extends them, such as an agent's next round, hits them "
        "on the device; evicting them later leaves the host copy to load back instead of a prefill. Default: the device "
        "copy is dropped once the host copy exists. Retracted requests leave the device either way.",
    )
    launch.add_argument(
        "--retract-by-priority",
        action="store_true",
        help="With --kv-host-pages or --preempt-recompute and a request policy (srpt, oracle, spf) or a session order: "
        "when the device pool "
        "is full, retract the request of the worst priority, the most tokens among equals, instead of the most "
        "tokens alone (vLLM's priority preemption, SGLang's --retraction-policy priority). "
        "Needs a flux_scheduler built with it.",
    )
    launch.add_argument(
        "--gemma-paged-kv",
        action="store_true",
        help="Diffusion-Gemma with the paged scheduler: the KV is a pool of --scheduler-num-device-pages pages "
        "(0: profiled from the memory, Gemma's bytes per page) that the native scheduler hands out by length, "
        "instead of max_model_len positions reserved per resident slot.",
    )
    launch.add_argument(
        "--preempt-recompute",
        action="store_true",
        help="With --gemma-paged-kv: a request the native scheduler drops when the page pool runs out is preempted "
        "instead of failed: it gives back its pages, keeps its open canvas, and comes back with its prompt and "
        "committed canvases as one prefill.",
    )
    launch.add_argument(
        "--preempt-discard-canvas",
        action="store_true",
        help="With --preempt-recompute, an ablation: a preempted request also loses its open canvas and draws a new "
        "one on return, as vLLM's Diffusion-Gemma does.",
    )
    launch.add_argument(
        "--gemma-window-kv",
        action="store_true",
        help="Diffusion-Gemma with --gemma-paged-kv: the sliding-window layers keep only their window (the last W - 1 "
        "positions before a forward's queries), in a pool of their own held by request; the scheduler's pages hold the "
        "full layers alone, so a long request takes about a tenth of the KV.",
    )
    launch.add_argument(
        "--gemma-window-pages",
        type=int,
        default=0,
        help="With --gemma-window-kv: the window pool's pages (0: every slot's window and canvas, ceil((W - 1 + "
        "canvas) / page) + 1 pages each, and a step's prefill chunks, the step budget in pages).",
    )
    launch.add_argument(
        "--gemma-window-host-pages",
        type=int,
        default=0,
        help="With --gemma-window-kv: host pages for the window pool, where the window of a request without a slot "
        "waits while the pool is short (0: with --kv-host-pages as many as the pool's, else none).",
    )
    launch.add_argument(
        "--gemma-kv-budget-pages",
        type=int,
        default=0,
        help="Diffusion-Gemma with --gemma-paged-kv: size the scheduler's pages to the memory this many pages of the "
        "plain layout take (every layer's K and V at its head_dim in one pool, plus its dummy page), after the window "
        "pool; for --gemma-window-kv and --gemma-full-k-from-v at the memory of a --scheduler-num-device-pages count.",
    )
    # kernels; --linear-fp8* are GEMM kernels as the MoE's (--help lists them with the server's options)
    launch.add_argument(
        "--attention-backend",
        choices=("sdpa", "flex", "flashinfer", "fa4"),
        default="flashinfer",
        action=StoreExplicit,
    )
    launch.set_defaults(attention_backend_explicit=False)
    launch.add_argument(
        "--flashinfer-decode-batch-mode",
        choices=("default", "max_batch"),
        default="max_batch",
    )
    launch.add_argument(
        "--flashinfer-prefill-mode",
        choices=("dense", "ragged", "paged"),
        default="paged",
    )
    launch.add_argument(
        "--flashinfer-cache-mode",
        choices=("dense", "paged"),
        default="paged",
    )
    launch.add_argument(
        "--fa4-sm120-paged-kv",
        action="store_true",
        help="FA4 on sm_120: pass the page table to FA4's kernel instead of copying max_model_len tokens of K and "
        "V per row and layer into a dense buffer first. Needs FA4 with flash-attention PR #2348's paged KV for "
        "SM120, ported onto the image's FA4 by docker/patches/fa4-sm120-paged-kv.patch: run "
        "docker/fa4_paged_overlay.sh and put its output first on PYTHONPATH.",
    )
    launch.add_argument(
        "--fa4-split-kv-min-len",
        type=int,
        default=0,
        help="FA4 SplitKV in the LLaDA decode graphs (sm_120 with the vendored FP8 FA4 of flash-attention PR #2980): "
        "buckets of up to 32 rows get a second graph whose attention splits each row's KV (16 ways at up to 4 rows, "
        "8 at 8, 4 at 16, 2 at 32: the best counts measured on the GPU), replayed when the plan's longest KV cover reaches this many "
        "positions. 0 (the default) = off.",
    )
    launch.add_argument(
        "--fp8-attention-kernel",
        choices=("fa4", "fi8", "auto"),
        default="fa4",
        help="With --kv-cache-dtype fp8_e4m3 on SM120: the E4M3 attention kernel. fa4: flash-attention PR #2980 "
        "(vendored in flux-kernel); fi8: FlashInfer's SM120 FP8 FMHA adapted to the engines' NHD pages, with per-row "
        "causality and split KV (flux_kernel.attention.sm120_fp8). The same numerics. "
        "For Diffusion-Gemma, fi8 puts the sliding-window layers on it (--gemma-sliding-attention fi8). auto: per "
        "forward the faster of fa4 and fi8 by --fp8-attention-table, by rows and keys (Gemma as fi8); on a GPU where "
        "fi8 does not run (SM100), or that has no table, FA4 in every call.",
    )
    launch.add_argument(
        "--fp8-attention-table",
        default="",
        help="With --fp8-attention-kernel auto: the per-forward table, JSON, measured on the GPU. Default: the table "
        "shipped for this GPU in python/fluxserve/backend/layers/attention/tables/ (fp8_attention_rtx_pro_6000.json "
        "for an RTX PRO 6000); on a GPU without a shipped table, or without FlashInfer's SM120 kernel (SM100), every "
        "attention call runs FA4.",
    )
    launch.add_argument(
        "--fused-ops",
        default=None,
        help="Comma list of fused layer kernels (layers/fused_ops.py): qkv (Q/K/V norms, RoPE and the paged KV append "
        "in one kernel), norms (Gemma 4's sandwich norms and residual adds), gelu (GELU and multiply), rows (the "
        "fused sampler reads logits rows by index), mask, router, sampler, onepass (Diffusion-Gemma); "
        "'all' for every one. Off by default.",
    )
    launch.add_argument(
        "--decode-fused-step",
        action="store_true",
        help="FA4 and flashinfer runners, threshold decoder at temperature 0: token, confidence and commits of a "
        "decode step from one read of the logits by a Triton kernel instead of argmax, an fp32 softmax and gather; "
        "the logits are then read in the head's dtype. Same commit decisions.",
    )
    launch.add_argument(
        "--decode-fused-vocab",
        action="store_true",
        help="FA4 runner with decode CUDA graphs, editing decoders (joint_threshold, levenshtein_joint): the step inside "
        "the decode graph takes the token, its confidence, the next two tokens and the block statistics from one read "
        "of the logits in the head's dtype (a Triton kernel), instead of an fp32 copy read three to seven times; the "
        "graph then returns no logits. Same decisions: confidences near a decision boundary are taken from the "
        "reference expression.",
    )
    launch.add_argument(
        "--decode-head-masked",
        action="store_true",
        help="With --decode-fused-step and decode CUDA graphs (LLaDA2.x), or Nemotron with --decode-plan-forwards (its "
        "plan's step: the greedy rows' masked positions, a sampled row's whole block, a commit's last position): the "
        "vocabulary head runs after the decode graph, "
        "for the masked positions of the forward only (about half of them on average); one host wait per "
        "forward. The product then has another number of rows than the full one, so its logits can differ in "
        "the last bit.",
    )
    launch.add_argument(
        "--moe-tuned-configs",
        action="store_true",
        help="Fused MoE kernel (BF16 experts on --moe-bf16-backend triton): read the tuned tile tables under "
        "layers/moe/fused_moe_triton/configs/ for this GPU and expert shape (one table per GEMM; the directory's "
        "README lists them: LLaDA2's E=256 N=512, Diffusion-Gemma's E=128 N=704) instead of Triton's default tiles.",
    )
    launch.add_argument(
        "--moe-fp4",
        choices=("none", "w4a16", "w4a4"),
        default=None,
        action=StoreOrNone,
        help="MoE models: quantize the experts to NVFP4 when the model is loaded (ModelOpt's encoding, round to "
        "nearest, per-expert global scale) and run them through FlashInfer's b12x fused MoE on SM120 (w4a16 keeps BF16 "
        "activations, w4a4 quantizes them too) or, w4a4, its CUTLASS MoE (--moe-fp4-backend). Changes every output; "
        "check accuracy. none (the default): BF16 experts, e.g. in place of a --config file's w4a4.",
    )
    launch.add_argument(
        "--moe-fp4-backend",
        choices=("auto", "b12x", "cutlass"),
        default="auto",
        help="With --moe-fp4 w4a4: run the NVFP4 experts through FlashInfer's b12x fused MoE (SM120 only) or its "
        "CUTLASS grouped-GEMM MoE (cutlass_fused_moe, autotuned at warm-up; vLLM's FLASHINFER_CUTLASS backend; SM100 "
        "and SM120). The same NVFP4 weights and scales. auto (default): b12x on SM120 / SM121, CUTLASS on any other GPU "
        "(SM100: B200).",
    )
    launch.add_argument(
        "--moe-bf16-backend",
        choices=("triton", "cutlass"),
        default="triton",
        help="MoE models with BF16 experts (no --moe-fp4): triton (default) runs the fused MoE Triton kernel (with "
        "--moe-tuned-configs, its tile table for this GPU); cutlass runs FlashInfer's CUTLASS grouped-GEMM MoE "
        "(cutlass_fused_moe on the BF16 weights, FC1 as [up; gate], autotuned at warm-up), vLLM's FLASHINFER_CUTLASS "
        "unquantized backend, which vLLM picks for Diffusion-Gemma on a B200. SM90, SM100 or SM120. The same weights; "
        "the sums run in another order than the Triton kernel's.",
    )
    launch.add_argument(
        "--moe-autotune-cache",
        default=None,
        help="With --moe-bf16-backend cutlass or --moe-fp4-backend cutlass: a JSON file of the CUTLASS MoE's tactics "
        "(FlashInfer's autotune(cache=...)). The warm-up takes the tactics the file has and writes the ones it "
        "measures back, so that a server on the same GPU, FlashInfer and expert shapes starts without tuning and picks "
        "the same tactics. Default: tuned at every start.",
    )
    launch.add_argument(
        "--linear-fp8",
        choices=("w8a8",),
        default=None,
        help="Nemotron-Labs-Diffusion: its linear layers (QKV and output projections, the MLP) as W8A8 FP8 GEMMs. "
        "Each BF16 weight is quantized to E4M3 with one scale when the model is loaded and freed; every call "
        "quantizes its activations with the scale of its tensor (vLLM's online fp8_per_tensor scheme). The vocabulary "
        "head and the embeddings stay BF16. Needs FP8 tensor cores (SM89 or newer). Changes every output; check "
        "accuracy.",
    )
    launch.add_argument(
        "--linear-fp8-backend",
        choices=("scaled_mm", "cutlass", "cublas", "cudnn"),
        default="scaled_mm",
        help="With --linear-fp8 w8a8: the FP8 GEMM. scaled_mm (default) is torch._scaled_mm (cuBLASLt); cutlass, "
        "cublas and cudnn are FlashInfer's bmm_fp8 with that backend. The same E4M3 operands and scales.",
    )
    launch.add_argument(
        "--linear-fp8-layers",
        choices=("all", "mlp", "attention"),
        default="all",
        help="With --linear-fp8 w8a8: the layers quantized. all (default); mlp: the MLPs' two projections only (four "
        "fifths of a layer's GEMM work), the attention's QKV and output projections staying BF16; attention: the "
        "reverse.",
    )
    # Diffusion-Gemma
    launch.add_argument(
        "--canvas-length",
        "--canvas_length",
        dest="canvas_length",
        type=int,
        default=None,
        help=(
            "Override the Diffusion-Gemma denoising canvas length. "
            "Defaults to the checkpoint configuration."
        ),
    )
    launch.add_argument(
        "--max-denoising-steps",
        type=int,
        default=None,
        help="Override checkpoint denoising steps (primarily for smoke tests).",
    )
    launch.add_argument(
        "--gemma-fused-sampler", action="store_true",
        help="Diffusion-Gemma serving (FlashInfer, paged): the sampler step from two reads of the head's bfloat16 "
        "output (argmax, Gumbel-max sample from each request's stateless Philox stream, entropy, probabilities for "
        "self-conditioning; decoders/diffusion_gemma_fused.py). Not the reference's random numbers: texts change.",
    )
    launch.add_argument(
        "--gemma-sc-topk",
        type=int,
        default=64,
        help="Diffusion-Gemma with the fused sampler: self-conditioning from the k most likely tokens of each position "
        "(a power of two up to 2048) instead of the whole vocabulary, the sampler in one read. Approximate; default 64 "
        "(+14.6%% capacity at the same GSM8K), 0 for the whole vocabulary.",
    )
    launch.add_argument(
        "--gemma-sc-tail",
        choices=("none", "mean"),
        default="none",
        help="With --gemma-sc-topk: drop the rest of the vocabulary's probability (none) or add it times the "
        "embedding's mean row (mean).",
    )
    launch.add_argument(
        "--gemma-sliding-attention",
        choices=("flashinfer", "fa4", "auto", "fi8"),
        default="flashinfer",
        help="Diffusion-Gemma: the kernel of the sliding-window layers (head_dim 256). fa4: our SM120 FA4 on the E4M3 "
        "cache (needs --kv-cache-dtype fp8_e4m3 and the vendored FP8 FA4; queries cast to E4M3); auto: per forward FA4 "
        "or FlashInfer, whichever --gemma-sliding-table says is faster at the forward's size, with FA4's KV splits; "
        "the full-attention layers keep attn512 and FlashInfer. fi8: FlashInfer's SM120 "
        "FP8 FMHA, adapted (flux_kernel.attention.sm120_fp8), in every forward.",
    )
    launch.add_argument(
        "--gemma-sliding-table",
        default="",
        help="Diffusion-Gemma with --gemma-sliding-attention auto (or fa4, for its KV splits): the sliding-layer kernel "
        "table, JSON, measured on the GPU.",
    )
    launch.add_argument(
        "--gemma-full-k-from-v",
        action="store_true",
        help="Diffusion-Gemma: a full-attention layer whose k_norm weight is one scalar keeps K = c*RoPE(V) as RoPE(V) on "
        "its 128 rotated dims (K reads 1/4) and attends with attn512 in every forward, split-KV for few rows over long "
        "keys.",
    )
    launch.add_argument(
        "--gemma-full-mla",
        action="store_true",
        help="Diffusion-Gemma with --gemma-full-k-from-v on an SM100 GPU (B200) and the BF16 cache: the full-attention "
        "layers whose K comes from V attend as FA4 MLA (the flash-attn-dllm fork's 2CTA kernel; the score "
        "c*(q_R.RoPE(V)_R + q_rest.V_rest) is MLA's q_pe.k_pe + qv.v) instead of attn512, in every forward, decode graphs "
        "included.",
    )
    launch.add_argument(
        "--gemma-full-attention-fp8",
        action="store_true",
        help="Diffusion-Gemma with --kv-cache-dtype fp8_e4m3: the full-attention layers attend with attn512's E4M3 "
        "products in every forward (the query and P cast to E4M3 in the kernel, as the sliding layers' FA4 and "
        "LLaDA's FA4).",
    )
    launch.add_argument(
        "--gemma-mixed-graphs",
        action="store_true",
        help="Diffusion-Gemma with decode graphs: a forward whose rows commit (a block's end, alone or next to denoising "
        "rows, the fused commit's included) replays a decode graph of its own instead of running eagerly; each bucket's "
        "is captured at start-up. Its attention takes each row's causality in the graph, so it needs the sliding layers "
        "on SM100's FA4 (--gemma-sliding-attention fa4) and --gemma-full-k-from-v (the full layers on FA4 MLA or "
        "attn512).",
    )
    # Nemotron-Labs-Diffusion's sampling, thinking budget and prefill
    launch.add_argument("--max-thinking-tokens", type=int, default=None)
    launch.add_argument("--end-think-token-id", type=int, default=None)
    launch.add_argument("--temperature", type=float, default=0.0, help="Nemotron / I-DLM default sampling temperature")
    launch.add_argument("--seed", type=int, default=None, help="Nemotron / I-DLM default request seed")
    launch.add_argument("--nemotron-prefill-chunk-size", type=int, default=1024)
    launch.add_argument(
        "--nemotron-prefill-token-budget", type=int, default=8192,
        help="Nemotron / I-DLM paged serving: the padded tokens (rows x longest prompt) of one prefill launch; "
        "a plan's prefill rows beyond it are split into length-sorted launches. 0: no bound.",
    )
    # I-DLM's Introspective Strided Decoding
    launch.add_argument("--top-k", type=int, default=-1, help="I-DLM default top-k (-1 disables)")
    launch.add_argument("--top-p", type=float, default=1.0, help="I-DLM default top-p")
    launch.add_argument(
        "--idlm-gen-block-size",
        type=int,
        default=None,
        help="I-DLM ISD stride N: at most N tokens per forward of width 2N-1 (default 4).",
    )
    launch.add_argument(
        "--idlm-lora",
        default=None,
        help="I-DLM gated LoRA adapter (R-ISD), e.g. yifanyu/I-DLM-8B-lora-r128 "
        "on --model Qwen/Qwen3-8B. Output is lossless w.r.t. the base model.",
    )
    # LLaDA decoding
    launch.add_argument(
        "--block-length",
        type=int,
        default=None,
        help="Tokens per decode block. Default: the checkpoint's block (Nemotron-Labs-Diffusion), the canvas "
        "(Diffusion-Gemma, whose block is always its canvas), 64 (I-DLM), else LLaDA2.x's: 32 on FA4, 64 on "
        "FlashInfer, whose decode graphs replay blocks of 64 only.",
    )
    launch.add_argument("--parallel-decoding", default="threshold", action=StoreExplicit)
    launch.set_defaults(parallel_decoding_explicit=False)
    launch.add_argument("--threshold", type=float, default=0.9)
    launch.add_argument("--low-threshold", type=float, default=0.3)
    launch.add_argument(
        "--editing-threshold",
        type=float,
        default=0.5,
        help="LLaDA2.1 T2T editing threshold (joint_threshold decoding). "
        "Official presets: 0.5 (Quality), 0.0 (Speed).",
    )
    launch.add_argument(
        "--max-post-steps",
        type=int,
        default=16,
        help="Max post-mask editing iterations per block (joint_threshold).",
    )
    launch.add_argument(
        "--steps",
        type=int,
        default=0,
        help="LLaDA2.2 M2T transfer-schedule steps (levenshtein_joint); "
        "0 means block_length.",
    )
    launch.add_argument(
        "--max-steps-per-block",
        type=int,
        default=1000,
        help="Hard per-block iteration cap (levenshtein_joint).",
    )
    # parallelism
    launch.add_argument("--tp-size", type=int, default=1)
    launch.add_argument("--dp-size", type=int, default=1)
    launch.add_argument("--ep-size", type=int, default=1)
    launch.add_argument("--pp-size", type=int, default=1)
    launch.add_argument("--enable-dp-attention", action="store_true", default=False)
    launch.add_argument(
        "--tp-allreduce",
        choices=("nccl", "flashinfer", "symm"),
        default="nccl",
        help="With --tp-size > 1: the tensor-parallel all-reduce. nccl (default); flashinfer: FlashInfer's TRT-LLM IPC "
        "all-reduce (one-shot / two-shot over NVLink, CUDA-graph safe) for messages up to --tp-allreduce-max-mb, NCCL "
        "above; symm: PyTorch symmetric memory's one-shot all-reduce up to that size.",
    )
    launch.add_argument(
        "--tp-allreduce-max-mb",
        type=float,
        default=64.0,
        help="With --tp-allreduce flashinfer or symm: the largest message (MiB) it takes; its buffers are allocated "
        "for this size at start-up.",
    )
    launch.add_argument("--distributed-backend", default="nccl")
    # CUDA graphs
    launch.add_argument("--use-cuda-graph", action="store_true")
    launch.add_argument("--use-prefill-cuda-graph", action="store_true")
    launch.add_argument("--use-decode-cuda-graph", action="store_true")
    launch.add_argument("--cuda-graph-decode-mode", choices=("decomposed", "padded"), default="padded")
    launch.add_argument(
        "--cuda-graph-capture-bs",
        "--cuda_graph_capture_bs",
        type=int,
        nargs="+",
        default=None,
        metavar="N",
        help=(
            "Decode CUDA graph batch sizes. Defaults to batch size 1 and "
            "every even size up to --max-forward-batch."
        ),
    )
    launch.add_argument(
        "--cuda-graph-capture-sizes",
        type=int,
        nargs="+",
        default=[64, 128, 256, 512, 1024],
        metavar="N",
        help="Prefill sequence-length buckets captured by CUDA graphs.",
    )
    sub.add_parser("env", help="Print environment and dependency information.")
    add_bench_subparser(sub)
    add_bench_offline_subparser(sub)
    add_bench_synthetic_subparser(sub)
    return parser


def context_margin(family: str, *, page_size: int | None, block_length: int, paged: bool = True,
                   self_speculation: bool = False) -> int:
    """Positions kept free at the end of max_model_len by the processor's clamp of max_tokens. The native scheduler
    holds a spare block past the open one (one from the prefill, one from every decode it schedules), so a request
    that runs to the window asks for one page more than the page table holds unless two pages stay free: IDLM's reason,
    and LLaDA's and Nemotron's on the paged scheduler since requests run without an output cap.
    Nemotron's self-speculation keeps one block for its drafts, paged or not. Diffusion-Gemma's runner asks
    for the space its canvases lack, but the scheduler still holds the prefill's spare page and the first decode's:
    with its page pool (``paged``: --gemma-paged-kv, whose row is max_model_len) a request of one canvas, or one
    prefilled again after a preemption with its last canvas open, holds one page past its last canvas, so one page
    stays free (a page row past the table fails every request of its plan)."""
    page = int(page_size or block_length)
    if family == "idlm":
        return 2 * page
    if family == "gemma":
        return page if paged else 0
    if self_speculation:
        return int(block_length)
    return 2 * page if paged else 0


def _gemma_scheduler_pages(args, runner, server_args, page_size: int) -> int:
    """Diffusion-Gemma's scheduler pages when --scheduler-num-device-pages leaves them to the server: from
    --gemma-kv-budget-pages, from the memory (--gemma-paged-kv), else its slots' pages."""
    budget_pages = int(args.gemma_kv_budget_pages)
    if args.gemma_paged_kv and budget_pages > 0:
        # the memory of budget_pages plain pages and their dummy page, less the window pool, in the scheduler's
        # pages, less its dummy page
        budget = (budget_pages + 1) * runner.kv_bytes_per_page(page_size, plain=True)
        pages = int((budget - runner.window_pool_bytes(page_size)) // runner.kv_bytes_per_page(page_size)) - 1
        if pages < 1:
            raise ValueError(f"--gemma-kv-budget-pages {budget_pages} leaves no pages after the window pool")
        logger.info("Diffusion-Gemma KV from a budget of %d plain pages: %d scheduler pages (%d bytes each), "
                    "window pool %d bytes", budget_pages, pages,
                    runner.kv_bytes_per_page(page_size), runner.window_pool_bytes(page_size))
        return pages
    if args.gemma_paged_kv:
        # a pool of pages by length: what the memory holds at Gemma's bytes per page (its
        # layers' own geometries) after the window pool, less the cache's dummy page
        return profile_paged_kv_pages(
            runner=runner, page_size=page_size, utilization=server_args.gpu_memory_utilization,
            safety_reserve=server_args.gpu_memory_safety_reserve,
            bytes_per_page=runner.kv_bytes_per_page(page_size),
            reserved_bytes=runner.window_pool_bytes(page_size), dummy_pages=1)
    # Its KV cache holds max_model_len positions per resident slot (serving.py): pages for
    # max_num_seqs sequences, one page of slack each, so that admission is the slots' limit.
    return int(args.max_num_seqs) * (-(-int(args.max_model_len) // page_size) + 1)


def _build_scheduler(args, server_args, family, max_forward_batch: int, page_size: int, embedding_table, prior_eval,
                     prior_calib):
    """Rank 0's scheduler adapter with --scheduler-policy paged (None otherwise): the native scheduler alone, or under
    the request policy of --request-policy."""
    if args.scheduler_policy != "paged":
        return None
    num_device_pages = int(server_args.scheduler_num_device_pages)
    paged_kwargs = dict(
        max_batch_size=max_forward_batch,
        max_resident_requests=args.max_num_seqs,
        decode_with_prefill=bool(args.scheduler_decode_with_prefill),
        mixed_prefill_decode=bool(args.scheduler_mixed_prefill_decode),
        max_scheduled_tokens=args.max_scheduled_tokens,
        page_size=page_size,
        num_device_pages=num_device_pages,
        max_model_len=args.max_model_len,
        full_prompt_prefill=family.other,
        enable_prefix_cache=bool(args.enable_prefix_cache),
        num_host_pages=int(args.kv_host_pages),
        retract_by_priority=bool(args.retract_by_priority),
        preempt_recompute=bool(args.preempt_recompute),
        memory_admission=args.kv_admission == "memory",
        keep_device_after_write_back=bool(args.kv_host_keep_device),
        prefill_batch=int(args.prefill_batch),
        prefill_batch_wait_ms=float(args.prefill_batch_wait_ms),
    )
    if args.request_policy is None:
        return PagedSchedulerAdapter(**paged_kwargs)
    return PolicySchedulerAdapter(
        **paged_kwargs,
        policy=_request_policy(args, max_forward_batch, prior_eval, prior_calib),
        vectorizer=TokenVectorizer(embedding_table) if _admission_vectors(args) else None,
        # --kv-admission predictive: the pool, the pages kept for the next plan, the
        # bound, tokens per block (Gemma: the canvas) and per page, the resident limit
        admission=None if args.kv_admission != "predictive" else dict(
            pool=num_device_pages,
            margin=(max_forward_batch if int(args.kv_admission_margin) < 0
                    else int(args.kv_admission_margin)),
            eps=float(args.kv_admission_eps),
            block=int(server_args.generation_block_size),
            page=page_size,
            max_residents=int(args.max_num_seqs),
        ),
        defer_policy=True,     # updates one plan late, in the GPU's time
        block_boundary_rows=bool(args.block_boundary_rows),
        session_ttl=float(args.policy_session_ttl),
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """``fluxserve``'s command line (``sys.argv[1:]`` by default), with ``launch --config`` files expanded into their
    flags ahead of the command line's own."""
    parser = build_parser()
    return parser.parse_args(expand_config_args(list(sys.argv[1:] if argv is None else argv), parser))


def launch(args) -> None:
    reject_external_distributed_launch()
    raise_open_file_limit()         # a socket per open request: Docker's default 1,024 cannot hold a burst of 1,000
    if getattr(args, "config", None):
        logger.info("launch flags from --config %s (the command line's flags replace theirs)", ", ".join(args.config))
    normalize_attention_backend_args(args)
    if should_launch_local_workers(args.tp_size):
        if args.process_name:
            set_process_title(f"{args.process_name}:supervisor")
        require_nvidia_cuda(args.device)
        launch_local_workers(_serve_worker, args)
        return
    _serve_worker(args)


def _serve_worker(args, *, init_method: str = "env://") -> None:
    configure_logging(int(os.environ.get("RANK", "0")))
    if args.process_name:
        set_process_title(args.process_name)

    # the checkpoint's family and the flags' checks first: a configuration the server cannot run fails before the
    # tokenizer, the model or the GPU is touched
    model_config = AutoConfig.from_pretrained(
        args.model_name,
        trust_remote_code=args.trust_remote_code,
    )
    family = normalize_family(args, model_config, serve=True)
    normalize_fp8_kernel(args, family)
    validate(args, family, model_config)
    is_diffusion_gemma, is_nemotron, is_idlm = family.gemma, family.nemotron, family.idlm
    model_config.quant_config = None
    max_forward_batch = int(args.max_forward_batch or args.max_num_seqs)
    page_size = int(args.page_size or args.block_length)        # the scheduler's page: --page-size, else the block
    mask_vector_layer = _mask_vector_layer(args)

    require_nvidia_cuda(args.device)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        trust_remote_code=args.trust_remote_code,
    )
    apply_template = uses_checkpoint_template(args, model_config, family.other)
    if apply_template and not args.apply_template:
        logger.info("Chat requests use the checkpoint chat template.")
    make_reasoning_parser(args.reasoning_parser, tokenizer)     # refuses a tokenizer without the parser's markers
    server_args = ServerArgs(
        model_name=args.model_name,
        model_config=model_config,
        device=args.device,
        host=args.host,
        port=args.port,
        apply_template=apply_template,
        reasoning_parser=args.reasoning_parser,
        max_num_seqs=args.max_num_seqs,
        collect_block_stats=(args.collect_block_stats or args.request_policy in ("srpt", "gittins", "oracle", "mlfq")
                             or bool(args.request_stats_file)),
        mask_vector_layer=mask_vector_layer,
        policy_session_ttl=float(args.policy_session_ttl),
        block_plans=not family.other and int(args.decode_plan_forwards) > 0 and args.parallel_decoding == "threshold",
        request_stats_file=args.request_stats_file,
        random_weights=bool(args.random_weights),
        random_weights_manifest=args.random_weights_manifest,
        max_forward_batch=max_forward_batch,
        decode_plan_forwards=int(args.decode_plan_forwards),
        decode_plan_lookahead=int(args.decode_plan_lookahead),
        decode_plan_forwards_idle=int(args.decode_plan_forwards_idle),
        decode_plan_forwards_busy=int(args.decode_plan_forwards_busy),
        decode_plan_busy_queue=int(args.decode_plan_busy_queue),
        decode_plan_forwards_queued=int(args.decode_plan_forwards_queued),
        decode_plan_forwards_prefill=int(args.decode_plan_forwards_prefill),
        decode_plan_prefill_max=int(args.decode_plan_prefill_max),
        block_boundary_rows=bool(args.block_boundary_rows),
        decode_fuse_commit=bool(args.decode_fuse_commit),
        decode_fuse_rows=int(args.decode_fuse_rows),
        kv_cache_dtype=args.kv_cache_dtype,
        enable_prefix_cache=bool(args.enable_prefix_cache),
        kv_host_pages=int(args.kv_host_pages),
        kv_host_keep_device=bool(args.kv_host_keep_device),
        gemma_paged_kv=bool(args.gemma_paged_kv),
        preempt_recompute=bool(args.preempt_recompute),
        preempt_discard_canvas=bool(args.preempt_discard_canvas),
        gemma_window_kv=bool(args.gemma_window_kv),
        gemma_window_pages=int(args.gemma_window_pages),
        gemma_window_host_pages=int(args.gemma_window_host_pages),
        gemma_kv_budget_pages=int(args.gemma_kv_budget_pages),
        fa4_sm120_paged_kv=bool(args.fa4_sm120_paged_kv),
        fa4_split_kv_min_len=int(args.fa4_split_kv_min_len),
        fp8_attention_kernel=str(args.fp8_attention_kernel),
        fp8_attention_table=str(args.fp8_attention_table),
        fused_ops=args.fused_ops,
        decode_fused_step=bool(args.decode_fused_step),
        decode_fused_vocab=bool(args.decode_fused_vocab),
        decode_head_masked=bool(args.decode_head_masked),
        moe_tuned_configs=bool(args.moe_tuned_configs),
        moe_fp4=args.moe_fp4,
        moe_fp4_backend=str(args.moe_fp4_backend),
        moe_bf16_backend=str(args.moe_bf16_backend),
        tp_allreduce=str(args.tp_allreduce),
        tp_allreduce_max_mb=float(args.tp_allreduce_max_mb),
        moe_autotune_cache=args.moe_autotune_cache or None,
        linear_fp8=args.linear_fp8,
        linear_fp8_backend=str(args.linear_fp8_backend),
        linear_fp8_layers=str(args.linear_fp8_layers),
        gemma_fused_sampler=bool(args.gemma_fused_sampler),
        gemma_sc_topk=int(args.gemma_sc_topk or 0),
        gemma_sc_tail=str(args.gemma_sc_tail),
        gemma_sliding_attention=str(args.gemma_sliding_attention),
        gemma_sliding_table=str(args.gemma_sliding_table),
        gemma_full_k_from_v=bool(args.gemma_full_k_from_v),
        gemma_full_mla=bool(args.gemma_full_mla),
        gemma_full_attention_fp8=bool(args.gemma_full_attention_fp8),
        gemma_mixed_graphs=bool(args.gemma_mixed_graphs),
        max_scheduled_tokens=args.max_scheduled_tokens,
        max_model_len=args.max_model_len,
        default_max_tokens=int(args.max_new_tokens),
        generation_block_size=(
            int(
                args.canvas_length
                or getattr(model_config, "canvas_length", None)
                or args.block_length
            )
            if is_diffusion_gemma
            # LLaDA runners emit whole blocks; admitting a request whose
            # remaining context cannot fit one block would stall it.
            else int(args.block_length)
        ),
        scheduler_policy=args.scheduler_policy,
        scheduler_page_size=page_size,
        scheduler_num_device_pages=args.scheduler_num_device_pages,
        gpu_memory_utilization=args.gpu_memory_utilization,
        gpu_memory_safety_reserve=args.gpu_memory_safety_reserve,
        trust_remote_code=args.trust_remote_code,
        tp_size=args.tp_size,
        dp_size=args.dp_size,
        ep_size=args.ep_size,
        pp_size=args.pp_size,
        enable_dp_attention=args.enable_dp_attention,
    )
    context = initialize_distributed(
        server_args,
        backend=args.distributed_backend,
        init_method=init_method,
    )
    if args.process_name and context.is_distributed:
        set_process_title(f"{args.process_name}:rank{context.rank}")
    if context.is_distributed:
        server_args.device = f"cuda:{context.local_rank}"
        args.device = server_args.device
    else:
        device_index = (
            int(args.device)
            if str(args.device).isdigit()
            else torch.device(args.device).index or 0
        )
        torch.cuda.set_device(device_index)

    try:
        initialize_dp_attention(server_args=server_args, model_config=model_config)
        initialize_moe_config(server_args)

        graph_capture_sizes = prefill_graph_sizes(args)
        graph_capture_batch_sizes = tuple(
            args.cuda_graph_capture_bs
            or default_cuda_graph_capture_batch_sizes(max_forward_batch + fused_graph_rows(args, family))
        )

        runner_config = RunnerConfig(
            gen_length=args.max_new_tokens,
            block_length=args.block_length,
            prefilling_limit=args.prefilling_limit,
            mini_batch_size=args.mini_batch_size,
            max_length=args.max_model_len,
            supported_batch_sizes=tuple(
                2**i for i in range(max(1, max_forward_batch).bit_length())
            ),
            enable_cuda_graph=args.use_cuda_graph,
            enable_prefill_cuda_graph=args.use_prefill_cuda_graph,
            enable_decode_cuda_graph=args.use_decode_cuda_graph,
            decode_cuda_graph_mode=args.cuda_graph_decode_mode,
            cuda_graph_capture_batch_sizes=graph_capture_batch_sizes,
            cuda_graph_capture_sizes=graph_capture_sizes,
            attention_backend=args.attention_backend,
            flashinfer_decode_batch_mode=args.flashinfer_decode_batch_mode,
            flashinfer_prefill_mode=args.flashinfer_prefill_mode,
            flashinfer_cache_mode=args.flashinfer_cache_mode,
            kv_cache_layout=args.kv_cache_layout,
            page_size=args.page_size,
            canvas_length=args.canvas_length,
            max_denoising_steps=args.max_denoising_steps,
            parallel_decoding=args.parallel_decoding,
            threshold=args.threshold,
            low_threshold=args.low_threshold,
            editing_threshold=args.editing_threshold,
            max_post_steps=args.max_post_steps,
            steps=args.steps,
            max_steps_per_block=args.max_steps_per_block,
            delete_token_id=int(getattr(model_config, "delete_token_id", 156930)),
            split_token_id=int(getattr(model_config, "split_token_id", 156931)),
            eos_ids=resolve_checkpoint_eos_ids(
                args.model_name, trust_remote_code=args.trust_remote_code
            ),
        )
        if is_nemotron:
            apply_nemotron_runner_config(runner_config, model_config, args)
            server_args.sampling_defaults = {"temperature": args.temperature, "seed": args.seed}
            runner_cls = get_nemotron_runner(args.attention_backend, args.parallel_decoding)
        elif is_idlm:
            apply_idlm_runner_config(runner_config, model_config, args)
            server_args.sampling_defaults = {
                "temperature": args.temperature, "seed": args.seed,
                "top_k": args.top_k, "top_p": args.top_p,
            }
            server_args.sampling_family = "idlm"
            runner_cls = get_idlm_runner(args.attention_backend)
        elif is_diffusion_gemma:
            runner_cls = (
                DiffusionGemmaFlashInferRunner
                if args.attention_backend == "flashinfer"
                else DiffusionGemmaRunner
            )
        elif args.attention_backend == "flashinfer":
            runner_cls = FlashInferDiffusionRunner
        elif args.attention_backend == "fa4":
            runner_cls = FA4DiffusionRunner
        else:
            runner_cls = BlockDiffusionRunner
        # Diffusion-Gemma has a page table only with its page pool (--gemma-paged-kv)
        server_args.speculative_context_margin = context_margin(
            family.name, page_size=args.page_size, block_length=args.block_length,
            paged=args.scheduler_policy == "paged" and (not is_diffusion_gemma or args.gemma_paged_kv),
            self_speculation=is_nemotron and args.parallel_decoding == "self_speculation",
        )
        runner = runner_cls(
            model_config=model_config,
            server_args=server_args,
            runner_config=runner_config,
            device=args.device,
        )
        if isinstance(
            runner, (NemotronSelfSpecRunner, NemotronSelfSpecPagedRunner)
        ):
            runner.load_draft_adapter()
        if is_idlm and args.idlm_lora:
            runner.load_lora(args.idlm_lora)
        if (is_diffusion_gemma and args.scheduler_policy == "paged"
                and int(server_args.scheduler_num_device_pages) <= 0):
            server_args.scheduler_num_device_pages = _gemma_scheduler_pages(args, runner, server_args, page_size)
        if args.scheduler_policy == "paged" and int(server_args.scheduler_num_device_pages) <= 0:
            server_args.scheduler_num_device_pages = profile_paged_kv_pages(
                runner=runner, page_size=page_size,
                utilization=server_args.gpu_memory_utilization,
                safety_reserve=server_args.gpu_memory_safety_reserve)
        base_executor = BlockDiffusionExecutor(runner=runner, tokenizer=tokenizer)
        executor = DistributedGenerationExecutor(base_executor, context)
        # the admission vectors read the whole input-embedding table: under TP every rank takes part in gathering
        # it, before rank 0 builds the scheduler
        embedding_table = full_input_embedding_table(runner.model) if _admission_vectors(args) else None
        if not context.is_rank0:
            embedding_table = None
        prior_eval, prior_calib = (load_prior_table(args.policy_prior_table) if args.policy_prior_table
                                   else (None, None))
        if context.is_rank0:
            scheduler = _build_scheduler(args, server_args, family, max_forward_batch, page_size, embedding_table,
                                         prior_eval, prior_calib)
            engine = AsyncLLM(
                server_args=server_args,
                executor=executor,
                tokenizer=tokenizer,
                scheduler=scheduler,
            )
            try:
                run(
                    engine,
                    host=args.host,
                    port=args.port,
                    runner_config=runner_config,
                    policy_config=request_policy_config(args, max_forward_batch),
                )
            finally:
                asyncio.run(executor.shutdown_workers())
        else:
            asyncio.run(executor.run_worker_loop())
    finally:
        destroy_distributed()


def main() -> None:
    from fluxserve.cli.app import main as app_main

    app_main()


if __name__ == "__main__":
    main()

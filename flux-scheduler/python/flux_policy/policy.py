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

"""Online request policy for the serving engine. numpy only.

``RequestPolicy`` keeps what the scheduler knows about each live request (``RequestState``: finished
blocks' steps and in-block features, prompt length, admission vector) and turns it into a priority for
the native scheduler (lower runs first):

    fcfs     0 for every request (native order: arrival)
    srpt     expected remaining denoising steps (``NeighborModel.expected_remaining_steps``)
    gittins  1 / Gittins index (``GittinsPolicy``, expected steps per unit completion probability) at
             admission, SRPT afterwards (as ``sim_online.py``)
    oracle   true remaining denoising steps from a table of a traced run of the same requests
             (``flux-scheduler/tools/build_oracle.py``; upper bound for evaluation only). Requests missing from
             the table use the SRPT prediction when a profile is given, else the table's mean.
    mlfq     multi-level feedback queue, a baseline that predicts nothing (FastServe, arXiv 2305.05920):
             the priority is the queue a request is in, queue k after
             ``mlfq_quantum`` * (2^k - 1) denoising forwards (quanta q, 2q, 4q, ...); within a queue the
             native order (arrival). FastServe's skip-join by input length does not apply: a prefill
             costs less than one decode forward here, so every request starts in queue 0.
    spf      shortest prompt first: the prompt's length in tokens, a baseline whose size estimate is the prompt
             alone (for long contexts, where the prefill is the work);
             ties in arrival order. It never changes, so it is sent once. With ``boost``
             its size is the prompt's prefill in forwards of one row, ``prefill_cost`` at an
             empty cache (which needs ``prefill_cost``): the same order, in the unit the guard boosts by, so SPF
             and FS can be compared with the same guard.

``aging`` = (a, period) applies DWS's multiplicative aging to positive priorities:
p * (1 - a) ** (sojourn / period). Priorities change only at block boundaries (and with aging over time),
so the adapter sends only changed values. Aging moves every positive priority all the time; the aged
values of requests whose own estimate did not change are sent again every ``aging_refresh`` seconds, not
at every plan (one message per live request costs about 1.3 us, a millisecond per plan with 1000 waiting
requests, and with plans of one forward a plan is a forward).

``boost`` is the other starvation guard (srpt and oracle):
Boost of Yu and Scully (arXiv 2404.08826). A request is ranked by its *boosted arrival time*

    arrival - b(s),      b(s) = log(1 / (1 - exp(-gamma s))) / gamma,

with s its estimated remaining work in seconds of the whole server (remaining forwards x ``boost_step_ms``,
the time of a forward of a full batch divided by its rows). gamma -> infinity is arrival order, gamma -> 0
is the order of the estimates; for gamma s << 1 the order is that of multiplicative aging with
(1 - a) ** (1 / period) = exp(-gamma). ``("gamma", g)`` fixes gamma (1/s): a request's priority then changes
only with its estimate, nothing is sent again as time passes. ``("work", c)`` sets
gamma = c / (W + ``boost_floor``), W = the estimated work of all live requests in seconds, which is the wait
a request arriving now would have under FCFS: the time over which requests may pass each other follows the
queue instead of being a constant. W is read once per ``aging_refresh`` seconds, and every priority is sent
again then.

The predictor is fitted at startup from a profile written by ``flux-scheduler/tools/build_profile.py``.

``first_block_first`` gives every request that has not finished a block the priority ``FIRST_BLOCK``
(below every prediction), so a new request runs its first block before started requests continue and is
then ranked by the block-level predictor instead of the admission prior; with a large resident limit this
also gives every request its first output block early. New requests tie at
``FIRST_BLOCK``, so they are admitted, and run their first blocks, in arrival order.

With ``boost``, ``first_block_first`` keeps the guard's order instead:
a request without a finished block is sent its boosted arrival time plus
``FIRST_BLOCK``, so first blocks run before started requests and both admission and the order among first
blocks follow the guard. Its estimate stays in ``base``, because W is the sum of the estimates. This follows
SGLang's autoregressive scheduler, where the policy orders the waiting queue and new prefills run before
decodes; the first block plays the prefill's role.

``prior="grow"`` replaces the static admission prior of ``srpt`` by ``GrowingPrior``: every completed
request joins the retrieval base with the steps it took, and requests that have not finished a block
are re-predicted after each refit.

``first_step_first`` (srpt with ``model_mask``): a request that is in a plan (its prefill under way) but has not
reported its mask vector gets the priority ``FIRST_BLOCK`` until it does, so it runs its first denoising step at once
and from then on is ranked by ``model_mask``. The admission estimate regresses to the mean (a prompt's neighbours
say little about its length) while the mask vector's spreads out, so without it a new request, ranked by the
first, can outrank a started request of the same length, ranked by the second, and pause it again and again; with
it every resident is compared on the mask vector's scale. Admission keeps the admission estimate.
``unmasked_factor`` K >= 1 (srpt with ``model_mask``): the estimate of a request without its mask vector counts K
times, so a new request passes a started one only when its estimate is K times smaller.

``model_mask`` (srpt only) is a second ``NeighborModel``, fitted on the calibration requests' mask vectors:
the mean of the layer-12 residual stream over the mask positions of a request's first denoising step.
The runner reports that vector after the request's first forward
(``mask_vector``); from then on the request is ranked by ``model_mask``, at admission and through its
admission-prior feature after every block. Until then the admission vector and ``model`` are used.

``prefill_cost`` = (a, b) (srpt and oracle) adds a waiting request's
prefill to its remaining work: n prompt tokens that the prefix cache does not hold, after p that it does,
take a * n + b * n * (p + n / 2) / 1000 ms (the second term is attention over the context), counted in
forwards of one row (``boost_step_ms`` each), the unit of the estimates. The adapter passes (n, p) at
arrival, read from its mirror of the device cache, and calls ``started`` when the request is first in a
plan; from then on the prefill is under way and the priority is the decode estimate alone. With long
agent prompts the prefill is no longer smaller than a forward (compare ``mlfq`` above).

``context_cost`` = B (srpt and oracle) prices a request's forwards by its
context: each remaining decode forward counts 1 + B * k / (1000 * ``boost_step_ms``) forwards of one row, with k
the request's context (its prompt and ``block_tokens`` per finished block) and B in ms per row-forward per
thousand tokens of context, fitted per workload from the plan timing as the prefill cost is. A forward reads
every row's whole context, so with agent contexts of tens of thousands of tokens one row's forward costs several
times another's; DeepInfer prices its requests by their query and key lengths for
the same reason (``csrc/engine/flops_estimator.hpp``). The guard's W sums the priced work.

``row_contention`` = (theta, tau, floor, max_rows) (srpt and oracle with ``prefill_cost``)
prices the remaining decode work by how contended the decode rows are. A request's priority becomes
its prefill (as ``prefill_cost`` gives it) plus w times its remaining decode forwards (with ``context_cost``'s
factor), where w = max(the share of recent plans with at least theta * max_rows rows, floor): an exponentially
weighted share over time with time constant tau seconds, updated at every plan (``observe_plan``). A decoding row
delays the others only when the rows are full; where they are not, its decode runs alongside them, and what a
waiting request takes from the others is its prefill (the step budget and the KV pages it fills). With w near 0 the
order is the prefill's, shortest prefill first (SPF); with w = 1 it is the remaining work as without this setting.
Measured: on LLaDA2.2-mini's mixed workload at most 5.5% of the plans had their rows full
and SPF beat the remaining work's order 2.0x to 1.1x on the mean latency; on LLaDA2.0-mini's, 26-54% of the plans
were full where requests queued, and the remaining work's order (the Oracle's) beat SPF. All priorities are priced
again with the new w once it has moved by ``REPRICE_STEP``. The guard boosts by the priced work, while its W stays the
work in the system (prefill plus decode forwards, unpriced), so that with no prefill term, where pricing scales every
size by the same w, the guard's order is the same as without this setting.

``session`` orders agent rounds by their session instead.
A round's request id is ``<session>/r<k>`` (the replay client's ``x-request-id``; other ids are
sessions of one round), and every live round of a session gets its session's priority:

    fcfs     the session's start (the arrival of its first round): Continuum's job-level FCFS (arXiv 2511.02230,
             ``ContinuumRequestQueue``)
    plas     the session's attained service, the time its finished rounds spent from their first plan to their end,
             least first: Autellix's PLAS (arXiv 2502.13965) without its discretised queues
    srpt     the session's estimated remaining rounds x ``session_round_ms``: the kNN ``session_model`` maps the mask
             vector of a round's first forward to the remaining rounds of the calibration sessions' rounds most like
             it; the estimate is carried to the session's later rounds less the rounds since (so a round is ranked at
             admission, before its first forward), and replaced at each round's first forward. Before a session's
             first estimate: ``session_prior`` less the round index.
    oracle   the true remaining rounds, ``session_rounds[session] - k`` (evaluation only)

With ``boost`` (srpt and oracle) the guard ranks by the session's start minus the boost of its remaining work, so
gamma -> infinity is ``fcfs`` and gamma -> 0 the order of the estimates. The session order replaces the request
policy's priority (``policy`` must be fcfs). Agent replies are one block in 94% of rounds,
so the order of rounds within a session's round does not matter.
"""

from __future__ import annotations

import json
import logging
import math
import time

import numpy as np

from flux_policy.gittins import GittinsPolicy
from flux_policy.neighbors import (ENTROPY_FEATURES, PROMPT_FEATURE, GrowingPrior, NeighborModel,
                                                    PromptNeighbors, cvar_score, gittins_of_samples)
from flux_policy.survival import RequestState

_log = logging.getLogger(__name__)

POLICIES = ("fcfs", "srpt", "gittins", "oracle", "mlfq", "spf")
ESTIMATES = ("mean", "gittins", "cvar")
SESSION_ORDERS = ("fcfs", "plas", "srpt", "oracle")
FIRST_BLOCK = -1e9


def session_of(rid: str, sep: str = "/r") -> tuple[str, int]:
    """(session, round) of an agent round's request id ``<session>/r<k>`` (``tools/sched/online_client.py
    --agentic``); any other id is a session of one round, round 0."""
    head, mark, tail = str(rid).rpartition(sep)
    if mark and head and tail.isdigit():
        return head, int(tail)
    return str(rid), 0


def load_session_profile(path: str, k: int = 20, n_pc: int = 2) -> tuple[PromptNeighbors, float]:
    """(kNN from the mask vectors of calibration rounds to their sessions' remaining rounds, the mean remaining rounds
    at a session's first round) from a ``flux-scheduler/tools/build_session_profile.py`` file."""
    z = np.load(path)
    return (PromptNeighbors(z["emb"].astype(np.float32), z["rem"].astype(np.float64), k=k, n_pc=n_pc),
            float(z["first_mean"]))


def load_session_rounds(path: str) -> dict[str, int]:
    """``{session: rounds}`` for the session oracle (``flux-scheduler/tools/build_session_profile.py --rounds``)."""
    with open(path) as f:
        return {str(s): int(n) for s, n in json.load(f).items()}


def load_profile(path: str, k: int = 20, prompt_k: int = 20, prompt_pcs: int = 2, priors: dict | None = None) -> NeighborModel:
    """``NeighborModel`` of the standard setting (kNN + entropy + admission prior, 2 PCs removed) from a
    ``build_profile.py`` file. ``priors``: {calibration request id: an external predictor's out-of-fold estimate of
    its total forwards} (``load_prior_table``): every trace then takes that value as its admission prior, both as
    the retrieval's feature and in the blend's calibration."""
    z = np.load(path)
    records = json.loads(str(z["traces"]))
    emb = z["emb"]
    traces = [{"s": r["s"], "f": r["f"], "prompt": r["prompt"], "emb": emb[i]} for i, r in enumerate(records)]
    if priors is not None:
        missing = [r.get("rid") for r in records if r.get("rid") not in priors]
        if missing:
            raise ValueError(f"the prior table lacks {len(missing)} calibration requests of {path}, e.g. {missing[:3]}")
        for t, r in zip(traces, records):
            t["prior"] = float(priors[r["rid"]])
    return NeighborModel.fit(traces, k=k, features=ENTROPY_FEATURES + (PROMPT_FEATURE,), prompt_k=prompt_k,
                             prompt_pcs=prompt_pcs)


def load_prior_table(path: str) -> tuple[dict[str, float], dict[str, float]]:
    """(serving table, calibration table) of an external predictor (``--policy-prior-table``): a JSON file
    ``{"eval": {request id: estimated total forwards}, "calib": {calibration request id: out-of-fold estimate}}``,
    e.g. the DWS baseline's trained predictor (its prior table)."""
    d = json.load(open(path))
    if not isinstance(d.get("eval"), dict) or not isinstance(d.get("calib"), dict) or not d["eval"] or not d["calib"]:
        raise ValueError(f"{path}: a prior table needs non-empty 'eval' and 'calib' maps")
    tab = {part: {str(k): float(v) for k, v in d[part].items()} for part in ("eval", "calib")}
    if any(not v > 0 for part in tab.values() for v in part.values()):
        raise ValueError(f"{path}: every estimate must be positive")
    return tab["eval"], tab["calib"]


def load_oracle(path: str) -> dict[str, list[int]]:
    """``{request id: [steps of block 0, 1, ...]}`` written by ``flux-scheduler/tools/build_oracle.py``."""
    with open(path) as f:
        return {rid: [int(x) for x in steps] for rid, steps in json.load(f).items()}


def profile_vector(path: str) -> tuple[str, int]:
    """(kind, layer) of the admission vectors in a ``build_profile.py`` file: ("prompt", 0) for the token
    vector, ("mask", 12) for the mask vector of layer 12."""
    meta = json.loads(str(np.load(path)["meta"]))
    return str(meta.get("emb", "prompt")), int(meta.get("emb_layer", 0))


def load_prior_base(path: str | None):
    """(vectors, total steps) of earlier requests for ``RequestPolicy(prior="grow", prior_base=...)``."""
    if not path:
        return None
    z = np.load(path)
    return z["emb"].astype(np.float32), z["totals"].astype(np.float64)


def parse_aging(spec: str | None):
    """``"0.1/30"`` -> (0.1, 30.0): priorities x 0.9 per 30 s of sojourn (DWS)."""
    if not spec:
        return None
    rate, period = spec.split("/")
    return float(rate), float(period)


def parse_boost(spec: str | None):
    """``"1"`` -> ("work", 1.0): gamma = 1 / (estimated work in the system in seconds + floor);
    ``"gamma=0.01"`` -> ("gamma", 0.01): a fixed gamma in 1/s."""
    if not spec:
        return None
    kind, value = ("gamma", spec.split("=", 1)[1]) if spec.startswith("gamma=") else ("work", spec)
    value = float(value)
    if not value > 0:
        raise ValueError(f"--policy-boost needs a positive value, got {spec!r}")
    return kind, value


def parse_prefill_cost(spec: str | None):
    """'a,b' (--policy-prefill-cost) -> (a, b): ms per uncached prompt token, and ms per uncached token per
    thousand tokens of context; None -> None."""
    if spec is None:
        return None
    try:
        a, b = (float(v) for v in str(spec).split(","))
    except ValueError:
        raise ValueError(f"--policy-prefill-cost needs 'a,b', got {spec!r}") from None
    if a < 0 or b < 0 or a + b <= 0:
        raise ValueError(f"--policy-prefill-cost needs a, b >= 0, not both 0, got {spec!r}")
    return a, b


def parse_context_cost(spec):
    """B (--policy-context-cost, ms per row-forward per thousand tokens of context) -> float; None -> None."""
    if spec is None:
        return None
    try:
        value = float(spec)
    except (TypeError, ValueError):
        raise ValueError(f"--policy-context-cost needs a number, got {spec!r}") from None
    if not value > 0:
        raise ValueError(f"--policy-context-cost needs a positive value, got {spec!r}")
    return value


REPRICE_STEP = 0.02     # row_contention: price every priority again once w has moved this much


def parse_row_contention(spec, max_rows: int):
    """'theta,tau[,floor]' (--policy-row-contention) and the rows of a full plan -> (theta, tau, floor, max_rows);
    None -> None. theta: the share of max_rows from which a plan's rows count as full; tau: seconds; floor: the
    least w (default 0.01, so that the decode work still breaks ties between equal prefills)."""
    if spec is None:
        return None
    try:
        parts = [float(v) for v in str(spec).split(",")]
    except (TypeError, ValueError):
        raise ValueError(f"--policy-row-contention needs 'theta,tau[,floor]', got {spec!r}") from None
    if len(parts) not in (2, 3):
        raise ValueError(f"--policy-row-contention needs 'theta,tau[,floor]', got {spec!r}")
    theta, tau, floor = parts[0], parts[1], (parts[2] if len(parts) == 3 else 0.01)
    if not 0 < theta <= 1 or not tau > 0 or not 0 <= floor <= 1 or int(max_rows) < 1:
        raise ValueError(f"--policy-row-contention needs 0 < theta <= 1, tau > 0, 0 <= floor <= 1 and full plans of "
                         f"at least one row, got {spec!r} with {max_rows!r} rows")
    return theta, tau, floor, int(max_rows)


def boost(work_s: float, gamma: float) -> float:
    """gamma-Boost's boost of a request with ``work_s`` seconds of work (Yu and Scully, arXiv 2404.08826)."""
    return -math.log(-math.expm1(-gamma * work_s)) / gamma


class RequestPolicy:
    def __init__(self, policy: str, model: NeighborModel | None = None, aging=None, clock=time.monotonic,
                 oracle: dict | None = None, prior: str = "static", prior_base=None,
                 first_block_first: bool = False, mlfq_quantum: int = 64, model_mask: NeighborModel | None = None,
                 aging_refresh: float = 1.0, boost=None, boost_step_ms: float = 1.4, boost_floor: float = 1.0,
                 blend: bool = False, prefill_cost=None, context_cost=None, block_tokens: int = 64, blend_fixed=None,
                 session: str | None = None, session_model: PromptNeighbors | None = None, session_prior: float = 0.0,
                 session_rounds: dict | None = None, session_round_ms: float = 98.0, prior_table: dict | None = None,
                 estimate: str = "mean", estimate_beta: float = 0.3, row_contention=None,
                 first_step_first: bool = False, unmasked_factor: float = 1.0):
        if policy not in POLICIES:
            raise ValueError(f"unknown request policy {policy!r}; choose from {POLICIES}")
        if session is not None:                   # agent rounds ordered by their session (see the module's notes)
            if session not in SESSION_ORDERS:
                raise ValueError(f"unknown session order {session!r}; choose from {SESSION_ORDERS}")
            if policy != "fcfs":
                raise ValueError("a session order replaces the request policy's priority: use the policy fcfs")
            if (aging is not None or prefill_cost is not None or context_cost is not None or first_block_first
                    or blend or model_mask is not None):
                raise ValueError("a session order excludes aging, prefill and context costs, first block first, "
                                 "blend and the mask profile")
            if boost is not None and session not in ("srpt", "oracle"):
                raise ValueError("boost needs the session order srpt or oracle")
            if session == "srpt" and session_model is None:
                raise ValueError("the session order srpt needs a session profile")
            if session == "oracle" and not session_rounds:
                raise ValueError("the session order oracle needs the sessions' rounds")
            if not float(session_round_ms) > 0 or not boost_step_ms > 0:
                raise ValueError(f"bad round work {session_round_ms!r} ms / step {boost_step_ms!r} ms")
        self.session = session
        self.session_model, self.session_prior = session_model, float(session_prior)
        self.session_rounds = dict(session_rounds or {})
        # a round's work in forwards of one row (a bad step is refused below, with the guard's other settings)
        self.round_rows = float(session_round_ms) / float(boost_step_ms) if boost_step_ms > 0 else 0.0
        self.sessions: dict[str, dict] = {}       # session -> start, attained service (s), estimate at round est_k
        self.round_of: dict[str, tuple[str, int]] = {}   # live round -> (session, round)
        self.run_from: dict[str, float] = {}      # live round -> the start of its first plan (attained service)
        # --policy-context-cost B: a remaining forward of a request with k tokens of context counts
        # 1 + B * k / (1000 * boost_step_ms) forwards of one row.
        if context_cost is not None:
            if policy not in ("srpt", "oracle"):
                raise ValueError("context_cost needs a policy whose priority is the remaining work (srpt, oracle)")
            if not float(context_cost) > 0 or not boost_step_ms > 0 or int(block_tokens) < 1:
                raise ValueError(f"bad context cost {context_cost!r} / step {boost_step_ms!r} ms / block {block_tokens!r}")
        self.context_cost = None if context_cost is None else float(context_cost)
        self.block_tokens = int(block_tokens)
        self.step_ms = float(boost_step_ms)
        # --policy-prefill-cost (a, b): a request that waits for admission also has its prefill to do,
        # a * n + b * n * (p + n / 2) / 1000 ms for n uncached tokens after p cached ones, counted in forwards of
        # one row (boost_step_ms each) so that it adds to the remaining work.
        if prefill_cost is not None:
            if policy not in ("srpt", "oracle") and not (policy == "spf" and boost is not None):
                raise ValueError("prefill_cost needs a policy whose priority is the remaining work (srpt, oracle), "
                                 "or spf with boost (its size)")
            if len(prefill_cost) != 2 or min(prefill_cost) < 0 or not boost_step_ms > 0:
                raise ValueError(f"bad prefill cost {prefill_cost!r} / step {boost_step_ms!r} ms")
        self.prefill_cost = None if prefill_cost is None else tuple(float(v) for v in prefill_cost)
        self.prefill_rows: dict[str, float] = {}   # waiting requests: their prefill in forwards of one row
        self.blend_weights = {}
        # --policy-blend-weights: the weights fixed instead of calibrated; 0 keeps the prior less the forwards spent,
        # i.e. no refresh at block boundaries (the static rungs of the 2026-10-22 review)
        if blend_fixed is not None:
            blend_fixed = [float(w) for w in blend_fixed]
            if not blend or not blend_fixed or len(blend_fixed) > 6 or not all(0.0 <= w <= 1.0 for w in blend_fixed):
                raise ValueError(f"blend_fixed needs blend and one to six weights in [0, 1], got {blend_fixed!r}")
        if blend:                                   # --policy-blend: per-boundary weights
            if policy != "srpt" or model is None:
                raise ValueError("blend needs the srpt policy and a profile")
            for name, m in (("prompt", model), ("mask", model_mask)):
                if m is None:
                    continue
                if blend_fixed is not None:
                    m.blend_weights = list(blend_fixed)
                    self.blend_weights[name] = {"weights": list(blend_fixed), "fixed": True}
                else:
                    m.blend_weights, table = m.calibrate_blend()
                    self.blend_weights[name] = {"weights": list(m.blend_weights), "table": table}
        if boost is not None:
            if (policy not in ("srpt", "oracle") and session not in ("srpt", "oracle")
                    and not (policy == "spf" and prefill_cost is not None)):
                raise ValueError("boost needs a policy whose priority is the remaining work (srpt, oracle), or spf "
                                 "with prefill_cost (its size in forwards)")
            if aging is not None:
                raise ValueError("boost excludes aging")
            if boost[0] not in ("gamma", "work") or not boost[1] > 0 or not boost_step_ms > 0:
                raise ValueError(f"bad boost setting {boost!r} / step {boost_step_ms!r} ms")
        self.boost = boost
        self.step_s = float(boost_step_ms) / 1000.0     # seconds of the whole server per forward of one row
        self.boost_floor = float(boost_floor)
        self.gamma = boost[1] if boost is not None and boost[0] == "gamma" else None
        self.work_s = 0.0                               # boost by work: the estimate gamma was computed from
        self.t0 = clock()                               # boosted arrival times are sent relative to this
        if model_mask is not None and (policy != "srpt" or model_mask.prompts is None):
            raise ValueError("model_mask needs the srpt policy and a profile with mask vectors")
        self.model_mask = model_mask
        self.masked: set[str] = set()             # requests whose mask vector has arrived
        if (first_step_first or float(unmasked_factor) != 1.0) and (policy != "srpt" or model_mask is None):
            raise ValueError("first_step_first and unmasked_factor need the srpt policy with a mask profile")
        if not float(unmasked_factor) >= 1.0:
            raise ValueError(f"unmasked_factor must be at least 1, got {unmasked_factor!r}")
        self.first_step_first, self.unmasked_factor = bool(first_step_first), float(unmasked_factor)
        self.probing: set[str] = set()            # first_step_first: in a plan, mask vector not yet reported
        self.admit_emb: dict[str, object] = {}    # their admission vectors (for the growing prior)
        if int(mlfq_quantum) < 1:
            raise ValueError(f"mlfq_quantum must be at least 1 forward, got {mlfq_quantum}")
        self.mlfq_quantum = int(mlfq_quantum)
        if policy in ("srpt", "gittins") and model is None:
            raise ValueError(f"request policy {policy!r} needs a policy profile")
        if policy == "oracle" and not oracle:
            raise ValueError("request policy 'oracle' needs an oracle step table")
        self.policy, self.model, self.aging, self.clock = policy, model, aging, clock
        self.oracle = oracle
        self.first_block_first = bool(first_block_first) and policy not in ("fcfs", "spf")
        self.grow = None                          # online admission prior (srpt only)
        if prior == "grow":
            if policy != "srpt" or model is None or model.prompts is None:
                raise ValueError("prior='grow' needs the srpt policy and a profile with admission vectors")
            self.grow = GrowingPrior(model.prompts)
            if prior_base is not None:            # (vectors, total steps) of requests served earlier
                self.grow.add_many(*prior_base)
            self.grow_version = self.grow.version
        elif prior != "static":
            raise ValueError(f"unknown admission prior {prior!r}")
        # --policy-prior-table: an external predictor's estimate of a listed request's total forwards replaces its
        # prompt neighbours' admission prior (the mask vector, if given, still replaces it after the first forward)
        if prior_table is not None and (policy != "srpt" or prior != "static" or model is None):
            raise ValueError("a prior table needs the srpt policy with a profile and the static admission prior")
        self.prior_table = None if prior_table is None else {str(k): float(v) for k, v in prior_table.items()}
        # --policy-estimate: how the neighbours' remaining forwards become one number. mean
        # (FS), gittins (the Gittins index of their distribution: a request likely to end soon goes first even if
        # its mean is long, SageSched, arXiv 2603.07917) or cvar (the mean plus beta times the mean of its upper 10%,
        # TIE, arXiv 2604.00499, with a fixed beta).
        if estimate not in ESTIMATES:
            raise ValueError(f"unknown estimate {estimate!r}; choose from {ESTIMATES}")
        if estimate != "mean" and (policy != "srpt" or model is None or prior_table is not None):
            raise ValueError("an estimate other than the mean needs the srpt policy with a profile and no prior table")
        if estimate == "cvar" and not float(estimate_beta) >= 0:
            raise ValueError(f"bad estimate beta {estimate_beta!r}")
        self.estimate, self.estimate_beta = estimate, float(estimate_beta)
        self.oracle_mean = float(np.mean([sum(s) for s in oracle.values()])) if oracle else 0.0
        self.gittins = GittinsPolicy(model) if policy == "gittins" else None
        # --policy-row-contention: the decode work priced by the rows' contention
        if row_contention is not None:
            if policy not in ("srpt", "oracle") or session is not None or prefill_cost is None:
                raise ValueError("row_contention needs the srpt or oracle policy with prefill_cost (no session order)")
            if estimate != "mean":
                raise ValueError("row_contention prices the mean estimate only")
            theta, tau, floor, max_rows = row_contention
            if not 0 < float(theta) <= 1 or not float(tau) > 0 or not 0 <= float(floor) <= 1 or int(max_rows) < 1:
                raise ValueError(f"bad row contention {row_contention!r}")
            row_contention = (float(theta), float(tau), float(floor), int(max_rows))
        self.row_contention = row_contention
        self.contention_w = 0.0                   # the share of recent plans with full rows
        self._contention_t = None                 # the clock at the last plan
        self._contention_full = 0.0               # whether the last plan's rows were full
        self.priced_w = None if row_contention is None else row_contention[2]   # the w the priorities were priced with
        self.reprices = 0
        self.decode_rows: dict[str, float] = {}   # with row_contention: each request's decode work, unpriced
        self.states: dict[str, RequestState] = {}
        self.arrival: dict[str, float] = {}
        self.base: dict[str, float] = {}          # priority before aging, recomputed at block boundaries
        self.in_block: dict[str, int] = {}        # forwards spent in a block that a plan left mid-way
        self.memo: dict[str, tuple[int, float]] = {}   # (blocks done, priority at that block boundary)
        self.sent: dict[str, float] = {}          # last value sent to the native scheduler
        self.sent_base: dict[str, object] = {}    # what it was computed from: aging, the value before aging;
                                                  # boost, (estimate, first block not finished)
        self.aging_refresh = float(aging_refresh)
        self._aged_at = float("-inf")             # when every aged priority was last sent
        # Requests a table did not list, which fall back to another estimate: --policy-prior-table's (the prompt
        # neighbours' prior), the Oracle's (the SRPT estimate, or the table's mean). Each kind is logged at its first
        # miss; the counts go out with the adapter's records (``RequestPolicy.record``).
        self.misses = {"prior_table": 0, "oracle": 0}
        self._oracle_missed: set[str] = set()

    def admit(self, rid: str, prompt_tokens: int, emb=None, prefill=None, prior=None) -> None:
        """``prefill``: (uncached, cached) prompt tokens of the prefill at arrival (with ``prefill_cost``). ``prior``:
        ``admission_prior(emb)``, computed already off the engine thread."""
        self.states[rid] = RequestState(prompt_tokens=int(prompt_tokens), emb=emb)
        if self.prior_table is not None and rid in self.prior_table:
            self.states[rid].prompt_prior = self.prior_table[rid]
        else:
            if self.prior_table is not None:
                self._miss("prior_table", rid, "uses the prompt neighbours' prior instead")
            if prior is not None:
                self.states[rid].prompt_prior = float(prior)
        self.arrival[rid] = self.clock()
        if self.session is not None:
            sid, k = session_of(rid)
            self.round_of[rid] = (sid, k)
            self.sessions.setdefault(sid, {"start": self.arrival[rid], "att": 0.0, "est": None, "est_k": 0})
        if self.prefill_cost is not None and prefill is not None and prefill[0] > 0:
            self.prefill_rows[rid] = self.prefill_ms(*prefill) / (self.step_s * 1000.0)
        self.base[rid] = self._priority(rid, self.states[rid])

    def admission_prior(self, emb):
        """The prompt neighbours' mean total forwards for an admission vector: the estimate ``admit`` would retrieve
        (``PromptNeighbors.predict_total``, read-only, so any thread may call it). None
        where the policy's admission estimate is something else."""
        prompts = getattr(self.model, "prompts", None)
        if (emb is None or prompts is None or self.policy != "srpt" or self.estimate != "mean"
                or self.session is not None or self.grow is not None):
            return None
        return float(prompts.predict_total(emb))

    def prefill_ms(self, uncached: int, cached: int) -> float:
        a, b = self.prefill_cost
        n = float(uncached)
        return a * n + b * n * (float(cached) + n / 2.0) / 1000.0

    def started(self, rid: str) -> None:
        """The request is in a plan: its prefill is under way, so it no longer counts towards its work."""
        if self.session == "plas" and rid in self.states:
            self.run_from.setdefault(rid, self.clock())
        if self.prefill_rows.pop(rid, None) is not None and rid in self.states:
            self.base[rid] = self._priority(rid, self.states[rid])
        if self.first_step_first and rid in self.states and rid not in self.masked and rid not in self.probing:
            self.probing.add(rid)                   # its first denoising step before anything else
            self.base[rid] = self._priority(rid, self.states[rid])

    def mask_vector(self, rid: str, emb) -> None:
        """The request ran its first denoising step; ``emb`` is its mask vector. Once per request."""
        st = self.states.get(rid)
        if self.session == "srpt":                # the session's estimate, from this round on
            if st is None or rid in self.masked or rid not in self.round_of:
                return
            self.masked.add(rid)
            sid, k = self.round_of[rid]
            est = float(self.session_model.predict_total(np.asarray(emb, dtype=np.float32)))
            self.sessions[sid].update(est=est, est_k=k)
            self._reprice_session(sid)
            return
        if st is None or self.model_mask is None or rid in self.masked:
            return
        self.masked.add(rid)
        self.probing.discard(rid)
        self.admit_emb[rid] = st.emb
        st.emb, st.prompt_prior = np.asarray(emb, dtype=np.float32), None
        self.memo.pop(rid, None)
        self.base[rid] = self._priority(rid, st)

    def block_done(self, rid: str, steps: int, feats: dict) -> None:
        """A decode block finished after ``steps`` forwards (including the KV refresh) with in-block
        features ``feats`` (``neighbors.block_features`` keys)."""
        st = self.states.get(rid)
        if st is None:
            return
        st.steps.append(int(steps))
        st.eos.append(feats.get("eos_mass_max"))
        st.feats.append({"steps": int(steps), **feats})
        self.in_block.pop(rid, None)
        self.base[rid] = self._priority(rid, st)

    def block_progress(self, rid: str, forwards: int) -> None:
        """A fixed-length plan left the request ``forwards`` forwards into its current block (0: at a block
        boundary). Remaining-work priorities count those forwards as done."""
        st = self.states.get(rid)
        if st is None:
            return
        if forwards > 0:
            self.in_block[rid] = int(forwards)
        else:
            self.in_block.pop(rid, None)
        self.base[rid] = self._priority(rid, st)

    def finish(self, rid: str, completed: bool = False) -> None:
        st = self.states.get(rid)
        emb = None if st is None else self.admit_emb.get(rid, st.emb)     # the base holds admission vectors
        if completed and self.grow is not None and emb is not None and st.steps:
            self.grow.add(emb, float(sum(st.steps)))
        repriced = None
        if self.session is not None:              # the round's service joins its session's attained service
            rk, began = self.round_of.pop(rid, None), self.run_from.pop(rid, None)
            if rk is not None and began is not None:
                self.sessions[rk[0]]["att"] += self.clock() - began
                repriced = rk[0]
        for d in (self.states, self.arrival, self.base, self.sent, self.sent_base, self.in_block, self.memo,
                  self.admit_emb, self.prefill_rows, self.decode_rows):
            d.pop(rid, None)
        self.masked.discard(rid)
        self.probing.discard(rid)
        if repriced is not None:
            self._reprice_session(repriced)

    def _reprice_session(self, sid: str) -> None:
        """Every live round of session ``sid`` gets its session's new priority: a round admitted before its
        session's estimate or attained service moved (its previous round's finish reaches the policy one plan late,
        and a session's next round often arrives in that plan) would otherwise keep the old one until it ends."""
        for rid, (s, _) in self.round_of.items():
            if s == sid and rid in self.states:
                self.base[rid] = self._priority(rid, self.states[rid])

    def _session_priority(self, rid: str) -> float:
        sid, k = self.round_of[rid]
        s = self.sessions[sid]
        if self.session == "fcfs":
            return s["start"] - self.t0
        if self.session == "plas":
            return s["att"]
        if self.session == "oracle" and sid in self.session_rounds:
            rounds = float(max(self.session_rounds[sid] - k, 1))
        elif s["est"] is not None:
            rounds = max(s["est"] - (k - s["est_k"]), 1.0)
        else:
            rounds = max(self.session_prior - k, 1.0)
        return rounds * self.round_rows

    def _start(self, rid: str) -> float:
        """The time the guard boosts from: the request's arrival, or with a session order its session's start."""
        rk = self.round_of.get(rid) if self.session is not None else None
        return self.arrival[rid] if rk is None else self.sessions[rk[0]]["start"]

    def _priority(self, rid: str, st: RequestState, remaining: float | None = None) -> float:
        """The request's priority (lower runs first). ``remaining``: its remaining forwards, already estimated (the
        growing prior's batch refresh in ``updates``); by default they are estimated here."""
        if self.session is not None:
            return self._session_priority(rid)
        if self.policy == "fcfs":
            return 0.0
        if self.policy == "spf":                  # the prompt's length, nothing else (no blocks, no prefill term)
            if self.boost is not None:            # the same order as a size in forwards, for the guard
                return self.prefill_ms(st.prompt_tokens, 0) / self.step_ms
            return float(st.prompt_tokens)
        if rid in self.probing:                   # first_step_first: the first denoising step, then the mask's rank
            return FIRST_BLOCK
        if self.first_block_first and st.blocks_done == 0 and self.boost is None:
            return FIRST_BLOCK                    # with boost the estimate stays; _boosted adds FIRST_BLOCK
        if self.policy == "mlfq":                 # the forwards run so far, finished blocks and the open one
            used = sum(st.steps) + self.in_block.get(rid, 0)
            return float((used // self.mlfq_quantum + 1).bit_length() - 1)
        index = self.policy == "gittins" and st.blocks_done == 0
        # The retrieval (or the index) depends on the finished blocks only. block_progress asks again after
        # every plan that leaves the request inside a block, which is every forward with plans of one
        # forward, so the value is kept until a block ends. The growing prior changes between blocks.
        memo = self.memo.get(rid)
        growing = self.grow is not None and st.blocks_done == 0 and rid not in self.masked
        if remaining is not None and not index:
            value = remaining
        elif memo is not None and memo[0] == st.blocks_done and not growing:
            value = memo[1]
        else:
            value = 1.0 / max(float(self.gittins.index(st)), 1e-12) if index else self._remaining(rid, st)
            self.memo[rid] = (st.blocks_done, value)
        if index:
            return value
        # a fixed-length plan may leave a request mid-block: the forwards spent there are done
        spent = self.in_block.get(rid, 0)
        value = max(value - spent, 1.0) if spent else value
        if self.context_cost is not None:          # a forward of this row reads its whole context
            context = st.prompt_tokens + self.block_tokens * st.blocks_done
            value *= 1.0 + self.context_cost * context / (1000.0 * self.step_ms)
        if self.unmasked_factor != 1.0 and rid not in self.masked:
            value *= self.unmasked_factor         # an admission estimate passes a mask estimate only K times smaller
        if self.row_contention is not None:       # the decode work counts as much as the rows are contended
            self.decode_rows[rid] = value
            return self.prefill_rows.get(rid, 0.0) + self.priced_w * value
        return value + self.prefill_rows.get(rid, 0.0)

    def observe_plan(self, rows: int) -> bool:
        """--policy-row-contention: a plan of ``rows`` decode rows is about to run. Updates w, the time-weighted
        share of plans whose rows were full: the time since the last plan is the time that plan ran, so it counts with
        that plan's fullness. Prices every priority again once w has moved by REPRICE_STEP; returns True then.
        Without row_contention it does nothing."""
        if self.row_contention is None:
            return False
        theta, tau, floor, max_rows = self.row_contention
        now = self.clock()
        if self._contention_t is not None:
            dt = max(now - self._contention_t, 0.0)
            self.contention_w += -math.expm1(-dt / tau) * (self._contention_full - self.contention_w)
        self._contention_t = now
        self._contention_full = 1.0 if rows >= theta * max_rows else 0.0
        w = max(self.contention_w, floor)
        if abs(w - self.priced_w) < REPRICE_STEP:
            return False
        self.priced_w = w
        self.reprices += 1
        for rid, d in self.decode_rows.items():
            if rid in self.base and rid not in self.probing:
                self.base[rid] = self.prefill_rows.get(rid, 0.0) + w * d
        return True

    def _remaining(self, rid: str, st: RequestState) -> float:
        if self.policy == "oracle":
            steps = self.oracle.get(rid)
            if steps is not None:                 # a block beyond the table: one more block of unknown length
                return float(sum(steps[st.blocks_done:])) if st.blocks_done < len(steps) else 1.0
            if rid not in self._oracle_missed:
                self._oracle_missed.add(rid)
                self._miss("oracle", rid, "uses the SRPT estimate" if self.model is not None else "uses the table's mean")
            if self.model is None:
                return self.oracle_mean
            return float(self.model.expected_remaining_steps(st))
        if self.grow is not None and st.blocks_done == 0 and st.emb is not None and rid not in self.masked:
            return float(self.grow.predict(st.emb))
        model = self.model_mask if rid in self.masked else self.model
        if self.estimate == "mean":
            return float(model.expected_remaining_steps(st))
        values, weights = model.remaining_samples(st)
        if self.estimate == "gittins":
            return gittins_of_samples(values, weights)
        return cvar_score(values, weights, beta=self.estimate_beta)

    def _miss(self, table: str, rid: str, fallback: str) -> None:
        self.misses[table] += 1
        if self.misses[table] == 1:
            _log.warning("request %s is not in the %s table and %s (further misses are only counted)",
                         rid, table.replace("_", " "), fallback)

    def record(self) -> dict:
        """What the policy reports with the plan timing: the table misses so far, when there are any."""
        misses = {k: v for k, v in self.misses.items() if v}
        return {"misses": misses} if misses else {}

    def updates(self) -> dict[str, float]:
        """Priorities to send: the ones that changed since the last call and, with aging, every aged
        priority once per ``aging_refresh`` seconds."""
        now = self.clock()
        if self.grow is not None and self.grow.version != self.grow_version:
            self.grow_version = self.grow.version
            fresh = [rid for rid, st in self.states.items()
                     if st.blocks_done == 0 and st.emb is not None and rid not in self.masked]
            if fresh and (self.boost is not None or not self.first_block_first):
                pred = self.grow.predict_many([self.states[rid].emb for rid in fresh])
                for rid, remaining in zip(fresh, pred):     # with the prefill, context and contention terms
                    self.base[rid] = self._priority(rid, self.states[rid], remaining=float(remaining))
        out = {}
        if self.boost is not None:
            return self._boosted(now)
        if self.aging is None:
            for rid, p in self.base.items():
                if self.sent.get(rid) != p:
                    out[rid] = p
                    self.sent[rid] = p
            return out
        a, period = self.aging
        refresh = now - self._aged_at >= self.aging_refresh
        if refresh:
            self._aged_at = now
        for rid, base in self.base.items():
            if not refresh and self.sent_base.get(rid) == base:
                continue                            # only time has passed for this request
            p = base * (1.0 - a) ** ((now - self.arrival[rid]) / period) if base > 0 else base
            self.sent_base[rid] = base
            if self.sent.get(rid) != p:
                out[rid] = p
                self.sent[rid] = p
        return out

    def _boosted(self, now: float) -> dict[str, float]:
        """Boosted arrival times that changed. With a fixed gamma that is the requests whose estimate (or, with
        ``first_block_first``, whose first block) changed; with gamma from the work in the system also every
        request, once per ``aging_refresh`` seconds."""
        refresh = False
        if self.boost[0] == "work" and (self.gamma is None or now - self._aged_at >= self.aging_refresh):
            self._aged_at, refresh = now, True
            if self.row_contention is None:
                self.work_s = self.step_s * sum(p for p in self.base.values() if p > 0)
            else:                                   # the work in the system, not its price (see row_contention)
                self.work_s = self.step_s * sum(
                    self.prefill_rows.get(rid, 0.0) + self.decode_rows[rid] if rid in self.decode_rows else max(p, 0.0)
                    for rid, p in self.base.items())
            self.gamma = self.boost[1] / (self.work_s + self.boost_floor)
        out = {}
        for rid, base in self.base.items():
            key = (base, self.first_block_first and self.states[rid].blocks_done == 0)
            if not refresh and self.sent_base.get(rid) == key:
                continue
            p = self._start(rid) - self.t0 - boost(base * self.step_s, self.gamma) if base > 0 else base
            if key[1]:                              # first blocks before started requests, in the guard's order
                p += FIRST_BLOCK
            self.sent_base[rid] = key
            if self.sent.get(rid) != p:
                out[rid] = p
                self.sent[rid] = p
        return out

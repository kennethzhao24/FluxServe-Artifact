"""fluxserve launch refuses configurations that would run wrong without a word, and states its request policy.

- delta (--policy-boost-step-ms) is required wherever the policy converts milliseconds into forwards or back: the
  prefill and context costs and the starvation guard (a session order's guard counts in rounds). It had a silent
  default of 1.4 ms, so a lane that lost its delta ran a mis-scaled formula.
- A host tier (--kv-host-pages) needs memory admission: with the native admission alone the scheduler can retract
  every resident and run empty plans forever.
- FLUX_DECODE_TRACE records one block per row and plan, so it is refused together with --decode-plan-forwards.
- The start-up banner holds the resolved request policy and adapter settings.
- bench_offline renders chats as the server does (the checkpoint template for Nemotron, I-DLM, Gemma, LLaDA2.2).
Driven through test_model_dispatch's stubbed launch."""

import json

import pytest

from fluxserve.backend.entrypoints.api_utils import resolved_config
from fluxserve.cli import bench_offline, launch
from test_model_dispatch import CONFIGS, _Dispatched, _launch, wiring  # noqa: F401  (the fixture)

PAGED = ["--scheduler-policy", "paged", "--attention-backend", "fa4", "--max-num-seqs", "8", "--block-length", "32"]
FS = [*PAGED, "--request-policy", "srpt", "--policy-profile", "p.npz", "--policy-prefill-cost", "0.1,0.02"]


@pytest.fixture
def policy_stubs(monkeypatch):
    """The policy pieces a srpt launch loads, without their files."""
    import test_model_dispatch

    monkeypatch.setattr(test_model_dispatch._StubRunner, "model", None, raising=False)
    monkeypatch.setattr(launch, "load_profile", lambda *a, **k: None)
    monkeypatch.setattr(launch, "full_input_embedding_table", lambda model: None)
    built = []

    class Policy:
        def __init__(self, name, profile, **kwargs):
            built.append(kwargs)

    monkeypatch.setattr(launch, "RequestPolicy", Policy)
    monkeypatch.setattr(launch, "PolicySchedulerAdapter", lambda **kw: type("S", (), {"kind": "policy", **kw})())
    monkeypatch.setattr(launch, "TokenVectorizer", lambda table: None)
    return built


@pytest.mark.parametrize("extra", [[], ["--policy-context-cost", "0.5"]])
def test_a_cost_without_delta_is_refused(wiring, policy_stubs, extra):
    with pytest.raises(ValueError, match="needs --policy-boost-step-ms"):
        _launch(wiring, "nemotron", *FS, *extra)


def test_the_guard_without_delta_is_refused(wiring, policy_stubs):
    with pytest.raises(ValueError, match="--policy-boost needs --policy-boost-step-ms"):
        _launch(wiring, "nemotron", *PAGED, "--request-policy", "srpt", "--policy-profile", "p.npz",
                "--policy-boost", "2")


def test_delta_reaches_the_policy_and_the_banner(wiring, policy_stubs):
    _launch(wiring, "nemotron", *FS, "--policy-boost-step-ms", "0.37", "--policy-row-contention", "0.9,5")
    assert policy_stubs[0]["boost_step_ms"] == 0.37
    _, kwargs = wiring.served[0]
    policy = kwargs["policy_config"]
    assert policy["request_policy"] == "srpt" and policy["step_ms"] == 0.37
    assert policy["prefill_cost"] == [0.1, 0.02] or tuple(policy["prefill_cost"]) == (0.1, 0.02)
    assert policy["max_resident_requests"] == 8 and policy["block_tokens"] == 32
    banner = resolved_config({"s": 1}, {"r": 2}, policy)
    assert json.loads(json.dumps(banner))["policy"]["step_ms"] == 0.37


def test_without_a_cost_no_delta_is_needed(wiring, policy_stubs):
    _launch(wiring, "nemotron", *PAGED, "--request-policy", "mlfq")
    assert "boost_step_ms" not in policy_stubs[0]
    assert wiring.served[0][1]["policy_config"]["request_policy"] == "mlfq"


def test_a_host_tier_needs_memory_admission(wiring):
    with pytest.raises(ValueError, match="--kv-host-pages needs --kv-admission memory"):
        _launch(wiring, "nemotron", *PAGED, "--kv-host-pages", "64")
    _launch(wiring, "nemotron", *PAGED, "--kv-host-pages", "64", "--kv-admission", "memory")


def test_the_decode_trace_is_refused_with_plans(wiring, monkeypatch):
    monkeypatch.setenv("FLUX_DECODE_TRACE", "/tmp/trace")
    with pytest.raises(ValueError, match="FLUX_DECODE_TRACE"):
        _launch(wiring, "nemotron", *PAGED, "--decode-plan-forwards", "2")


def test_bench_offline_renders_nemotron_chats_with_its_template(wiring, monkeypatch):
    seen = []

    def load_inputs(*args, apply_chat_template=False, **kwargs):
        seen.append(apply_chat_template)
        raise _Dispatched

    monkeypatch.setattr(bench_offline, "load_inputs", load_inputs)
    wiring.model_config = CONFIGS["nemotron"]()
    args = launch.build_parser().parse_args(["bench_offline", "--model", "m", "--dataset", "d.jsonl",
                                             "--output-dir", str(wiring.tmp_path)])
    with pytest.raises(_Dispatched):
        bench_offline.bench_offline(args)
    assert seen == [True]


@pytest.mark.parametrize("flags,match", [
    (["--random-weights-manifest", "m.json"], "needs --random-weights"),
    (["--random-weights"], "LLaDA2.x checkpoints only"),
    (["--decode-fused-vocab"], "LLaDA2.x FA4 runner"),
    (["--moe-fp4-backend", "cutlass"], "needs --moe-fp4 w4a4"),
    (["--moe-bf16-backend", "cutlass", "--moe-fp4", "w4a4", "--moe-fp4-backend", "cutlass"], "runs BF16 experts"),
    (["--moe-autotune-cache", "t.json"], "needs --moe-bf16-backend cutlass"),
    (["--gemma-sliding-attention", "fa4"], "needs Diffusion-Gemma"),
    (["--linear-fp8-backend", "cutlass"], "needs --linear-fp8 w8a8"),
    (["--linear-fp8-layers", "mlp"], "needs --linear-fp8 w8a8"),
])
def test_flags_that_would_do_nothing_are_refused(wiring, flags, match):
    with pytest.raises(ValueError, match=match):
        _launch(wiring, "nemotron", *PAGED, *flags)


@pytest.mark.parametrize("cache", [[], ["--kv-cache-dtype", "fp8_e4m3"]])
def test_gemma_s_sliding_fa4_takes_either_cache(wiring, cache):
    """fa4 / auto run E4M3 on SM120 and BF16 on SM100, which the runner checks by the GPU."""
    _launch(wiring, "gemma", "--gemma-sliding-attention", "fa4", *cache)


def test_gemma_s_sliding_fi8_needs_the_e4m3_cache(wiring):
    with pytest.raises(ValueError, match="fi8 needs --kv-cache-dtype fp8_e4m3"):
        _launch(wiring, "gemma", "--gemma-sliding-attention", "fi8")


@pytest.mark.parametrize("flags", [
    [],
    ["--gemma-sliding-attention", "fa4", "--gemma-full-k-from-v"],          # no decode graphs
    ["--use-decode-cuda-graph", "--gemma-full-k-from-v"],                  # the sliding layers on FlashInfer
    ["--use-decode-cuda-graph", "--gemma-sliding-attention", "fa4"],       # the full layers on FlashInfer
])
def test_gemma_s_mixed_graphs_need_per_row_causal_kernels(wiring, flags):
    with pytest.raises(ValueError, match="--gemma-mixed-graphs needs"):
        _launch(wiring, "gemma", "--gemma-mixed-graphs", *flags)


@pytest.mark.parametrize("flags,match", [
    ([], "needs --gemma-full-k-from-v"),
    (["--gemma-full-k-from-v", "--kv-cache-dtype", "fp8_e4m3"], "runs the BF16 cache"),
    (["--gemma-full-k-from-v"], None),
])
def test_gemma_s_full_mla_reads_the_bf16_k_from_v_cache(wiring, flags, match):
    if match is None:
        _launch(wiring, "gemma", "--gemma-full-mla", *flags)
        return
    with pytest.raises(ValueError, match=match):
        _launch(wiring, "gemma", "--gemma-full-mla", *flags)


def test_a_policy_setting_the_policy_does_not_read_is_warned(wiring, policy_stubs, caplog):
    import logging

    with caplog.at_level(logging.WARNING):
        _launch(wiring, "nemotron", *PAGED, "--request-policy", "fcfs", "--policy-profile", "p.npz",
                "--policy-mlfq-quantum", "32")
    text = caplog.text
    assert "--policy-profile has no effect" in text and "--policy-mlfq-quantum has no effect" in text


def test_the_server_s_output_cap_is_the_default_of_a_request_without_one(wiring):
    _launch(wiring, "nemotron", "--max-new-tokens", "777")
    engine, _ = wiring.served[0]
    assert engine.server_args.default_max_tokens == 777
    args = launch.build_parser().parse_args(["launch", "--model", "m", "--no-trust-remote-code"])
    assert args.trust_remote_code is False
    assert launch.build_parser().parse_args(["launch", "--model", "m"]).trust_remote_code is True


def test_nemotron_s_flashinfer_attention_refuses_an_fp8_cache_at_start_up(wiring):
    with pytest.raises(ValueError, match="an FP8 KV cache needs --attention-backend fa4"):
        _launch(wiring, "nemotron", "--attention-backend", "flashinfer", "--kv-cache-dtype", "fp8_e4m3")


def test_w8a8_linears_reach_nemotron_s_runner(wiring):
    engine = _launch(wiring, "nemotron", *PAGED, "--linear-fp8", "w8a8", "--linear-fp8-backend", "cutlass")
    assert (engine.server_args.linear_fp8, engine.server_args.linear_fp8_backend) == ("w8a8", "cutlass")


def test_w8a8_linears_are_refused_for_another_model(wiring):
    with pytest.raises(ValueError, match="quantizes Nemotron-Labs-Diffusion's linear layers"):
        _launch(wiring, "gemma", "--linear-fp8", "w8a8")


def test_the_idle_plan_length_needs_a_shorter_plan_length(wiring):
    with pytest.raises(ValueError, match="--decode-plan-forwards-idle needs"):
        _launch(wiring, "nemotron", *PAGED, "--decode-plan-forwards-idle", "4")          # no plans
    with pytest.raises(ValueError, match="--decode-plan-forwards-idle needs"):
        _launch(wiring, "nemotron", *PAGED, "--decode-plan-forwards", "4", "--decode-plan-forwards-idle", "4")
    engine = _launch(wiring, "nemotron", *PAGED, "--decode-plan-forwards", "2", "--decode-plan-forwards-idle", "4")
    assert (engine.server_args.decode_plan_forwards, engine.server_args.decode_plan_forwards_idle) == (2, 4)


def test_the_plan_length_rules_are_wired_for_llada_gemma_and_nemotron_not_idlm():
    from fluxserve.cli.family import Family
    from fluxserve.cli.launch_checks import RULES

    args = launch.build_parser().parse_args(["launch", "--model", "m", "--scheduler-policy", "paged",
                                             "--decode-plan-forwards", "2", "--decode-plan-forwards-idle", "4"])
    args.decode_plan_forwards_busy, args.decode_plan_forwards_queued, args.decode_plan_forwards_prefill = 1, 8, 8
    for flag in ("--decode-plan-forwards-idle", "--decode-plan-forwards-busy", "--decode-plan-forwards-queued",
                 "--decode-plan-forwards-prefill"):
        message = f"{flag} is wired for LLaDA2.x, Diffusion-Gemma and Nemotron, not I-DLM"
        rules = [r for r in RULES if isinstance(r, tuple) and r[2] == message]
        assert len(rules) == 1, flag
        _, violated, _ = rules[0]
        assert violated(args, Family(idlm=True))
        for family in (Family(), Family(gemma=True), Family(nemotron=True)):     # LLaDA2.x, Gemma, Nemotron
            assert not violated(args, family)


def test_the_busy_plan_length_needs_a_longer_plan_length(wiring):
    with pytest.raises(ValueError, match="--decode-plan-forwards-busy needs"):
        _launch(wiring, "nemotron", *PAGED, "--decode-plan-forwards", "2", "--decode-plan-forwards-busy", "2")
    with pytest.raises(ValueError, match="--decode-plan-forwards-busy needs"):
        _launch(wiring, "nemotron", *PAGED, "--decode-plan-forwards-busy", "1")
    engine = _launch(wiring, "nemotron", *PAGED, "--decode-plan-forwards", "2", "--decode-plan-forwards-idle", "4",
                     "--decode-plan-forwards-busy", "1", "--decode-plan-busy-queue", "16")
    assert (engine.server_args.decode_plan_forwards_busy, engine.server_args.decode_plan_busy_queue) == (1, 16)


def test_the_busy_and_queued_plan_lengths_run_under_tensor_parallelism():
    from fluxserve.cli.launch_checks import RULES

    # rank 0 sends its counts with each plan (distributed_executor), so neither flag is refused at --tp-size > 1
    assert not [r for r in RULES if isinstance(r, tuple) and "engine's rank" in r[2]]


def test_the_queued_plan_length_needs_a_shorter_plan_length(wiring):
    with pytest.raises(ValueError, match="--decode-plan-forwards-queued needs"):
        _launch(wiring, "nemotron", *PAGED, "--decode-plan-forwards", "4", "--decode-plan-forwards-queued", "4")
    with pytest.raises(ValueError, match="--decode-plan-forwards-queued needs"):
        _launch(wiring, "nemotron", *PAGED, "--decode-plan-forwards-queued", "8")
    engine = _launch(wiring, "nemotron", *PAGED, "--decode-plan-forwards", "4", "--decode-plan-forwards-queued", "8")
    assert (engine.server_args.decode_plan_forwards, engine.server_args.decode_plan_forwards_queued) == (4, 8)


def test_the_prefill_plan_length_needs_plans_and_decode_with_prefill(wiring):
    with pytest.raises(ValueError, match="--decode-plan-forwards-prefill needs --decode-plan-forwards"):
        _launch(wiring, "nemotron", *PAGED, "--scheduler-decode-with-prefill", "--decode-plan-forwards", "4",
                "--decode-plan-forwards-prefill", "4")
    with pytest.raises(ValueError, match="--decode-plan-forwards-prefill needs --scheduler-decode-with-prefill"):
        _launch(wiring, "nemotron", *PAGED, "--decode-plan-forwards", "4", "--decode-plan-forwards-prefill", "8")
    engine = _launch(wiring, "nemotron", *PAGED, "--scheduler-decode-with-prefill", "--decode-plan-forwards", "4",
                     "--decode-plan-forwards-prefill", "8")
    assert (engine.server_args.decode_plan_forwards, engine.server_args.decode_plan_forwards_prefill) == (4, 8)


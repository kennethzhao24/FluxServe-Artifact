"""A waiting request's uncached prefill in its remaining work (--policy-prefill-cost),
the adapter that passes it from its mirror of the device cache, the agent workload builder and the
clients' requests with token ids."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from fluxserve.backend.engine.request import RequestState
from flux_policy.policy import RequestPolicy, parse_prefill_cost

STEP_MS = 2.0
TOOLS = Path(__file__).resolve().parents[2] / "tools" / "sched"


def _tool(name):
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _policy(steps: dict, cost=(0.01, 0.002), **kw):
    clock = {"t": 100.0}
    policy = RequestPolicy("oracle", oracle={rid: list(s) for rid, s in steps.items()}, boost_step_ms=STEP_MS,
                           clock=lambda: clock["t"], prefill_cost=cost, **kw)
    return policy, clock


def test_spec():
    assert parse_prefill_cost(None) is None
    assert parse_prefill_cost("0.01,0.002") == (0.01, 0.002) and parse_prefill_cost("0.02,0") == (0.02, 0.0)
    for bad in ("0.01", "0,0", "-1,0", "a,b", "1,2,3"):
        with pytest.raises(ValueError):
            parse_prefill_cost(bad)
    with pytest.raises(ValueError):
        RequestPolicy("fcfs", prefill_cost=(0.01, 0.0))


def test_the_prefill_adds_to_the_work_until_the_request_is_in_a_plan():
    policy, _ = _policy({"r": [30, 20]})
    policy.admit("r", 4200, prefill=(4096, 1024))
    ms = 0.01 * 4096 + 0.002 * 4096 * (1024 + 2048) / 1000.0
    assert policy.prefill_ms(4096, 1024) == pytest.approx(ms)
    assert policy.base["r"] == pytest.approx(50.0 + ms / STEP_MS)
    policy.started("r")
    assert policy.base["r"] == 50.0
    policy.started("r")                         # once only
    assert policy.base["r"] == 50.0
    policy.admit("s", 64, prefill=(0, 4096))    # a fully cached prompt has no prefill to do
    assert "s" not in policy.prefill_rows


def test_equal_decodes_are_admitted_shortest_prefill_first():
    policy, _ = _policy({"long": [40], "short": [40], "cached": [40]})
    policy.admit("long", 9000, prefill=(8960, 0))
    policy.admit("short", 9000, prefill=(1024, 0))
    policy.admit("cached", 9000, prefill=(64, 8896))
    keys = policy.updates()
    assert sorted(keys, key=keys.get) == ["cached", "short", "long"]


def test_the_guard_counts_the_prefill_in_the_work_in_the_system():
    policy, clock = _policy({"a": [10], "b": [10]}, boost=("work", 1.0))
    policy.admit("a", 9000, prefill=(8960, 0))
    policy.admit("b", 64)
    policy.updates()
    with_prefill = policy.work_s
    policy.started("a")
    clock["t"] += 2.0                            # the next refresh of gamma
    policy.updates()
    assert with_prefill == pytest.approx(policy.work_s + policy.prefill_ms(8960, 0) / 1000.0)
    policy.finish("a")
    assert "a" not in policy.prefill_rows


class _Adapter:
    """PolicySchedulerAdapter's submit and first-plan hook on a stub native scheduler."""

    def __new__(cls, policy, mirror_pages=None, page_size=64):
        from fluxserve.backend.engine.scheduler_adapter import PolicySchedulerAdapter, PrefixCacheMirror

        adapter = object.__new__(PolicySchedulerAdapter)
        adapter.policy, adapter.vectorizer, adapter._log = policy, None, None
        adapter.page_size, adapter.max_model_len, adapter.full_prompt_prefill = page_size, 65536, False
        adapter._active, adapter._prefill_length, adapter.cached_tokens = set(), {}, {}
        adapter.prefix_totals = {"requests": 0, "prefill_tokens": 0, "cached_tokens": 0}
        adapter.prefix_mirror = PrefixCacheMirror(page_size) if mirror_pages is not None else None
        events = []
        if mirror_pages is not None:
            parent = None
            for i, page in enumerate(mirror_pages):
                events.append(SimpleNamespace(kind="BlockStored", block_hashes=[1000 + i], parent_block_hash=parent,
                                              token_ids=page, block_size=page_size))
                parent = 1000 + i
        adapter._scheduler = SimpleNamespace(drain_kv_events=lambda: [events.pop(0) for _ in range(len(events))],
                                             submit_requests=lambda specs: None)
        adapter._request_spec_cls = lambda: SimpleNamespace()
        return adapter


def test_the_adapter_passes_the_uncached_prefill_from_its_mirror():
    tokens = list(range(1000, 1000 + 300))
    pages = [tokens[i : i + 64] for i in range(0, 192, 64)]       # three pages of the prompt are cached
    policy, _ = _policy({"r": [20], "s": [20]})
    adapter = _Adapter(policy, mirror_pages=pages)
    adapter.submit([RequestState(rid="r", input_ids=tokens, max_new_tokens=64),
                    RequestState(rid="s", input_ids=list(range(5, 305)), max_new_tokens=64)])
    # r: prefill floor 256, 192 cached, so 64 to do; s: nothing cached, 256 to do
    assert policy.prefill_rows["r"] == pytest.approx(policy.prefill_ms(64, 192) / STEP_MS)
    assert policy.prefill_rows["s"] == pytest.approx(policy.prefill_ms(256, 0) / STEP_MS)
    adapter.on_first_plan("r", 192)
    assert "r" not in policy.prefill_rows and "s" in policy.prefill_rows


def test_without_the_cache_the_whole_prefill_counts():
    policy, _ = _policy({"r": [20]})
    adapter = _Adapter(policy)
    adapter.submit([RequestState(rid="r", input_ids=list(range(130)), max_new_tokens=64)])
    assert policy.prefill_rows["r"] == pytest.approx(policy.prefill_ms(128, 0) / STEP_MS)


class _Tokenizer:
    """One token per character (ord), the role tags of LLaDA2.x as single tokens."""

    TAGS = {"<role>SYSTEM</role>": [-1], "<|role_end|>": [-2], "<role>HUMAN</role>": [-3], "<role>ASSISTANT</role>": [-4]}

    def encode(self, text, add_special_tokens=False):
        out, i = [], 0
        while i < len(text):
            for tag, ids in self.TAGS.items():
                if text.startswith(tag, i):
                    out += ids
                    i += len(tag)
                    break
            else:
                out.append(ord(text[i]))
                i += 1
        return out


def test_agent_prompts_share_exactly_the_blocks_the_trace_shares():
    agent = _tool("agent_trace")
    tok = _Tokenizer()
    blocks = agent.Blocks(tok, np.arange(100000, 160000))
    rows = [{"timestamp": 1000, "input_length": 1300, "output_length": 5, "hash_ids": [0, 1, 2]},
            {"timestamp": 1500, "input_length": 2000, "output_length": 5, "hash_ids": [0, 1, 3, 4]},
            {"timestamp": 4000, "input_length": 900, "output_length": 5, "hash_ids": [5, 6]},
            {"timestamp": 4100, "input_length": 99999, "output_length": 5, "hash_ids": list(range(7, 200))}]
    tasks = [{"messages": [{"role": "user", "content": f"task {i}"}], "metadata": {"task_id": f"t/{i}",
                                                                                   "dataset": "gsm8k"}}
             for i in range(4)]
    out, times = agent.build(rows, tasks, tok, blocks, max_model_len=20000, max_tokens=100, start=7)
    assert len(out) == 3 and np.allclose(times, [0.0, 0.5, 3.0])                # the long one is left out
    a, b, c = (r["input_ids"] for r in out)
    assert len(blocks(0)) == agent.BLOCK and blocks(0) != blocks(1) and blocks(0) == blocks(0)
    common = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)
    assert common == 1 + 2 * agent.BLOCK                       # the head and the blocks of ids 0 and 1
    assert a[: 1 + 2 * agent.BLOCK] == [-1] + blocks(0) + blocks(1) and a[1 + 2 * agent.BLOCK] == -2
    assert c[1 : 1 + agent.BLOCK] == blocks(5)
    assert a[-1] == -4 and tok.encode("<|role_end|><role>ASSISTANT</role>")[-1] == -4
    meta = out[1]["metadata"]
    assert meta["task_id"] == "agent7/8/t/1" and meta["shared_blocks"] == 2 and meta["blocks"] == 4
    assert out[0]["max_tokens"] == 100 and meta["dataset"] == "gsm8k" and meta["prompt_tokens"] == len(b)
    assert np.allclose(agent.scale_arrivals(np.array([0.0, 1.0, 4.0]), 1.0), [0.0, 0.5, 2.0])


def test_rows_with_token_ids_go_to_the_completions_endpoint():
    for name in ("online_client", "calib_client"):
        client = _tool(name)
        url, payload = client.request_payload({"input_ids": [1, 2, 3], "max_tokens": 7}, 9000)
        assert url.endswith(":9000/v1/completions") and payload["input_ids"] == [1, 2, 3]
        assert payload["max_tokens"] == 7 and "messages" not in payload
        url, payload = client.request_payload({"messages": [{"role": "user", "content": "x"}]}, 9000)
        assert url.endswith("/v1/chat/completions") and payload["messages"][0]["content"] == "x"
        assert json.dumps(payload)


def test_cli_accepts_the_flags():
    from fluxserve.cli.app import build_parser

    args = build_parser().parse_args(["launch", "--model", "m", "--enable-prefix-cache",
                                      "--policy-prefill-cost", "0.01,0.002"])
    assert args.enable_prefix_cache and args.policy_prefill_cost == "0.01,0.002"
    args = build_parser().parse_args(["launch", "--model", "m"])
    assert not args.enable_prefix_cache and args.policy_prefill_cost is None

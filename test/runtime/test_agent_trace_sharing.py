"""agent_trace.py counts a request's shared blocks against the requests it writes out only: a request left out for
its length shares nothing with the later ones (its blocks were counted as shared before)."""

import numpy as np

from test_sched_policy_prefill import _Tokenizer, _tool


def test_a_left_out_request_shares_no_blocks():
    agent = _tool("agent_trace")
    tok = _Tokenizer()
    blocks = agent.Blocks(tok, np.arange(100000, 160000))
    rows = [{"timestamp": 1000, "input_length": 99999, "output_length": 5, "hash_ids": list(range(0, 200))},
            {"timestamp": 1500, "input_length": 900, "output_length": 5, "hash_ids": [0, 1, 500]}]
    tasks = [{"messages": [{"role": "user", "content": f"task {i}"}], "metadata": {"task_id": f"t/{i}"}}
             for i in range(2)]
    out, _ = agent.build(rows, tasks, tok, blocks, max_model_len=20000, max_tokens=100, start=0)
    assert len(out) == 1                                    # the long first request is left out
    assert out[0]["metadata"]["shared_blocks"] == 0

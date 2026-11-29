"""LLaDA2.2's chats are rendered by its own chat template, LLaDA2.0 and 2.1's by LLaDA2.0's HUMAN / ASSISTANT format.

LLaDA2.2's template writes user / assistant role tags (``'<role>' + role_name + '</role>'``) and no default system
prompt, so ``prompt_utils.render_openai_messages`` gave it another model's format. The launcher recognises LLaDA2.2 by
the Levenshtein editing tokens in its config. With the checkpoints present (``HF_HOME``), the server's rendering of
sample chats is compared with the checkpoint template's own output."""

import glob
import json
import os
from types import SimpleNamespace

import pytest

from fluxserve.backend.entrypoints.http_server import _messages_to_prompt
from fluxserve.backend.entrypoints.prompt_utils import render_openai_messages
from fluxserve.cli.launch import is_llada22, uses_checkpoint_template

CHATS = [
    [{"role": "user", "content": "What is 2 + 3?"}],
    [{"role": "system", "content": "You are a careful assistant."},
     {"role": "user", "content": "Name a prime number above 10."}],
    [{"role": "user", "content": "Write a haiku about rain."},
     {"role": "assistant", "content": "Soft rain on the roof"},
     {"role": "user", "content": "Now one about snow."}],
]


def _snapshot(name):
    roots = [os.environ.get("HF_HOME", ""), os.path.expanduser("~/.cache/huggingface")]
    for root in roots:
        found = sorted(glob.glob(os.path.join(root, "hub", f"models--inclusionAI--{name}", "snapshots", "*")))
        if found and os.path.exists(os.path.join(found[0], "tokenizer_config.json")):
            return found[0]
    return None


def _config(name):
    snap = _snapshot(name)
    if snap is None or not os.path.exists(os.path.join(snap, "config.json")):
        pytest.skip(f"{name} is not in the local HF cache")
    return SimpleNamespace(**json.load(open(os.path.join(snap, "config.json"))))


def test_llada22_is_recognised_by_its_editing_tokens():
    assert is_llada22(SimpleNamespace(delete_token_id=156930, split_token_id=156931))
    assert not is_llada22(SimpleNamespace())
    assert not is_llada22(SimpleNamespace(delete_token_id=156930))


def test_which_models_use_their_checkpoint_template():
    off, on = SimpleNamespace(apply_template=False), SimpleNamespace(apply_template=True)
    llada22 = SimpleNamespace(delete_token_id=156930, split_token_id=156931)
    assert uses_checkpoint_template(off, llada22, False)
    assert not uses_checkpoint_template(off, SimpleNamespace(), False)          # LLaDA2.0 / 2.1
    assert uses_checkpoint_template(off, SimpleNamespace(), True)               # Gemma, Nemotron, I-DLM
    assert uses_checkpoint_template(on, SimpleNamespace(), False)               # --apply-template


@pytest.mark.parametrize("name,expected", [("LLaDA2.0-mini", False), ("LLaDA2.1-mini", False), ("LLaDA2.2-mini", True)])
def test_the_checkpoints_configs(name, expected):
    assert is_llada22(_config(name)) is expected


def test_llada22_chats_match_its_own_template():
    snap = _snapshot("LLaDA2.2-mini")
    if snap is None:
        pytest.skip("LLaDA2.2-mini is not in the local HF cache")
    transformers = pytest.importorskip("transformers")
    tokenizer = transformers.AutoTokenizer.from_pretrained(snap, trust_remote_code=True)
    for messages in CHATS:
        served = _messages_to_prompt(messages, tokenizer, apply_template=True)
        assert served == tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        assert "<role>user</role>" in served and served.endswith("<role>assistant</role>")
        assert "<role>HUMAN</role>" not in served
        assert served != render_openai_messages(messages)                       # what f502990 sent before

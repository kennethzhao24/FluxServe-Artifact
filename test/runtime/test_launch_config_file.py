"""fluxserve launch's defaults that make a short command line, on the CPU:

- ``--config FILE`` reads launch flags from YAML; the command line's own flags replace a file's, several files apply in
  order, and a key that is no launch flag, or a value of the wrong kind, is refused with the file and the key.
- The shipped LLaDA2.x configs (configs/llada2.x-mini.yaml) parse to the engine every compared algorithm runs on and
  pass the launch checks, alone, with FS's flags and as the BF16 engine.
- ``--moe-fp4-backend auto`` (the default) is b12x on SM120 and the CUTLASS MoE on SM100.
- ``--fp8-attention-kernel auto`` without ``--fp8-attention-table`` takes the table shipped for the GPU, and is FA4 in
  every call on SM100 or on a GPU without a table."""

import os
from types import SimpleNamespace

import pytest

from fluxserve.backend.layers.attention.fi8 import TABLE_DIR, resolve_fp8_attention, shipped_fp8_attention_table
from fluxserve.backend.layers.moe.fp4_b12x import resolve_moe_fp4_backend
from fluxserve.cli.common import normalize_attention_backend_args
from fluxserve.cli.family import Family
from fluxserve.cli.launch import parse_args
from fluxserve.cli.launch_checks import validate

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RTX = "NVIDIA RTX PRO 6000 Blackwell Server Edition"


def _write(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_a_file_s_flags_and_the_command_line_s(tmp_path):
    path = _write(tmp_path, "a.yaml", """
model: m
max-num-seqs: 1024
scheduler-policy: paged
use-decode-cuda-graph: true
moe-tuned-configs: false
cuda-graph-capture-bs: [1, 2, 4]
trust-remote-code: false
kv_cache_dtype: fp8_e4m3
threshold: 0.95
""")
    args = parse_args(["launch", "--config", path, "--max-num-seqs", "256"])
    assert args.model_name == "m" and args.config == [path]
    assert args.max_num_seqs == 256                        # the command line wins
    assert args.scheduler_policy == "paged" and args.use_decode_cuda_graph and not args.moe_tuned_configs
    assert args.cuda_graph_capture_bs == [1, 2, 4] and args.trust_remote_code is False
    assert args.kv_cache_dtype == "fp8_e4m3" and args.threshold == 0.95
    assert parse_args(["launch", f"--config={path}"]).max_num_seqs == 1024
    # a command line without a file parses as before
    assert parse_args(["launch", "--model", "m"]).config == []


def test_several_files_apply_in_order(tmp_path):
    first = _write(tmp_path, "a.yaml", "model: m\nmax-num-seqs: 1024\nmax-forward-batch: 256\n")
    second = _write(tmp_path, "b.yaml", "max-num-seqs: 512\n")
    args = parse_args(["launch", "--config", first, "--config", second])
    assert (args.max_num_seqs, args.max_forward_batch, args.config) == (512, 256, [first, second])
    args = parse_args(["launch", "--max-forward-batch", "64", "--config", first, "--config", second])
    assert (args.max_num_seqs, args.max_forward_batch) == (512, 64)    # before or after --config, the command line wins


@pytest.mark.parametrize("text,match", [
    ("model: m\nmax-num-sequences: 8\n", "'max-num-sequences' is not a flag"),
    ("model: m\nconfig: other.yaml\n", "'config' is not a flag"),
    ("model: m\nuse-decode-cuda-graph: yes please\n", "is true or false"),
    ("model: m\nmax-num-seqs: [8, 16]\n", "takes one value"),
    ("model: m\nmax-num-seqs:\n", "takes a value"),
    ("- model\n- m\n", "a mapping of launch flags"),
])
def test_a_wrong_key_or_value_is_refused(tmp_path, text, match):
    path = _write(tmp_path, "bad.yaml", text)
    with pytest.raises(SystemExit, match=match):
        parse_args(["launch", "--config", path])


def test_a_missing_file_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="--config .*missing.yaml"):
        parse_args(["launch", "--config", str(tmp_path / "missing.yaml")])


def test_moe_fp4_none_gives_back_bf16_experts(tmp_path):
    path = _write(tmp_path, "a.yaml", "model: m\nmoe-fp4: w4a4\n")
    assert parse_args(["launch", "--config", path]).moe_fp4 == "w4a4"
    assert parse_args(["launch", "--config", path, "--moe-fp4", "none"]).moe_fp4 is None
    assert parse_args(["launch", "--model", "m"]).moe_fp4 is None


DECODING = {
    "llada2.0-mini": dict(parallel_decoding="threshold", threshold=0.95, decode_fused_step=True,
                          decode_head_masked=True, decode_fused_vocab=False),
    "llada2.1-mini": dict(parallel_decoding="joint_threshold", threshold=0.5, editing_threshold=0.0, max_post_steps=16,
                          decode_fused_step=False, decode_fused_vocab=True),
    "llada2.2-mini": dict(parallel_decoding="levenshtein_joint", threshold=0.5, editing_threshold=0.0, steps=32,
                          max_post_steps=16, max_steps_per_block=1000, decode_fused_step=False, decode_fused_vocab=True),
}
FS = ["--scheduler-decode-with-prefill", "--decode-plan-forwards", "2", "--request-policy", "srpt",
      "--policy-profile", "p.npz", "--policy-mask-profile", "m.npz", "--policy-blend", "--policy-boost-step-ms",
      "0.202", "--policy-prefill-cost", "0.006415,0.000189", "--policy-context-cost", "0.00606",
      "--policy-row-contention", "0.9,5"]


@pytest.mark.parametrize("name", sorted(DECODING))
@pytest.mark.parametrize("extra", [[], FS, ["--kv-cache-dtype", "auto", "--fp8-attention-kernel", "fa4",
                                            "--moe-fp4", "none"]])
def test_the_shipped_llada_configs(name, extra):
    path = os.path.join(REPO, "configs", f"{name}.yaml")
    args = parse_args(["launch", "--config", path, *extra])
    assert args.model_name == "inclusionAI/" + name.replace("llada", "LLaDA")
    assert (args.attention_backend, args.attention_backend_explicit, args.scheduler_policy) == ("fa4", True, "paged")
    assert (args.block_length, args.max_num_seqs, args.max_forward_batch) == (32, 1024, 256)
    assert (args.max_model_len, args.max_scheduled_tokens, args.gpu_memory_utilization) == (32768, 8192, 0.55)
    assert args.use_decode_cuda_graph and args.moe_tuned_configs and args.moe_fp4_backend == "auto"
    if not extra or extra is FS:
        assert (args.kv_cache_dtype, args.fp8_attention_kernel, args.moe_fp4) == ("fp8_e4m3", "auto", "w4a4")
    else:
        assert (args.kv_cache_dtype, args.fp8_attention_kernel, args.moe_fp4) == ("auto", "fa4", None)
    for key, value in DECODING[name].items():
        assert getattr(args, key) == value, key
    normalize_attention_backend_args(args)
    validate(args, Family(), SimpleNamespace())


def test_the_fp8_attention_table_follows_the_gpu():
    shipped = os.path.join(TABLE_DIR, "fp8_attention_rtx_pro_6000.json")
    assert os.path.isfile(shipped) and shipped_fp8_attention_table(RTX) == shipped
    assert shipped_fp8_attention_table("NVIDIA B200") is None
    assert resolve_fp8_attention("auto", "", capability=(12, 0), device_name=RTX)[:2] == ("auto", shipped)
    assert resolve_fp8_attention("auto", "/t.json", capability=(12, 0), device_name=RTX)[:2] == ("auto", "/t.json")
    kernel, table, why = resolve_fp8_attention("auto", "", capability=(10, 0), device_name="NVIDIA B200")
    assert (kernel, table) == ("fa4", "") and "SM100" in why
    kernel, table, why = resolve_fp8_attention("auto", "", capability=(12, 0), device_name="NVIDIA GeForce RTX 5090")
    assert (kernel, table) == ("fa4", "") and "no table" in why
    for kernel in ("fa4", "fi8"):
        assert resolve_fp8_attention(kernel, "", capability=(10, 0), device_name="NVIDIA B200") == (kernel, "", "")


def _checked(*flags):
    args = parse_args(["launch", "--model", "m", "--scheduler-policy", "paged", "--attention-backend", "fa4",
                       "--block-length", "32", "--max-num-seqs", "8", *flags])
    normalize_attention_backend_args(args)
    validate(args, Family(), SimpleNamespace())


def test_the_launch_checks_of_the_auto_kernels():
    _checked("--kv-cache-dtype", "fp8_e4m3", "--fp8-attention-kernel", "auto")      # no table: the GPU's
    _checked("--kv-cache-dtype", "fp8_e4m3", "--fp8-attention-kernel", "auto", "--fp8-attention-table", "t.json")
    with pytest.raises(ValueError, match="--fp8-attention-table needs --fp8-attention-kernel auto"):
        _checked("--kv-cache-dtype", "fp8_e4m3", "--fp8-attention-table", "t.json")
    with pytest.raises(ValueError, match="needs --kv-cache-dtype fp8_e4m3"):
        _checked("--fp8-attention-kernel", "auto")
    _checked()                                                                       # auto backend, BF16 experts
    _checked("--moe-fp4", "w4a4", "--moe-autotune-cache", "t.json")                  # auto: CUTLASS on SM100
    with pytest.raises(ValueError, match="needs --moe-fp4 w4a4"):
        _checked("--moe-fp4", "w4a16", "--moe-fp4-backend", "cutlass")
    with pytest.raises(ValueError, match="--moe-autotune-cache keeps the CUTLASS MoE's tactics"):
        _checked("--moe-fp4", "w4a4", "--moe-fp4-backend", "b12x", "--moe-autotune-cache", "t.json")


def test_the_moe_backend_follows_the_gpu():
    assert resolve_moe_fp4_backend("auto", "w4a4", (12, 0)) == "b12x"
    assert resolve_moe_fp4_backend("auto", "w4a4", (12, 1)) == "b12x"
    assert resolve_moe_fp4_backend("auto", "w4a4", (10, 0)) == "cutlass"
    assert resolve_moe_fp4_backend("auto", "w4a16", (10, 0)) == "b12x"      # only b12x runs W4A16
    assert resolve_moe_fp4_backend("auto", None, (10, 0)) == "b12x"         # BF16 experts: unused
    assert resolve_moe_fp4_backend("cutlass", "w4a4", (12, 0)) == "cutlass"
    assert resolve_moe_fp4_backend("b12x", "w4a4", (10, 0)) == "b12x"

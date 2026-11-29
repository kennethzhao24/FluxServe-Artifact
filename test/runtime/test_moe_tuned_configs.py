"""Tuned tables of the fused MoE kernel (--moe-tuned-configs): off by default, SGLang's
tables when on, a separate table for the down GEMM with the first GEMM's BLOCK_SIZE_M, TMA keys for the caller
(test_moe_tma.py), and a GPU without its own table takes one of its architecture (configs/README.md)."""

import json

import pytest

from fluxserve.backend.layers.moe.fused_moe_triton import fused_moe_triton_config as cfg

PRO6000 = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
W1 = (256, 1024, 2048)  # LLaDA2.0-mini experts: E, 2 x 512, hidden 2048
W2 = (256, 2048, 512)
DEFAULT_LARGE_M = {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32, "GROUP_SIZE_M": 8}


@pytest.fixture
def pro6000(monkeypatch):
    monkeypatch.setattr(cfg, "get_device_name", lambda: PRO6000)
    monkeypatch.setattr(cfg, "get_device_capability", lambda: (12, 0))
    monkeypatch.setattr(cfg.triton, "__version__", "3.6.0")
    monkeypatch.delenv("SGLANG_MOE_CONFIG_DIR", raising=False)
    cfg.set_moe_tuned_configs(False)
    yield
    cfg.set_moe_tuned_configs(False)


def _configs(M):
    return cfg.try_get_optimal_moe_config(W1, W2, 8, None, M, return_down_config=True)


def test_file_names(pro6000):
    assert (
        cfg.get_config_file_name(256, 512, None)
        == "E=256,N=512,device_name=NVIDIA_RTX_PRO_6000_Blackwell_Server_Edition.json"
    )
    assert (
        cfg.get_config_file_name(256, 512, None, down_moe=True)
        == "E=256,N=512,device_name=NVIDIA_RTX_PRO_6000_Blackwell_Server_Edition_down.json"
    )


def test_default_tiles_unless_switched_on(pro6000):
    assert cfg.get_moe_configs(256, 512, None) is None
    assert _configs(2048) == (DEFAULT_LARGE_M, None)


def test_tuned_tables_for_this_gpu(pro6000):
    cfg.set_moe_tuned_configs(True)
    config, down = _configs(2048)  # 32 rows of 64 tokens
    assert config == {
        "BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 128,
        "GROUP_SIZE_M": 64, "num_warps": 8, "num_stages": 3,
    }
    assert down == {
        "BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 64,
        "GROUP_SIZE_M": 64, "num_warps": 4, "num_stages": 3, "USE_TMA": False,
    }
    # The single-config call (dead pre-permute path) still returns the first GEMM's config only.
    assert cfg.try_get_optimal_moe_config(W1, W2, 8, None, 2048) == config


def test_down_config_takes_the_first_gemms_block_m_and_keeps_tma_for_the_caller(pro6000):
    cfg.set_moe_tuned_configs(True)
    grid = sorted(cfg.get_moe_configs(256, 512, None))
    for m in grid:
        for M in (m, m + 1, max(1, m - 1)):
            config, down = _configs(M)
            assert down["BLOCK_SIZE_M"] == config["BLOCK_SIZE_M"]
            # The PRO 6000 down table never asks for TMA; fused_experts_impl pops the key.
            assert "USE_TMA" not in config and down["USE_TMA"] is False
            down.pop("USE_TMA")
    # Popping from a returned entry leaves the cached tables as read.
    assert all("USE_TMA" in entry for entry in cfg.get_moe_configs(256, 512, None, down_moe=True).values())


def test_first_gemm_never_gets_tma(pro6000, tmp_path, monkeypatch):
    table = tmp_path / "configs" / "triton_3_6_0"
    table.mkdir(parents=True)
    entry = {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 1, "num_warps": 4, "num_stages": 3}
    (table / cfg.get_config_file_name(256, 512, None)).write_text(json.dumps({"64": {**entry, "USE_TMA": True}}))
    (table / cfg.get_config_file_name(256, 512, None, down_moe=True)).write_text(json.dumps({"64": {**entry, "USE_TMA": True}}))
    monkeypatch.setenv("SGLANG_MOE_CONFIG_DIR", str(tmp_path))
    cfg.get_moe_configs.cache_clear()
    assert _configs(64) == (entry, {**entry, "USE_TMA": True})
    assert cfg.try_get_optimal_moe_config(W1, W2, 8, None, 64) == entry


def test_missing_down_table_reuses_the_first_one(pro6000, tmp_path, monkeypatch):
    table = tmp_path / "configs" / "triton_3_6_0"
    table.mkdir(parents=True)
    entry = {"BLOCK_SIZE_M": 32, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 1, "num_warps": 4, "num_stages": 2}
    (table / cfg.get_config_file_name(256, 512, None)).write_text(json.dumps({"64": entry}))
    monkeypatch.setenv("SGLANG_MOE_CONFIG_DIR", str(tmp_path))  # an explicit directory needs no switch
    cfg.get_moe_configs.cache_clear()
    assert _configs(64) == (entry, entry)


def _gpu(monkeypatch, name, capability):
    monkeypatch.setattr(cfg, "get_device_name", lambda: name)
    monkeypatch.setattr(cfg, "get_device_capability", lambda: capability)
    cfg.set_moe_tuned_configs(True)


def _table(device, down=False, version="triton_3_6_0"):
    name = f"E=256,N=512,device_name={device}{'_down' if down else ''}.json"
    with open(f"{cfg.os.path.dirname(cfg.__file__)}/configs/{version}/{name}") as f:
        return {int(k): v for k, v in json.load(f).items()}


def test_gpus_of_another_architecture_keep_the_default_tiles(pro6000, monkeypatch):
    _gpu(monkeypatch, "NVIDIA A100-SXM4-80GB", (8, 0))
    assert _configs(2048) == (DEFAULT_LARGE_M, None)


@pytest.mark.parametrize("name", ["NVIDIA H100 80GB HBM3", "NVIDIA H100 PCIe", "NVIDIA GH200 480GB"])
def test_other_sm90_gpus_take_the_gh200_tables(pro6000, monkeypatch, name):
    # The tree's GH200 tables (tuned on DeltaAI) are the first sm_90 fallback.
    _gpu(monkeypatch, name, (9, 0))
    assert cfg.get_moe_configs(256, 512, None) == _table("NVIDIA_GH200_120GB")
    assert cfg.get_moe_configs(256, 512, None, down_moe=True) == _table("NVIDIA_GH200_120GB", down=True)


def test_the_gh200_and_the_h200_use_their_own_tables(pro6000, monkeypatch):
    _gpu(monkeypatch, "NVIDIA GH200 120GB", (9, 0))
    assert cfg.get_moe_configs(256, 512, None) == _table("NVIDIA_GH200_120GB")
    config, down = _configs(2048)  # the 2048 entries, with the TMA options the tuning chose
    assert config == _table("NVIDIA_GH200_120GB")[2048]
    assert down == {**_table("NVIDIA_GH200_120GB", down=True)[2048], "BLOCK_SIZE_M": config["BLOCK_SIZE_M"]}
    assert config["USE_TMA_B"] is True and down["USE_TMA_B"] is True and down["USE_TMA"] is False
    _gpu(monkeypatch, "NVIDIA H200", (9, 0))
    assert cfg.get_moe_configs(256, 512, None) == _table("NVIDIA_H200")
    assert all(entry["USE_TMA"] for entry in cfg.get_moe_configs(256, 512, None, down_moe=True).values())


def test_without_the_gh200_tables_sm90_takes_the_h200s(pro6000, tmp_path, monkeypatch):
    root = tmp_path / "configs" / "triton_3_6_0"
    root.mkdir(parents=True)
    tree = f"{cfg.os.path.dirname(cfg.__file__)}/configs/triton_3_6_0"
    for name in cfg.os.listdir(tree):
        if "GH200" not in name:
            (root / name).write_text(open(f"{tree}/{name}").read())
    monkeypatch.setenv("SGLANG_MOE_CONFIG_DIR", str(tmp_path))
    _gpu(monkeypatch, "NVIDIA H100 80GB HBM3", (9, 0))
    assert cfg.get_moe_configs(256, 512, None) == _table("NVIDIA_H200")


def test_an_own_table_comes_before_the_architecture_fallback(pro6000, tmp_path, monkeypatch):
    table = tmp_path / "configs" / "triton_3_6_0"
    table.mkdir(parents=True)
    own = {"BLOCK_SIZE_M": 32, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 1, "num_warps": 4, "num_stages": 2}
    other = {**own, "BLOCK_SIZE_M": 16}
    _gpu(monkeypatch, "NVIDIA GH200 120GB", (9, 0))
    (table / cfg.get_config_file_name(256, 512, None)).write_text(json.dumps({"64": own}))
    (table / cfg.get_config_file_name(256, 512, None, device_name="NVIDIA_H200")).write_text(json.dumps({"64": other}))
    monkeypatch.setenv("SGLANG_MOE_CONFIG_DIR", str(tmp_path))
    cfg.get_moe_configs.cache_clear()
    assert cfg.get_moe_configs(256, 512, None) == {64: own}
    # An H100 takes the GH200's table before the H200's.
    _gpu(monkeypatch, "NVIDIA H100 80GB HBM3", (9, 0))
    assert cfg.get_moe_configs(256, 512, None) == {64: own}


def test_the_b200_takes_its_triton_3_4_table_for_both_gemms(pro6000, monkeypatch):
    _gpu(monkeypatch, "NVIDIA B200", (10, 0))
    first = _table("NVIDIA_B200", version="triton_3_4_0")
    assert cfg.get_moe_configs(256, 512, None) == first
    assert cfg.get_moe_configs(256, 512, None, down_moe=True) == first


@pytest.mark.parametrize("name", ["NVIDIA RTX PRO 6000 Blackwell Workstation Edition", "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition"])
def test_other_pro6000_editions_take_the_server_editions_tables(pro6000, monkeypatch, name):
    _gpu(monkeypatch, name, (12, 0))
    assert cfg.get_moe_configs(256, 512, None) == _table("NVIDIA_RTX_PRO_6000_Blackwell_Server_Edition")


def test_use_tma_b_reaches_the_caller_and_not_the_single_config(pro6000, tmp_path, monkeypatch):
    table = tmp_path / "configs" / "triton_3_6_0"
    table.mkdir(parents=True)
    entry = {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 1, "num_warps": 4, "num_stages": 3}
    (table / cfg.get_config_file_name(256, 512, None)).write_text(json.dumps({"64": {**entry, "USE_TMA_B": True}}))
    (table / cfg.get_config_file_name(256, 512, None, down_moe=True)).write_text(json.dumps({"64": {**entry, "USE_TMA_B": True}}))
    monkeypatch.setenv("SGLANG_MOE_CONFIG_DIR", str(tmp_path))
    cfg.get_moe_configs.cache_clear()
    assert _configs(64) == ({**entry, "USE_TMA_B": True}, {**entry, "USE_TMA_B": True})
    assert cfg.try_get_optimal_moe_config(W1, W2, 8, None, 64) == entry

from dataclasses import replace

import pytest
import yaml
from conftest import EXAMPLES

from tiered_gpu_serving.settings import load_groups
from tiered_gpu_serving.sleepgroup import write_group


@pytest.fixture
def group(company, deployments):
    return load_groups(EXAMPLES / "groups.example.yaml", company, deployments)["small-models"]


def test_each_member_gets_its_own_gpu_share_flags_and_memory_cap(company, deployments, group, tmp_path):
    write_group(company, deployments, group, tmp_path)
    machine = tmp_path / "small-models/machine"
    config = yaml.safe_load((machine / "llama-swap.yaml").read_text())
    # 80 GB minus 2 members x 2 GB asleep.
    assert config["routing"]["router"]["settings"]["capacity"]["pools"] == {"gpu": 76_000}
    member = config["models"]["search-rerank"]
    assert member["capacities"]["gpu"] == 4_000
    assert "--gpu-memory-utilization 0.0500" in member["cmd"] and "--max-model-len 1024" in member["cmd"]
    service = yaml.safe_load((machine / "compose.yaml").read_text())["services"]["group"]
    assert service["deploy"]["resources"]["reservations"]["devices"][0]["device_ids"] == ["3"]


def test_only_the_member_whose_clients_need_no_key_has_it_in_its_route(company, deployments, group, tmp_path):
    write_group(company, deployments, replace(group, clients_send_key=("chat-small",)), tmp_path)
    folder = tmp_path / "small-models"
    keys = {e["name"]: e["key"] for e in yaml.safe_load((folder / "machine/auth.yaml").read_text())["keys"]}
    rerank, chat = ((folder / f"router/{name}.yaml").read_text() for name in ("search-rerank", "chat-small"))
    assert keys["search-rerank"] in rerank and keys["chat-small"] not in rerank
    assert "sk-" not in chat
    for file in folder.rglob("*.*"):
        assert file.stat().st_mode & 0o077 == 0 or "sk-" not in file.read_text()


def test_writing_again_with_a_new_member_keeps_the_old_keys(company, deployments, group, tmp_path):
    def keys():
        entries = yaml.safe_load((tmp_path / "small-models/machine/auth.yaml").read_text())["keys"]
        return {entry["name"]: entry["key"] for entry in entries}

    write_group(company, deployments, replace(group, member_cap_gb={"search-rerank": 4.0}), tmp_path)
    before = keys()
    write_group(company, deployments, group, tmp_path)
    assert keys()["search-rerank"] == before["search-rerank"] and len(set(keys().values())) == 2


def test_a_member_that_left_loses_its_route_file(company, deployments, group, tmp_path):
    write_group(company, deployments, group, tmp_path)
    write_group(company, deployments, replace(group, member_cap_gb={"search-rerank": 4.0}), tmp_path)
    assert [file.name for file in (tmp_path / "small-models/router").iterdir()] == ["search-rerank.yaml"]

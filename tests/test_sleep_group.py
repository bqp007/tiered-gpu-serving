from dataclasses import replace

import pytest
import yaml
from conftest import EXAMPLES

from tiered_gpu_serving.settings import SettingsError, load_groups
from tiered_gpu_serving.sleepgroup import check_limits, write_group


@pytest.fixture
def group(company, deployments):
    return load_groups(EXAMPLES / "groups.example.yaml", company, deployments)["small-models"]


def test_the_pool_leaves_out_what_sleeping_members_hold(company, deployments, group, tmp_path):
    write_group(company, deployments, group, tmp_path)
    config = yaml.safe_load((tmp_path / "small-models/machine/llama-swap.yaml").read_text())
    # 80 GB minus 2 members x 1 GB asleep.
    assert config["routing"]["router"]["settings"]["capacity"]["pools"] == {"gpu": 78_000}
    assert {name: m["capacities"]["gpu"] for name, m in config["models"].items()} == {
        "search-rerank": 4_000,
        "chat-small": 16_000,
    }


def test_each_route_carries_only_its_own_key_and_the_files_are_private(company, deployments, group, tmp_path):
    write_group(company, deployments, group, tmp_path)
    auth = yaml.safe_load((tmp_path / "small-models/machine/auth.yaml").read_text())
    for entry in auth["keys"]:
        route = tmp_path / f"small-models/router/{entry['name']}.yaml"
        others = [e["key"] for e in auth["keys"] if e is not entry]
        assert entry["key"] in route.read_text() and not any(key in route.read_text() for key in others)
        assert route.stat().st_mode & 0o077 == 0


def test_writing_again_with_a_new_member_keeps_the_old_keys(company, deployments, group, tmp_path):
    def keys():
        entries = yaml.safe_load((tmp_path / "small-models/machine/auth.yaml").read_text())["keys"]
        return {entry["name"]: entry["key"] for entry in entries}

    write_group(company, deployments, replace(group, member_cap_gb={"search-rerank": 4.0}), tmp_path)
    before = keys()
    write_group(company, deployments, group, tmp_path)
    assert keys()["search-rerank"] == before["search-rerank"] and len(set(keys().values())) == 2


@pytest.mark.parametrize(
    "change, message",
    [
        ({"ram_gb": 9.0}, "9.1 GB of RAM"),
        ({"member_cap_gb": {"chat-small": 8.0}}, "exceed its weights"),
        ({"member_cap_gb": {"chat-small": 79.5}}, "pool of 79 GB"),
        ({"gpu": 8}, "no GPU 8"),
        ({"machine": "gpu-a", "gpu": 0}, "one owner per GPU"),
    ],
)
def test_a_group_beyond_its_limits_is_refused(company, deployments, group, change, message):
    changed = replace(group, **change)
    with pytest.raises(SettingsError, match=message):
        check_limits(company, [deployments[name] for name in changed.member_cap_gb], changed)

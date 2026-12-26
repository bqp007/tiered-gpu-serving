from dataclasses import replace

import pytest
import yaml
from conftest import EXAMPLES

from tgs.settings import SettingsError, load_company, load_deployments

COMPANY = (EXAMPLES / "company.example.yaml").read_text()
DEPLOYMENTS = (EXAMPLES / "deployments.example.yaml").read_text()


@pytest.mark.parametrize(
    "change, message",
    [
        ({"scaler": {"mode": "on"}}, "scaler.mode"),
        ({"scaler": {"add_at_lod": 0.8}}, "add_at_lod"),
        ({"scaler": {"add_at_load": "high"}}, "scaler.add_at_load"),
        ({"machines": {"m": {"address": "m", "gpu_type": "T4", "gpus": 1}}}, "unknown gpu_type"),
        (
            {"machines": {"m": {"address": "m", "gpu_type": "A100-80GB", "gpus": 1, "warm_slices": {0: ["7g.80gb"]}}}},
            "'7g.80gb'. not in the slices of A100-80GB",
        ),
        (
            {"machines": {n: {"address": "gpu-a", "gpu_type": "A100-80GB", "gpus": 1} for n in ("gpu-a", "gpu-b")}},
            "'gpu-a'. is the address of two",
        ),
        (
            {"router": {"domain": "x", "instances": [{"address": "r", "api_url": "u"}] * 2}},
            "'r'. is the address of two",
        ),
        ({"router": {"domain": "x"}}, "missing fields"),
        ({"scaler": {"load_after_removal": 0.7}}, "must be under add_at_load"),  # it would add the copy again at once
        ({"sleep_groups": {"small": {"machine": "gpu-z", "gpu": 0, "ram_gb": 9}}}, "unknown machine"),
        ({"sleep_groups": {"small": {"machine": "gpu-c", "gpu": 8, "ram_gb": 9}}}, "no such GPU"),
        ({"sleep_groups": {"small": {"machine": "gpu-c", "gpu": 4, "ram_gb": 9}}}, "also in machines.gpu-c.dedicated"),
        ({"sleep_groups": {"small": {"machine": "gpu-c", "gpu": 6, "ram_gb": 9}}}, "also in machines.gpu-c.warm"),
        (
            {"sleep_groups": {n: {"machine": "gpu-c", "gpu": 3, "ram_gb": 9} for n in ("one", "two")}},
            "also in sleep_groups.one",
        ),
    ],
)
def test_a_wrong_company_setting_is_refused_by_name(tmp_path, change, message):
    path = tmp_path / "company.yaml"
    path.write_text(yaml.safe_dump(yaml.safe_load(COMPANY) | change))
    with pytest.raises(SettingsError, match=message):
        load_company(path)


@pytest.mark.parametrize(
    "name, change, message",
    [
        ("docs-search", {"name": "Chat_Large"}, "host name"),
        ("docs-search", {"name": "chat-small"}, "listed twice"),
        ("docs-search", {"average_rps": 0}, "above 0"),
        ("docs-search", {"peak_to_average": 0.5}, "at least 1"),
        ("docs-search", {"accepted_wait_s": 0}, "at least 1"),
        ("docs-search", {"restart_limit_s": 301}, "above max_restart_limit_s, 300"),
        ("chat-small", {"copies": "many"}, "copies: must be one of"),
        ("docs-search", {"prometheus_name": "chat-small"}, "Prometheus calls chat-small 'chat-small' too"),
        ("chat-large", {"prometheus_name": "org/chat"}, "remove prometheus_name"),
        ("docs-search", {"tier": "warm_slice"}, "needs `slice`"),
        ("docs-search", {"tier": "sleep_group"}, "needs `sleep_groups`"),
        # `tgs` starts copies only from a record that says all it needs:
        ("docs-search", {"copies": 1}, "missing fields .'tier'"),
        ("chat-large", {"engine": "other"}, "engine: must be one of"),
        ("chat-large", {"average_rps": None}, "missing fields .'average_rps'"),
        ("chat-large", {"gpus_per_copy": 8}, "8 x H100-80GB"),
        ("chat-large", {"copies": 1}, "2 when no outage is accepted"),
        ("chat-large", {"weights_gb": 165}, "do not fit the 80 GB"),
        ("chat-large", {"serving_flags": ["--max-model-len 1024"]}, "as two entries"),
        ("chat-small", {"tier": "warm_slice", "slice": "7g.80gb"}, "A100-80GB 7g.80gb"),
        ("chat-small", {"compose_file": "/srv/own.yaml"}, "can only be dedicated"),
        ("chat-large", {"serving_flags": ["--disable-log-stats"]}, "metrics show that it works"),
        ("chat-large", {"serving_flags": ["--api-key=secret"]}, "its keys are in keys.json"),
        # A sleep group:
        ("chat-small", {"sleep_groups": ["small-3"]}, "unknown sleep_groups"),
        ("chat-small", {"sleep_groups": ["small-1", "small-1"]}, "on two machines"),
        ("chat-small", {"copies": None, "sleep_groups": ["small-2"], "outage_accepted": False}, "needs a second copy"),
        ("chat-small", {"may_share": None}, "needs `may_share: true` from its team"),  # nobody shares without a word
        ("chat-small", {"awake_memory_gb": None}, "needs weights_gb and awake_memory_gb"),
        ("chat-small", {"awake_memory_gb": 8}, "exceed its weights"),
        ("chat-small", {"awake_memory_gb": 79.5}, "room of 76 GB"),
        ("search-rerank", {"serving_flags": ["--disable-log-stats"]}, "metrics show that it works"),
    ],
)
def test_a_wrong_record_is_refused_by_name(tmp_path, company, name, change, message):
    data = yaml.safe_load(DEPLOYMENTS)
    [record] = [d for d in data["deployments"] if d["name"] == name]
    record |= change
    data["deployments"][:] = [{k: v for k, v in d.items() if v is not None} for d in data["deployments"]]
    path = tmp_path / "deployments.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(SettingsError, match=message):
        load_deployments(path, company)


def test_a_key_that_is_there_twice_is_refused(tmp_path):
    path = tmp_path / "company.yaml"
    path.write_text("machines:\n  gpu-a: {address: a}\n  gpu-a: {address: b}\n")  # a copied line, not changed
    with pytest.raises(SettingsError, match="line 3: gpu-a is there twice"):
        load_company(path)


def test_the_members_of_a_sleep_group_fit_the_ram_set_aside(company):
    groups = {name: replace(group, ram_gb=29) for name, group in company.sleep_groups.items()}
    with pytest.raises(SettingsError, match="need 29.1 GB of RAM"):
        load_deployments(EXAMPLES / "deployments.example.yaml", replace(company, sleep_groups=groups))


def test_a_company_that_only_measures_needs_no_router(company, tmp_path):
    record = DEPLOYMENTS.split("  - name: ")[-1]
    path = tmp_path / "deployments.yaml"
    path.write_text(f"deployments:\n  - name: {record}")
    alone = replace(company, router=None)
    assert load_deployments(path, alone).keys() == {"docs-search"}
    with pytest.raises(SettingsError, match="need the router's settings"):
        load_deployments(EXAMPLES / "deployments.example.yaml", alone)

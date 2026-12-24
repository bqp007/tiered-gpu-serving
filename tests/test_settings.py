from datetime import datetime

import pytest
import yaml
from conftest import EXAMPLES

from tiered_gpu_serving import cli
from tiered_gpu_serving.settings import SettingsError, load_company, load_deployments, load_groups


def test_the_example_files_are_valid(company, deployments):
    assert load_groups(EXAMPLES / "groups.example.yaml", company, deployments).keys() == {"small-models"}


@pytest.mark.parametrize(
    "change, message",
    [
        ({"scaler": {"mode": "on"}}, "scaler.mode"),
        ({"scaler": {"add_at_lod": 0.8}}, "add_at_lod"),
        ({"scaler": {"add_at_load": "high"}}, "scaler.add_at_load"),
        ({"machines": {"m": {"address": "m", "gpu_type": "T4", "gpus": 1}}}, "unknown gpu_type"),
        ({"machines": {"m": {"address": "m", "gpu_type": "H100-80GB", "gpus": 1, "scaler_gpus": [1]}}}, "scaler_gpus"),
        ({"router": {"domain": "x"}}, "missing fields"),
        ({"router": None}, "needs the router"),
        ({"scaler": {"remove_below_load": 0.4}}, "at most half of add_at_load"),  # it would add the copy again at once
    ],
)
def test_a_wrong_company_setting_is_refused_by_name(tmp_path, change, message):
    data = yaml.safe_load((EXAMPLES / "company.example.yaml").read_text()) | change
    path = tmp_path / "company.yaml"
    path.write_text(yaml.safe_dump({key: value for key, value in data.items() if value is not None}))
    with pytest.raises(SettingsError, match=message):
        load_company(path)


@pytest.mark.parametrize(
    "change, message",
    [
        ({"name": "Chat_Large"}, "host name"),
        ({"name": "chat-small"}, "listed twice"),
        ({"placed_on": ["gpu-z"]}, "unknown machines"),
        ({"capacity": {"rps": 0, "concurrent": 24}}, "above 0"),
        (
            {"planned_floors": [{"copies": 2, "start": datetime(2027, 1, 5), "end": datetime(2027, 1, 6)}]},
            "time zone",
        ),
    ],
)
def test_a_wrong_record_is_refused_by_name(tmp_path, company, change, message):
    data = yaml.safe_load((EXAMPLES / "deployments.example.yaml").read_text())
    data["deployments"][-1] |= change
    path = tmp_path / "deployments.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(SettingsError, match=message):
        load_deployments(path, company)


def test_the_command_reports_a_settings_error_without_a_traceback(tmp_path, capsys):
    assert cli.main(["--config", str(tmp_path), "check"]) == 1
    assert "company.yaml" in capsys.readouterr().err


@pytest.mark.parametrize(
    "change, message",
    [
        ({"setup": "sleep_group"}, "setup: must be one of"),
        ({"engine": "other"}, "engine: must be one of"),
        ({"capacity": None}, "missing fields .'capacity'"),
        ({"gpus_per_copy": 8}, "8 scaler_gpus"),
    ],
)
def test_the_scalers_list_takes_only_records_it_can_act_on(company, tmp_path, change, message):
    data = yaml.safe_load((EXAMPLES / "deployments.example.yaml").read_text())
    [record] = [d for d in data["deployments"] if d["name"] == "chat-large"]
    record |= change
    file = tmp_path / "deployments.yaml"
    file.write_text(yaml.safe_dump({"deployments": [{k: v for k, v in record.items() if v is not None}]}))
    with pytest.raises(SettingsError, match=message):
        load_deployments(file, company)


@pytest.mark.parametrize(
    "change, message",
    [
        ({"ram_gb": 29.0}, "29.1 GB of RAM"),
        ({"member_cap_gb": {"chat-small": 8.0}}, "exceed its weights"),
        ({"member_cap_gb": {"chat-small": 79.5}}, "pool of 78 GB"),
        ({"gpu": 8}, "no GPU 8"),
        ({"machine": "gpu-a", "gpu": 0}, "one owner per GPU"),
        ({"clients_send_key": ["chat-large"]}, "not members"),
    ],
)
def test_a_sleep_group_beyond_its_limits_is_refused(company, deployments, tmp_path, change, message):
    data = yaml.safe_load((EXAMPLES / "groups.example.yaml").read_text())
    data["groups"][0] |= change
    file = tmp_path / "groups.yaml"
    file.write_text(yaml.safe_dump(data))
    with pytest.raises(SettingsError, match=message):
        load_groups(file, company, deployments)


def test_two_sleep_groups_cannot_share_a_gpu_or_a_member(company, deployments, tmp_path):
    data = yaml.safe_load((EXAMPLES / "groups.example.yaml").read_text())
    file = tmp_path / "groups.yaml"
    for gpu, message in [(3, "belongs to small-models"), (4, "shares a member")]:
        file.write_text(yaml.safe_dump({"groups": [data["groups"][0], data["groups"][0] | {"name": "b", "gpu": gpu}]}))
        with pytest.raises(SettingsError, match=message):
            load_groups(file, company, deployments)

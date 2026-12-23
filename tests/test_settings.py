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
    ],
)
def test_a_wrong_company_setting_is_refused_by_name(tmp_path, change, message):
    data = yaml.safe_load((EXAMPLES / "company.example.yaml").read_text()) | change
    path = tmp_path / "company.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(SettingsError, match=message):
        load_company(path)


@pytest.mark.parametrize(
    "change, message",
    [
        ({"name": "Chat_Large"}, "host name"),
        ({"placed_on": ["gpu-z"]}, "unknown machines"),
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
        ({"setup": "sleep_group"}, "for whole GPUs"),
        ({"engine": "other"}, "vLLM's metrics"),
        ({"capacity": None}, "needs .'capacity'"),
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


def test_two_sleep_groups_cannot_share_a_gpu(company, deployments, tmp_path):
    data = yaml.safe_load((EXAMPLES / "groups.example.yaml").read_text())
    data["groups"].append(data["groups"][0] | {"name": "second", "port": 8101})
    file = tmp_path / "groups.yaml"
    file.write_text(yaml.safe_dump(data))
    with pytest.raises(SettingsError, match="belongs to small-models"):
        load_groups(file, company, deployments)

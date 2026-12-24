"""The `tgs` commands from the settings files to their output."""

import pytest
from conftest import EXAMPLES

from tiered_gpu_serving.cli import main


@pytest.fixture
def tgs(tmp_path, prometheus_url, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config").mkdir()
    for name in ("company", "deployments", "groups"):
        text = (EXAMPLES / f"{name}.example.yaml").read_text()
        text = text.replace("http://prometheus.internal:9090", prometheus_url)
        (tmp_path / f"config/{name}.yaml").write_text(text)
    return lambda *args: main(list(args))


def test_each_command_works_on_the_example_settings(tgs, tmp_path, capsys):
    assert tgs("check") == 0
    assert "3 machines, 3 deployments, 1 sleep groups: settings are valid" in capsys.readouterr().out
    assert tgs("sleep-group", "small-models") == 0
    assert (tmp_path / "out/sleep-groups/small-models/machine/llama-swap.yaml").exists()
    assert tgs("report") == 0 and (tmp_path / "out/report/report.md").exists()
    capsys.readouterr()
    assert tgs("scaler", "replay", "--days", "1") == 0
    assert "chat-large" in capsys.readouterr().out


def test_an_error_in_the_settings_is_one_line(tgs, tmp_path, capsys):
    (tmp_path / "config/groups.yaml").write_text("groups: [{name: x}]")
    assert tgs("sleep-group", "x") == 1
    error = capsys.readouterr().err
    assert error.startswith("tgs: ") and "groups.yaml" in error and error.count("\n") == 1

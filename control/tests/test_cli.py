"""The `tgs` commands from the settings files to their output."""

import pytest
from conftest import EXAMPLES

from tgs.cli import main


@pytest.fixture
def tgs(tmp_path, prometheus_url, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config").mkdir()
    for name in ("company", "deployments"):
        text = (EXAMPLES / f"{name}.example.yaml").read_text()
        text = text.replace("http://prometheus.internal:9090", prometheus_url)
        (tmp_path / f"config/{name}.yaml").write_text(text)
    return lambda *args: main(list(args))


def test_each_command_works_on_the_example_settings(tgs, tmp_path, capsys):
    assert tgs("check") == 0
    assert "4 machines, 4 deployments, 2 sleep groups: settings are valid" in capsys.readouterr().out
    assert tgs("files") == 0
    assert (tmp_path / "out/machines/gpu-c.internal/sleep-groups/small-1/tgs-gpu.json").exists()
    assert tgs("report") == 0 and (tmp_path / "out/report/report.md").exists()
    capsys.readouterr()
    assert tgs("scaler", "replay", "--days", "1") == 0
    assert "chat-large" in capsys.readouterr().out


def test_an_error_in_the_settings_is_one_line(tgs, tmp_path, capsys):
    (tmp_path / "config/deployments.yaml").write_text("deployments: [{name: x}]")
    assert tgs("files") == 1
    error = capsys.readouterr().err
    assert error.startswith("tgs: ") and "deployments.yaml" in error and error.count("\n") == 1

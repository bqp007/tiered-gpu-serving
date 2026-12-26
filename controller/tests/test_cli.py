"""The `tgs` commands from the settings files to their output."""

import pytest
from conftest import EXAMPLES

from tgs.cli import main
from tgs.commands import check


@pytest.fixture
def tgs(tmp_path, prometheus, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "settings").mkdir()
    for name in ("company", "deployments"):
        text = (EXAMPLES / f"{name}.example.yaml").read_text()
        text = text.replace("http://prometheus.internal:9090", prometheus.url)
        (tmp_path / f"settings/{name}.yaml").write_text(text)
    return lambda *args: main(list(args))


def test_each_command_works_on_the_example_settings(tgs, tmp_path, capsys):
    assert tgs("check") == 0
    assert "note:" not in capsys.readouterr().out
    assert tgs("files") == 0
    assert (tmp_path / "out/machines/gpu-c.internal/sleep-groups/small-1/tgs-gpu.json").exists()
    assert tgs("report") == 0 and (tmp_path / "out/report/report.md").exists()
    assert "Days of history: 7. No data: none" in (tmp_path / "out/report/report.md").read_text()
    assert tgs("report", "--days", "1") == 0
    assert "Days of history: 1. No data: none" in (tmp_path / "out/report/report.md").read_text()
    capsys.readouterr()
    assert tgs("scaler", "replay", "--days", "1") == 0
    output = capsys.readouterr().out
    assert "Replay of 1.0 days" in output and "chat-large" in output


@pytest.mark.parametrize("command", [("report",), ("scaler", "replay")])
def test_what_reads_the_past_needs_a_number_of_days(tgs, tmp_path, capsys, command):
    company = tmp_path / "settings/company.yaml"
    company.write_text(company.read_text() + "\nplacement: {history_days: 0}\n")
    assert tgs(*command) == 1 and "--days" in capsys.readouterr().err


def test_the_check_shows_what_the_settings_mean(tgs, tmp_path, capsys):
    record = tmp_path / "settings/deployments.yaml"
    right = "average_rps: 6\n    peak_to_average: 4\n    outage_accepted: false\n    accepted_wait_s: 2\n"
    wrong = right.replace(": 4", ": 24").replace("_s: 2", "_s: 2000")  # the peak itself, and milliseconds
    assert right in record.read_text()
    record.write_text(record.read_text().replace(right, wrong))
    assert tgs("check") == 0
    output = capsys.readouterr().out
    [line] = [line for line in output.splitlines() if line.startswith("chat-large")]
    assert line.endswith(" 2000 s") and "up to 24, each 1 x H100-80GB" in line and " 144 " in line
    assert "note: chat-large plans 24 copies, and the devices of tgs hold 8" in output


@pytest.mark.parametrize("groups, notes", [("small-2, small-1", 0), ("small-1, small-2", 1)])
def test_the_check_names_a_group_whose_main_copies_take_turns(tgs, tmp_path, capsys, groups, notes):
    """search-rerank has its main copy in small-1. A second copy there takes no room from it."""
    record = tmp_path / "settings/deployments.yaml"
    old = "sleep_groups: [small-2, small-1]\n    awake_memory_gb: 16"
    assert old in record.read_text()
    record.write_text(record.read_text().replace(old, f"sleep_groups: [{groups}]\n    awake_memory_gb: 75"))
    assert tgs("check") == 0
    note = "note: the main copies in small-1 need 79 GB, and its GPU has room for 76: they take turns"
    output = capsys.readouterr().out
    assert output.count("note:") == output.count(note) == notes


def test_an_error_in_the_settings_is_one_line(tgs, tmp_path, capsys):
    (tmp_path / "settings/deployments.yaml").write_text("deployments: [{name: x}]")
    assert tgs("files") == 1
    error = capsys.readouterr().err
    assert error.startswith("tgs: ") and "deployments.yaml" in error and error.count("\n") == 1


@pytest.mark.parametrize("problem, code", [(None, 0), ("no answer", 1)])
def test_the_exit_code_of_the_check_says_if_everything_is_well(tgs, monkeypatch, capsys, problem, code):
    monkeypatch.setattr(check, "everything", lambda *_: iter([("gpu-a: tgs-machine", None), ("gpu-b", problem)]))
    assert tgs("check", "--connections") == code
    assert "ok      gpu-a: tgs-machine" in capsys.readouterr().out

import hashlib
import json
from dataclasses import replace

import pytest
import yaml

from tgs.commands.files import SETTINGS, copy_compose_file, version, vllm_command, write_files
from tgs.settings import SettingsError, managed


@pytest.fixture
def write(company, deployments, tmp_path):
    def write(**changes):
        """The files, after `changes` in some records. None: the record is gone."""
        changes = {name.replace("_", "-"): change for name, change in changes.items()}
        records = {
            n: replace(d, **changes.get(n, {})) for n, d in deployments.items() if changes.get(n, {}) is not None
        }
        write_files(company, records, tmp_path)
        return tmp_path

    return write


def test_a_sleep_group_gets_each_members_memory_flags_and_wait(write):
    folder = write() / "gpu-c.internal/sleep-groups/small-1"
    settings = json.loads((folder / "tgs-gpu.json").read_text())
    assert settings["room_mb"] == 76_000  # 80 GB minus 2 members x 2 GB asleep
    [rerank, docs] = settings["members"]
    assert (rerank["memory_mb"], rerank["wait_s"], rerank["start_s"], rerank["restart_limit_s"]) == (4_000, 5, 900, 30)
    assert rerank["main"] and not docs["main"]
    command = " ".join(rerank["command"])
    assert "--gpu-memory-utilization 0.0500 --kv-cache-memory-bytes 2900000000" in command  # 4 GB minus the weights
    assert "--enable-sleep-mode" in command and "--max-model-len 1024" in command
    service = yaml.safe_load((folder / "compose.yaml").read_text())["services"]["tgs-gpu"]
    assert service["environment"] == {"NVIDIA_VISIBLE_DEVICES": "3"} and service["ports"] == ["9030:8080"]


def test_a_copy_of_its_own_uses_the_whole_device_and_never_sleeps(company, deployments):
    text = copy_compose_file(company, replace(managed(deployments)["chat-small"], serving_flags=("--x", "$HOME")))
    file = yaml.safe_load(text)
    assert file["services"]["tgs-gpu"]["environment"] == {"NVIDIA_VISIBLE_DEVICES": "${TGS_DEVICES}"}
    assert file["services"]["tgs-gpu"]["configs"] == [{"source": "settings", "target": str(SETTINGS)}]
    content = file["configs"]["settings"]["content"]
    assert "$$HOME" in content  # compose reads a single $ as one of its variables
    [member] = json.loads(content)["members"]
    assert not {"--enable-sleep-mode", "--gpu-memory-utilization"} & set(member["command"])
    assert member["alone"] and (member["wait_s"], member["restart_limit_s"]) == (10, 60)  # the defaults
    assert file["services"]["tgs-gpu"]["stop_grace_period"] == "310s"  # Docker cuts nothing that a record may allow


@pytest.mark.parametrize(
    "flags, names",
    [
        ((), ["chat-small", "Qwen/Qwen3-4B"]),
        (("--served-model-name", "chat", "chat-v2", "--seed", "1"), ["chat-small", "chat", "chat-v2"]),
        (("--seed", "1", "--served-model-name=chat-small"), ["chat-small"]),
    ],
)
def test_a_server_answers_to_the_deployment_and_to_the_names_that_clients_send(deployments, flags, names):
    command = vllm_command(replace(deployments["chat-small"], serving_flags=flags))
    start = command.index("--served-model-name") + 1
    end = start + len(names)
    assert command[start:end] == names and all(word.startswith("--") for word in command[end : end + 1])
    assert command.count("--served-model-name") == 1 and ("--seed" in command) == ("--seed" in flags)


def test_only_the_owner_can_read_the_files(write):
    route = write() / "router-1.internal/routes/search-rerank.yaml"
    route.chmod(0o644)
    files = [path for path in write().rglob("*") if path.is_file()]
    assert route in files and all(file.stat().st_mode & 0o077 == 0 for file in files)


def test_each_deployment_of_tgs_has_a_key_and_the_machines_know_only_its_hash(write):
    out = write()
    keys = json.loads((out / "keys.json").read_text())
    assert keys.keys() == {"chat-large", "chat-small", "search-rerank"}  # `docs-search` is run by its team
    for machine in "abcd":
        known = json.loads((out / f"gpu-{machine}.internal/keys/keys.json").read_text())
        assert known == {name: [hashlib.sha256(key.encode()).hexdigest()] for name, [key] in keys.items()}
    everywhere = "".join(path.read_text() for path in out.rglob("*") if path.is_file() and path.parent != out)
    assert not any(key in everywhere for [key] in keys.values())
    write(chat_large={"compose_file": "/srv/chat.yaml"})
    assert "chat-large" not in json.loads((out / "keys.json").read_text())  # a file of its own checks its own keys


def test_a_second_key_works_beside_the_first_one(write):
    out = write()
    keys = json.loads((out / "keys.json").read_text())
    keys["chat-large"].append("the-key-that-its-clients-have-today")
    (out / "keys.json").write_text(json.dumps(keys))
    write()
    assert json.loads((out / "keys.json").read_text()) == keys
    assert len(json.loads((out / "gpu-a.internal/keys/keys.json").read_text())["chat-large"]) == 2


@pytest.mark.parametrize(
    "keys, message",
    [
        ({"chat-large": "a-single-key-and-no-list"}, "must be a list"),
        ({"chat-large": [""]}, "at least 16 characters"),
        ({"chat-large": ["the-same-key-twice"], "chat-small": ["the-same-key-twice"]}, "for one deployment only"),
    ],
)
def test_a_wrong_key_is_refused(write, keys, message):
    out = write()
    (out / "keys.json").write_text(json.dumps(keys))
    with pytest.raises(SettingsError, match=message):
        write()


def test_writing_again_keeps_the_keys_and_removes_the_files_of_a_deployment_that_left(write):
    out = write()
    before = json.loads((out / "keys.json").read_text())
    write(chat_small=None)
    del before["chat-small"]
    assert json.loads((out / "keys.json").read_text()) == before
    assert not list(out.rglob("chat-small*")) and (out / "gpu-a.internal/deployments/chat-large.yaml").exists()
    machine = json.loads((out / "gpu-c.internal/machine.json").read_text())
    assert machine["compose_files"] == {}  # `tgs` may start nothing there now, but still stop what runs
    write(chat_small=None, search_rerank=None)
    group = json.loads((out / "gpu-c.internal/sleep-groups/small-1/tgs-gpu.json").read_text())
    assert group["members"] == []  # the running group reads this, and stops its last server


def test_each_machine_gets_only_what_it_may_do(write, company, deployments):
    out = write()
    gpu = json.loads((out / "gpu-c.internal/machine.json").read_text())
    assert gpu["devices"] == {"4": 9040, "5": 9050, "6:0": 9060, "6:1": 9061, "6:2": 9062}
    assert gpu["compose_files"].keys() == {"chat-small"}
    router = json.loads((out / "router-1.internal/machine.json").read_text())
    assert router["routes"].keys() == {"chat-small", "chat-large"}
    text = (out / "gpu-a.internal/deployments/chat-large.yaml").read_text()
    assert version(text) != version(copy_compose_file(company, replace(deployments["chat-large"], model="other")))
    write(chat_large={"compose_file": "/srv/chat/compose.yaml"})
    gpu = json.loads((out / "gpu-a.internal/machine.json").read_text())
    assert gpu["compose_files"] == {"chat-large": "/srv/chat/compose.yaml"}
    assert not (out / "gpu-a.internal/deployments/chat-large.yaml").exists()

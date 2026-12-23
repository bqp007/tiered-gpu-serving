import os
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).parent.parent / "warm-slices" / "slice-env"
LISTING = """\
GPU 0: NVIDIA A100-SXM4-80GB (UUID: GPU-0a)
GPU 3: NVIDIA A100-SXM4-80GB (UUID: GPU-3a)
  MIG 3g.40gb     Device  0: (UUID: MIG-aaaa)
  MIG 1g.10gb     Device  1: (UUID: MIG-bbbb)
  MIG 1g.10gb     Device  2: (UUID: MIG-cccc)
"""


def run(tmp_path, listing):
    fake = tmp_path / "nvidia-smi"
    fake.write_text(f"#!/bin/sh\ncat <<'END'\n{listing}END\n")
    fake.chmod(0o755)
    env = os.environ | {"PATH": f"{tmp_path}:{os.environ['PATH']}"}
    return subprocess.run([SCRIPT], env=env, capture_output=True, text=True)


def test_each_slice_gets_a_name_that_survives_a_new_id(tmp_path):
    assert run(tmp_path, LISTING).stdout.splitlines() == [
        "SLICE_3_3G_40GB_0=MIG-aaaa",
        "SLICE_3_1G_10GB_0=MIG-bbbb",
        "SLICE_3_1G_10GB_1=MIG-cccc",
    ]


def test_a_machine_without_slices_is_an_error(tmp_path):
    assert run(tmp_path, "GPU 0: NVIDIA A100-SXM4-80GB (UUID: GPU-0a)\n").returncode != 0

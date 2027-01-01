"""Exercise GPU scheduling without consulting any device or changing PATH."""

import fcntl
import os
import subprocess
from pathlib import Path

import pytest

QUEUE = Path(__file__).resolve().parents[1] / "scripts/hillclimb/run_when_gpu_free.sh"


def simulate(tmp_path, allowed):
    script = """
    function nvidia-smi { echo '5, 1'; }
    export -f nvidia-smi
    exec bash "$1" "$2" bash -c 'echo "selected=$CUDA_VISIBLE_DEVICES"; exit 7'
    """
    return subprocess.run(
        ["bash", "-c", script, "test", str(QUEUE), allowed],
        env={
            "PATH": os.defpath,
            "BASH_ENV": "/dev/null",
            "XDG_RUNTIME_DIR": str(tmp_path),
            "INTERVAL": "0.01",
            "CHECKS": "2",
        },
        text=True,
        capture_output=True,
        check=False,
        timeout=5,
    )


@pytest.mark.parametrize("allowed", ["", "0", "1,0,3", "1,2,", "00"])
def test_rejects_reserved_or_malformed_list(tmp_path, allowed):
    proc = simulate(tmp_path, allowed)
    assert proc.returncode == 2
    assert "selected=" not in proc.stdout


def test_honors_other_job_lock_and_propagates_exit_code(tmp_path):
    folder = tmp_path / "ecg-hillclimb"
    folder.mkdir()
    with (folder / "gpu-1.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        proc = simulate(tmp_path, "1,2")
    assert proc.returncode == 7, proc.stderr
    assert "selected=2" in proc.stdout.splitlines()
    assert proc.stdout.count("GPU_JOB_DONE rc=7") == 1

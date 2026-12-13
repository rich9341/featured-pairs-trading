import os
from pathlib import Path
import subprocess
import sys

import pytest


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
COMMANDS = [
    ("prepare_data", ["--config", "missing.yaml", "--output", "prepared.npz"]),
    ("train", ["--config", "missing.yaml", "--dataset", "data.npz", "--output", "run"]),
    ("evaluate", ["--algorithm", "baseline", "--dataset", "missing.npz", "--output", "evaluation"]),
    ("run_experiment", ["--data-config", "missing.yaml", "--algorithm", "ppo", "--output", "experiment"]),
]


@pytest.mark.parametrize(("name", "arguments"), COMMANDS)
@pytest.mark.parametrize("help_requested", [True, False])
def test_cli(name, arguments, help_requested, tmp_path):
    options = ["--help"] if help_requested else arguments
    result = subprocess.run(
        [sys.executable, str(SCRIPTS / f"{name}.py"), *options],
        cwd=tmp_path,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        encoding="utf-8",
        capture_output=True,
        check=False,
    )
    if help_requested:
        assert result.returncode == 0, result.stderr
        assert "usage:" in result.stdout
        assert all(flag in result.stdout for flag in arguments[::2])
    else:
        assert result.returncode == 2
        expected = {
            "prepare_data": "missing.yaml",
            "train": "missing.yaml",
            "evaluate": "missing.npz",
            "run_experiment": "missing.yaml",
        }
        assert expected[name] in result.stderr

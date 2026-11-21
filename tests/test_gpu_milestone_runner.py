"""Shell failure-path rehearsal; no CUDA/model execution or GPU evidence."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile

import pytest


@pytest.mark.parametrize("mode,first,second", [
    ("protocol", "protocol-legacy-v4", "protocol-columnar"),
    ("study", "v2-dev-columnar", "v2-preference-train-main"),
])
def test_failed_qualification_packages_diagnostics_and_stops_expansion(tmp_path, mode, first, second):
    for command in ("bash", "tar", "sha256sum"):
        if not shutil.which(command):
            pytest.skip(f"shell rehearsal requires {command}")
    job = tmp_path / "job"
    (job / "source").mkdir(parents=True)
    (job / "transfer_manifest.json").write_text("{}")
    digest = hashlib.sha256(b"{}").hexdigest()
    (job / "SHA256SUMS").write_text(f"{digest}  transfer_manifest.json\n")
    script = Path(__file__).resolve().parents[1] / "scripts/run_gpu_milestone.sh"
    home = tmp_path / "home"
    gpu_py = home / "CMSC723/telemetry-failure-explainability-alienware-20261118/.venv-gpu/bin/python"
    gpu_py.parent.mkdir(parents=True)
    gpu_py.write_text("""#!/usr/bin/env bash
if [[ "$1" == "-" ]]; then cat >/dev/null; echo '{}'; exit 0; fi
echo "$*" >> "$HOME/invocations.txt"
if [[ "$1" == "scripts/qualify_gpu_experiment.py" ]]; then
  echo 'synthetic memory refusal'; exit 1
fi
exit 0
""")
    gpu_py.chmod(0o755)
    commands = tmp_path / "commands"
    commands.mkdir()
    for name, body in {"timeout": 'shift; exec "$@"', "nvidia-smi": "echo 'synthetic snapshot'; exit 1"}.items():
        path = commands / name
        path.write_text(f"#!/usr/bin/env bash\n{body}\n")
        path.chmod(0o755)
    environment = {**os.environ, "HOME": str(home), "PATH": f"{commands}:{os.environ['PATH']}"}
    invocation = ["bash", str(script), *([mode] if mode == "study" else [])]
    result = subprocess.run(invocation, cwd=job, env=environment, capture_output=True, text=True)
    assert result.returncode == 1, result.stderr
    assert json.loads((job / "results/runner_exit.json").read_text())["script_exit_code"] == 1
    calls = (home / "invocations.txt").read_text()
    assert "qualify_gpu_experiment.py" in calls
    assert "gpu_experiment.py run" not in calls
    assert first in calls and second not in calls
    archive, = (home / "CMSC723").glob("milestone-*-results-*.tar.gz")
    before = archive.read_bytes()
    with tarfile.open(archive) as handle:
        for label in ("initial", "after-kernel-probe", f"before-qualification-{first}", "exit"):
            assert b"synthetic snapshot" in handle.extractfile(f"results/gpu-{label}.txt").read()
        assert handle.extractfile(f"results/qualification-{first}.log").read() == b"synthetic memory refusal\n"
    again = subprocess.run(invocation, cwd=job, env=environment, capture_output=True)
    assert again.returncode != 0
    assert archive.read_bytes() == before

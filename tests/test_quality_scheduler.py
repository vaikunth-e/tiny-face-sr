"""Exercise the real warning wrapper and dependency-aware submission journal"""

import json
import os
import signal
import subprocess
import time
from pathlib import Path

import pytest
from tinysr.training import quality_submit


@pytest.mark.parametrize("requested_stop", [False, True])
def test_warning_waits_for_saved_state_before_requeue(tmp_path, requested_stop):
    if not hasattr(signal, "SIGUSR1"):
        pytest.skip("POSIX signal contract")
    python = tmp_path / "python"
    python.write_text("""#!/usr/bin/env python3
import os, signal, sys, time
from pathlib import Path
def save(*args):
    time.sleep(.1)
    Path("saved_state").write_text("complete optimizer update")
    sys.exit(75)
signal.signal(signal.SIGUSR1, save)
Path("ready").write_text(str(os.getpid()))
while True:
    time.sleep(.01)
""")
    python.chmod(0o755)
    control = tmp_path / "scontrol"
    control.write_text(
        '#!/bin/bash\ntest -f saved_state || exit 9\nprintf "%s\\n" "$*" > requeued\n'
    )
    control.chmod(0o755)
    study = tmp_path / "study"
    run = study / "runs/qat"
    run.mkdir(parents=True)
    if requested_stop:
        (run / "stop.request").touch()
    script = Path(__file__).resolve().parents[1] / "scripts/quality_study.slurm"
    process = subprocess.Popen(
        ["bash", str(script), str(study), "qat"],
        cwd=tmp_path,
        env={
            **os.environ,
            "TINYSR_PYTHON": str(python),
            "SLURM_JOB_ID": "12345",
            "PATH": str(tmp_path) + ":" + os.environ["PATH"],
        },
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        deadline = time.monotonic() + 5
        while not (tmp_path / "ready").exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert (tmp_path / "ready").exists()
        process.send_signal(signal.SIGUSR1)
        stdout, stderr = process.communicate(timeout=5)
        assert process.returncode == 0, (stdout, stderr)
        assert (tmp_path / "saved_state").is_file()
        assert (tmp_path / "requeued").exists() != requested_stop
        if not requested_stop:
            assert (tmp_path / "requeued").read_text().strip() == "requeue 12345"
    finally:
        if process.poll() is None:
            process.kill()


def test_submission_journal_and_teacher_dependencies(tmp_path, monkeypatch):
    (tmp_path / "study.json").write_text("{}")
    monkeypatch.setattr(quality_submit, "read_study", lambda _: {})
    calls = []

    def accept(command, **_):
        calls.append(command)
        return str(100 + len(calls)) + ";cluster\n"

    monkeypatch.setattr(quality_submit.subprocess, "check_output", accept)
    quality_submit.submit(tmp_path, "gpu", "12:00:00")
    assert len(calls) == 5
    for call in calls[1:3]:
        assert not any(arg.startswith("--dependency") for arg in call)
    for call in calls[3:]:
        assert "--dependency=afterok:101" in call
    quality_submit.submit(tmp_path, "gpu", "12:00:00")
    assert len(calls) == 5
    receipt = json.loads((tmp_path / "launch.json").read_text())
    assert len(receipt["jobs"]) == 5

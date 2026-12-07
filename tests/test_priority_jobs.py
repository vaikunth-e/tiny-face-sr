"""Verify checkpoint holds without contacting a scheduler or changing real jobs"""

import json
from pathlib import Path

import pytest
from tinysr.common.io import sha256, write_json
from tinysr.training import priority_jobs as jobs


def scheduler(tmp_path, monkeypatch, broken=False):
    workspace = tmp_path / "workspace"
    source = workspace / "frozen"
    engine = source / "src/tinysr/training/campaign_engine.py"
    engine.parent.mkdir(parents=True)
    engine.write_text("SIGUSR1\npause.set()\natomic_save(last, saved)\nreturn 75\n")
    folder = workspace / "old/runs/small_8_gan"
    folder.mkdir(parents=True)
    (folder / "last.pt").write_bytes(b"saved state")
    write_json(
        folder / "identity.json", {"code": {"campaign_engine.py": sha256(engine)}}
    )
    state = {"123": ["RUNNING", "100"], "124": ["PENDING", "100"]}
    calls = []

    def command(*args):
        calls.append(tuple(map(str, args)))
        if args[0] == "squeue":
            return f"123|sr-small_8_gan|{state['123'][0]}\n124|sr-iat-submit|PENDING\n999|afe-filterbank|RUNNING"
        if args[:3] == ("scontrol", "show", "job"):
            key = args[-1]
            return f"JobId={key} Priority={state[key][1]} JobState={state[key][0]} WorkDir={source} StdOut={folder.parent}/slurm.log Reason=None"
        if args[:3] == ("scontrol", "write", "batch_script"):
            Path(args[-1]).write_text(
                "unknown"
                if broken
                else 'trap forward_warning USR1\nkill -USR1 "$child"\nscontrol requeue "$SLURM_JOB_ID"\n'
            )
            return ""
        if args[:2] == ("scontrol", "hold"):
            state[args[-1]][1] = "0"
            return ""
        if args[0] == "scancel":
            assert all(item[1] == "0" for item in state.values())
            assert args[1:3] == ("--batch", "--signal=USR1")
            state[args[-1]][0] = "PENDING"
            (folder / "last.pt").write_bytes(b"new complete state with optimizers")
            return ""
        if args[:2] == ("scontrol", "release"):
            state[args[-1]][1] = "100"
            return ""
        raise AssertionError(args)

    monkeypatch.setattr(jobs, "command", command)
    return workspace, calls, state


def test_all_holds_precede_checkpoint_warning_and_release_uses_receipt(
    tmp_path, monkeypatch
):
    workspace, calls, state = scheduler(tmp_path, monkeypatch)
    receipt = tmp_path / "pause.json"
    jobs.pause(workspace, receipt, apply=True)
    assert jobs.status(receipt) == 0
    assert all(item[0] == "PENDING" for item in state.values())
    jobs.release(receipt)
    assert all(item[1] == "100" for item in state.values())
    assert not any("999" in call for call in calls if call[0] != "squeue")
    before = len(calls)
    jobs.release(receipt)
    assert len(calls) == before


def test_read_only_inspection_never_signals_or_holds(tmp_path, monkeypatch):
    workspace, calls, _ = scheduler(tmp_path, monkeypatch)
    jobs.pause(workspace, tmp_path / "inventory.json")
    assert not any(
        call[:2] == ("scontrol", "hold") or call[0] == "scancel" for call in calls
    )


def test_unrecognized_wrapper_causes_no_mutations(tmp_path, monkeypatch):
    workspace, calls, _ = scheduler(tmp_path, monkeypatch, broken=True)
    with pytest.raises(ValueError, match="wrapper"):
        jobs.pause(workspace, tmp_path / "pause.json", apply=True)
    assert not any(
        call[:2] == ("scontrol", "hold") or call[0] == "scancel" for call in calls
    )


def test_existing_holds_are_not_released(tmp_path, monkeypatch):
    workspace, calls, state = scheduler(tmp_path, monkeypatch)
    state["124"][1] = "0"
    receipt = tmp_path / "pause.json"
    jobs.pause(workspace, receipt, apply=True)
    assert jobs.status(receipt) == 0
    jobs.release(receipt)
    assert state["124"][1] == "0"
    assert ("scontrol", "release", "124") not in calls


def test_no_pause_verification_while_checkpoint_is_unchanged(tmp_path, monkeypatch):
    workspace, _, _ = scheduler(tmp_path, monkeypatch)
    receipt = tmp_path / "pause.json"
    jobs.pause(workspace, receipt, apply=True)
    record = json.loads(receipt.read_text())
    running = next(j for j in record["jobs"] if j["id"] == "123")
    running["old_checkpoint_mtime_ns"] = (
        (Path(running["folder"]) / "last.pt").stat().st_mtime_ns
    )
    write_json(receipt, record)
    assert jobs.status(receipt) == 2


def test_pause_receipt_rejects_a_changed_frozen_trainer(tmp_path, monkeypatch):
    workspace, _, _ = scheduler(tmp_path, monkeypatch)
    receipt = tmp_path / "pause.json"
    jobs.pause(workspace, receipt, apply=True)
    engine = workspace / "frozen/src/tinysr/training/campaign_engine.py"
    engine.write_text(engine.read_text() + "changed after pause\n")
    assert jobs.status(receipt) == 2


def test_command_line_receipt_lock_prevents_overlapping_mutations(
    tmp_path, monkeypatch
):
    fcntl = pytest.importorskip("fcntl")
    import sys

    receipt = tmp_path / "pause.json"
    monkeypatch.setattr(
        sys, "argv", ["priority_jobs", "status", "--receipt", str(receipt)]
    )
    with receipt.with_suffix(".json.lock").open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="Another priority command"):
            jobs.main()

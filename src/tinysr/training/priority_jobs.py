"""Hold TinySR submissions and ask verified trainers to save before freeing GPUs"""

import argparse
import json
import re
import subprocess
from pathlib import Path

from tinysr.common.io import sha256, write_json


def command(*arguments):
    """Pass arguments directly so scheduler names and paths never become shell code"""
    return subprocess.check_output(list(map(str, arguments)), text=True).strip()


def fields(text):
    """Read Slurm key/value fields while retaining spaces inside field values"""
    matches = list(re.finditer(r"(?:^|\s)([A-Za-z][A-Za-z0-9_:]*)=", text))
    return {
        m.group(1): text[
            m.end() : matches[i + 1].start() if i + 1 < len(matches) else len(text)
        ].strip()
        for i, m in enumerate(matches)
    }


def queue():
    """Restrict inventory to the current user's TinySR jobs and exclude this study"""
    result = []
    for line in command("squeue", "--me", "-h", "-o", "%i|%j|%T").splitlines():
        job, name, state = line.strip().split("|", 2)
        if name.startswith("sr-") and not name.startswith("sr-q-"):
            if not job.isdigit():
                raise ValueError(
                    "Inspect TinySR arrays manually before changing scheduling"
                )
            result.append({"id": job, "name": name, "state": state})
    return result


def inspect_job(job, workspace, receipt_dir):
    """Verify the old frozen source, checkpoint identity and trapped warning before signaling"""
    info_text = command("scontrol", "show", "job", "-o", job["id"])
    info = fields(info_text)
    job["info"] = info
    job.setdefault("changed_hold", False)
    job.setdefault("signaled", False)
    write_json(receipt_dir / (job["id"] + ".json"), info)
    command(
        "scontrol",
        "write",
        "batch_script",
        job["id"],
        receipt_dir / (job["id"] + ".sh"),
    )
    source = Path(info["WorkDir"]).resolve()
    root = Path(info["StdOut"]).parent.resolve()
    if not source.is_relative_to(workspace) or not root.is_relative_to(workspace):
        raise ValueError(f"{job['id']}: source or results leave the selected workspace")
    if info.get("JobState") != "RUNNING":
        return
    node = job["name"][3:]
    folder = root / node
    identity_path = folder / "identity.json"
    if not (folder / "last.pt").is_file() or not identity_path.is_file():
        raise ValueError(
            f"{job['id']}: no resumable training checkpoint; let this job finish"
        )
    identity = json.loads(identity_path.read_text())
    code = identity["code"]
    # old versions may record paths as keys, so compare by final component
    by_name = {Path(name).name: digest for name, digest in code.items()}
    engine_path = source / "src/tinysr/training/campaign_engine.py"
    if by_name.get("campaign_engine.py") != sha256(engine_path):
        raise ValueError(
            f"{job['id']}: the running trainer source differs from its resume identity"
        )
    engine = engine_path.read_text()
    script = (receipt_dir / (job["id"] + ".sh")).read_text()
    if not all(
        token in engine
        for token in ("SIGUSR1", "pause.set()", "atomic_save(last", "return 75")
    ):
        raise ValueError(f"{job['id']}: checkpoint-on-warning was not recognized")
    if not all(
        token in script
        for token in (
            "trap forward_warning USR1",
            'kill -USR1 "$child"',
            'scontrol requeue "$SLURM_JOB_ID"',
        )
    ):
        raise ValueError(
            f"{job['id']}: the submitted wrapper cannot checkpoint and requeue safely"
        )
    job.update(
        folder=str(folder),
        old_checkpoint_mtime_ns=(folder / "last.pt").stat().st_mtime_ns,
        source=str(source),
        engine_sha256=sha256(engine_path),
    )


def pause(workspace, receipt, apply=False):
    """Set holds first, then send the wrapper's existing checkpoint warning"""
    workspace, receipt = Path(workspace).resolve(), Path(receipt).resolve()
    if receipt.exists():
        raise FileExistsError(
            "Use the existing receipt with status/release; do not repeat pause"
        )
    jobs = queue()
    if any(j["state"] not in ("RUNNING", "PENDING") for j in jobs):
        raise ValueError(
            "Wait for configuring/completing TinySR jobs before taking a snapshot"
        )
    receipt.parent.mkdir(parents=True, exist_ok=True)
    details = receipt.parent / (receipt.stem + "_details")
    details.mkdir()
    # complete the read-only preflight for every job before changing any scheduling
    for job in jobs:
        inspect_job(job, workspace, details)
    record = {
        "schema": "tinysr.priority_pause.v1",
        "workspace": str(workspace),
        "jobs": jobs,
        "applied": apply,
        "checkpoint_wait_required": apply,
    }
    write_json(receipt, record)
    if not apply:
        print(json.dumps(record, indent=2))
        return
    for job in jobs:
        # retain pre-existing holds so release cannot undo someone else's decision
        if job["info"].get("Priority") != "0":
            job["hold_requested"] = True
            write_json(receipt, record)
            command("scontrol", "hold", job["id"])
            job["changed_hold"] = True
            write_json(receipt, record)
        current = fields(command("scontrol", "show", "job", "-o", job["id"]))
        if current.get("Priority") != "0":
            raise RuntimeError("A hold was not verified; no pause signal was sent")
    for job in jobs:
        current = fields(command("scontrol", "show", "job", "-o", job["id"]))
        if current.get("JobState") == "RUNNING":
            if "folder" not in job:
                # a pending job may have started between inventory and its hold
                inspect_job(job, workspace, details)
                write_json(receipt, record)
            job["signal_requested"] = True
            write_json(receipt, record)
            command("scancel", "--batch", "--signal=USR1", job["id"])
            job["signaled"] = True
            write_json(receipt, record)
    print(
        "Checkpoint pauses requested; run status and wait for every paused_verified flag"
    )


def status(receipt):
    """Require a newer checkpoint and a held, non-running allocation before reporting a pause"""
    receipt = Path(receipt)
    record = json.loads(receipt.read_text())
    if not record["applied"]:
        raise ValueError("This receipt is a read-only inventory")
    live = {j["id"]: j for j in queue()}
    # a launcher may have created children during the snapshot; never overlook them
    unrecorded = sorted(set(live) - {j["id"] for j in record["jobs"]})
    complete = not unrecorded
    for job in record["jobs"]:
        info = fields(command("scontrol", "show", "job", "-o", job["id"]))
        held = info.get("Priority") == "0" and info.get("JobState") == "PENDING"
        saved = True
        if job.get("signaled"):
            checkpoint = Path(job["folder"]) / "last.pt"
            saved = (
                checkpoint.is_file()
                and checkpoint.stat().st_size > 0
                and checkpoint.stat().st_mtime_ns > job["old_checkpoint_mtime_ns"]
                and sha256(
                    Path(job["source"]) / "src/tinysr/training/campaign_engine.py"
                )
                == job["engine_sha256"]
            )
        job["paused_verified"] = bool(held and saved)
        job["current_state"] = info.get("JobState")
        complete &= job["paused_verified"]
    record["checkpoint_wait_required"] = not complete
    write_json(receipt, record)
    print(
        json.dumps(
            {
                "all_paused_verified": complete,
                "unrecorded_job_ids": unrecorded,
                "jobs": [
                    {
                        k: j.get(k)
                        for k in ("id", "name", "current_state", "paused_verified")
                    }
                    for j in record["jobs"]
                ],
            },
            indent=2,
        )
    )
    return 0 if complete else 2


def release(receipt):
    """Release only recorded holds, retaining the original source and Slurm dependencies"""
    receipt = Path(receipt)
    record = json.loads(receipt.read_text())
    if not record["applied"]:
        raise ValueError("This receipt never applied holds")
    for job in record["jobs"]:
        if job.get("changed_hold") and not job.get("released"):
            info = fields(command("scontrol", "show", "job", "-o", job["id"]))
            if info.get("JobState") != "PENDING" or info.get("Priority") != "0":
                raise ValueError(
                    f"Inspect changed scheduler state before releasing {job['id']}"
                )
            command("scontrol", "release", job["id"])
            job["released"] = True
            write_json(receipt, record)
    print(
        "Recorded holds released; saved jobs retain their source, outputs and dependencies"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("pause")
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--receipt", type=Path, required=True)
    p.add_argument("--apply", action="store_true")
    for action in ("status", "release"):
        p = sub.add_parser(action)
        p.add_argument("--receipt", type=Path, required=True)
    args = vars(parser.parse_args())
    # serialize command-line writers so a progress check cannot overwrite a release receipt
    import fcntl

    receipt = args["receipt"]
    receipt.parent.mkdir(parents=True, exist_ok=True)
    with receipt.with_suffix(receipt.suffix + ".lock").open("a+") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(
                "Another priority command is updating this receipt; retry shortly"
            ) from error
        return {"pause": pause, "status": status, "release": release}[
            args.pop("action")
        ](**args)


if __name__ == "__main__":
    raise SystemExit(main())

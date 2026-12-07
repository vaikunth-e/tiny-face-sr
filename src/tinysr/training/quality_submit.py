"""Submit and journal each priority job without duplicating accepted submissions"""

import argparse
import json
import subprocess
from pathlib import Path

from tinysr.common.io import sha256, write_json
from tinysr.training.campaign_engine import writer_lock
from tinysr.training.quality_study import ARMS, read_study


def submit(
    study,
    partition,
    time,
    account=None,
    constraint=None,
    gpus=1,
    cpus_per_task=4,
    mem="48G",
):
    study = Path(study).resolve()
    read_study(study)
    root = Path(__file__).resolve().parents[3]
    script = root / "scripts/quality_study.slurm"
    with writer_lock(study / "submission.lock"):
        receipt = study / "launch.json"
        digest = sha256(study / "study.json")
        record = (
            json.loads(receipt.read_text())
            if receipt.exists()
            else {"study_sha256": digest, "jobs": {}}
        )
        if record["study_sha256"] != digest:
            raise ValueError("Submitted study settings changed")
        for arm in ("screen", *ARMS):
            if arm in record["jobs"]:
                continue
            options = [
                "sbatch",
                "--parsable",
                f"--job-name=sr-q-{arm}",
                f"--partition={partition}",
                f"--gpus={gpus}",
                f"--cpus-per-task={cpus_per_task}",
                f"--mem={mem}",
                f"--time={time}",
                "--signal=B:USR1@300",
                "--requeue",
                "--open-mode=append",
                f"--chdir={root}",
                f"--output={study}/slurm-%x-%j.log",
            ]
            if account:
                options.append(f"--account={account}")
            if constraint:
                options.append(f"--constraint={constraint}")
            if arm in ("distill", "distill_qat"):
                options.append(f"--dependency=afterok:{record['jobs']['screen']}")
            # ordinary and QAT can start while the independent teacher screen runs
            job = (
                subprocess.check_output(
                    [*options, str(script), str(study), arm], text=True
                )
                .strip()
                .split(";")[0]
            )
            if not job.isdigit():
                raise ValueError(
                    "Uncertain scheduler submission; inspect the queue before retrying"
                )
            record["jobs"][arm] = job
            write_json(receipt, record)
            print(f"{arm}={job}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--partition", default="gpu-highvram")
    parser.add_argument("--time", default="5-00:00:00")
    parser.add_argument("--account")
    parser.add_argument("--constraint")
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--cpus-per-task", type=int, default=4)
    parser.add_argument("--mem", default="48G")
    submit(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()

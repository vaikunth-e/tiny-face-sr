"""Prepare unchanged weights for the IDE ROMFS editor and select their storage"""

import argparse
import json
from pathlib import Path

from tinysr.common.io import write_json
from tinysr.evaluation.split_camera import copy_verified, relative_path, verified_review

SELECTION = Path("work/camera_model_storage.json")


def identity(manifest):
    """Bind a storage choice to the exact reviewed model components"""
    return {"schema": "tinysr.model_storage.v1", "model_storage": "rom",
            "source_sha256": manifest["source_sha256"],
            "component_hashes": {name: entry["sha256"]
                                 for name, entry in manifest["components"].items()}}


def selected_storage(manifest, requested=None):
    """Keep existing defaults and refuse stale local ROM selections"""
    if requested is not None:
        if requested not in ("rom", "filesystem"):
            raise ValueError("Choose rom or filesystem model storage")
        return requested
    if not SELECTION.exists():
        return "filesystem"
    if json.loads(SELECTION.read_text(encoding="utf-8")) != identity(manifest):
        raise ValueError("ROM selection differs from this model; prepare it again or select filesystem")
    return "rom"


def prepare(review, output):
    """Copy only hash-verified components to the computer without opening USB"""
    review, output = Path(review), Path(output)
    manifest = verified_review(review)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, entry in manifest["components"].items():
        filename = Path(relative_path(manifest, name)).name
        copy_verified(review / "components" / entry["file"], output / filename, entry["sha256"])
        rows.append({"component": name, "file": filename, "bytes": entry["bytes"],
                     "sha256": entry["sha256"], "camera_path": "/rom/" + filename})
    result = {**identity(manifest), "files": rows, "total_model_bytes": sum(r["bytes"] for r in rows)}
    write_json(output / "rom_manifest.json", result)
    for row in rows:
        print(row["file"], "->", row["camera_path"], "|", row["bytes"], "bytes")
    print("Computer bundle ready. Add both .tflite files to the ROMFS root using OpenMV IDE.")
    print("Back up existing ROMFS first; retain its other files. The bundle has not changed the camera.")
    return result


def enable(review, proof):
    """Use ROM in the existing viewer only after a matching live feature check"""
    from tinysr.evaluation.camera_job_check import proof_matches

    manifest = verified_review(review)
    result = json.loads(Path(proof).read_text(encoding="utf-8"))
    if not proof_matches(result, manifest, "rom"):
        raise ValueError("A matching passed live ROM feature report is required")
    write_json(SELECTION, identity(manifest))
    print("ROM selected for the existing camera viewer; model weights and application files are unchanged")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "enable", "filesystem"))
    parser.add_argument("--review", type=Path, default=Path("work/split_int8_02"))
    parser.add_argument("--output", type=Path, default=Path("work/camera_rom"))
    parser.add_argument("--proof", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.review, args.output)
    elif args.action == "filesystem":
        SELECTION.unlink(missing_ok=True)
        print("Existing filesystem model loading restored")
    else:
        proof = args.proof
        if proof is None:
            from tinysr.evaluation.camera_job_check import ROOT, proof_matches

            manifest = verified_review(args.review)
            for candidate in sorted(ROOT.glob("run_*/report.json"), reverse=True):
                if proof_matches(json.loads(candidate.read_text(encoding="utf-8")), manifest, "rom"):
                    proof = candidate
                    break
        if proof is None:
            parser.error("No matching passed live ROM feature report was found")
        enable(args.review, proof)


if __name__ == "__main__":
    main()

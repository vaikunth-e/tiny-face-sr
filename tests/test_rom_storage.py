"""Check unchanged exports, model-bound selection and ROM evidence gates"""

import json

import pytest
from test_split_camera import reviewed as reviewed  # noqa: PLC0414 -- share verified fixture
from tinysr.evaluation import rom_storage as rom
from tinysr.evaluation.camera_job_check import proof_matches, public_device
from tinysr.evaluation.split_camera import verified_review
from tinysr.evaluation.tiled_demo import settings_for


def proof(manifest):
    return {"schema": "tinysr.quiet_camera_job.v1", "status": "passed", "action": "features",
            "firmware": "5.0.1", "blocked_host_queries": 0, "outbound_packets_while_waiting": 0,
            "source_sha256": manifest["source_sha256"],
            "component_hashes": rom.identity(manifest)["component_hashes"], "model_storage": "rom",
            "device": {"status": "complete", "stage": "feature_check", "model_storage": "rom",
                       "features_rom_mapped": True, "inference_completed": True,
                       "feature_copy_survived_unload": True, "retained_feature_bytes": 1048576}}


def test_prepare_copies_exact_components_and_refuses_conflicting_files(reviewed, tmp_path):
    output = tmp_path / "bundle"
    report = rom.prepare(reviewed, output)
    manifest = verified_review(reviewed)
    for row in report["files"]:
        expected = reviewed / "components" / manifest["components"][row["component"]]["file"]
        assert (output / row["file"]).read_bytes() == expected.read_bytes()
        assert row["camera_path"] == "/rom/" + row["file"]
    rom.prepare(reviewed, output)
    (output / report["files"][0]["file"]).write_bytes(b"retain conflicting work")
    with pytest.raises(FileExistsError):
        rom.prepare(reviewed, output)


def test_enable_requires_live_rom_proof_and_shared_viewer_settings_follow_it(reviewed, tmp_path, monkeypatch):
    monkeypatch.setattr(rom, "SELECTION", tmp_path / "selection.json")
    manifest = verified_review(reviewed)
    report = proof(manifest)
    path = tmp_path / "proof.json"
    report["device"]["features_rom_mapped"] = False
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="live ROM"):
        rom.enable(reviewed, path)
    assert not rom.SELECTION.exists()
    report["device"]["features_rom_mapped"] = True
    path.write_text(json.dumps(report))
    rom.enable(reviewed, path)
    assert settings_for(reviewed, False, None, (0, 0, 128))["model_storage"] == "rom"
    assert settings_for(reviewed, False, None, (0, 0, 128), model_storage="filesystem")["model_storage"] == "filesystem"
    wrong = rom.identity(manifest)
    wrong["source_sha256"] = "different"
    rom.SELECTION.write_text(json.dumps(wrong))
    with pytest.raises(ValueError, match="differs"):
        rom.selected_storage(manifest)


def test_feature_proof_cannot_be_reused_with_a_different_store(reviewed):
    manifest = verified_review(reviewed)
    report = proof(manifest)
    assert proof_matches(report, manifest, "rom")
    assert not proof_matches(report, manifest, "filesystem")
    assert public_device(report["device"])["features_rom_mapped"] is True
    report["device"].pop("features_rom_mapped")
    assert not proof_matches(report, manifest, "rom")


def test_host_rom_run_keeps_verified_storage_evidence(reviewed, tmp_path):
    from test_camera_job_check import execute

    manifest = verified_review(reviewed)
    result = execute(reviewed, tmp_path / "run", [], model_storage="rom",
                     camera={"outcome": proof(manifest)["device"]})
    assert proof_matches(result, manifest, "rom")

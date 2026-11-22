"""Exercise real HTTP interruptions, range validation and durable checkpoint acquisition"""

import hashlib
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from tinysr.models.downloads import verified_download


@pytest.fixture
def server():
    state = {
        "data": bytes(range(256)) * 16,
        "ranges": [],
        "fail_at": None,
        "mode": "normal",
        "failures": 0,
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            match = re.fullmatch(r"bytes=(\d+)-(\d+)", self.headers["Range"])
            start, end = map(int, match.groups())
            state["ranges"].append((start, end))
            body = state["data"][start : end + 1]
            mode = state["mode"]
            if mode == "not_found":
                self.send_error(404)
                return
            if mode == "busy" and state["failures"] == 0:
                state["failures"] += 1
                self.send_error(503)
                return
            self.send_response(200 if mode == "ignore_range" else 206)
            reported_start = start + 1 if mode == "wrong_range" else start
            self.send_header(
                "Content-Range", f"bytes {reported_start}-{end}/{len(state['data'])}"
            )
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if start == state["fail_at"]:
                body = body[: len(body) // 2]
                self.close_connection = True
            self.wfile.write(body)

    http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=http.serve_forever, daemon=True)
    thread.start()
    record = {
        "url": f"http://127.0.0.1:{http.server_port}/weights",
        "size": len(state["data"]),
        "sha256": hashlib.sha256(state["data"]).hexdigest(),
    }
    try:
        yield state, record
    finally:
        http.shutdown()
        http.server_close()
        thread.join()


def test_interrupted_transfer_resumes_only_after_completed_ranges(server, tmp_path):
    state, record = server
    target = tmp_path / "model.ckpt"
    state["fail_at"] = 1024
    with pytest.raises(RuntimeError, match="preserved"):
        verified_download(record, target, chunk_size=1024, attempts=1)
    assert not target.exists()
    partial = tmp_path / "model.ckpt.partial"
    assert partial.read_bytes() == state["data"][:1024]
    assert not list(tmp_path.glob("*.lock"))
    state["fail_at"] = None
    state["ranges"].clear()
    verified_download(record, target, chunk_size=1024)
    assert state["ranges"][0] == (1024, 2047)
    assert target.read_bytes() == state["data"]
    assert not partial.exists()
    assert not list(tmp_path.glob("*.partial.json"))
    state["ranges"].clear()
    verified_download(record, target)
    assert not state["ranges"]


@pytest.mark.parametrize("mode", ["ignore_range", "wrong_range"])
def test_invalid_range_response_never_reaches_partial_file(server, tmp_path, mode):
    state, record = server
    state["mode"] = mode
    target = tmp_path / "model.ckpt"
    with pytest.raises(ValueError, match="exact requested"):
        verified_download(record, target, chunk_size=1024)
    assert not target.exists()
    assert (tmp_path / "model.ckpt.partial").stat().st_size == 0


def test_checksum_failure_is_never_published(server, tmp_path):
    _, record = server
    record["sha256"] = "0" * 64
    target = tmp_path / "model.ckpt"
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        verified_download(record, target, chunk_size=1024)
    assert not target.exists()
    assert not (tmp_path / "model.ckpt.receipt.json").exists()


def test_changed_partial_identity_is_preserved_and_rejected(server, tmp_path):
    state, record = server
    state["fail_at"] = 1024
    target = tmp_path / "model.ckpt"
    with pytest.raises(RuntimeError):
        verified_download(record, target, chunk_size=1024, attempts=1)
    original = (tmp_path / "model.ckpt.partial").read_bytes()
    with pytest.raises(ValueError, match="different file"):
        verified_download({**record, "sha256": "0" * 64}, target)
    assert (tmp_path / "model.ckpt.partial").read_bytes() == original


def test_preexisting_complete_file_requires_expected_digest(server, tmp_path):
    state, record = server
    target = tmp_path / "model.ckpt"
    target.write_bytes(state["data"])
    verified_download(record, target)
    assert not state["ranges"]
    receipt = json.loads((tmp_path / "model.ckpt.receipt.json").read_text())
    assert receipt["source_url"] == "preexisting_local_file"
    target.write_bytes(b"incorrect")
    with pytest.raises(ValueError, match="Existing checkpoint"):
        verified_download(record, target)
    assert target.read_bytes() == b"incorrect"


def test_transient_server_failure_retries_the_same_range(server, tmp_path, monkeypatch):
    import tinysr.models.downloads as download

    state, record = server
    state["mode"] = "busy"
    monkeypatch.setattr(download.time, "sleep", lambda duration: None)
    verified_download(record, tmp_path / "model.ckpt", chunk_size=1024)
    assert state["ranges"][:2] == [(0, 1023), (0, 1023)]


def test_permanent_http_failure_is_not_retried(server, tmp_path):
    state, record = server
    state["mode"] = "not_found"
    with pytest.raises(OSError):
        verified_download(record, tmp_path / "model.ckpt", chunk_size=1024)
    assert len(state["ranges"]) == 1


def test_active_download_lock_blocks_another_writer(server, tmp_path):
    _, record = server
    (tmp_path / "model.ckpt.download.lock").write_text("active")
    with pytest.raises(FileExistsError):
        verified_download(record, tmp_path / "model.ckpt")


def test_weights_only_setup_skips_installers_and_preserves_other_profiles(
    tmp_path, monkeypatch
):
    import tinysr.models.quality_setup as setup
    import tinysr.models.downloads as downloads

    root = tmp_path / "runtime"
    upstream = root / "supir/upstream"
    upstream.mkdir(parents=True)
    (root / "supir/environment").mkdir()
    configuration = tmp_path / "profiles.json"
    configuration.write_text(json.dumps({"codeformer": {"root": "retained"}}))
    monkeypatch.setattr(
        setup.subprocess,
        "check_output",
        lambda argv, **kw: setup.EXTERNALS["supir"][1] if "HEAD" in argv else "",
    )
    calls = []

    def run(argv, **kw):
        calls.append(argv)
        assert not ("pip" in argv and "install" in argv)

    monkeypatch.setattr(setup.subprocess, "run", run)
    acquired = []
    monkeypatch.setattr(
        downloads, "verified_download", lambda record, path: acquired.append(path.name)
    )
    setup.setup("supir", root, configuration, "unused-index", weights_only=True)
    assert acquired == ["SUPIR-v0Q.ckpt", "sd_xl_base_1.0_0.9vae.safetensors"]
    assert any("--check-imports" in argv for argv in calls)
    assert json.loads(configuration.read_text())["codeformer"]["root"] == "retained"

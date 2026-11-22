"""Bounded HTTP range transfers with durable progress and pinned file verification"""

import http.client
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

from tinysr.common.io import sha256, write_json

SUPIR_Q = {
    "url": "https://huggingface.co/camenduru/SUPIR/resolve/97b24ec4d42bbdf6b3c5a8d701f78ac67aacba04/SUPIR-v0Q.ckpt",
    "size": 5329810432,
    "sha256": "d7f418398bb024d0d3c779c4ee4e9f171eb072306093f5bcfb2bf096aa2738f8",
    "source_kind": "community_mirror",
}
SDXL_BASE = {
    "url": "https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/resolve/462165984030d82259a11f4367a4eed129e94a7b/sd_xl_base_1.0_0.9vae.safetensors",
    "size": 6938078334,
    "sha256": "e6bb9ea85bbf7bf6478a7c6d18b71246f22e95d41bcdd80ed40aa212c33cfeff",
    "source_kind": "publisher",
}


def verified_download(record, target, *, chunk_size=16 * 1024**2, attempts=5):
    """Resume exact byte ranges and publish only an expected-size, SHA256-matching file"""
    target = Path(target)
    expected, digest, url = record["size"], record["sha256"], record["url"]
    if (
        type(expected) is not int
        or not 0 < expected <= 16 * 1024**3
        or not re.fullmatch(r"[0-9a-f]{64}", digest)
        or type(chunk_size) is not int
        or chunk_size <= 0
        or attempts < 1
    ):
        raise ValueError("Invalid pinned download identity or transfer limits")
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".partial")
    identity = partial.with_suffix(partial.suffix + ".json")
    receipt = target.with_suffix(target.suffix + ".receipt.json")
    lock = target.with_suffix(target.suffix + ".download.lock")
    # a second process must never append to the same partial file
    with lock.open("x", encoding="utf-8") as stream:
        stream.write("active download\n")
    try:
        if target.exists():
            if target.stat().st_size != expected or sha256(target) != digest:
                raise ValueError(
                    "Existing checkpoint differs from the pinned size or SHA256"
                )
            prior = json.loads(receipt.read_text()) if receipt.exists() else {}
            write_json(
                receipt,
                {
                    **prior,
                    "source_url": prior.get("source_url", "preexisting_local_file"),
                    "verification_url": url,
                    "sha256": digest,
                    "file_bytes": expected,
                },
            )
            print("Keeping verified", target.name, flush=True)
            return target
        pinned = {"url": url, "size": expected, "sha256": digest}
        if identity.exists() and json.loads(identity.read_text()) != pinned:
            raise ValueError("Partial download belongs to a different file identity")
        if partial.exists() and not identity.exists():
            raise ValueError(
                "Partial download has no identity record; preserve it separately"
            )
        if partial.exists() and partial.stat().st_size > expected:
            raise ValueError("Partial download exceeds the expected size")
        write_json(identity, pinned)
        offset = partial.stat().st_size if partial.exists() else 0
        print("Downloading", target.name, "from", offset // 1024**2, "MiB", flush=True)
        with partial.open("ab") as output:
            while offset < expected:
                end = min(offset + chunk_size, expected) - 1
                wanted = end - offset + 1
                for attempt in range(attempts):
                    try:
                        # distinguish range requests in intermediate redirect caches
                        request_url = (
                            url
                            + ("&" if "?" in url else "?")
                            + f"download=true&tinysr_range={offset}-{end}"
                        )
                        request = urllib.request.Request(
                            request_url,
                            headers={
                                "Range": f"bytes={offset}-{end}",
                                "Accept-Encoding": "identity",
                                "User-Agent": "TinySR-verified-acquisition",
                            },
                        )
                        with urllib.request.urlopen(request, timeout=30) as response:
                            match = re.fullmatch(
                                r"bytes (\d+)-(\d+)/(\d+)",
                                response.headers.get("Content-Range", ""),
                            )
                            if (
                                response.status != 206
                                or not match
                                or tuple(map(int, match.groups()))
                                != (offset, end, expected)
                            ):
                                raise ValueError(
                                    "Server did not honor the exact requested byte range"
                                )
                            length = response.headers.get("Content-Length")
                            if length is not None and int(length) != wanted:
                                raise ValueError(
                                    "Server returned an inconsistent range length"
                                )
                            chunk = response.read(wanted + 1)
                        if len(chunk) != wanted:
                            raise OSError("Incomplete byte range")
                        break
                    except (OSError, http.client.HTTPException) as exc:
                        if isinstance(exc, urllib.error.HTTPError) and exc.code not in (
                            408,
                            429,
                            500,
                            502,
                            503,
                            504,
                        ):
                            raise
                        if attempt + 1 == attempts:
                            raise RuntimeError(
                                "Transfer interrupted; completed ranges are preserved for the same command"
                            ) from exc
                        print("Retrying range at", offset // 1024**2, "MiB", flush=True)
                        time.sleep(min(2**attempt, 8))
                # only a complete, correctly addressed range reaches the durable partial file
                output.write(chunk)
                output.flush()
                os.fsync(output.fileno())
                offset += len(chunk)
                print(
                    target.name,
                    offset // 1024**2,
                    "/",
                    expected // 1024**2,
                    "MiB",
                    flush=True,
                )
        print("Verifying SHA256:", target.name, flush=True)
        if partial.stat().st_size != expected or sha256(partial) != digest:
            raise ValueError(
                "SHA256 mismatch; preserve the partial file for inspection before a fresh download"
            )
        partial.replace(target)
        write_json(
            receipt,
            {
                "source_url": url,
                "source_kind": record.get("source_kind", "pinned"),
                "sha256": digest,
                "file_bytes": expected,
                "verification": "pinned size and publisher or mirror SHA256",
            },
        )
        identity.unlink(missing_ok=True)
        return target
    finally:
        # partial data and its identity survive network failure and deliberate interruption
        lock.unlink(missing_ok=True)

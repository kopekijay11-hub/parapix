"""Cryptographic file stamping and verification for Parapix (WO-037).

Computes SHA-256 of any file and writes ``<file>.stamp.json`` containing
``{file, sha256, utc, parapix_version}``. Supports ``--verify`` to check a file
against its stamp and optional ``--ots`` to submit the raw 32-byte digest to an
OpenTimestamps calendar over stdlib HTTPS (never called unless ``--ots`` is
explicitly requested).
"""

from __future__ import annotations

import hashlib
import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from parapix import __version__

DEFAULT_OTS_URL = "https://a.pool.opentimestamps.org/digest"
OTS_TIMEOUT_SECONDS = 10.0


class StampError(Exception):
    """A plain-English stamping or verification error (exit code 2)."""


@dataclass(frozen=True)
class StampRecord:
    """Contents of ``<file>.stamp.json``."""

    file: str
    sha256: str
    utc: str
    parapix_version: str
    stamp_path: Path
    ots_proof_path: Path | None = None
    ots_error: str | None = None


@dataclass(frozen=True)
class VerifyResult:
    """Result of verifying ``<file>`` against ``<file>.stamp.json``."""

    matched: bool
    file: Path
    stamp_path: Path
    expected_sha256: str
    actual_sha256: str
    utc: str | None = None


def sha256_file(path: Path) -> str:
    """Return the lowercase hex SHA-256 digest of ``path``."""
    if not path.exists():
        raise StampError(f"file does not exist: {path}")
    if path.is_dir():
        raise StampError(f"path is a directory, not a file: {path}")
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def stamp_path_for(path: Path) -> Path:
    """Return ``<file>.stamp.json`` for ``path``."""
    return Path(f"{path}.stamp.json")


def ots_path_for(path: Path) -> Path:
    """Return ``<file>.ots`` for ``path``."""
    return Path(f"{path}.ots")


def _submit_ots_digest(
    sha256_hex: str,
    *,
    calendar_url: str = DEFAULT_OTS_URL,
    timeout: float = OTS_TIMEOUT_SECONDS,
) -> bytes:
    """Submit a 32-byte SHA-256 digest to an OpenTimestamps calendar via HTTPS."""
    digest_bytes = bytes.fromhex(sha256_hex)
    req = urllib.request.Request(
        calendar_url,
        data=digest_bytes,
        headers={
            "Accept": "application/vnd.opentimestamps.v1",
            "Content-Type": "application/x-www-form-urlencoded",
            "User-Agent": f"parapix/{__version__}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def create_stamp(
    file_path: str | Path,
    *,
    ots: bool = False,
    ots_url: str = DEFAULT_OTS_URL,
    now: datetime | None = None,
) -> StampRecord:
    """Compute SHA-256 of ``file_path`` and write ``<file>.stamp.json``."""
    path = Path(file_path)
    digest = sha256_file(path)
    stamp_dt = now or datetime.now(timezone.utc)
    utc = stamp_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    payload = {
        "file": path.name,
        "sha256": digest,
        "utc": utc,
        "parapix_version": __version__,
    }
    s_path = stamp_path_for(path)
    s_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    ots_proof_path: Path | None = None
    ots_error: str | None = None
    if ots:
        try:
            proof_bytes = _submit_ots_digest(digest, calendar_url=ots_url)
            o_path = ots_path_for(path)
            o_path.write_bytes(proof_bytes)
            ots_proof_path = o_path
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as exc:
            ots_error = str(exc)

    return StampRecord(
        file=path.name,
        sha256=digest,
        utc=utc,
        parapix_version=__version__,
        stamp_path=s_path,
        ots_proof_path=ots_proof_path,
        ots_error=ots_error,
    )


def verify_stamp(file_path: str | Path) -> VerifyResult:
    """Verify ``file_path`` against ``<file_path>.stamp.json``."""
    path = Path(file_path)
    actual = sha256_file(path)
    s_path = stamp_path_for(path)
    if not s_path.exists():
        raise StampError(f"stamp file does not exist: {s_path}")
    try:
        data = json.loads(s_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        raise StampError(f"could not read stamp file {s_path}: {exc}") from None
    if not isinstance(data, dict) or not isinstance(data.get("sha256"), str):
        raise StampError(f"invalid stamp file {s_path}: missing 'sha256' string")

    expected = data["sha256"]
    utc = data.get("utc") if isinstance(data.get("utc"), str) else None
    return VerifyResult(
        matched=(actual == expected),
        file=path,
        stamp_path=s_path,
        expected_sha256=expected,
        actual_sha256=actual,
        utc=utc,
    )

"""Local web front door for Parapix (WO-040, v0.10.0).

A stdlib-only HTTP server with a single-page UI. It reuses the CLI's engine and
JSON builders so app check/review/batch results match
``parapix check/review/batch --json`` on the same inputs.

Security and data handling:
- Binds to loopback by default. A non-loopback ``--host`` is allowed only when
  passed explicitly and prints a warning.
- Uploads are written to a per-request temporary directory and deleted before
  the response is complete. Nothing is persisted server-side.
- Each file is capped at 5 MiB and a batch at 20 MiB total (request cap 24 MiB).
- Malformed CSV/input produces a plain-English error; no stack trace is returned.
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import math
import sys
import tempfile
from datetime import datetime, timezone
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from email.parser import BytesParser
from email.policy import default as email_policy

from parapix import __version__
from parapix.batch import BatchError, run_batch
from parapix.csv_loader import CsvLoadError, load_returns_csv
from parapix.evaluate import evaluate_mean, evaluate_sharpe
from parapix.json_output import (
    build_batch_json,
    build_check_json,
    build_review_json,
    dumps_json,
)
from parapix.plain import plain_verdict
from parapix.prereg import validate as validate_prereg
from parapix.review import ReviewError, review_trades
from parapix.verdict import verdict

# CLI constants, so the app uses exactly the same seeds, bootstrap count, and
# permutation-resolution rule as ``parapix check``/``parapix batch``.
from parapix.cli import N_BOOT, N_PERM, _make_prereg, _reproduce_command

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8766

MAX_UPLOAD_BYTES = 5 * 1024 * 1024          # per CSV file
MAX_BATCH_TOTAL_BYTES = 20 * 1024 * 1024    # all files in a batch
MAX_REQUEST_BYTES = 24 * 1024 * 1024        # multipart overhead headroom

_PERCENT_ERROR = (
    "values look like percentages (median |value| = {median_abs:g}); "
    "pass --percent to divide by 100, or --no-percent to keep them as decimals"
)


class InputError(Exception):
    """A plain-English form/input problem (HTTP 400)."""


class TooLargeError(InputError):
    """A size-cap violation (HTTP 413)."""


def _human_mb(size: int) -> str:
    return f"{size / (1024 * 1024):.1f} MB"


def _too_large(label: str, size: int, limit: int, limit_label: str) -> TooLargeError:
    return TooLargeError(
        f"{label} is too large: the {limit_label} limit is {_human_mb(limit)} "
        f"(this upload is {_human_mb(size)}). Reduce the file or batch and try again."
    )


def _is_loopback_host(host: str) -> bool:
    """Return True for loopback names/addresses, False otherwise."""
    host = (host or "").strip()
    if host.lower() in ("localhost",):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _startup_lines(host: str, port: int) -> list[str]:
    """Startup transcript lines; non-loopback hosts always print a warning."""
    lines = [f"Parapix web app {__version__}"]
    if _is_loopback_host(host):
        lines.append(f"Serving on http://{host}:{port} (loopback only).")
        lines.append("This server is not reachable from other machines.")
    else:
        lines.append(f"Serving on http://{host}:{port}.")
        lines.append(
            f"WARNING: non-loopback address {host}. Other devices/networks that can "
            f"reach port {port} can use this Parapix instance. There is no "
            "authentication; expose it only if you intend that."
        )
    lines.append(
        "Uploads are processed in memory/temporary storage and deleted after each "
        "request; nothing is stored on the server."
    )
    lines.append("Open the URL above in your browser. Press Ctrl+C to stop.")
    return lines


def _repo_samples_root() -> Path | None:
    """Examples root in a source checkout, or None when installed elsewhere."""
    root = Path(__file__).resolve().parents[2]
    candidate = root / "examples" / "sample-data"
    if candidate.is_dir() and (candidate / "returns.csv").is_file():
        return candidate
    return None


@lru_cache(maxsize=1)
def _packaged_samples() -> dict[str, str]:
    path = Path(__file__).with_name("samples.json")
    return json.loads(path.read_text(encoding="utf-8"))


def _sample_bytes(name: str) -> bytes:
    """Return a sample CSV by relative name (repo file when present)."""
    root = _repo_samples_root()
    if root is not None:
        candidate = root / name
        if candidate.is_file():
            return candidate.read_bytes()
    samples = _packaged_samples()
    if name in samples:
        return samples[name].encode("utf-8")
    raise KeyError(name)


@lru_cache(maxsize=1)
def _index_html() -> str:
    return Path(__file__).with_name("index.html").read_text(encoding="utf-8")


def _parse_multipart(body: bytes, content_type: str) -> list[tuple[str, str | None, bytes]]:
    if not content_type.lower().startswith("multipart/form-data"):
        raise InputError("Expected a multipart/form-data upload.")
    header = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8")
    message = BytesParser(policy=email_policy).parsebytes(header + body)
    if not message.is_multipart():
        raise InputError("Could not read the upload (unexpected form encoding).")
    parts: list[tuple[str, str | None, bytes]] = []
    for part in message.iter_parts():
        name = part.get_param("name", header="content-disposition") or ""
        filename = part.get_filename()
        payload = part.get_payload(decode=True)
        if payload is None:
            payload = b""
        parts.append((name, filename, payload))
    return parts


def _text(parts: list[tuple[str, str | None, bytes]], name: str, default: str = "") -> str:
    for part_name, filename, data in parts:
        if part_name == name and filename is None:
            return data.decode("utf-8", errors="replace")
    return default


def _uploads(parts: list[tuple[str, str | None, bytes]], field: str) -> list[tuple[str, bytes]]:
    uploaded: list[tuple[str, bytes]] = []
    for part_name, filename, data in parts:
        if part_name == field and filename is not None:
            name = Path(filename).name or "upload.csv"
            uploaded.append((name, data))
    return uploaded


def _single_upload(parts: list[tuple[str, str | None, bytes]], field: str) -> tuple[str, bytes]:
    uploads = _uploads(parts, field)
    if not uploads:
        raise InputError("No CSV file was uploaded.")
    if len(uploads) > 1:
        raise InputError("Expected one CSV file for this tool, but multiple were uploaded.")
    return uploads[0]


def _source_upload(parts, field: str) -> tuple[str, bytes]:
    """One CSV file, or pasted CSV text for check (stored as pasted.csv)."""
    uploads = _uploads(parts, field)
    if uploads:
        if len(uploads) > 1:
            raise InputError("Expected one CSV file for this tool, but multiple were uploaded.")
        return uploads[0]
    pastes = [data for name, filename, data in parts if name == "paste" and filename is None]
    if pastes:
        return "pasted.csv", pastes[0]
    raise InputError("No CSV file or pasted CSV values were provided.")


def _required_text(parts, name: str, label: str, help_text: str) -> str:
    value = _text(parts, name, "").strip()
    if not value:
        raise InputError(f"{label} is required: {help_text}")
    return value


def _required_int(parts, name: str, label: str, help_text: str, minimum: int) -> int:
    raw = _text(parts, name, "").strip()
    if not raw:
        raise InputError(f"{label} is required: {help_text}")
    try:
        value = int(raw)
    except ValueError:
        raise InputError(f"{label} must be a whole number (got {raw!r}).") from None
    if value < minimum:
        raise InputError(f"{label} must be at least {minimum} (got {value}).")
    return value


def _required_float(
    parts,
    name: str,
    label: str,
    help_text: str,
    *,
    minimum: float | None = None,
    strict_range: tuple[float, float] | None = None,
) -> float:
    raw = _text(parts, name, "").strip()
    if not raw:
        raise InputError(f"{label} is required: {help_text}")
    try:
        value = float(raw)
    except ValueError:
        raise InputError(f"{label} must be a number (got {raw!r}).") from None
    if not math.isfinite(value):
        raise InputError(f"{label} must be a finite number (got {raw!r}).")
    if strict_range is not None:
        low, high = strict_range
        if not (low < value < high):
            raise InputError(f"{label} must be strictly between {low:g} and {high:g} (got {value:g}).")
    if minimum is not None and value < minimum:
        raise InputError(f"{label} must be zero or positive (got {value:g}).")
    return value


def _flag(parts, name: str, default: bool = False) -> bool:
    raw = _text(parts, name, "").strip().lower()
    if raw == "":
        return default
    if raw in ("true", "1", "on", "yes"):
        return True
    if raw in ("false", "0", "off", "no"):
        return False
    raise InputError(f"{name} must be true or false (got {raw!r}).")


def _write_upload(directory: Path, filename: str, data: bytes) -> Path:
    path = directory / filename
    path.write_bytes(data)
    return path


def _run_check(parts, workdir: Path) -> dict[str, Any]:
    filename, data = _source_upload(parts, "csv")
    if len(data) > MAX_UPLOAD_BYTES:
        raise _too_large("CSV upload", len(data), MAX_UPLOAD_BYTES, "per-file")
    csv_path = _write_upload(workdir, filename, data)

    trials = _required_int(
        parts,
        "trials",
        "Trials",
        "how many strategy variants did you try before picking this one? Count everything, including the ones that failed.",
        1,
    )
    search_space = _required_text(
        parts,
        "search_space",
        "Search space",
        "describe the strategies, parameters, or ideas you compared, in one line.",
    )
    minimum_effect = _required_float(
        parts,
        "minimum_effect",
        "Minimum effect",
        "the smallest effect that would matter to you, in per-period Sharpe units. Must be zero or positive.",
        minimum=0.0,
    )
    alpha = _required_float(
        parts,
        "alpha",
        "Alpha",
        "the false-positive rate you accept. Must be strictly between 0 and 1.",
        strict_range=(0.0, 1.0),
    )
    metric = _text(parts, "metric", "sharpe").strip().lower() or "sharpe"
    if metric not in ("sharpe", "mean"):
        raise InputError(f"Metric must be 'sharpe' or 'mean' (got {metric!r}).")
    column_raw = _text(parts, "column", "").strip()
    percent = _flag(parts, "percent", False)

    try:
        loaded = load_returns_csv(
            csv_path,
            label=filename,
            column=column_raw or None,
            percent=percent,
            no_percent=False,
            interactive=False,
            quiet=True,
            percent_error=_PERCENT_ERROR,
        )
    except CsvLoadError as exc:
        raise InputError(str(exc)) from None

    prereg = _make_prereg(
        Path(filename),
        metric=metric,
        minimum_effect=minimum_effect,
        alpha=alpha,
        trials=trials,
        search_space=search_space,
        now=datetime.now(timezone.utc),
    )
    validate_prereg(prereg)
    values = loaded.values
    if metric == "sharpe":
        results = evaluate_sharpe(values, prereg, n_boot=N_BOOT)
        n_perm = None
    else:
        n_perm = max(N_PERM, int(math.ceil(trials / alpha)) + 1)
        results = evaluate_mean(values, prereg, n_perm=n_perm, n_boot=N_BOOT)
    v = verdict(prereg, results)
    state = plain_verdict(prereg, results)
    command = _reproduce_command(
        Path(filename),
        trials=trials,
        search_space=search_space,
        minimum_effect=minimum_effect,
        alpha=alpha,
        metric=metric,
        column=loaded.column,
        scaled=loaded.scaled,
        looks_percent=loaded.looks_percent,
    )
    return build_check_json(
        path=filename,
        prereg=prereg,
        results=results,
        verdict_dict=v,
        state=state,
        column=loaded.column,
        reproduce_command=command,
    )


def _run_review(parts, workdir: Path) -> dict[str, Any]:
    filename, data = _single_upload(parts, "csv")
    if len(data) > MAX_UPLOAD_BYTES:
        raise _too_large("CSV upload", len(data), MAX_UPLOAD_BYTES, "per-file")
    csv_path = _write_upload(workdir, filename, data)

    alpha = _required_float(
        parts,
        "alpha",
        "Alpha",
        "the false-positive rate you accept. Must be strictly between 0 and 1.",
        strict_range=(0.0, 1.0),
    )
    correction = _text(parts, "correction", "").strip().lower()
    if correction not in ("bonferroni", "bh"):
        raise InputError("Correction must be 'bonferroni' or 'bh'.")

    try:
        report = review_trades(csv_path, alpha=alpha, correction=correction)
    except ReviewError as exc:
        raise InputError(str(exc).replace(str(csv_path), filename)) from None
    # The temp path is an implementation detail; show/reproduce the uploaded name.
    report.path = Path(filename)
    report.reproduce_command = report.reproduce_command.replace(str(csv_path), filename)
    return build_review_json(report)


def _run_batch(parts, workdir: Path) -> dict[str, Any]:
    uploads = _uploads(parts, "csv")
    if not uploads:
        raise InputError("Upload at least one CSV file for the batch.")
    total = sum(len(data) for _, data in uploads)
    if total > MAX_BATCH_TOTAL_BYTES:
        raise _too_large("Batch", total, MAX_BATCH_TOTAL_BYTES, "whole-batch")
    for name, data in uploads:
        if len(data) > MAX_UPLOAD_BYTES:
            raise _too_large(f"CSV upload {name!r}", len(data), MAX_UPLOAD_BYTES, "per-file")

    names = [name for name, _ in uploads]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise InputError(
            "Two uploaded files have the same name (" + ", ".join(duplicates) + "); "
            "rename one and upload again."
        )

    trials = _required_int(
        parts,
        "trials",
        "Trials",
        "how many strategy variants did you try across the batch? Count failures too.",
        1,
    )
    search_space = _required_text(
        parts,
        "search_space",
        "Search space",
        "describe the strategies, parameters, or ideas you compared, in one line.",
    )
    minimum_effect = _required_float(
        parts,
        "minimum_effect",
        "Minimum effect",
        "the smallest effect that would matter to you, in per-period Sharpe units. Must be zero or positive.",
        minimum=0.0,
    )
    alpha = _required_float(
        parts,
        "alpha",
        "Alpha",
        "the false-positive rate you accept. Must be strictly between 0 and 1.",
        strict_range=(0.0, 1.0),
    )
    metric = _text(parts, "metric", "sharpe").strip().lower() or "sharpe"
    if metric not in ("sharpe", "mean"):
        raise InputError(f"Metric must be 'sharpe' or 'mean' (got {metric!r}).")
    correction = _text(parts, "correction", "").strip().lower()
    if correction not in ("bonferroni", "bh"):
        raise InputError("Correction must be 'bonferroni' or 'bh'.")
    reality_check = _flag(parts, "reality_check", False)

    for name, data in uploads:
        _write_upload(workdir, name, data)

    try:
        report = run_batch(
            workdir,
            trials=trials,
            search_space=search_space,
            minimum_effect=minimum_effect,
            alpha=alpha,
            metric=metric,
            correction=correction,
            reality_check=reality_check,
        )
    except BatchError as exc:
        raise InputError(str(exc).replace(str(workdir), "<your-folder>")) from None
    payload = build_batch_json(report)

    def replace_temp(value: Any) -> Any:
        if isinstance(value, str):
            return value.replace(str(workdir), "<your-folder>")
        if isinstance(value, dict):
            return {key: replace_temp(item) for key, item in value.items()}
        if isinstance(value, list):
            return [replace_temp(item) for item in value]
        return value

    return replace_temp(payload)


def _send_json(handler: BaseHTTPRequestHandler, status: int, payload: Any) -> None:
    body = dumps_json(payload).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Cache-Control", "no-store")
    handler.send_header("X-Content-Type-Options", "nosniff")
    handler.end_headers()
    handler.wfile.write(body)


def _send_html(handler: BaseHTTPRequestHandler, status: int, text: str) -> None:
    body = text.encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "text/html; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Cache-Control", "no-store")
    handler.send_header("X-Content-Type-Options", "nosniff")
    handler.end_headers()
    handler.wfile.write(body)


def _read_body(handler: BaseHTTPRequestHandler, limit: int) -> bytes | None:
    if "chunked" in handler.headers.get("Transfer-Encoding", "").lower():
        _send_json(
            handler,
            411,
            {"ok": False, "error": "Chunked requests are not supported; send Content-Length."},
        )
        return None
    raw_length = handler.headers.get("Content-Length")
    if raw_length is None:
        _send_json(
            handler,
            411,
            {"ok": False, "error": "Content-Length is required for uploads."},
        )
        return None
    try:
        length = int(raw_length)
    except ValueError:
        _send_json(handler, 400, {"ok": False, "error": "Invalid Content-Length header."})
        return None
    if length < 0:
        _send_json(handler, 400, {"ok": False, "error": "Invalid Content-Length header."})
        return None
    if length > limit:
        _send_json(
            handler,
            413,
            {
                "ok": False,
                "error": (
                    "Request too large: the limit is "
                    f"{_human_mb(limit)}. Each CSV is capped at 5 MB and a whole "
                    "batch at 20 MB."
                ),
            },
        )
        return None
    body = handler.rfile.read(length)
    if len(body) != length:
        _send_json(handler, 400, {"ok": False, "error": "Incomplete request body."})
        return None
    return body


class AppHandler(BaseHTTPRequestHandler):
    server_version = f"Parapix/{__version__}"
    sys_version = ""

    def log_message(self, fmt: str, *args: Any) -> None:
        # Keep the console quiet; diagnostics are not part of the response.
        return

    def do_GET(self) -> None:  # noqa: N802 - http.server API
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            _send_html(self, 200, _index_html())
            return
        if path == "/api/health":
            _send_json(self, 200, {"ok": True, "service": "parapix-app", "version": __version__})
            return
        if path.startswith("/api/samples/"):
            name = unquote(path[len("/api/samples/") :])
            try:
                data = _sample_bytes(name)
            except KeyError:
                _send_json(self, 404, {"ok": False, "error": "Unknown sample."})
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/csv; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)
            return
        _send_json(self, 404, {"ok": False, "error": "Not found."})

    def do_POST(self) -> None:  # noqa: N802 - http.server API
        path = urlparse(self.path).path
        if path not in ("/api/check", "/api/review", "/api/batch"):
            _send_json(self, 404, {"ok": False, "error": "Not found."})
            return
        body = _read_body(self, MAX_REQUEST_BYTES)
        if body is None:
            return
        try:
            parts = _parse_multipart(body, self.headers.get("Content-Type", ""))
            with tempfile.TemporaryDirectory(prefix="parapix-app-") as temp_name:
                workdir = Path(temp_name)
                if path == "/api/check":
                    payload = _run_check(parts, workdir)
                elif path == "/api/review":
                    payload = _run_review(parts, workdir)
                else:
                    payload = _run_batch(parts, workdir)
            _send_json(self, 200, payload)
        except TooLargeError as exc:
            _send_json(self, 413, {"ok": False, "error": str(exc)})
        except InputError as exc:
            _send_json(self, 400, {"ok": False, "error": str(exc)})
        except (CsvLoadError, ReviewError, BatchError) as exc:
            _send_json(self, 422, {"ok": False, "error": str(exc)})
        except Exception as exc:  # pragma: no cover - last-resort guard
            # Never return a traceback or internals to the client.
            print(f"parapix app: internal error: {type(exc).__name__}: {exc}", file=sys.stderr)
            _send_json(
                self,
                500,
                {
                    "ok": False,
                    "error": (
                        "Something went wrong while processing this upload. "
                        "Please try again, or run the same input with the CLI for details."
                    ),
                },
            )


def make_server(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> ThreadingHTTPServer:
    """Create (but do not start) the loopback-default app server."""
    return ThreadingHTTPServer((host, port), AppHandler)


def run_server(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> int:
    """Serve the app until Ctrl+C. Returns a process exit code."""
    for line in _startup_lines(host, port):
        print(line)
    try:
        server = make_server(host, port)
    except OSError as exc:
        print(f"parapix app: cannot start on {host}:{port}: {exc.strerror or exc}", file=sys.stderr)
        return 2
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping.", file=sys.stderr)
    finally:
        server.server_close()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="parapix app",
        description=(
            "Run the local Parapix web front door. Binds to loopback by default; "
            "pass --host explicitly to listen on another address (a warning is printed)."
        ),
    )
    parser.add_argument("--host", default=DEFAULT_HOST, help=f"bind host (default: {DEFAULT_HOST})")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"bind port (default: {DEFAULT_PORT})")
    args = parser.parse_args(argv)
    return run_server(args.host, args.port)


if __name__ == "__main__":
    raise SystemExit(main())
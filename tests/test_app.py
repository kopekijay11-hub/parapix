"""WO-040 app equivalence, honesty, and safety tests (hermetic loopback only).

The app is driven over HTTP against a real loopback test server. CLI comparisons
run the same source tree via ``python -m parapix``. No external network access.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SAMPLE = REPO / "examples" / "sample-data"
sys.path.insert(0, str(REPO / "src"))

from parapix import app  # noqa: E402


def run_cli_json(*args: str) -> dict:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO / "src") + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [sys.executable, "-m", "parapix", *args],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


def multipart(fields: list[tuple[str, str]], files: list[tuple[str, str, bytes, str]] = ()):
    boundary = "----parapixTestBoundary" + os.urandom(8).hex()
    chunks: list[bytes] = []
    for name, value in fields:
        chunks.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
            f"{value}\r\n".encode()
        )
    for name, filename, data, content_type in files:
        chunks.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'
            f"Content-Type: {content_type}\r\n\r\n".encode()
            + data
            + b"\r\n"
        )
    chunks.append(f"--{boundary}--\r\n".encode())
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def post(base_url: str, path: str, fields=(), files=()):
    body, content_type = multipart(list(fields), list(files))
    request = urllib.request.Request(
        base_url + path,
        data=body,
        method="POST",
        headers={"Content-Type": content_type},
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def sample_file(name: str) -> tuple[str, str, bytes, str]:
    return ("csv", Path(name).name, (SAMPLE / name).read_bytes(), "text/csv")


@pytest.fixture()
def base_url():
    server = app.make_server("127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    try:
        yield f"http://{host}:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _check_fields(**overrides):
    fields = {
        "trials": "5",
        "search_space": "5 MA windows",
        "minimum_effect": "0.05",
        "alpha": "0.05",
        "metric": "sharpe",
        "column": "",
        "percent": "false",
    }
    fields.update(overrides)
    return list(fields.items())


def test_check_equivalence_with_cli_json(base_url):
    status, payload = post(
        base_url,
        "/api/check",
        fields=_check_fields(),
        files=[sample_file("returns.csv")],
    )
    assert status == 200
    cli = run_cli_json(
        "check",
        str(SAMPLE / "returns.csv"),
        "--trials", "5",
        "--search-space", "5 MA windows",
        "--minimum-effect", "0.05",
        "--alpha", "0.05",
        "--metric", "sharpe",
        "--yes",
        "--json",
    )
    assert payload["schema_version"] == "1.0"
    assert payload["command"] == "check"
    for key in (
        "plain_state",
        "pass_fail",
        "corrected_p",
        "n_obs",
        "estimate",
        "ci_low",
        "ci_high",
        "p_raw",
        "p_method",
        "alpha",
        "mde",
        "warnings",
        "reasons",
    ):
        assert payload[key] == cli[key], key
    # Full payload equality except the four fields that legitimately differ:
    # display path, run id timestamp, prereg hash timestamp, and command path.
    drop = {"file", "run_id", "prereg_hash", "reproduce_command"}
    assert {k: v for k, v in payload.items() if k not in drop} == {
        k: v for k, v in cli.items() if k not in drop
    }


def test_check_mean_equivalence_with_cli_json(base_url):
    status, payload = post(
        base_url,
        "/api/check",
        fields=_check_fields(metric="mean", minimum_effect="0.0005"),
        files=[sample_file("returns.csv")],
    )
    assert status == 200
    cli = run_cli_json(
        "check",
        str(SAMPLE / "returns.csv"),
        "--trials", "5",
        "--search-space", "5 MA windows",
        "--minimum-effect", "0.0005",
        "--alpha", "0.05",
        "--metric", "mean",
        "--yes",
        "--json",
    )
    assert payload["plain_state"] == cli["plain_state"]
    assert payload["corrected_p"] == cli["corrected_p"]
    assert payload["p_method"] == cli["p_method"]
    drop = {"file", "run_id", "prereg_hash", "reproduce_command"}
    assert {k: v for k, v in payload.items() if k not in drop} == {
        k: v for k, v in cli.items() if k not in drop
    }


@pytest.mark.parametrize("correction", ["bonferroni", "bh"])
def test_review_equivalence_with_cli_json(base_url, correction):
    status, payload = post(
        base_url,
        "/api/review",
        fields=[("alpha", "0.05"), ("correction", correction)],
        files=[sample_file("trades.csv")],
    )
    assert status == 200
    cli = run_cli_json(
        "review",
        str(SAMPLE / "trades.csv"),
        "--alpha", "0.05",
        "--correction", correction,
        "--json",
    )
    assert payload["plain_state"] == cli["plain_state"]
    assert payload["corrected_p"] == cli["corrected_p"]
    assert payload["pass_fail"] == cli["pass_fail"]
    drop = {"file", "reproduce_command"}
    assert {k: v for k, v in payload.items() if k not in drop} == {
        k: v for k, v in cli.items() if k not in drop
    }


def test_batch_equivalence_with_cli_json(base_url):
    names = ["strat_a.csv", "strat_b.csv", "strat_c.csv", "broken.csv"]
    files = [sample_file(f"candidates/{name}") for name in names]
    status, payload = post(
        base_url,
        "/api/batch",
        fields=[
            ("trials", "4"),
            ("search_space", "4 candidate strategies"),
            ("minimum_effect", "0.2"),
            ("alpha", "0.05"),
            ("metric", "sharpe"),
            ("correction", "bonferroni"),
            ("reality_check", "false"),
        ],
        files=files,
    )
    assert status == 200
    cli = run_cli_json(
        "batch",
        str(SAMPLE / "candidates"),
        "--trials", "4",
        "--search-space", "4 candidate strategies",
        "--minimum-effect", "0.2",
        "--alpha", "0.05",
        "--metric", "sharpe",
        "--correction", "bonferroni",
        "--yes",
        "--json",
    )
    assert payload["evaluated_count"] == cli["evaluated_count"]
    assert payload["counts"] == cli["counts"]
    assert payload["rows"] == cli["rows"]
    assert payload["declaration"] == cli["declaration"]
    drop = {"folder", "reproduce_command"}
    assert {k: v for k, v in payload.items() if k not in drop} == {
        k: v for k, v in cli.items() if k not in drop
    }


def test_batch_reality_check_equivalence_with_cli_json(base_url):
    names = ["strat_a.csv", "strat_b.csv", "strat_c.csv", "broken.csv"]
    files = [sample_file(f"candidates/{name}") for name in names]
    status, payload = post(
        base_url,
        "/api/batch",
        fields=[
            ("trials", "4"),
            ("search_space", "4 candidate strategies"),
            ("minimum_effect", "0.2"),
            ("alpha", "0.05"),
            ("metric", "sharpe"),
            ("correction", "bonferroni"),
            ("reality_check", "true"),
        ],
        files=files,
    )
    assert status == 200
    cli = run_cli_json(
        "batch",
        str(SAMPLE / "candidates"),
        "--trials", "4",
        "--search-space", "4 candidate strategies",
        "--minimum-effect", "0.2",
        "--alpha", "0.05",
        "--metric", "sharpe",
        "--correction", "bonferroni",
        "--reality-check",
        "--yes",
        "--json",
    )
    assert payload["reality_check"] == cli["reality_check"]


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"trials": ""}, "Trials is required"),
        ({"search_space": ""}, "Search space is required"),
        ({"minimum_effect": ""}, "Minimum effect is required"),
        ({"trials": "0"}, "Trials must be at least 1"),
        ({"minimum_effect": "-0.1"}, "Minimum effect must be zero or positive"),
        ({"alpha": "0"}, "Alpha must be strictly between 0 and 1"),
    ],
)
def test_check_honesty_errors_are_inline_and_honest(base_url, overrides, message):
    fields = _check_fields(**overrides)
    status, payload = post(
        base_url,
        "/api/check",
        fields=fields,
        files=[sample_file("returns.csv")],
    )
    assert status == 400
    assert payload["ok"] is False
    assert message in payload["error"]
    assert "Traceback" not in json.dumps(payload)


def test_batch_honesty_errors_are_inline_and_honest(base_url):
    files = [sample_file("candidates/strat_a.csv")]
    base = [
        ("trials", "4"),
        ("search_space", "4 candidate strategies"),
        ("minimum_effect", "0.2"),
        ("alpha", "0.05"),
        ("metric", "sharpe"),
        ("correction", "bonferroni"),
        ("reality_check", "false"),
    ]
    for overrides, message in [
        ({"trials": ""}, "Trials is required"),
        ({"search_space": ""}, "Search space is required"),
        ({"minimum_effect": ""}, "Minimum effect is required"),
    ]:
        fields = [(k, v) for k, v in base if k not in overrides] + list(overrides.items())
        status, payload = post(
            base_url,
            "/api/batch",
            fields=fields,
            files=files,
        )
        assert status == 400
        assert message in payload["error"]


def test_size_cap_per_file_enforced(base_url):
    big = b"0.01\n" * 1_200_000  # ~6 MB, above the 5 MiB per-file cap
    status, payload = post(
        base_url,
        "/api/check",
        fields=_check_fields(),
        files=[("csv", "big.csv", big, "text/csv")],
    )
    assert status == 413
    assert "too large" in payload["error"].lower()
    assert "5.0 MB" in payload["error"]
    assert "Traceback" not in json.dumps(payload)


def test_size_cap_batch_total_enforced(base_url, monkeypatch):
    monkeypatch.setattr(app, "MAX_BATCH_TOTAL_BYTES", 1024)
    files = [
        sample_file("candidates/strat_a.csv"),
        sample_file("candidates/strat_b.csv"),
    ]
    status, payload = post(
        base_url,
        "/api/batch",
        fields=[
            ("trials", "4"),
            ("search_space", "4 candidate strategies"),
            ("minimum_effect", "0.2"),
            ("alpha", "0.05"),
            ("metric", "sharpe"),
            ("correction", "bonferroni"),
            ("reality_check", "false"),
        ],
        files=files,
    )
    assert status == 413
    assert "whole-batch" in payload["error"]
    assert "Traceback" not in json.dumps(payload)


def test_malformed_uploads_are_plain_errors_without_traceback(base_url):
    bad = b"return\n0.01\n0.02\n0.03\n0.04\n0.05\n"
    status, payload = post(
        base_url,
        "/api/check",
        fields=_check_fields(),
        files=[("csv", "bad.csv", bad, "text/csv")],
    )
    assert status == 400
    assert "only 5 row(s)" in payload["error"]
    assert "/tmp/parapix-app-" not in payload["error"]
    assert "Traceback" not in json.dumps(payload)

    ragged = b"a,b\n1,2\n3\n"
    status, payload = post(
        base_url,
        "/api/check",
        fields=_check_fields(),
        files=[("csv", "ragged.csv", ragged, "text/csv")],
    )
    assert status == 400
    assert "has 1 field(s) but the table has 2" in payload["error"]
    assert "Traceback" not in json.dumps(payload)

    status, payload = post(
        base_url,
        "/api/review",
        fields=[("alpha", "0.05"), ("correction", "bonferroni")],
        files=[("csv", "bad_trades.csv", b"pnl,symbol\n1.0,A\n2.0,B\n", "text/csv")],
    )
    assert status == 400
    assert "only 2 trade(s)" in payload["error"]
    assert "/tmp/parapix-app-" not in payload["error"]
    assert "Traceback" not in json.dumps(payload)


def test_paste_matches_file_and_percent_error_is_plain(base_url):
    pasted = (SAMPLE / "returns.csv").read_bytes()
    body, content_type = multipart(
        _check_fields() + [("paste", pasted.decode("utf-8"))],
        [],
    )
    import urllib.request as urlrequest

    request = urlrequest.Request(
        base_url + "/api/check",
        data=body,
        method="POST",
        headers={"Content-Type": content_type},
    )
    with urlrequest.urlopen(request, timeout=120) as response:
        pasted_payload = json.loads(response.read())
    assert pasted_payload["plain_state"] == "STRONG"
    assert pasted_payload["corrected_p"] == 0.0

    percent_csv = b"".join(
        f"{float(line) * 100!r}\n".encode() for line in pasted.decode().splitlines()[1:]
    )
    status, payload = post(
        base_url,
        "/api/check",
        fields=_check_fields(percent="false"),
        files=[("csv", "percent.csv", percent_csv, "text/csv")],
    )
    assert status == 400
    assert "look like percentages" in payload["error"]
    assert "Traceback" not in json.dumps(payload)


def test_loopback_default_and_non_loopback_warning():
    assert app.DEFAULT_HOST == "127.0.0.1"
    assert app.DEFAULT_PORT == 8766
    assert app._is_loopback_host("127.0.0.1")
    assert app._is_loopback_host("localhost")
    assert app._is_loopback_host("::1")
    assert not app._is_loopback_host("0.0.0.0")
    assert not app._is_loopback_host("example.com")
    server = app.make_server(app.DEFAULT_HOST, 0)
    try:
        assert server.server_address[0] == "127.0.0.1"
    finally:
        server.server_close()
    loopback = "\n".join(app._startup_lines("127.0.0.1", 8766))
    assert "WARNING" not in loopback
    non_loopback = "\n".join(app._startup_lines("0.0.0.0", 8766))
    assert "WARNING" in non_loopback
    assert "non-loopback" in non_loopback


def test_samples_match_repo_and_packaged_fallback(base_url, monkeypatch):
    names = [
        "returns.csv",
        "trades.csv",
        "candidates/strat_a.csv",
        "candidates/strat_b.csv",
        "candidates/strat_c.csv",
        "candidates/broken.csv",
    ]
    for name in names:
        with urllib.request.urlopen(
            base_url + "/api/samples/" + name, timeout=30
        ) as response:
            assert response.read() == (SAMPLE / name).read_bytes()
    monkeypatch.setattr(app, "_repo_samples_root", lambda: None)
    for name in names:
        assert app._sample_bytes(name) == (SAMPLE / name).read_bytes()


def test_uploads_are_not_persisted_beyond_request(base_url, monkeypatch, tmp_path):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    status, payload = post(
        base_url,
        "/api/check",
        fields=_check_fields(),
        files=[sample_file("returns.csv")],
    )
    assert status == 200 and payload["plain_state"] == "STRONG"
    status, payload = post(
        base_url,
        "/api/review",
        fields=[("alpha", "0.05"), ("correction", "bonferroni")],
        files=[sample_file("trades.csv")],
    )
    assert status == 200 and payload["plain_state"] == "STRONG"
    status, payload = post(
        base_url,
        "/api/batch",
        fields=[
            ("trials", "4"),
            ("search_space", "4 candidate strategies"),
            ("minimum_effect", "0.2"),
            ("alpha", "0.05"),
            ("metric", "sharpe"),
            ("correction", "bonferroni"),
            ("reality_check", "false"),
        ],
        files=[sample_file("candidates/strat_a.csv"), sample_file("candidates/strat_b.csv")],
    )
    assert status == 200
    assert list(tmp_path.iterdir()) == []
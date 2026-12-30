"""Tests for ``--json`` output across check, review, batch, and watch."""

import csv
import json
import os
import random
from datetime import datetime, timedelta, timezone

import parapix
import parapix.cli as cli
from parapix.watch import watch_file


def _write_returns(path, values):
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["returns"])
        for v in values:
            w.writerow([v])


def _write_trades(path, rows):
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["pnl", "symbol", "direction"])
        w.writerows(rows)


def _gauss(n=120, mu=0.01, sigma=0.01, seed=7):
    rng = random.Random(seed)
    return [round(rng.gauss(mu, sigma), 6) for _ in range(n)]


def test_check_json_payload_and_pure_stdout(tmp_path, capsys):
    csv_path = tmp_path / "ret.csv"
    _write_returns(csv_path, _gauss(n=120, mu=0.01, sigma=0.01, seed=1))

    rc = cli.main(
        [
            "check",
            str(csv_path),
            "--trials",
            "5",
            "--search-space",
            "5 windows",
            "--yes",
            "--json",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    data = json.loads(captured.out)

    assert data["schema_version"] == "1.0"
    assert data["command"] == "check"
    assert data["parapix_version"] == parapix.__version__
    assert data["plain_state"] in {
        "STRONG",
        "PROMISING",
        "NO_EVIDENCE",
        "UNDERPOWERED",
        "INSUFFICIENT_DATA",
    }
    assert data["pass_fail"] in {"PASS", "FAIL"}
    assert isinstance(data["corrected_p"], float)
    assert data["alpha"] == 0.05
    assert data["n_obs"] == 120
    assert isinstance(data["warnings"], list)
    assert isinstance(data["reasons"], list)
    assert data["declaration"]["trials"] == 5
    assert data["declaration"]["search_space"] == "5 windows"
    assert "parapix check" in data["reproduce_command"]


def test_review_json_payload(tmp_path, capsys):
    csv_path = tmp_path / "trades.csv"
    rng = random.Random(42)
    rows = []
    for _ in range(30):
        rows.append([round(rng.gauss(15.0, 5.0), 2), "AAPL", "long"])
    for _ in range(30):
        rows.append([round(rng.gauss(-5.0, 10.0), 2), "MSFT", "short"])
    _write_trades(csv_path, rows)

    rc = cli.main(["review", str(csv_path), "--yes", "--json"])
    assert rc == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    data = json.loads(captured.out)

    assert data["schema_version"] == "1.0"
    assert data["command"] == "review"
    assert data["parapix_version"] == parapix.__version__
    assert data["plain_state"] in {
        "STRONG",
        "PROMISING",
        "NO_EVIDENCE",
        "UNDERPOWERED",
        "INSUFFICIENT_DATA",
    }
    assert data["pass_fail"] in {"PASS", "FAIL"}
    assert isinstance(data["corrected_p"], float)
    assert data["alpha"] == 0.05
    assert data["n_trades"] == 60
    assert data["correction"] == "bonferroni"
    assert isinstance(data["warnings"], list)
    assert isinstance(data["reasons"], list)
    assert data["declaration"]["type"] == "computed"
    assert data["declaration"]["total_tests"] >= 1
    assert isinstance(data["segments"], list)
    assert set(data["segment_tables"].keys()) == {
        "tested",
        "insufficient_data",
        "where_evidence_is",
        "where_you_bleed",
        "do_not_build_rules",
    }
    assert "parapix review" in data["reproduce_command"]


def test_batch_json_payload(tmp_path, capsys):
    _write_returns(tmp_path / "a_good.csv", _gauss(n=150, mu=0.01, sigma=0.01, seed=1))
    _write_returns(tmp_path / "b_noise.csv", _gauss(n=150, mu=0.0, sigma=0.01, seed=2))

    rc = cli.main(
        [
            "batch",
            str(tmp_path),
            "--trials",
            "2",
            "--search-space",
            "two files",
            "--yes",
            "--json",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    data = json.loads(captured.out)

    assert data["schema_version"] == "1.0"
    assert data["command"] == "batch"
    assert data["parapix_version"] == parapix.__version__
    assert data["alpha"] == 0.05
    assert data["correction"] == "bonferroni"
    assert data["declaration"]["trials"] == 2
    assert data["declaration"]["search_space"] == "two files"
    assert data["evaluated_count"] == 2
    assert len(data["rows"]) == 2
    for row in data["rows"]:
        assert "file" in row
        assert "plain_state" in row
        assert "pass_fail" in row
        assert "corrected_p" in row
    assert "parapix batch" in data["reproduce_command"]


def test_watch_once_json_and_diagnostics_to_stderr(tmp_path, capsys):
    csv_path = tmp_path / "ret.csv"
    _write_returns(csv_path, _gauss(n=150, mu=0.01, sigma=0.01, seed=3))

    rc = cli.main(
        [
            "watch",
            str(csv_path),
            "--once",
            "--trials",
            "2",
            "--search-space",
            "two variants",
            "--yes",
            "--json",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    # Diagnostics (Mode: ...) go to stderr, NOT stdout
    assert "Mode: check" in captured.err
    lines = [ln for ln in captured.out.splitlines() if ln.strip()]
    assert len(lines) == 1
    data = json.loads(lines[0])
    assert data["schema_version"] == "1.0"
    assert data["command"] == "watch"
    assert data["event"] == "initial"
    assert data["mode"] == "check"
    assert data["plain_state"] == "STRONG"
    assert data["pass_fail"] == "PASS"
    assert data["n_obs"] == 150


def test_watch_verdict_change_emits_jsonl(tmp_path):
    csv_path = tmp_path / "ret.csv"
    _write_returns(csv_path, _gauss(n=150, mu=0.01, sigma=0.01, seed=5))

    t0 = datetime(2026, 12, 29, 12, 0, 0, tzinfo=timezone.utc)
    ticks = [t0]

    def clock():
        return ticks[0]

    def fake_sleep(secs):
        ticks[0] += timedelta(seconds=secs)
        if len(emitted) == 1:
            # Rewrite with pure negative/noise returns so verdict flips
            _write_returns(csv_path, _gauss(n=150, mu=-0.01, sigma=0.01, seed=6))
            st = os.stat(csv_path)
            os.utime(csv_path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))

    emitted = []
    diags = []
    runs, changes = watch_file(
        csv_path,
        mode="check",
        trials=2,
        search_space="two variants",
        interval=5.0,
        json_output=True,
        sleep_fn=fake_sleep,
        clock_fn=clock,
        emit=emitted.append,
        diag_emit=diags.append,
        max_polls=2,
    )
    assert runs == 2
    assert changes == 1
    assert len(emitted) == 2
    first = json.loads(emitted[0])
    second = json.loads(emitted[1])
    assert first["event"] == "initial"
    assert second["event"] == "verdict_changed"
    assert second["previous_state"] == first["plain_state"]
    assert second["plain_state"] != first["plain_state"]
    assert any("Mode: check" in d for d in diags)
    assert any("Stopped watching" in d for d in diags)

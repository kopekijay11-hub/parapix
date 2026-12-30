"""Tests for ``parapix watch <file>`` (WO-031).

Hermetic: uses ``tmp_path``, injected clock/sleep functions (no real sleeping),
and mtime manipulation via ``os.utime``.
"""

import csv
import os
import random
from datetime import datetime, timedelta, timezone

import pytest

import parapix.cli as cli
from parapix.watch import WatchError, watch_file


def write_returns_csv(path, values):
    with path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["returns"])
        for v in values:
            writer.writerow([v])


def write_trades_csv(path, pnls):
    with path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["pnl", "symbol"])
        for i, p in enumerate(pnls):
            writer.writerow([p, "AAPL" if i % 2 == 0 else "MSFT"])


def gauss_values(n=200, mu=0.01, sigma=0.01, seed=7):
    rng = random.Random(seed)
    return [round(rng.gauss(mu, sigma), 6) for _ in range(n)]


def test_watch_once_check_mode_auto_detected(tmp_path, capsys):
    path = tmp_path / "returns.csv"
    write_returns_csv(path, gauss_values(n=150, mu=0.01, sigma=0.01))

    rc = cli.main(
        [
            "watch",
            str(path),
            "--once",
            "--trials",
            "2",
            "--search-space",
            "two variants",
            "--yes",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "Mode: check (auto-detected: check (no pnl column in header))" in out
    assert "Plain verdict: STRONG" in out


def test_watch_once_review_mode_auto_detected(tmp_path, capsys):
    path = tmp_path / "trades.csv"
    write_trades_csv(path, [50.0 + (i % 5) for i in range(40)])

    rc = cli.main(["watch", str(path), "--once", "--yes"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Mode: review (auto-detected: review (pnl column found in header))" in out
    assert "Parapix review:" in out


def test_watch_interval_floor_enforced(tmp_path, capsys):
    path = tmp_path / "returns.csv"
    write_returns_csv(path, gauss_values(n=50))

    rc = cli.main(
        [
            "watch",
            str(path),
            "--interval",
            "4",
            "--trials",
            "2",
            "--search-space",
            "two",
            "--yes",
        ]
    )
    assert rc == 2
    assert "at least 5 seconds" in capsys.readouterr().err


def test_watch_check_mode_honesty_flags_required(tmp_path, capsys):
    path = tmp_path / "returns.csv"
    write_returns_csv(path, gauss_values(n=50))

    rc = cli.main(["watch", str(path), "--once", "--yes"])
    assert rc == 2
    assert "--trials" in capsys.readouterr().err

    rc2 = cli.main(["watch", str(path), "--once", "--trials", "2", "--yes"])
    assert rc2 == 2
    assert "--search-space" in capsys.readouterr().err


def test_watch_change_detection_verdict_only_and_ctrl_c(tmp_path):
    path = tmp_path / "returns.csv"
    # Start with noise -> NO_EVIDENCE (FAIL)
    write_returns_csv(path, gauss_values(n=150, mu=0.0, sigma=0.01, seed=99))
    base_time = 1_700_000_000
    os.utime(path, (base_time, base_time))

    clock_ticks = [datetime(2026, 12, 29, 12, 0, i, tzinfo=timezone.utc) for i in range(20)]
    clock_iter = iter(clock_ticks)
    emitted: list[str] = []
    poll_step = {"n": 0}

    def fake_sleep(_seconds: float) -> None:
        poll_step["n"] += 1
        step = poll_step["n"]
        if step == 1:
            # Poll 1: mtime unchanged -> no re-run
            return
        if step == 2:
            # Poll 2: touch mtime only, same data -> re-run, unchanged verdict -> heartbeat
            os.utime(path, (base_time + 10, base_time + 10))
            return
        if step == 3:
            # Poll 3: rewrite with strong signal -> verdict changes!
            write_returns_csv(path, gauss_values(n=150, mu=0.01, sigma=0.01, seed=1))
            os.utime(path, (base_time + 20, base_time + 20))
            return
        if step == 4:
            # Poll 4: Ctrl-C exits cleanly
            raise KeyboardInterrupt

    runs, changes = watch_file(
        path,
        mode="check",
        interval=5.0,
        trials=2,
        search_space="two",
        sleep_fn=fake_sleep,
        clock_fn=lambda: next(clock_iter),
        emit=emitted.append,
    )

    assert runs == 3
    assert changes == 1
    joined = "\n".join(emitted)
    assert "Parapix watch (check):" in joined
    assert "unchanged:" in joined
    assert "VERDICT CHANGED:" in joined
    assert "-> STRONG (PASS)" in joined
    assert "Stopped watching" in emitted[-1]
    assert "3 run(s), 1 verdict change(s)." in emitted[-1]


def test_watch_quiet_suppresses_heartbeat(tmp_path):
    path = tmp_path / "returns.csv"
    write_returns_csv(path, gauss_values(n=150, mu=0.01, sigma=0.01, seed=1))
    base_time = 1_700_000_000
    os.utime(path, (base_time, base_time))

    emitted: list[str] = []
    poll_step = {"n": 0}

    def fake_sleep(_seconds: float) -> None:
        poll_step["n"] += 1
        if poll_step["n"] == 1:
            os.utime(path, (base_time + 10, base_time + 10))
        else:
            raise KeyboardInterrupt

    runs, changes = watch_file(
        path,
        mode="check",
        interval=5.0,
        trials=2,
        search_space="two",
        quiet=True,
        sleep_fn=fake_sleep,
        clock_fn=lambda: datetime(2026, 12, 29, 12, 0, 0, tzinfo=timezone.utc),
        emit=emitted.append,
    )

    assert runs == 2
    assert changes == 0
    assert not any("unchanged:" in line for line in emitted)


def test_watch_unreadable_file_resilience(tmp_path):
    path = tmp_path / "returns.csv"
    write_returns_csv(path, gauss_values(n=120, mu=0.01, sigma=0.01, seed=1))
    base_time = 1_700_000_000
    os.utime(path, (base_time, base_time))

    emitted: list[str] = []
    poll_step = {"n": 0}

    def fake_sleep(_seconds: float) -> None:
        poll_step["n"] += 1
        step = poll_step["n"]
        if step == 1:
            # Simulate mid-write empty file
            path.write_text("", encoding="utf-8")
            os.utime(path, (base_time + 10, base_time + 10))
        elif step == 2:
            # Still empty / unreadable -> should not spam duplicate error
            os.utime(path, (base_time + 20, base_time + 20))
        elif step == 3:
            # File recovers
            write_returns_csv(path, gauss_values(n=120, mu=0.01, sigma=0.01, seed=1))
            os.utime(path, (base_time + 30, base_time + 30))
        else:
            raise KeyboardInterrupt

    runs, changes = watch_file(
        path,
        mode="check",
        interval=5.0,
        trials=2,
        search_space="two",
        sleep_fn=fake_sleep,
        clock_fn=lambda: datetime(2026, 12, 29, 12, 0, 0, tzinfo=timezone.utc),
        emit=emitted.append,
    )

    assert runs == 2
    assert changes == 0
    error_lines = [line for line in emitted if "error:" in line]
    assert len(error_lines) == 1
    assert "keeping watch" in error_lines[0]


def test_watch_check_mode_mean_metric(tmp_path, capsys):
    path = tmp_path / "returns.csv"
    write_returns_csv(path, gauss_values(n=150, mu=0.01, sigma=0.01))

    rc = cli.main(
        [
            "watch",
            str(path),
            "--once",
            "--metric",
            "mean",
            "--trials",
            "2",
            "--search-space",
            "two variants",
            "--yes",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "Metric: mean" in out
    assert "Plain verdict: STRONG" in out


def test_watch_check_mode_heartbeat_states_metric(tmp_path):
    path = tmp_path / "returns.csv"
    write_returns_csv(path, gauss_values(n=150, mu=0.01, sigma=0.01, seed=1))
    base_time = 1_700_000_000
    os.utime(path, (base_time, base_time))

    emitted: list[str] = []
    poll_step = {"n": 0}

    def fake_sleep(_seconds: float) -> None:
        poll_step["n"] += 1
        if poll_step["n"] == 1:
            os.utime(path, (base_time + 10, base_time + 10))
        else:
            raise KeyboardInterrupt

    runs, changes = watch_file(
        path,
        mode="check",
        metric="mean",
        interval=5.0,
        trials=2,
        search_space="two",
        sleep_fn=fake_sleep,
        clock_fn=lambda: datetime(2026, 12, 29, 12, 0, 0, tzinfo=timezone.utc),
        emit=emitted.append,
    )
    assert runs == 2
    assert changes == 0
    heartbeat_lines = [line for line in emitted if "unchanged:" in line]
    assert len(heartbeat_lines) == 1
    assert "metric=mean" in heartbeat_lines[0]


def test_watch_review_mode_rejects_metric(tmp_path, capsys):
    path = tmp_path / "trades.csv"
    write_trades_csv(path, [50.0 + (i % 5) for i in range(40)])

    rc = cli.main(["watch", str(path), "--once", "--metric", "mean", "--yes"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "--metric" in err
    assert "check mode" in err

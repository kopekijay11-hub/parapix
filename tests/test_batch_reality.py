"""Tests for ``parapix batch --reality-check`` (WO-037)."""

import csv
import json
import random

import parapix.cli as cli


def _write_csv(folder, name, values):
    path = folder / name
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["returns"])
        for v in values:
            w.writerow([v])
    return path


def _gauss(n, mu, sigma, seed):
    rng = random.Random(seed)
    return [round(rng.gauss(mu, sigma), 6) for _ in range(n)]


def test_batch_reality_check_text_and_json_aligned_truncation(tmp_path, capsys):
    _write_csv(tmp_path, "a_noise.csv", _gauss(150, 0.0, 0.01, seed=1))
    _write_csv(tmp_path, "b_winner.csv", _gauss(120, 0.005, 0.01, seed=2))

    rc = cli.main(
        [
            "batch",
            str(tmp_path),
            "--trials",
            "2",
            "--search-space",
            "2 strategies",
            "--reality-check",
            "--yes",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "Joint Reality Check / SPA (best-of-N across aligned folder returns):" in out
    assert "common length truncation to first 120 observations (truncated from max 150)" in out
    assert "White's Reality Check p =" in out
    assert "Hansen's SPA p =" in out
    assert "plain meaning:" in out
    assert "--reality-check" in out

    rc_json = cli.main(
        [
            "batch",
            str(tmp_path),
            "--trials",
            "2",
            "--search-space",
            "2 strategies",
            "--reality-check",
            "--yes",
            "--json",
        ]
    )
    assert rc_json == 0
    payload = json.loads(capsys.readouterr().out)
    assert "reality_check" in payload
    rc_obj = payload["reality_check"]
    assert rc_obj["evaluated"] is True
    assert rc_obj["n_candidates"] == 2
    assert rc_obj["n_obs_aligned"] == 120
    assert rc_obj["best_file"] == "b_winner.csv"
    assert rc_obj["spa_p"] < 0.05


def test_batch_default_unchanged_without_reality_check(tmp_path, capsys):
    _write_csv(tmp_path, "a.csv", _gauss(100, 0.0, 0.01, seed=10))
    _write_csv(tmp_path, "b.csv", _gauss(100, 0.001, 0.01, seed=11))
    assert (
        cli.main(
            [
                "batch",
                str(tmp_path),
                "--trials",
                "2",
                "--search-space",
                "2 strategies",
                "--yes",
                "--json",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert "reality_check" not in payload


def test_batch_reality_check_skips_insufficient_series_gracefully(tmp_path, capsys):
    _write_csv(tmp_path, "only_one.csv", _gauss(100, 0.002, 0.01, seed=21))
    _write_csv(tmp_path, "bad.csv", ["not_a_number", "bad"])

    rc = cli.main(
        [
            "batch",
            str(tmp_path),
            "--trials",
            "2",
            "--search-space",
            "2 strategies",
            "--reality-check",
            "--yes",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "Joint Reality Check / SPA: skipped: need at least 2 valid return series" in out

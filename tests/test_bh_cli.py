"""Tests for ``--correction {bonferroni,bh}`` on review and batch."""

import csv
import json
import random

import parapix.cli as cli
from parapix.review import review_trades


def _write_returns(path, values):
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["returns"])
        for v in values:
            w.writerow([v])


def _gauss(n=120, mu=0.0, sigma=0.01, seed=1):
    rng = random.Random(seed)
    return [round(rng.gauss(mu, sigma), 6) for _ in range(n)]


def test_review_bh_vs_bonferroni_planted_segment(tmp_path, capsys):
    # Plant 1 strong symbol (SYM_EDGE) + 7 null symbols (8 symbols * 15 trades = 120 trades)
    # plus direction (2 segments) -> 10+ tests total.
    # Under BH, SYM_EDGE's q-value is much smaller than Bonferroni's p_raw * total_tests.
    csv_path = tmp_path / "trades.csv"
    rng = random.Random(101)
    rows = []
    for _ in range(25):
        rows.append([round(rng.gauss(12.0, 6.0), 3), "SYM_EDGE", "long"])
    for idx in range(7):
        sym = f"SYM_NULL_{idx}"
        for j in range(15):
            direction = "long" if j % 2 == 0 else "short"
            rows.append([round(rng.gauss(0.0, 10.0), 3), sym, direction])

    with csv_path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["pnl", "symbol", "direction"])
        w.writerows(rows)

    bonf = review_trades(csv_path, correction="bonferroni")
    bh = review_trades(csv_path, correction="bh")

    assert bonf.correction == "bonferroni"
    assert bh.correction == "bh"

    bonf_edge = next(s for s in bonf.segments if s.label == "SYM_EDGE")
    bh_edge = next(s for s in bh.segments if s.label == "SYM_EDGE")
    assert bonf_edge.p_raw == bh_edge.p_raw
    assert bh_edge.corrected_p <= bonf_edge.corrected_p

    # CLI output in BH mode states FDR not FWER and reports q-values
    rc = cli.main(["review", str(csv_path), "--correction", "bh", "--yes"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Benjamini-Hochberg (BH) FDR correction" in out
    assert "False Discovery Rate (FDR" in out
    assert "NOT the Family-Wise Error Rate (FWER)" in out
    assert "q-value=" in out
    assert "--correction bh" in out


def test_batch_bh_reports_qvalues_and_fdr_note(tmp_path, capsys):
    _write_returns(tmp_path / "01_edge.csv", _gauss(n=150, mu=0.01, sigma=0.01, seed=1))
    _write_returns(tmp_path / "02_edge2.csv", _gauss(n=150, mu=0.008, sigma=0.01, seed=2))
    _write_returns(tmp_path / "03_null.csv", _gauss(n=150, mu=0.0, sigma=0.01, seed=3))

    rc = cli.main(
        [
            "batch",
            str(tmp_path),
            "--trials",
            "2",
            "--search-space",
            "3 files",
            "--correction",
            "bh",
            "--yes",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "correction: bh" in out
    assert "False Discovery Rate (FDR)" in out
    assert "NOT the Family-Wise Error Rate (FWER)" in out
    assert "q_value" in out
    assert "--correction bh" in out

    # JSON mode also carries q_value and correction_note
    rc2 = cli.main(
        [
            "batch",
            str(tmp_path),
            "--trials",
            "2",
            "--search-space",
            "3 files",
            "--correction",
            "bh",
            "--yes",
            "--json",
        ]
    )
    assert rc2 == 0
    data = json.loads(capsys.readouterr().out)
    assert data["correction"] == "bh"
    assert "False Discovery Rate" in data["correction_note"]
    assert all("q_value" in row for row in data["rows"])

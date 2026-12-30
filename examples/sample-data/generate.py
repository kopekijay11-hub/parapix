"""Generate the synthetic sample inputs used by the README samples (F-07).

Every file here is committed so the README sample outputs are bound to exact
inputs and reproducible. Seeds are stated per sample in README.md. Run:

    python examples/sample-data/generate.py

Outputs land next to this script under examples/sample-data/.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def _write_returns(path: Path, values: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["returns"])
        for v in values:
            w.writerow([repr(float(v))])


def _write_trades(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["pnl", "symbol"])
        w.writerows(rows)


def main() -> None:
    # check / JSON sample: 300-row strong-Sharpe returns file (seed 42).
    # check sample: trials=3, "3 moving-average windows", min-effect 0.05, sharpe.
    # JSON sample: trials=5, "5 MA windows", --json.
    rng = np.random.default_rng(42)
    _write_returns(HERE / "returns.csv", rng.normal(0.0113, 0.01, 300))

    # review sample: 160 trades, two symbols x 80 (seed 101).
    # EDGE: strong planted edge (mean ~8.4). FLAT: weak, no edge (mean ~1.5).
    # Rows are shuffled so the overall pnl series is not a block mean-shift
    # (which would trip the non-gating Ljung-Box warning); review groups by
    # symbol, so order does not affect segment results.
    rng = np.random.default_rng(101)
    rows = []
    for _ in range(80):
        rows.append([round(float(rng.normal(8.37, 6.0)), 3), "EDGE"])
    for _ in range(80):
        rows.append([round(float(rng.normal(1.47, 10.0)), 3), "FLAT"])
    rng.shuffle(rows)
    _write_trades(HERE / "trades.csv", rows)

    # batch sample: candidates/ folder, trials=4, min-effect 0.2, sharpe (seed 7).
    rng = np.random.default_rng(7)
    _write_returns(HERE / "candidates" / "strat_a.csv", rng.normal(0.02, 0.01, 200))   # strong
    _write_returns(HERE / "candidates" / "strat_b.csv", rng.normal(0.0, 0.01, 200))    # no evidence
    _write_returns(HERE / "candidates" / "strat_c.csv", rng.normal(0.0, 0.02, 35))     # underpowered (n=35)
    (HERE / "candidates" / "broken.csv").write_text("return,symbol\nnot_a_number,AAPL\nalso_bad,TSLA\n")

    # reality sample: null_candidates/ folder, 4 x 250-row noise (seed 11).
    rng = np.random.default_rng(11)
    for i in range(4):
        _write_returns(HERE / "null_candidates" / f"cand_{i}.csv", rng.normal(0.0, 0.01, 250))

    # stamp sample: a small pre-registration JSON to hash/verify.
    (HERE / "prereg.json").write_text(
        '{\n'
        '  "run_id": "sample-stamp-001",\n'
        '  "created_utc": "2026-12-30T00:00:00Z",\n'
        '  "hypothesis": "sample synthetic edge for stamping demo",\n'
        '  "metric": "sharpe",\n'
        '  "minimum_effect": 0.05,\n'
        '  "alpha": 0.05,\n'
        '  "n_candidates_tried": 3,\n'
        '  "n_trials": 3,\n'
        '  "seeds": {"data": 20261216, "permutation": 20261217, "split": 20261218},\n'
        '  "split_scheme": "single_series",\n'
        '  "bars": {"ci_level": 0.95},\n'
        '  "code_version": {"parapix_version": "0.9.1", "git_sha": null, "dirty": null},\n'
        '  "search_space": "3 moving-average windows"\n'
        '}\n'
    )
    print(f"wrote sample inputs under {HERE}")


if __name__ == "__main__":
    main()
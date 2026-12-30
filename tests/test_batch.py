"""Tests for ``parapix batch <folder>`` (WO-031).

Hermetic: all CSV fixtures live in ``tmp_path``, prompts are monkeypatched,
and no test touches the network or user's terminal.
"""

import csv
import io
import os
import random
import shlex
import sys

import numpy as np

import parapix.cli as cli
from parapix.fdr import bh_qvalues
from parapix.permtest import permutation_pvalue


def write_csv(folder, name, header, rows):
    path = folder / name
    with path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        if header is not None:
            writer.writerow(header)
        writer.writerows(rows)
    return path


def gauss_returns(n=200, mu=0.01, sigma=0.01, seed=7):
    rng = random.Random(seed)
    return [round(rng.gauss(mu, sigma), 6) for _ in range(n)]


class TtyStdin(io.StringIO):
    def isatty(self):
        return True


def feed(monkeypatch, answers, tty=True):
    answers = iter(answers)
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    monkeypatch.setattr(sys, "stdin", TtyStdin() if tty else io.StringIO())


def test_batch_ranking_and_bad_file_continues(tmp_path, capsys):
    # Strong: high positive mean, large N
    write_csv(tmp_path, "03_strong.csv", ["returns"], [[v] for v in gauss_returns(n=200, mu=0.01, sigma=0.01, seed=1)])
    # Noise: zero mean, large N, small minimum-effect so not underpowered
    write_csv(tmp_path, "02_noise.csv", ["returns"], [[v] for v in gauss_returns(n=200, mu=-0.0005, sigma=0.01, seed=2)])
    # Underpowered: small N=35, zero mean, minimum-effect large enough that MDE > minimum_effect
    write_csv(tmp_path, "01_underpowered.csv", ["returns"], [[v] for v in gauss_returns(n=35, mu=0.0, sigma=0.02, seed=3)])
    # Insufficient data: N=15 (< 30)
    write_csv(tmp_path, "04_insufficient.csv", ["returns"], [[v] for v in gauss_returns(n=15, mu=0.01, sigma=0.01, seed=4)])
    # Bad file: non-numeric data
    write_csv(tmp_path, "05_bad.csv", ["returns"], [["oops"], ["bad"]])

    # Subdirectory CSV must be ignored (non-recursive)
    sub = tmp_path / "nested"
    sub.mkdir()
    write_csv(sub, "ignored.csv", ["returns"], [[v] for v in gauss_returns(n=100)])

    rc = cli.main(
        [
            "batch",
            str(tmp_path),
            "--trials",
            "3",
            "--search-space",
            "3 variants",
            "--minimum-effect",
            "0.2",
            "--yes",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out

    assert "Trials declared once for the batch: 3" in out
    assert "per-file searching beyond this declaration is not corrected for" in out
    assert "ignored.csv" not in out
    assert "05_bad.csv" in out
    assert "ERROR" in out
    assert "Summary by state (5 total):" in out
    assert "Reproduce this run non-interactively:" in out

    # Verify ranking order: STRONG -> UNDERPOWERED -> NO_EVIDENCE -> INSUFFICIENT_DATA -> ERROR
    pos_strong = out.index("03_strong.csv")
    pos_under = out.index("01_underpowered.csv")
    pos_noise = out.index("02_noise.csv")
    pos_insuff = out.index("04_insufficient.csv")
    pos_bad = out.index("05_bad.csv")
    assert pos_strong < pos_under < pos_noise < pos_insuff < pos_bad

    # Verify reproduce line is valid and executable
    repro_line = [ln.strip() for ln in out.splitlines() if "parapix batch " in ln][-1]
    tokens = shlex.split(repro_line)
    assert tokens[:2] == ["parapix", "batch"]
    assert cli.main(tokens[1:]) == 0


def test_batch_within_state_ranked_by_corrected_p(tmp_path, capsys):
    # Two strong files with different SNR -> different corrected_p
    write_csv(tmp_path, "b_weaker.csv", ["returns"], [[v] for v in gauss_returns(n=120, mu=0.004, sigma=0.01, seed=10)])
    write_csv(tmp_path, "a_stronger.csv", ["returns"], [[v] for v in gauss_returns(n=200, mu=0.012, sigma=0.01, seed=11)])

    rc = cli.main(
        [
            "batch",
            str(tmp_path),
            "--trials",
            "2",
            "--search-space",
            "two variants",
            "--yes",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert out.index("a_stronger.csv") < out.index("b_weaker.csv")


def test_batch_honesty_flag_errors_non_interactive(tmp_path, capsys):
    write_csv(tmp_path, "a.csv", ["returns"], [[v] for v in gauss_returns(n=50)])

    rc_trials = cli.main(["batch", str(tmp_path), "--search-space", "grid", "--yes"])
    assert rc_trials == 2
    assert "--trials" in capsys.readouterr().err

    rc_space = cli.main(["batch", str(tmp_path), "--trials", "2", "--yes"])
    assert rc_space == 2
    assert "--search-space" in capsys.readouterr().err


def test_batch_interactive_prompts_for_honesty(tmp_path, monkeypatch, capsys):
    write_csv(tmp_path, "a.csv", ["returns"], [[v] for v in gauss_returns(n=100, mu=0.01, sigma=0.01)])
    feed(monkeypatch, ["2", "two moving averages", ""])
    rc = cli.main(["batch", str(tmp_path)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Trials declared once for the batch: 2" in out
    assert "a.csv" in out


def test_batch_empty_and_missing_folder_exit_2(tmp_path, capsys):
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    rc_empty = cli.main(
        ["batch", str(empty_dir), "--trials", "2", "--search-space", "x", "--yes"]
    )
    assert rc_empty == 2
    assert "no *.csv files found" in capsys.readouterr().err

    missing_dir = tmp_path / "does_not_exist"
    rc_missing = cli.main(
        ["batch", str(missing_dir), "--trials", "2", "--search-space", "x", "--yes"]
    )
    assert rc_missing == 2
    assert "does not exist" in capsys.readouterr().err


def test_batch_all_files_fail_exits_2(tmp_path, capsys):
    write_csv(tmp_path, "bad1.csv", ["returns"], [["x"]])
    write_csv(tmp_path, "bad2.csv", ["returns"], [["y"]])
    rc = cli.main(
        ["batch", str(tmp_path), "--trials", "2", "--search-space", "x", "--yes"]
    )
    assert rc == 2
    captured = capsys.readouterr()
    assert "ERROR" in captured.out
    assert "no files could be evaluated" in captured.err


def test_batch_mean_metric(tmp_path, capsys):
    write_csv(tmp_path, "m.csv", ["returns"], [[v] for v in gauss_returns(n=100, mu=0.003, sigma=0.01)])
    rc = cli.main(
        [
            "batch",
            str(tmp_path),
            "--trials",
            "2",
            "--search-space",
            "two",
            "--metric",
            "mean",
            "--minimum-effect",
            "0.0005",
            "--yes",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "Metric: mean" in out
    assert "m.csv" in out


# --- F-01: batch BH must use raw per-file p, never an already-adjusted p ---

def _mean_files(folder, mus, n=500, sigma=0.01, seed=42):
    rng = np.random.default_rng(seed)
    for idx, mu in enumerate(mus, start=1):
        x = rng.normal(mu, sigma, n)
        write_csv(folder, f"f{idx}.csv", ["returns"], [[v] for v in x])


def _mean_raw_p(values, n_perm=9999):
    # Batch uses n_perm=max(9999, ceil(trials/alpha)+1)=9999 and seed 20261217
    # for the mean permutation p; recompute independently here.
    return permutation_pvalue(values, 20261217, n_perm=n_perm)


def _batch_qmap_json(capsys, tmp_path, extra):
    """Run batch with --json and return {file: q_value} at full precision."""
    rc = cli.main(["batch", str(tmp_path), "--yes", "--json"] + extra)
    assert rc == 0
    import json

    data = json.loads(capsys.readouterr().out)
    return {row["file"]: row["q_value"] for row in data["rows"] if row.get("q_value") is not None}


def test_batch_bh_5file_q_00025_not_double_adjusted(tmp_path, capsys):
    # Audit WO-038 1d: 5 mean files, trials=3, two strong (raw p=0.0001).
    # Proper BH on raw p gives q=0.00025; the old bug (BH on Bonferroni p=0.0003)
    # gave 0.00075. Regression: must be 0.00025, read at full precision via JSON.
    mus = [0.002, 0.0, 0.002, 0.0, 0.0]
    _mean_files(tmp_path, mus, n=500, seed=42)
    qmap = _batch_qmap_json(
        capsys, tmp_path,
        ["--trials", "3", "--search-space", "5 files", "--metric", "mean",
         "--minimum-effect", "0.0005", "--correction", "bh"],
    )
    # independent raw p and proper BH
    raw = []
    for f in sorted(os.listdir(tmp_path)):
        if f.endswith(".csv"):
            raw.append(_mean_raw_p(np.loadtxt(tmp_path / f, delimiter=",", skiprows=1)))
    proper = bh_qvalues(raw)
    names = sorted(f for f in os.listdir(tmp_path) if f.endswith(".csv"))
    # the two strong files (f1, f3) carry the proper q, not the doubled 0.00075
    strong = [n for n in ("f1.csv", "f3.csv")]
    for n in strong:
        i = names.index(n)
        assert abs(qmap[n] - proper[i]) < 1e-15
        assert abs(qmap[n] - 0.00025) < 1e-12, qmap[n]
        assert qmap[n] != 0.00075


def test_batch_bh_matches_bh_on_raw_p_and_flips_vs_buggy(tmp_path, capsys):
    # 20 mean files (14 strong mean 0.002, 6 null mean 0), n=1000, trials=3.
    # Tool q must equal bh_qvalues(raw p) for every file, and a file with raw
    # p=0.0349 that proper BH rejects (q=0.0465) must be rejected by the tool
    # whereas BH-on-Bonferroni (3x) would leave it at q=0.1396 (false negative).
    mus = [0.002] * 14 + [0.0] * 6
    _mean_files(tmp_path, mus, n=1000, seed=200003)
    qmap = _batch_qmap_json(
        capsys, tmp_path,
        ["--trials", "3", "--search-space", "20 files", "--metric", "mean",
         "--minimum-effect", "0.0005", "--correction", "bh"],
    )

    names = sorted(f for f in os.listdir(tmp_path) if f.endswith(".csv"))
    raw = np.array([_mean_raw_p(np.loadtxt(tmp_path / f, delimiter=",", skiprows=1)) for f in names])
    proper = np.array(bh_qvalues(raw))
    buggy = np.array(bh_qvalues(np.minimum(1.0, raw * 3)))

    # Tool q == proper BH on raw p for every file (exact, no double adjustment).
    for i, name in enumerate(names):
        assert abs(qmap[name] - proper[i]) < 1e-15, (name, qmap[name], proper[i])

    # Decision flip vs the buggy logic: a file with raw p~0.0349 that proper BH
    # rejects (q=0.0465) must be rejected by the tool, whereas BH-on-Bonferroni
    # (3x) would leave it at q=0.1396 (false negative).
    flip_idx = next(i for i in range(20) if proper[i] <= 0.05 < buggy[i])
    assert proper[flip_idx] <= 0.05 < buggy[flip_idx]
    assert qmap[names[flip_idx]] == proper[flip_idx]
    assert qmap[names[flip_idx]] <= 0.05  # tool rejects it (fixes false negative)


def test_batch_bonferroni_unchanged_by_f01(tmp_path, capsys):
    # F-01 STOP: Bonferroni path must be byte-identical (corrected_p stays the
    # per-file min(1, p_raw * n_candidates_tried), no q_value, no BH).
    mus = [0.002, 0.0, 0.002, 0.0, 0.0]
    _mean_files(tmp_path, mus, n=500, seed=42)
    # single --json run in default bonferroni mode
    rc = cli.main(["batch", str(tmp_path), "--yes", "--json",
                   "--trials", "3", "--search-space", "5 files", "--metric", "mean",
                   "--minimum-effect", "0.0005"])
    assert rc == 0
    import json
    data = json.loads(capsys.readouterr().out)
    assert all("q_value" not in row for row in data["rows"])
    # corrected_p == min(1, p_raw * trials) for each evaluated file (original formula)
    names = sorted(f for f in os.listdir(tmp_path) if f.endswith(".csv"))
    by_name = {row["file"]: row["corrected_p"] for row in data["rows"]}
    for f in names:
        p_raw = _mean_raw_p(np.loadtxt(tmp_path / f, delimiter=",", skiprows=1))
        expected = min(1.0, p_raw * 3)
        assert abs(by_name[f] - expected) < 1e-15, (f, by_name[f], expected)


def test_batch_bh_q_le_bonferroni_across_batch(tmp_path, capsys):
    # Property: BH q <= Bonferroni-adjusted p across the batch family
    # (min(1, p_raw * n_evaluated)) for every evaluated file on a planted folder.
    mus = [0.002] * 8 + [0.0] * 4
    _mean_files(tmp_path, mus, n=400, seed=77)
    qmap = _batch_qmap_json(
        capsys, tmp_path,
        ["--trials", "3", "--search-space", "12 files", "--metric", "mean",
         "--minimum-effect", "0.0005", "--correction", "bh"],
    )
    names = sorted(f for f in os.listdir(tmp_path) if f.endswith(".csv"))
    raw = np.array([_mean_raw_p(np.loadtxt(tmp_path / f, delimiter=",", skiprows=1)) for f in names])
    bonf_across = np.minimum(1.0, raw * len(names))
    for i, name in enumerate(names):
        assert qmap[name] <= bonf_across[i] + 1e-15, (name, qmap[name], bonf_across[i])

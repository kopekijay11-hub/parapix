"""Tests for ``parapix batch <folder>`` (WO-031).

Hermetic: all CSV fixtures live in ``tmp_path``, prompts are monkeypatched,
and no test touches the network or user's terminal.
"""

import csv
import io
import random
import shlex
import sys

import parapix.cli as cli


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

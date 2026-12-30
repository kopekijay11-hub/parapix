"""Tests for the command-line wizard (WO-024).

Hermetic: CSV fixtures live in tmp_path, prompts are monkeypatched, and no
test touches the network or the user's terminal.
"""

import csv
import io
import random
import re
import shlex
import sys
from datetime import datetime, timezone

import pytest

import parapix.cli as cli


def write_csv(tmp_path, header, rows, name="returns.csv"):
    path = tmp_path / name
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


def base_args(path, *extra):
    return [
        "check",
        str(path),
        "--trials",
        "2",
        "--search-space",
        "two variants",
        "--yes",
        *extra,
    ]


# ---------- top-level interface ----------


def test_version(capsys):
    assert cli.main(["--version"]) == 0
    assert capsys.readouterr().out == "parapix 0.10.0\n"


def test_python_m_parapix_version():
    import subprocess
    import sys

    proc = subprocess.run(
        [sys.executable, "-m", "parapix", "--version"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout == "parapix 0.10.0\n"


def test_check_help_has_examples_and_csv_format(capsys):
    assert cli.main(["check", "--help"]) == 0
    out = capsys.readouterr().out
    assert "Examples:" in out
    assert "parapix check returns.csv" in out
    assert "CSV format:" in out
    assert "0.01 means 1%" in out


def test_no_command_prints_help_and_returns_2(capsys):
    assert cli.main([]) == 2
    assert "usage: parapix" in capsys.readouterr().out


# ---------- happy paths ----------


def test_sharpe_happy_path(tmp_path, capsys):
    path = write_csv(tmp_path, ["returns"], [[v] for v in gauss_returns()])
    assert cli.main(base_args(path)) == 0
    out = capsys.readouterr().out
    assert "Plain verdict:" in out
    assert "PASS/FAIL: PASS" in out
    assert "# Verdict:" in out
    assert "p_method: deflated_sharpe" in out
    assert "Reproduce this run non-interactively:" in out


def test_mean_happy_path(tmp_path, capsys):
    path = write_csv(
        tmp_path, ["returns"], [[v] for v in gauss_returns(mu=0.002)]
    )
    args = base_args(path, "--metric", "mean", "--minimum-effect", "0.0005")
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    assert "metric: mean" in out
    assert "p_method: signflip_permutation_bonferroni" in out
    assert "n_perm: 9999" in out


def test_exit_zero_even_when_verdict_fails(tmp_path, capsys):
    path = write_csv(tmp_path, ["returns"], [[v] for v in gauss_returns()])
    args = base_args(path, "--minimum-effect", "0.9")
    assert cli.main(args) == 0
    assert "PASS/FAIL: FAIL" in capsys.readouterr().out


def test_headerless_csv(tmp_path, capsys):
    path = write_csv(tmp_path, None, [[v] for v in gauss_returns()])
    assert cli.main(base_args(path)) == 0
    assert "Using column 0" in capsys.readouterr().out


# ---------- prompt wizard ----------


def test_prompted_trials_and_search_space(tmp_path, monkeypatch, capsys):
    path = write_csv(tmp_path, ["returns"], [[v] for v in gauss_returns()])
    feed(monkeypatch, ["5", "grid of five windows", ""])
    assert cli.main(["check", str(path)]) == 0
    out = capsys.readouterr().out
    assert "How many strategy variants did you try" in out
    assert "Count everything, including the ones that failed." in out
    assert "trials: 5" in out
    assert "search_space: 'grid of five windows'" in out


def test_prompted_trials_rejects_bad_answers(tmp_path, monkeypatch, capsys):
    path = write_csv(tmp_path, ["returns"], [[v] for v in gauss_returns()])
    feed(monkeypatch, ["abc", "0", "2", "space", ""])
    assert cli.main(["check", str(path)]) == 0
    out = capsys.readouterr().out
    assert "Please type a whole number" in out
    assert "Please type a number of at least 1" in out
    assert "trials: 2" in out


def test_minimum_effect_default_is_explicit_enter(tmp_path, monkeypatch, capsys):
    path = write_csv(tmp_path, ["returns"], [[v] for v in gauss_returns()])
    feed(monkeypatch, ["", ""])
    args = ["check", str(path), "--trials", "1", "--search-space", "one"]
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    assert "suggested default accepted with Enter" in out
    assert "minimum_effect: 0.05" in out


def test_minimum_effect_mean_default(tmp_path, monkeypatch, capsys):
    path = write_csv(tmp_path, ["returns"], [[v] for v in gauss_returns()])
    feed(monkeypatch, [""])
    args = ["check", str(path), "--trials", "1", "--search-space", "one", "--metric", "mean"]
    assert cli.main(args) == 0
    assert "minimum_effect: 0.0005" in capsys.readouterr().out


# ---------- non-interactive honesty ----------


def test_noninteractive_missing_trials(tmp_path, capsys):
    path = write_csv(tmp_path, ["returns"], [[v] for v in gauss_returns()])
    args = ["check", str(path), "--search-space", "x", "--yes"]
    assert cli.main(args) == 2
    assert "--trials" in capsys.readouterr().err


def test_noninteractive_missing_search_space(tmp_path, capsys):
    path = write_csv(tmp_path, ["returns"], [[v] for v in gauss_returns()])
    args = ["check", str(path), "--trials", "3", "--yes"]
    assert cli.main(args) == 2
    assert "--search-space" in capsys.readouterr().err


def test_no_tty_without_yes_is_noninteractive(tmp_path, monkeypatch, capsys):
    path = write_csv(tmp_path, ["returns"], [[v] for v in gauss_returns()])
    monkeypatch.setattr(sys, "stdin", io.StringIO())
    assert cli.main(["check", str(path)]) == 2
    assert "--trials" in capsys.readouterr().err


# ---------- CSV errors ----------


def test_empty_file(tmp_path, capsys):
    path = tmp_path / "empty.csv"
    path.write_text("")
    assert cli.main(base_args(path)) == 2
    err = capsys.readouterr().err
    assert "is empty" in err
    assert "Traceback" not in err


def test_non_numeric_cell(tmp_path, capsys):
    rows = [[v] for v in gauss_returns()] + [["not-a-number"]]
    path = write_csv(tmp_path, ["returns"], rows)
    assert cli.main(base_args(path, "--column", "0")) == 2
    err = capsys.readouterr().err
    assert "not a number" in err
    assert "data row 201" in err


def test_non_numeric_cell_default_column(tmp_path, capsys):
    rows = [[v] for v in gauss_returns()] + [["not-a-number"]]
    path = write_csv(tmp_path, ["returns"], rows)
    assert cli.main(base_args(path)) == 2
    err = capsys.readouterr().err
    assert "no column is numeric in every row" in err
    assert "data row 201" in err


def test_too_few_rows(tmp_path, capsys):
    path = write_csv(tmp_path, ["returns"], [[v] for v in gauss_returns(n=5)])
    assert cli.main(base_args(path)) == 2
    err = capsys.readouterr().err
    assert "at least 10" in err


def test_header_only(tmp_path, capsys):
    path = write_csv(tmp_path, ["returns"], [])
    assert cli.main(base_args(path)) == 2
    assert "no data rows" in capsys.readouterr().err


def test_ragged_row(tmp_path, capsys):
    path = write_csv(tmp_path, ["a", "b"], [[1.0], [2.0, 3.0]])
    assert cli.main(base_args(path)) == 2
    assert "comma missing" in capsys.readouterr().err


def test_missing_file(tmp_path, capsys):
    assert cli.main(base_args(tmp_path / "nope.csv")) == 2
    assert "cannot read" in capsys.readouterr().err


def test_no_numeric_column(tmp_path, capsys):
    path = write_csv(tmp_path, ["a", "b"], [["x", "y"], ["z", "w"]])
    assert cli.main(base_args(path)) == 2
    err = capsys.readouterr().err
    assert "no column is numeric" in err


# ---------- column selection ----------


def test_default_column_is_first_numeric(tmp_path, capsys):
    path = write_csv(
        tmp_path,
        ["date", "returns"],
        [[f"2026-01-{i + 1:02d}", v] for i, v in enumerate(gauss_returns())],
    )
    assert cli.main(base_args(path)) == 0
    assert "Using column 1 ('returns')" in capsys.readouterr().out


def test_column_by_name(tmp_path, capsys):
    path = write_csv(
        tmp_path,
        ["date", "returns"],
        [[f"2026-01-{i + 1:02d}", v] for i, v in enumerate(gauss_returns())],
    )
    assert cli.main(base_args(path, "--column", "returns")) == 0
    assert "column: 1" in capsys.readouterr().out


def test_column_by_index(tmp_path, capsys):
    path = write_csv(
        tmp_path,
        ["date", "returns"],
        [[f"2026-01-{i + 1:02d}", v] for i, v in enumerate(gauss_returns())],
    )
    assert cli.main(base_args(path, "--column", "1")) == 0
    assert "column: 1" in capsys.readouterr().out


def test_column_out_of_range(tmp_path, capsys):
    path = write_csv(tmp_path, ["returns"], [[v] for v in gauss_returns()])
    assert cli.main(base_args(path, "--column", "9")) == 2
    assert "out of range" in capsys.readouterr().err


def test_column_name_without_header(tmp_path, capsys):
    path = write_csv(tmp_path, None, [[v] for v in gauss_returns()])
    assert cli.main(base_args(path, "--column", "returns")) == 2
    assert "no header row" in capsys.readouterr().err


def test_column_name_not_found(tmp_path, capsys):
    path = write_csv(tmp_path, ["returns"], [[v] for v in gauss_returns()])
    assert cli.main(base_args(path, "--column", "signal")) == 2
    err = capsys.readouterr().err
    assert "not found" in err
    assert "returns" in err


# ---------- percent guard ----------


def percent_rows(n=200, seed=3):
    rng = random.Random(seed)
    return [[round(rng.gauss(1.0, 0.4), 4)] for _ in range(n)]


def test_percent_guard_noninteractive_errors(tmp_path, capsys):
    path = write_csv(tmp_path, ["returns"], percent_rows())
    assert cli.main(base_args(path)) == 2
    err = capsys.readouterr().err
    assert "--percent" in err
    assert "look like percentages" in err


def test_percent_flag_divides(tmp_path, capsys):
    path = write_csv(tmp_path, ["returns"], percent_rows())
    out = capsys.readouterr().out
    assert cli.main(base_args(path, "--percent")) == 0
    out = capsys.readouterr().out
    assert "divided every value by 100" in out
    assert "percent scaling: values divided by 100" in out


def test_percent_interactive_yes(tmp_path, monkeypatch, capsys):
    path = write_csv(tmp_path, ["returns"], percent_rows())
    feed(monkeypatch, ["y", "2", "two", ""])
    assert cli.main(["check", str(path)]) == 0
    out = capsys.readouterr().out
    assert "Divided every value by 100." in out


def test_percent_interactive_no(tmp_path, monkeypatch, capsys):
    path = write_csv(tmp_path, ["returns"], percent_rows())
    feed(monkeypatch, ["n", "2", "two", ""])
    assert cli.main(["check", str(path)]) == 0
    out = capsys.readouterr().out
    assert "no rescaling applied" in out
    assert "--no-percent" in out


def test_percent_and_no_percent_conflict(tmp_path, capsys):
    path = write_csv(tmp_path, ["returns"], [[v] for v in gauss_returns()])
    assert cli.main(base_args(path, "--percent", "--no-percent")) == 2
    assert "not allowed with" in capsys.readouterr().err


# ---------- flags and recorded settings ----------


def test_trials_must_be_positive(tmp_path, capsys):
    path = write_csv(tmp_path, ["returns"], [[v] for v in gauss_returns()])
    assert cli.main(base_args(path, "--trials", "0")) == 2
    assert "--trials must be at least 1" in capsys.readouterr().err


def test_alpha_out_of_range(tmp_path, capsys):
    path = write_csv(tmp_path, ["returns"], [[v] for v in gauss_returns()])
    assert cli.main(base_args(path, "--alpha", "1.5")) == 2
    assert "--alpha" in capsys.readouterr().err


def test_defaults_are_recorded(tmp_path, capsys):
    path = write_csv(tmp_path, ["returns"], [[v] for v in gauss_returns()])
    assert cli.main(base_args(path)) == 0
    out = capsys.readouterr().out
    assert "alpha: 0.05 (default" in out
    assert "seeds: data=20261216, permutation=20261217, split=20261218 (fixed defaults)" in out
    assert "code_version: parapix_version='0.10.0', git_sha=None, dirty=None" in out
    assert "bars: ci_level=0.95" in out
    assert "n_boot: 1999" in out


def test_provenance_does_not_claim_a_git_sha(tmp_path, capsys):
    path = write_csv(tmp_path, ["returns"], [[v] for v in gauss_returns()])
    assert cli.main(base_args(path)) == 0
    out = capsys.readouterr().out
    assert "- git_sha: None" in out
    assert "git_sha='0.8.0'" not in out
    assert "git_sha: 0.8.0" not in out
    assert "dirty=False" not in out


def test_make_prereg_fields(tmp_path):
    path = tmp_path / "my_returns.csv"
    path.write_text("returns\n")
    now = datetime(2026, 12, 16, 12, 34, 56, tzinfo=timezone.utc)
    prereg = cli._make_prereg(
        path,
        metric="sharpe",
        minimum_effect=0.05,
        alpha=0.05,
        trials=7,
        search_space="seven variants",
        now=now,
    )
    assert re.fullmatch(r"my_returns-20261216T123456Z", prereg.run_id)
    assert prereg.created_utc == "2026-12-16T12:34:56Z"
    assert "my_returns.csv" in prereg.hypothesis
    assert prereg.n_trials == 7
    assert prereg.n_candidates_tried == 7
    assert prereg.search_space == "seven variants"
    assert prereg.bars == {"ci_level": 0.95}
    assert prereg.seeds == {"data": 20261216, "permutation": 20261217, "split": 20261218}
    assert prereg.code_version == {"parapix_version": "0.10.0", "git_sha": None, "dirty": None}
    datetime.fromisoformat(prereg.created_utc.replace("Z", "+00:00"))


# ---------- reproduce line ----------


def _reproduce_line(out):
    lines = [line for line in out.splitlines() if line.strip()]
    assert lines[-2] == "Reproduce this run non-interactively:"
    return lines[-1].strip()


def test_reproduce_line_reruns_identically(tmp_path, capsys):
    path = write_csv(tmp_path, ["returns"], percent_rows())
    assert cli.main(base_args(path, "--percent")) == 0
    first = capsys.readouterr().out
    command = shlex.split(_reproduce_line(first))
    assert command[0] == "parapix"
    assert command[1] == "check"
    assert "--percent" in command
    assert "--yes" in command
    assert cli.main(command[1:]) == 0
    second = capsys.readouterr().out

    def verdict_lines(text):
        return [line for line in text.splitlines() if line.startswith(("Plain verdict:", "PASS/FAIL:"))]

    assert verdict_lines(first) == verdict_lines(second)


def test_reproduce_line_has_all_answers(tmp_path, capsys):
    path = write_csv(tmp_path, ["returns"], [[v] for v in gauss_returns()])
    args = base_args(
        path,
        "--minimum-effect",
        "0.02",
        "--alpha",
        "0.1",
        "--metric",
        "mean",
        "--column",
        "0",
    )
    assert cli.main(args) == 0
    command = shlex.split(_reproduce_line(capsys.readouterr().out))
    for flag, value in [
        ("--trials", "2"),
        ("--search-space", "two variants"),
        ("--minimum-effect", "0.02"),
        ("--alpha", "0.1"),
        ("--metric", "mean"),
        ("--column", "0"),
    ]:
        assert command[command.index(flag) + 1] == value

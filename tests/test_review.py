"""Tests for the trade-history review (WO-028).

Hermetic: synthetic trade logs in tmp_path, fixed seeds, no network, no
terminal prompts (review never prompts).
"""

import csv
import random
import shlex
from datetime import datetime, timedelta

import pytest

import parapix.cli as cli
from parapix.review import ReviewError, review_trades

BASE = datetime(2026, 1, 5, 9, 30)  # a Monday
FAST_N_PERM = 1999


def write_trades(tmp_path, header, rows, name="trades.csv"):
    path = tmp_path / name
    with path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)
    return path


def make_rows(groups, seed=11, sigma=10.0, shuffle=True):
    """groups: list of (symbol, n, mu). Other attributes vary independently."""
    rng = random.Random(seed)
    rows = []
    for symbol, n, mu in groups:
        for i in range(n):
            entry = BASE + timedelta(days=rng.randrange(0, 28), hours=rng.randrange(0, 12))
            hold_hours = rng.choice([0.5, 2.0, 12.0, 30.0])
            exit_ = entry + timedelta(hours=hold_hours)
            direction = rng.choice(["long", "short"])
            pnl = round(rng.gauss(mu, sigma), 4)
            rows.append(
                [
                    symbol,
                    direction,
                    entry.strftime("%Y-%m-%dT%H:%M:%S"),
                    exit_.strftime("%Y-%m-%dT%H:%M:%S"),
                    pnl,
                ]
            )
    if shuffle:
        rng.shuffle(rows)
    return rows


HEADER = ["symbol", "direction", "entry_time", "exit_time", "pnl"]


def planted_path(tmp_path):
    rows = make_rows([("EDGE", 80, 8.0), ("FLAT", 80, 0.0)], seed=42)
    return write_trades(tmp_path, HEADER, rows)


def noise_path(tmp_path):
    rows = make_rows([("AAA", 60, 0.0), ("BBB", 60, 0.0)], seed=7)
    return write_trades(tmp_path, HEADER, rows)


def section(out, start_marker, end_marker=None):
    start = out.index(start_marker)
    if end_marker is None:
        return out[start:]
    return out[start : out.index(end_marker, start)]


# ---------- planted edge / pure noise ----------


def test_planted_segment_edge_detected_after_correction(tmp_path):
    report = review_trades(planted_path(tmp_path), n_perm=FAST_N_PERM)
    edge = next(s for s in report.segments if s.family == "symbol" and s.label == "EDGE")
    assert edge.tested
    assert edge.corrected_p <= report.alpha
    out = report.render()
    evidence = section(out, "(b) Where the evidence is", "(c) Where you bleed")
    assert "symbol=EDGE" in evidence
    assert "Plain verdict:" in out
    assert "evidence about your past trades" in out
    assert "does not recommend picks" in out


def test_pure_noise_yields_no_supported_segment(tmp_path):
    report = review_trades(noise_path(tmp_path), n_perm=FAST_N_PERM)
    tested = [s for s in report.segments if s.tested]
    assert tested, "noise fixture should still produce testable segments"
    assert all(s.corrected_p > report.alpha for s in tested)
    out = report.render()
    evidence = section(out, "(b) Where the evidence is", "(c) Where you bleed")
    assert "No tested segment survives" in evidence


# ---------- Bonferroni counting ----------


def test_bonferroni_count_equals_segments_tested(tmp_path):
    report = review_trades(planted_path(tmp_path), n_perm=FAST_N_PERM)
    tested = [s for s in report.segments if s.tested]
    negative = [s for s in tested if s.mean_pnl < 0]
    assert report.n_segment_tests == len(tested)
    assert report.n_bleed_tests == len(negative)
    assert report.total_tests == 1 + len(tested) + len(negative)
    # The overall prereg carries exactly the computed count.
    assert report.prereg.n_trials == report.total_tests
    assert report.prereg.n_candidates_tried == report.total_tests
    assert report.results.corrected_p == pytest.approx(
        min(1.0, report.results.p_raw * report.total_tests)
    )
    for seg in tested:
        assert seg.corrected_p == pytest.approx(min(1.0, seg.p_raw * report.total_tests))
    out = report.render()
    assert f"= {report.total_tests} tests in total" in out
    assert "symbol" in report.prereg.search_space
    assert "direction" in report.prereg.search_space


def test_bleed_section_sign_flip_counting(tmp_path):
    rows = make_rows([("BLEED", 80, -9.0), ("FLAT", 80, 0.0)], seed=23)
    path = write_trades(tmp_path, HEADER, rows)
    report = review_trades(path, n_perm=FAST_N_PERM)
    bleed_seg = next(s for s in report.segments if s.family == "symbol" and s.label == "BLEED")
    assert bleed_seg.mean_pnl < 0
    assert bleed_seg.corrected_p_neg is not None
    assert bleed_seg.corrected_p_neg <= report.alpha
    # Every negative tested segment paid for its sign-flip test in the same total.
    tested = [s for s in report.segments if s.tested]
    for seg in tested:
        if seg.mean_pnl < 0:
            assert seg.corrected_p_neg == pytest.approx(
                min(1.0, seg.p_raw_neg * report.total_tests)
            )
        else:
            assert seg.corrected_p_neg is None
    out = report.render()
    bleed_section = section(out, "(c) Where you bleed", "(d) Do not build rules on these")
    assert "symbol=BLEED" in bleed_section
    assert "supported" in bleed_section
    assert "is NOT corrected for" in out


# ---------- small segments ----------


def test_small_segments_insufficient_not_tested_or_ranked(tmp_path):
    rows = make_rows([("EDGE", 60, 8.0), ("FLAT", 60, 0.0), ("TINY", 5, 50.0)], seed=5)
    path = write_trades(tmp_path, HEADER, rows)
    report = review_trades(path, n_perm=FAST_N_PERM)
    tiny = next(s for s in report.segments if s.family == "symbol" and s.label == "TINY")
    assert tiny.n == 5
    assert not tiny.tested
    assert tiny.p_raw is None and tiny.corrected_p is None
    assert tiny.state == "INSUFFICIENT_DATA"
    out = report.render()
    assert "INSUFFICIENT_DATA" in out
    assert "symbol=TINY" in out
    for marker, nxt in [
        ("(b) Where the evidence is", "(c) Where you bleed"),
        ("(c) Where you bleed", "(d) Do not build rules on these"),
        ("(d) Do not build rules on these", "(e) Reproduce"),
    ]:
        assert "symbol=TINY" not in section(out, marker, nxt)


# ---------- column detection ----------


def test_missing_pnl_column_is_plain_error(tmp_path):
    path = write_trades(tmp_path, ["symbol", "price"], [["AAA", 1.0]] * 20)
    with pytest.raises(ReviewError, match="no pnl column"):
        review_trades(path, n_perm=FAST_N_PERM)


def test_ambiguous_pnl_column_is_plain_error(tmp_path):
    rng = random.Random(1)
    rows = [["AAA", round(rng.gauss(0, 1), 4), round(rng.gauss(0, 1), 4)] for _ in range(20)]
    path = write_trades(tmp_path, ["symbol", "pnl", "profit"], rows)
    with pytest.raises(ReviewError, match="more than one column looks like the pnl column"):
        review_trades(path, n_perm=FAST_N_PERM)


def test_column_auto_detection_by_common_names(tmp_path):
    rows = make_rows([("AAA", 40, 1.0), ("BBB", 40, 0.0)], seed=3)
    renamed = [[r[0], r[1], r[2], r[3], r[4]] for r in rows]
    path = write_trades(
        tmp_path,
        ["Ticker", "Side", "Open_Time", "Close_Time", "Profit"],
        renamed,
    )
    report = review_trades(path, n_perm=FAST_N_PERM)
    assert report.columns["pnl"][1] == "Profit"
    assert report.columns["symbol"][1] == "Ticker"
    assert report.columns["direction"][1] == "Side"
    assert report.columns["time"][1] == "Open_Time"
    assert report.columns["exit_time"][1] == "Close_Time"
    out = report.render()
    assert "'Profit'" in out
    assert "auto-detected by name" in out


def test_column_override_by_flag(tmp_path):
    rows = make_rows([("AAA", 40, 1.0), ("BBB", 40, 0.0)], seed=3)
    path = write_trades(tmp_path, ["s1", "s2", "s3", "s4", "money"], rows)
    report = review_trades(
        path,
        pnl_column="money",
        symbol_column="s1",
        direction_column="s2",
        time_column="s3",
        exit_time_column="s4",
        n_perm=FAST_N_PERM,
    )
    assert report.columns["pnl"][1] == "money"
    assert "flag --pnl-column 'money'" in report.render()
    # Unknown override name is an input error naming the available columns.
    with pytest.raises(ReviewError, match="available columns"):
        review_trades(path, pnl_column="nope", n_perm=FAST_N_PERM)


# ---------- missing optional columns / skipped families ----------


def test_missing_optional_columns_skip_families_loudly(tmp_path):
    rng = random.Random(9)
    rows = [[round(rng.gauss(1.0, 10.0), 4)] for _ in range(40)]
    path = write_trades(tmp_path, ["pnl"], rows)
    report = review_trades(path, n_perm=FAST_N_PERM)
    assert report.segments == []
    assert report.total_tests == 1
    out = report.render()
    assert "symbol segments: skipped" in out
    assert "direction segments: skipped" in out
    assert "entry hour-of-day segments: skipped" in out
    assert "weekday segments: skipped" in out
    assert "holding-time segments" in out and "skipped" in out


def test_holding_family_needs_exit_time(tmp_path):
    rows = make_rows([("AAA", 40, 1.0), ("BBB", 40, 0.0)], seed=4)
    slim = [[r[0], r[1], r[2], r[4]] for r in rows]
    path = write_trades(tmp_path, ["symbol", "direction", "entry_time", "pnl"], slim)
    report = review_trades(path, n_perm=FAST_N_PERM)
    families = {s.family for s in report.segments}
    assert "entry hour-of-day" in families and "weekday" in families
    assert "holding time" not in families
    assert any("holding-time" in s and "skipped" in s for s in report.skipped_families)


def test_time_families_and_holding_buckets_present(tmp_path):
    rows = make_rows([("AAA", 80, 0.5)], seed=8)
    # make_rows cycles 4 holding durations randomly; with 80 rows each bucket
    # should appear with at least 10 trades in this fixed seed.
    path = write_trades(tmp_path, HEADER, rows)
    report = review_trades(path, n_perm=FAST_N_PERM)
    holding = {s.label for s in report.segments if s.family == "holding time"}
    assert holding == {"<1h", "1-4h", "4-24h", ">24h"}
    assert any(s.family == "weekday" for s in report.segments)
    assert any(s.family == "entry hour-of-day" for s in report.segments)
    assert "timezone as-given" in report.render()


# ---------- CLI: exit codes, honesty, reproduce ----------


def test_review_help_lists_flags(capsys):
    assert cli.main(["review", "--help"]) == 0
    out = capsys.readouterr().out
    assert "--pnl-column" in out
    assert "--symbol-column" in out
    assert "--direction-column" in out
    assert "--time-column" in out
    assert "--alpha" in out


def test_review_cli_happy_path_exit_zero(tmp_path, capsys):
    path = planted_path(tmp_path)
    assert cli.main(["review", str(path), "--yes"]) == 0
    out = capsys.readouterr().out
    assert "Plain verdict:" in out
    assert "PASS/FAIL:" in out
    assert "(b) Where the evidence is" in out
    assert "(c) Where you bleed" in out
    assert "(d) Do not build rules on these" in out
    assert "Reproduce this run non-interactively:" in out


def test_review_cli_exit_zero_even_when_overall_fails(tmp_path, capsys):
    path = noise_path(tmp_path)
    assert cli.main(["review", str(path), "--yes"]) == 0
    assert "PASS/FAIL: FAIL" in capsys.readouterr().out


def test_review_cli_missing_pnl_exit_2_no_traceback(tmp_path, capsys):
    path = write_trades(tmp_path, ["symbol", "price"], [["AAA", 1.0]] * 20)
    assert cli.main(["review", str(path), "--yes"]) == 2
    captured = capsys.readouterr()
    assert "no pnl column" in captured.err
    assert "Traceback" not in captured.err
    assert captured.out == ""


def test_review_cli_missing_file_exit_2(tmp_path, capsys):
    assert cli.main(["review", str(tmp_path / "nope.csv"), "--yes"]) == 2
    err = capsys.readouterr().err
    assert "cannot read" in err and "Traceback" not in err


def test_review_cli_column_override_flags(tmp_path, capsys):
    rows = make_rows([("AAA", 40, 1.0), ("BBB", 40, 0.0)], seed=3)
    path = write_trades(tmp_path, ["s1", "s2", "s3", "s4", "money"], rows)
    assert (
        cli.main(
            [
                "review",
                str(path),
                "--pnl-column",
                "money",
                "--symbol-column",
                "s1",
                "--direction-column",
                "s2",
                "--time-column",
                "s3",
                "--exit-time-column",
                "s4",
                "--yes",
            ]
        )
        == 0
    )
    assert "'money'" in capsys.readouterr().out


def test_review_never_prompts(tmp_path, monkeypatch, capsys):
    def boom(*a, **k):
        raise AssertionError("review must never prompt")

    monkeypatch.setattr("builtins.input", boom)
    path = noise_path(tmp_path)
    # No --yes and no terminal needed: review asks nothing.
    assert cli.main(["review", str(path)]) == 0
    assert "How many" not in capsys.readouterr().out


def _reproduce_line(out):
    lines = [line for line in out.splitlines() if line.strip()]
    assert lines[-2].strip() == "(e) Reproduce this run non-interactively:"
    return lines[-1].strip()


def test_reproduce_line_reruns_identically(tmp_path, capsys):
    path = planted_path(tmp_path)
    assert cli.main(["review", str(path), "--yes"]) == 0
    first = capsys.readouterr().out
    command = shlex.split(_reproduce_line(first))
    assert command[0] == "parapix" and command[1] == "review"
    for flag in ("--pnl-column", "--symbol-column", "--direction-column",
                 "--time-column", "--exit-time-column", "--alpha", "--yes"):
        assert flag in command
    assert cli.main(command[1:]) == 0
    second = capsys.readouterr().out

    def stable_lines(text):
        keep = []
        for line in text.splitlines():
            if line.startswith(("Plain verdict:", "PASS/FAIL:")) or "corrected p=" in line:
                keep.append(line)
        return keep

    assert stable_lines(first) == stable_lines(second)


def test_do_not_build_rules_section_names_non_survivors(tmp_path):
    report = review_trades(noise_path(tmp_path), n_perm=FAST_N_PERM)
    out = report.render()
    section_d = section(out, "(d) Do not build rules on these", "(e) Reproduce")
    positive = [s for s in report.segments if s.tested and s.mean_pnl > 0]
    for seg in positive:
        assert f"  - {seg.family}={seg.label}: n={seg.n}, mean pnl=" in section_d
        assert f"n={seg.n} (n={seg.n})" not in section_d

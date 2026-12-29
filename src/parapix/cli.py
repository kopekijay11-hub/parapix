"""Command-line wizard for Parapix (WO-024).

Additive front end only: this module reads a CSV of per-period returns, asks a
few plain-English questions, builds a ``PreReg``, calls the existing library
evaluators, and prints the plain-language verdict. It changes no statistic,
test, seed, or library behavior.
"""

from __future__ import annotations

import argparse
import csv
import io
import math
import shlex
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

from parapix import __version__
from parapix.evaluate import evaluate_mean, evaluate_sharpe
from parapix.plain import VerdictState, plain_verdict, render
from parapix.prereg import PreReg, validate as validate_prereg
from parapix.verdict import verdict

EXIT_OK = 0
EXIT_INPUT = 2

MIN_ROWS = 10
PERCENT_MEDIAN_ABS = 0.5
DEFAULT_ALPHA = 0.05
DEFAULT_CI_LEVEL = 0.95
DEFAULT_SEEDS = {"data": 20261216, "permutation": 20261217, "split": 20261218}
DEFAULT_MINIMUM_EFFECT = {"sharpe": 0.05, "mean": 0.0005}
N_BOOT = 1999
N_PERM = 9999

STATE_MEANING = {
    VerdictState.STRONG: "the evidence for a real edge is strong",
    VerdictState.PROMISING: "the evidence is promising but not strong yet",
    VerdictState.NO_EVIDENCE: "no evidence of an edge",
    VerdictState.UNDERPOWERED: (
        "not enough power to tell; a non-result says little about the effect you declared"
    ),
    VerdictState.INSUFFICIENT_DATA: "not enough data for an honest verdict",
}

CHECK_EXAMPLES = """\
Examples:
  parapix check returns.csv
      The wizard: reads returns.csv and asks how many variants you tried.

  parapix check returns.csv --trials 20 --search-space "20 moving-average windows" --yes
      Fully non-interactive: every answer is a flag.

  parapix check returns.csv --column signal --metric mean --minimum-effect 0.0005
      Use the "signal" column and test the mean return instead of the Sharpe.

CSV format: one row per period, an optional header row, and the chosen column
holds per-period returns as decimals (0.01 means 1%).
"""

REVIEW_EXAMPLES = """\
Examples:
  parapix review trades.csv
      Audit a trade log: overall verdict first, then the segments (symbol,
      direction, entry hour, weekday, holding time) where the evidence is,
      where you bleed, and the best-looking segments not to build rules on.
      Review reports evidence about your past trades; it never recommends
      picks, entries, or future trades, and it never asks how many trials
      you ran -- the segment count is computed and corrected for.

  parapix review trades.csv --pnl-column profit --alpha 0.05 --yes
      Fully non-interactive, naming the pnl column yourself.

CSV format: one row per trade with a header row. The pnl column is required
(auto-detected from pnl, profit, pl or net); symbol, direction and entry /
exit time columns are auto-detected when present and their segment families
are stated as skipped when they are not.
"""


class CliError(Exception):
    """A plain-English input or usage problem (exit code 2)."""


def _is_interactive(yes: bool) -> bool:
    if yes:
        return False
    try:
        return bool(sys.stdin.isatty())
    except Exception:
        return False


def _ask_trials() -> int:
    print("How many strategy variants did you try before picking this one?")
    print("Count everything, including the ones that failed.")
    while True:
        raw = input("Number of variants tried: ").strip()
        try:
            n = int(raw)
        except ValueError:
            print("Please type a whole number (1 if this is the only one you tried).")
            continue
        if n < 1:
            print("Please type a number of at least 1.")
            continue
        return n


def _ask_search_space() -> str:
    print("Describe the search you did: which strategies, parameters, or ideas you compared.")
    print("This is recorded with the verdict (empty caps a STRONG result at PROMISING).")
    raw = input("Search space (one line): ").strip()
    if not raw:
        print("Note: left empty; a STRONG result will be capped at PROMISING.")
    return raw


def _ask_minimum_effect(metric: str) -> tuple[float, str]:
    default = DEFAULT_MINIMUM_EFFECT[metric]
    unit = "per-period Sharpe" if metric == "sharpe" else "per-period mean return"
    print(f"Smallest effect that would matter to you, in {unit}.")
    print(f"Press Enter to accept the suggested default {default}.")
    while True:
        raw = input(f"Minimum effect [{default}]: ").strip()
        if raw == "":
            return default, "suggested default accepted with Enter"
        try:
            value = float(raw)
        except ValueError:
            print("Please type a number, or press Enter for the default.")
            continue
        if not math.isfinite(value) or value < 0:
            print("Please type a finite number that is zero or positive.")
            continue
        return value, "answered at the prompt"


def _read_rows(path: Path) -> list[list[str]]:
    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise CliError(f"cannot read {path}: {exc.strerror or exc}") from None
    except UnicodeDecodeError:
        raise CliError(f"cannot read {path}: it is not a UTF-8 text file") from None
    rows = [row for row in csv.reader(io.StringIO(text)) if any(c.strip() for c in row)]
    if not rows:
        raise CliError(f"{path} is empty: expected a CSV with one row per period of returns")
    return rows


def _as_number(cell: str):
    try:
        value = float(cell)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value):
        return None
    return value


def _is_header(row: list[str]) -> bool:
    return not all(_as_number(cell) is not None for cell in row)


def _choose_column(path: Path, column, names, data, width: int) -> int:
    if column is None:
        for j in range(width):
            if all(_as_number(row[j]) is not None for row in data):
                label = f" ('{names[j]}')" if names is not None else ""
                print(f"Using column {j}{label}: the first column that is numeric in every row.")
                return j
        for i, row in enumerate(data, start=1):
            for j, cell in enumerate(row):
                if _as_number(cell) is None:
                    raise CliError(
                        f"{path}: no column is numeric in every row; for example "
                        f"data row {i}, column {j} is {cell!r}"
                    )
        raise CliError(f"{path}: no numeric column found")

    try:
        index = int(column)
    except ValueError:
        index = None
    if index is not None:
        if not (0 <= index < width):
            raise CliError(
                f"--column {index} is out of range: this table has {width} "
                f"column(s), numbered 0 to {width - 1}"
            )
        return index
    if names is None:
        raise CliError(
            f"--column {column!r} is a name, but this CSV has no header row; "
            "use a 0-based number instead"
        )
    if column not in names:
        raise CliError(f"--column {column!r} not found; available columns: {', '.join(names)}")
    return names.index(column)


def _load_returns(path: Path, column, percent: bool, no_percent: bool, interactive: bool):
    rows = _read_rows(path)
    header = rows[0] if _is_header(rows[0]) else None
    data = rows[1:] if header is not None else rows
    names = header if header is not None else None
    width = len(names) if names is not None else len(data[0])
    if width == 0:
        raise CliError(f"{path} has no columns")
    if not data:
        raise CliError(f"{path} has a header but no data rows")
    for i, row in enumerate(data, start=1):
        if len(row) != width:
            raise CliError(
                f"{path}: data row {i} has {len(row)} field(s) but the table has "
                f"{width}; is a comma missing?"
            )

    index = _choose_column(path, column, names, data, width)
    values = []
    for i, row in enumerate(data, start=1):
        cell = row[index]
        value = _as_number(cell)
        if value is None:
            where = f"column {index}" + (f" ('{names[index]}')" if names is not None else "")
            raise CliError(
                f"{path}: data row {i}, {where} is {cell!r}, which is not a number"
            )
        values.append(value)
    if len(values) < MIN_ROWS:
        raise CliError(
            f"{path}: only {len(values)} row(s) of returns; at least {MIN_ROWS} "
            "are needed for an honest verdict"
        )

    median_abs = statistics.median(abs(v) for v in values)
    looks_percent = median_abs > PERCENT_MEDIAN_ABS
    scaled = False
    if percent:
        values = [v / 100.0 for v in values]
        scaled = True
        print(f"Note: --percent given; divided every value by 100 (median |value| was {median_abs:g}).")
    elif looks_percent:
        print(
            f"Note: these values look like percentages (median |value| = {median_abs:g}; "
            "decimal returns are usually well below 0.5)."
        )
        if no_percent:
            print("Kept them as decimals because --no-percent was given.")
        elif interactive:
            answer = input("Divide every value by 100 (treat them as percentages)? [y/N]: ").strip().lower()
            if answer in ("y", "yes"):
                values = [v / 100.0 for v in values]
                scaled = True
                print("Divided every value by 100.")
            else:
                print("Kept them as decimals: no rescaling applied.")
        else:
            raise CliError(
                f"values look like percentages (median |value| = {median_abs:g}); "
                "pass --percent to divide by 100, or --no-percent to keep them as decimals"
            )
    return values, index, scaled, looks_percent


def _make_prereg(
    path: Path,
    *,
    metric: str,
    minimum_effect: float,
    alpha: float,
    trials: int,
    search_space: str,
    now: datetime,
) -> PreReg:
    created_utc = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    run_id = f"{path.stem or 'returns'}-{now.strftime('%Y%m%dT%H%M%SZ')}"
    return PreReg(
        run_id=run_id,
        created_utc=created_utc,
        hypothesis=f"edge in {path.name} is real ({metric})",
        metric=metric,
        minimum_effect=float(minimum_effect),
        alpha=float(alpha),
        n_candidates_tried=int(trials),
        n_trials=int(trials),
        seeds=dict(DEFAULT_SEEDS),
        split_scheme="single_series",
        bars={"ci_level": DEFAULT_CI_LEVEL},
        code_version={"parapix_version": __version__, "git_sha": None, "dirty": None},
        search_space=search_space,
    )


def _number(value: float) -> str:
    return repr(float(value))


def _reproduce_command(
    path: Path,
    *,
    trials: int,
    search_space: str,
    minimum_effect: float,
    alpha: float,
    metric: str,
    column: int,
    scaled: bool,
    looks_percent: bool,
) -> str:
    parts = [
        "parapix",
        "check",
        shlex.quote(str(path)),
        "--trials",
        str(trials),
        "--search-space",
        shlex.quote(search_space),
        "--minimum-effect",
        _number(minimum_effect),
        "--alpha",
        _number(alpha),
        "--metric",
        metric,
        "--column",
        str(column),
    ]
    if scaled:
        parts.append("--percent")
    elif looks_percent:
        parts.append("--no-percent")
    parts.append("--yes")
    return " ".join(parts)


def _settings_block(
    prereg: PreReg,
    *,
    alpha_source: str,
    minimum_effect_source: str,
    trials_source: str,
    search_space_source: str,
    column: int,
    n_perm,
    scaled: bool,
    looks_percent: bool,
) -> list[str]:
    seeds = prereg.seeds
    lines = [
        "Recorded settings (what went into the preregistration):",
        f"  run_id: {prereg.run_id}",
        f"  created_utc: {prereg.created_utc}",
        f"  metric: {prereg.metric}",
        f"  column: {column}",
        f"  alpha: {prereg.alpha:g} ({alpha_source})",
        f"  minimum_effect: {prereg.minimum_effect:g} ({minimum_effect_source})",
        f"  trials: {prereg.n_trials} (used as n_trials and n_candidates_tried; {trials_source})",
        f"  search_space: {prereg.search_space!r} ({search_space_source})",
        f"  seeds: data={seeds['data']}, permutation={seeds['permutation']}, "
        f"split={seeds['split']} (fixed defaults)",
        f"  bars: ci_level={prereg.bars['ci_level']}",
        f"  code_version: parapix_version={prereg.code_version['parapix_version']!r}, "
        f"git_sha={prereg.code_version['git_sha']!r}, dirty={prereg.code_version['dirty']!r} "
        "(git sha and dirty are not determinable from an installed package)",
        f"  n_boot: {N_BOOT}",
    ]
    if n_perm is not None:
        lines.append(f"  n_perm: {n_perm}")
    if scaled:
        lines.append("  percent scaling: values divided by 100")
    elif looks_percent:
        lines.append("  percent scaling: none (percent-looking values kept as decimals)")
    return lines


def _run_check(args) -> None:
    metric = args.metric
    path = Path(args.csv)
    interactive = _is_interactive(args.yes)

    values, column, scaled, looks_percent = _load_returns(
        path, args.column, args.percent, args.no_percent, interactive
    )

    if args.trials is None:
        if interactive:
            trials = _ask_trials()
            trials_source = "answered at the prompt"
        else:
            raise CliError(
                "--trials is required when not running interactively (no terminal, "
                "or --yes): how many strategy variants did you try before picking "
                "this one? Count everything, including the ones that failed."
            )
    else:
        trials = args.trials
        trials_source = "flag --trials"
    if trials < 1:
        raise CliError("--trials must be at least 1")

    if args.search_space is None:
        if interactive:
            search_space = _ask_search_space()
            search_space_source = "answered at the prompt"
        else:
            raise CliError(
                "--search-space is required when not running interactively (no "
                "terminal, or --yes): describe the strategies, parameters, or ideas "
                'you compared, for example "20 moving-average windows".'
            )
    else:
        search_space = args.search_space
        search_space_source = "flag --search-space"

    if args.minimum_effect is not None:
        minimum_effect = args.minimum_effect
        minimum_effect_source = "flag --minimum-effect"
    elif interactive:
        minimum_effect, minimum_effect_source = _ask_minimum_effect(metric)
    else:
        minimum_effect = DEFAULT_MINIMUM_EFFECT[metric]
        minimum_effect_source = "suggested default, no terminal; pass --minimum-effect to change"

    if args.alpha is not None:
        alpha = args.alpha
        alpha_source = "flag --alpha"
    else:
        alpha = DEFAULT_ALPHA
        alpha_source = "default; pass --alpha to change"
    if not (0.0 < alpha < 1.0):
        raise CliError("--alpha must be strictly between 0 and 1")

    now = datetime.now(timezone.utc)
    prereg = _make_prereg(
        path,
        metric=metric,
        minimum_effect=minimum_effect,
        alpha=alpha,
        trials=trials,
        search_space=search_space,
        now=now,
    )
    try:
        validate_prereg(prereg)
    except ValueError as exc:
        raise CliError(f"the answers do not form a valid preregistration: {exc}") from None

    if metric == "sharpe":
        results = evaluate_sharpe(values, prereg, n_boot=N_BOOT)
        n_perm = None
    else:
        n_perm = max(N_PERM, int(math.ceil(trials / alpha)) + 1)
        results = evaluate_mean(values, prereg, n_perm=n_perm, n_boot=N_BOOT)

    v = verdict(prereg, results)
    state = plain_verdict(prereg, results)
    report = render(prereg, results)

    print()
    print(f"Parapix check: {path}")
    print()
    print(f"Plain verdict: {state.value} - {STATE_MEANING[state]}")
    print(f"PASS/FAIL: {v['verdict']}")
    print("Reasons:")
    reasons = v.get("reasons") or []
    for reason in reasons or ["(none)"]:
        print(f"  - {reason}")
    print("Warnings:")
    warnings = v.get("warnings") or []
    for warning in warnings or ["(none)"]:
        print(f"  - {warning}")
    print()
    print(report.rstrip("\n"))
    print()
    for line in _settings_block(
        prereg,
        alpha_source=alpha_source,
        minimum_effect_source=minimum_effect_source,
        trials_source=trials_source,
        search_space_source=search_space_source,
        column=column,
        n_perm=n_perm,
        scaled=scaled,
        looks_percent=looks_percent,
    ):
        print(line)
    print()
    command = _reproduce_command(
        path,
        trials=trials,
        search_space=search_space,
        minimum_effect=minimum_effect,
        alpha=alpha,
        metric=metric,
        column=column,
        scaled=scaled,
        looks_percent=looks_percent,
    )
    print("Reproduce this run non-interactively:")
    print(f"  {command}")


def _resolve_honesty_args(args, metric: str) -> tuple[int, str, float, float]:
    interactive = _is_interactive(args.yes)
    if args.trials is None:
        if interactive:
            trials = _ask_trials()
        else:
            raise CliError(
                "--trials is required when not running interactively (no terminal, "
                "or --yes): how many strategy variants did you try before picking "
                "this one? Count everything, including the ones that failed."
            )
    else:
        trials = args.trials
    if trials < 1:
        raise CliError("--trials must be at least 1")

    if args.search_space is None:
        if interactive:
            search_space = _ask_search_space()
        else:
            raise CliError(
                "--search-space is required when not running interactively (no "
                "terminal, or --yes): describe the strategies, parameters, or ideas "
                'you compared, for example "20 moving-average windows".'
            )
    else:
        search_space = args.search_space

    if args.minimum_effect is not None:
        minimum_effect = args.minimum_effect
    elif interactive:
        minimum_effect, _ = _ask_minimum_effect(metric)
    else:
        minimum_effect = DEFAULT_MINIMUM_EFFECT[metric]

    alpha = DEFAULT_ALPHA if args.alpha is None else args.alpha
    if not (0.0 < alpha < 1.0):
        raise CliError("--alpha must be strictly between 0 and 1")
    return trials, search_space, minimum_effect, alpha


def _run_batch(args) -> int:
    from parapix.batch import BatchError, run_batch

    trials, search_space, minimum_effect, alpha = _resolve_honesty_args(args, args.metric)
    try:
        report = run_batch(
            args.folder,
            trials=trials,
            search_space=search_space,
            minimum_effect=minimum_effect,
            alpha=alpha,
            metric=args.metric,
        )
    except BatchError as exc:
        raise CliError(str(exc)) from None
    print(report.render(), end="")
    if report.evaluated_count == 0:
        print("parapix batch: no files could be evaluated", file=sys.stderr)
        return EXIT_INPUT
    return EXIT_OK


def _run_watch(args) -> int:
    from parapix.watch import MIN_INTERVAL, WatchError, detect_mode, watch_file

    if not math.isfinite(args.interval) or args.interval < MIN_INTERVAL:
        raise CliError(
            f"--interval must be at least {int(MIN_INTERVAL)} seconds (got {args.interval:g})"
        )
    alpha = DEFAULT_ALPHA if args.alpha is None else args.alpha
    if not (0.0 < alpha < 1.0):
        raise CliError("--alpha must be strictly between 0 and 1")

    path = Path(args.file)
    try:
        if args.mode is None:
            resolved_mode, mode_reason = detect_mode(path)
        else:
            resolved_mode = args.mode
            mode_reason = f"flag --mode {args.mode}"
    except WatchError as exc:
        raise CliError(str(exc)) from None

    if resolved_mode == "check":
        trials, search_space, minimum_effect, alpha = _resolve_honesty_args(args, "sharpe")
    else:
        trials = None
        search_space = None
        minimum_effect = None

    try:
        watch_file(
            path,
            mode=resolved_mode,
            mode_reason=mode_reason,
            interval=args.interval,
            trials=trials,
            search_space=search_space,
            minimum_effect=minimum_effect,
            alpha=alpha,
            once=args.once,
            quiet=args.quiet,
        )
    except WatchError as exc:
        raise CliError(str(exc)) from None
    return EXIT_OK


def _run_review(args) -> None:
    # Review never prompts: the segment count is computed, not declared, and
    # --yes is accepted for scripted use (it changes nothing here).
    from parapix.review import review_trades

    path = Path(args.csv)
    alpha = DEFAULT_ALPHA if args.alpha is None else args.alpha
    report = review_trades(
        path,
        alpha=alpha,
        pnl_column=args.pnl_column,
        symbol_column=args.symbol_column,
        direction_column=args.direction_column,
        time_column=args.time_column,
        exit_time_column=args.exit_time_column,
    )
    print(report.render(), end="")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="parapix",
        description="Is this strategy's edge real, or is it noise?",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="command")
    check = sub.add_parser(
        "check",
        help="check a CSV of returns and get a plain-English verdict",
        description=(
            "Read a CSV of per-period returns, ask a few plain-English questions, "
            "and print a plain verdict plus the full report."
        ),
        epilog=CHECK_EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    check.add_argument("csv", help="CSV file with one row per period of returns")
    check.add_argument(
        "--trials",
        type=int,
        default=None,
        metavar="N",
        help="how many strategy variants you tried before picking this one (count failures too)",
    )
    check.add_argument(
        "--search-space",
        default=None,
        metavar="TEXT",
        help="one-line description of the strategies/parameters you compared",
    )
    check.add_argument(
        "--minimum-effect",
        type=float,
        default=None,
        metavar="X",
        help="smallest effect that would matter to you (per-period Sharpe, or mean return)",
    )
    check.add_argument(
        "--alpha",
        type=float,
        default=None,
        metavar="A",
        help="false-positive rate you accept (default 0.05)",
    )
    check.add_argument(
        "--metric",
        choices=("sharpe", "mean"),
        default="sharpe",
        help="what to test: the Sharpe ratio (default) or the mean return",
    )
    check.add_argument(
        "--column",
        default=None,
        metavar="NAME|INDEX",
        help="which column holds the returns (name, or 0-based index; default: first numeric column)",
    )
    percent = check.add_mutually_exclusive_group()
    percent.add_argument(
        "--percent",
        action="store_true",
        help="treat the values as percentages and divide them by 100",
    )
    percent.add_argument(
        "--no-percent",
        action="store_true",
        dest="no_percent",
        help="keep percent-looking values as decimals (no rescaling)",
    )
    check.add_argument(
        "--yes",
        action="store_true",
        help="never ask questions: every answer must come from a flag",
    )
    review = sub.add_parser(
        "review",
        help="audit a trade-history CSV and report where the evidence is",
        description=(
            "Read a CSV trade log, print the overall plain verdict first, then "
            "segment evidence (symbol, direction, entry hour-of-day, weekday, "
            "holding time) with every segment test counted in one Bonferroni "
            "correction. Review reports evidence about your past trades; it "
            "never recommends picks, entries, or future trades."
        ),
        epilog=REVIEW_EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    review.add_argument("csv", help="CSV trade log with a header row, one row per trade")
    review.add_argument(
        "--pnl-column",
        default=None,
        metavar="NAME",
        help="which column holds each trade's profit/loss (auto-detected from pnl, profit, pl or net; required)",
    )
    review.add_argument(
        "--symbol-column",
        default=None,
        metavar="NAME",
        help="which column holds the symbol (auto-detected from symbol, ticker or instrument)",
    )
    review.add_argument(
        "--direction-column",
        default=None,
        metavar="NAME",
        help="which column holds the direction (auto-detected from direction, side or type)",
    )
    review.add_argument(
        "--time-column",
        default=None,
        metavar="NAME",
        help="which column holds the entry time (auto-detected from entry_time, open_time, time or date; times are taken as given)",
    )
    review.add_argument(
        "--exit-time-column",
        default=None,
        metavar="NAME",
        dest="exit_time_column",
        help="which column holds the exit time, for holding-time segments (auto-detected from exit_time or close_time)",
    )
    review.add_argument(
        "--alpha",
        type=float,
        default=None,
        metavar="A",
        help="false-positive rate you accept (default 0.05)",
    )
    review.add_argument(
        "--yes",
        action="store_true",
        help="never ask questions (review never prompts anyway; accepted for scripts)",
    )
    batch = sub.add_parser(
        "batch",
        help="evaluate every *.csv in a folder and rank the evidence",
        description=(
            "Read every *.csv in a folder (non-recursive, sorted by name), run each "
            "through the same evaluation as check with one shared trial declaration, "
            "and print a ranked evidence table."
        ),
    )
    batch.add_argument("folder", help="folder containing *.csv return files")
    batch.add_argument(
        "--trials",
        type=int,
        default=None,
        metavar="N",
        help="how many strategy variants you tried across the batch (count failures too)",
    )
    batch.add_argument(
        "--search-space",
        default=None,
        metavar="TEXT",
        help="one-line description of the strategies/parameters you compared",
    )
    batch.add_argument(
        "--minimum-effect",
        type=float,
        default=None,
        metavar="X",
        help="smallest effect that would matter to you (per-period Sharpe, or mean return)",
    )
    batch.add_argument(
        "--alpha",
        type=float,
        default=None,
        metavar="A",
        help="false-positive rate you accept (default 0.05)",
    )
    batch.add_argument(
        "--metric",
        choices=("sharpe", "mean"),
        default="sharpe",
        help="what to test: the Sharpe ratio (default) or the mean return",
    )
    batch.add_argument(
        "--yes",
        action="store_true",
        help="never ask questions: every answer must come from a flag",
    )
    watch = sub.add_parser(
        "watch",
        help="watch a CSV file and re-evaluate when it changes",
        description=(
            "Poll a CSV file for mtime+size changes and re-run check or review on "
            "change, printing a timestamped line only when the verdict changes."
        ),
    )
    watch.add_argument("file", help="CSV file to watch")
    watch.add_argument(
        "--mode",
        choices=("check", "review"),
        default=None,
        help="evaluation mode (default: auto-detect from headers)",
    )
    watch.add_argument(
        "--interval",
        type=float,
        default=60.0,
        metavar="SECONDS",
        help="poll interval in seconds (default 60, minimum 5)",
    )
    watch.add_argument(
        "--trials",
        type=int,
        default=None,
        metavar="N",
        help="how many strategy variants you tried (required in check mode)",
    )
    watch.add_argument(
        "--search-space",
        default=None,
        metavar="TEXT",
        help="one-line description of the search (required in check mode)",
    )
    watch.add_argument(
        "--minimum-effect",
        type=float,
        default=None,
        metavar="X",
        help="smallest effect that would matter to you (check mode)",
    )
    watch.add_argument(
        "--alpha",
        type=float,
        default=None,
        metavar="A",
        help="false-positive rate you accept (default 0.05)",
    )
    watch.add_argument(
        "--once",
        action="store_true",
        help="run a single evaluation and exit",
    )
    watch.add_argument(
        "--quiet",
        action="store_true",
        help="suppress heartbeat lines when re-check verdict is unchanged",
    )
    watch.add_argument(
        "--yes",
        action="store_true",
        help="never ask questions: every answer must come from a flag",
    )
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        code = exc.code
        return EXIT_OK if code in (None, 0) else EXIT_INPUT
    if args.command == "review":
        from parapix.review import ReviewError

        try:
            _run_review(args)
        except ReviewError as exc:
            print(f"parapix review: {exc}", file=sys.stderr)
            return EXIT_INPUT
        except (ValueError, OSError) as exc:
            print(f"parapix review: {exc}", file=sys.stderr)
            return EXIT_INPUT
        return EXIT_OK
    if args.command == "batch":
        try:
            return _run_batch(args)
        except CliError as exc:
            print(f"parapix batch: {exc}", file=sys.stderr)
            return EXIT_INPUT
        except (ValueError, OSError) as exc:
            print(f"parapix batch: {exc}", file=sys.stderr)
            return EXIT_INPUT
    if args.command == "watch":
        try:
            return _run_watch(args)
        except CliError as exc:
            print(f"parapix watch: {exc}", file=sys.stderr)
            return EXIT_INPUT
        except (ValueError, OSError) as exc:
            print(f"parapix watch: {exc}", file=sys.stderr)
            return EXIT_INPUT
    if args.command != "check":
        parser.print_help()
        return EXIT_INPUT
    try:
        _run_check(args)
    except CliError as exc:
        print(f"parapix check: {exc}", file=sys.stderr)
        return EXIT_INPUT
    except (ValueError, OSError) as exc:
        print(f"parapix check: {exc}", file=sys.stderr)
        return EXIT_INPUT
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())

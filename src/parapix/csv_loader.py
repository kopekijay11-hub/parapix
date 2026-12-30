"""Shared CSV returns loader for Parapix CLI, batch, and watch."""

from __future__ import annotations

import csv
import io
import math
import statistics
from pathlib import Path
from typing import NamedTuple

MIN_ROWS = 10
PERCENT_MEDIAN_ABS = 0.5


class CsvLoadError(Exception):
    """Plain-English CSV loading error."""


class LoadedReturns(NamedTuple):
    """Loaded per-period returns and column/scaling metadata."""

    values: list[float]
    column: int
    scaled: bool
    looks_percent: bool


def as_number(cell: str) -> float | None:
    """Parse *cell* as a finite float, or return ``None``."""
    try:
        value = float(cell)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value):
        return None
    return value


def is_header(row: list[str]) -> bool:
    """Return True if at least one cell in *row* is non-numeric."""
    return not all(as_number(cell) is not None for cell in row)


def _read_rows(path: Path, display: str) -> list[list[str]]:
    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise CsvLoadError(f"cannot read {display}: {exc.strerror or exc}") from None
    except UnicodeDecodeError:
        raise CsvLoadError(f"cannot read {display}: it is not a UTF-8 text file") from None
    rows = [row for row in csv.reader(io.StringIO(text)) if any(c.strip() for c in row)]
    if not rows:
        raise CsvLoadError(
            f"{display} is empty: expected a CSV with one row per period of returns"
        )
    return rows


def _choose_column(
    display: str,
    column: str | int | None,
    names: list[str] | None,
    data: list[list[str]],
    width: int,
    *,
    quiet: bool,
) -> int:
    if column is None:
        for j in range(width):
            if all(as_number(row[j]) is not None for row in data):
                if not quiet:
                    label = f" ('{names[j]}')" if names is not None else ""
                    print(f"Using column {j}{label}: the first column that is numeric in every row.")
                return j
        if not quiet:
            for i, row in enumerate(data, start=1):
                for j, cell in enumerate(row):
                    if as_number(cell) is None:
                        raise CsvLoadError(
                            f"{display}: no column is numeric in every row; for example "
                            f"data row {i}, column {j} is {cell!r}"
                        )
        raise CsvLoadError(f"{display}: no column is numeric in every row")

    try:
        index = int(column)
    except ValueError:
        index = None
    if index is not None:
        if not (0 <= index < width):
            raise CsvLoadError(
                f"--column {index} is out of range: this table has {width} "
                f"column(s), numbered 0 to {width - 1}"
            )
        return index
    if names is None:
        raise CsvLoadError(
            f"--column {column!r} is a name, but this CSV has no header row; "
            "use a 0-based number instead"
        )
    if column not in names:
        raise CsvLoadError(f"--column {column!r} not found; available columns: {', '.join(names)}")
    return names.index(column)


def load_returns_csv(
    path: Path,
    *,
    column: str | int | None = None,
    percent: bool = False,
    no_percent: bool = False,
    interactive: bool = False,
    quiet: bool = True,
    label: str | None = None,
    percent_error: str | None = None,
) -> LoadedReturns:
    """Load per-period decimal returns from *path*."""
    display = label if label is not None else str(path)
    rows = _read_rows(path, display)
    header = rows[0] if is_header(rows[0]) else None
    data = rows[1:] if header is not None else rows
    names = header if header is not None else None
    width = len(names) if names is not None else len(data[0])
    if width == 0:
        raise CsvLoadError(f"{display} has no columns")
    if not data:
        raise CsvLoadError(f"{display} has a header but no data rows")
    for i, row in enumerate(data, start=1):
        if len(row) != width:
            suffix = "; is a comma missing?" if not quiet else ""
            raise CsvLoadError(
                f"{display}: data row {i} has {len(row)} field(s) but the table has "
                f"{width}{suffix}"
            )

    index = _choose_column(display, column, names, data, width, quiet=quiet)
    values: list[float] = []
    for i, row in enumerate(data, start=1):
        cell = row[index]
        value = as_number(cell)
        if value is None:
            where = f"column {index}" + (f" ('{names[index]}')" if names is not None else "")
            raise CsvLoadError(
                f"{display}: data row {i}, {where} is {cell!r}, which is not a number"
            )
        values.append(value)

    if len(values) < MIN_ROWS:
        raise CsvLoadError(
            f"{display}: only {len(values)} row(s) of returns; at least {MIN_ROWS} "
            "are needed for an honest verdict"
        )

    median_abs = statistics.median(abs(v) for v in values)
    looks_percent = median_abs > PERCENT_MEDIAN_ABS
    scaled = False
    if percent:
        values = [v / 100.0 for v in values]
        scaled = True
        if not quiet:
            print(
                f"Note: --percent given; divided every value by 100 "
                f"(median |value| was {median_abs:g})."
            )
    elif looks_percent:
        if not quiet:
            print(
                f"Note: these values look like percentages (median |value| = {median_abs:g}; "
                "decimal returns are usually well below 0.5)."
            )
        if no_percent:
            if not quiet:
                print("Kept them as decimals because --no-percent was given.")
        elif interactive:
            answer = input(
                "Divide every value by 100 (treat them as percentages)? [y/N]: "
            ).strip().lower()
            if answer in ("y", "yes"):
                values = [v / 100.0 for v in values]
                scaled = True
                print("Divided every value by 100.")
            else:
                print("Kept them as decimals: no rescaling applied.")
        else:
            msg = (
                percent_error
                or "values look like percentages (median |value| = {median_abs:g}); "
                "pass --percent to divide by 100, or --no-percent to keep them as decimals"
            )
            raise CsvLoadError(msg.format(display=display, median_abs=median_abs))

    return LoadedReturns(values=values, column=index, scaled=scaled, looks_percent=looks_percent)

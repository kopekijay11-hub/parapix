"""JSON output builders for Parapix CLI commands (schema_version 1.0)."""

from __future__ import annotations

import json
import math
from typing import Any

from parapix import __version__

JSON_SCHEMA_VERSION = "1.0"


def _num(value: Any) -> Any:
    """Return None for non-finite floats so JSON output is always RFC 8259 valid."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def dumps_json(payload: dict[str, Any], *, compact: bool = False) -> str:
    """Serialize *payload* to JSON, rejecting NaN/Inf."""
    if compact:
        return json.dumps(payload, allow_nan=False, separators=(",", ":"))
    return json.dumps(payload, allow_nan=False, indent=2)


def _correction_note(correction: str) -> str:
    if correction == "bh":
        return (
            "Benjamini-Hochberg (BH) controls the False Discovery Rate (FDR -- "
            "expected proportion of false discoveries among rejected tests), NOT "
            "the Family-Wise Error Rate (FWER) that Bonferroni controls; state "
            "thresholds are applied to q-values."
        )
    return "Bonferroni controls the Family-Wise Error Rate (FWER) across all tested hypotheses."


def build_check_json(
    *,
    path: str,
    prereg: Any,
    results: Any,
    verdict_dict: dict[str, Any],
    state: Any,
    column: int,
    reproduce_command: str,
) -> dict[str, Any]:
    return {
        "schema_version": JSON_SCHEMA_VERSION,
        "command": "check",
        "parapix_version": __version__,
        "file": path,
        "metric": prereg.metric,
        "plain_state": state.value,
        "pass_fail": verdict_dict.get("verdict"),
        "corrected_p": _num(results.corrected_p),
        "p_raw": _num(getattr(results, "p_raw", None)),
        "p_method": getattr(results, "p_method", None),
        "alpha": _num(prereg.alpha),
        "n_obs": results.n_obs,
        "estimate": _num(results.estimate),
        "ci_low": _num(results.ci_low),
        "ci_high": _num(results.ci_high),
        "ci_level": _num(results.ci_level),
        "mde": _num(getattr(results, "mde", None)),
        "prereg_hash": verdict_dict.get("prereg_hash"),
        "run_id": prereg.run_id,
        "warnings": list(verdict_dict.get("warnings") or []),
        "reasons": list(verdict_dict.get("reasons") or []),
        "declaration": {
            "trials": prereg.n_trials,
            "search_space": prereg.search_space,
            "metric": prereg.metric,
            "minimum_effect": _num(prereg.minimum_effect),
            "column": column,
        },
        "reproduce_command": reproduce_command,
    }


def _segment_to_dict(seg: Any, *, is_bh: bool) -> dict[str, Any]:
    item: dict[str, Any] = {
        "family": seg.family,
        "label": seg.label,
        "n": seg.n,
        "mean_pnl": _num(seg.mean_pnl),
        "total_pnl": _num(seg.total_pnl),
        "win_rate": _num(seg.win_rate),
        "tested": bool(seg.tested),
        "p_raw": _num(seg.p_raw),
        "corrected_p": _num(seg.corrected_p),
        "p_raw_neg": _num(seg.p_raw_neg),
        "corrected_p_neg": _num(seg.corrected_p_neg),
        "plain_state": seg.state,
    }
    if is_bh:
        item["q_value"] = _num(seg.corrected_p)
        item["q_value_neg"] = _num(seg.corrected_p_neg)
    return item


def build_review_json(report: Any) -> dict[str, Any]:
    is_bh = report.correction == "bh"
    tested = [s for s in report.segments if s.tested]
    insufficient = [s for s in report.segments if not s.tested]
    surviving = sorted(
        [s for s in tested if s.corrected_p is not None and s.corrected_p <= report.alpha],
        key=lambda s: (s.corrected_p, -s.total_pnl),
    )
    bleed = sorted([s for s in tested if s.mean_pnl < 0], key=lambda s: s.total_pnl)
    not_surviving = sorted(
        [
            s
            for s in tested
            if s.mean_pnl > 0
            and not (s.corrected_p is not None and s.corrected_p <= report.alpha)
        ],
        key=lambda s: -s.mean_pnl,
    )

    bleed_rows = []
    for seg in bleed:
        row = _segment_to_dict(seg, is_bh=is_bh)
        row["supported"] = bool(
            seg.corrected_p_neg is not None and seg.corrected_p_neg <= report.alpha
        )
        bleed_rows.append(row)

    payload: dict[str, Any] = {
        "schema_version": JSON_SCHEMA_VERSION,
        "command": "review",
        "parapix_version": __version__,
        "file": str(report.path),
        "plain_state": report.state.value,
        "pass_fail": report.verdict_dict.get("verdict"),
        "corrected_p": _num(report.results.corrected_p),
        "p_raw": _num(report.results.p_raw),
        "alpha": _num(report.alpha),
        "n_trades": report.n_trades,
        "mean_pnl": _num(report.mean_pnl),
        "total_pnl": _num(report.total_pnl),
        "win_rate": _num(report.win_rate),
        "correction": report.correction,
        "correction_note": _correction_note(report.correction),
        "warnings": list(report.verdict_dict.get("warnings") or []),
        "reasons": list(report.verdict_dict.get("reasons") or []),
        "declaration": {
            "type": "computed",
            "overall_tests": 1,
            "segment_tests": report.n_segment_tests,
            "bleed_tests": report.n_bleed_tests,
            "total_tests": report.total_tests,
            "search_space": report.prereg.search_space,
        },
        "skipped_families": list(report.skipped_families),
        "segments": [_segment_to_dict(s, is_bh=is_bh) for s in report.segments],
        "segment_tables": {
            "tested": [_segment_to_dict(s, is_bh=is_bh) for s in tested],
            "insufficient_data": [_segment_to_dict(s, is_bh=is_bh) for s in insufficient],
            "where_evidence_is": [_segment_to_dict(s, is_bh=is_bh) for s in surviving],
            "where_you_bleed": bleed_rows,
            "do_not_build_rules": [_segment_to_dict(s, is_bh=is_bh) for s in not_surviving],
        },
        "reproduce_command": report.reproduce_command,
    }
    if is_bh:
        payload["q_value"] = _num(report.results.corrected_p)
    return payload


def build_batch_json(report: Any) -> dict[str, Any]:
    is_bh = report.correction == "bh"
    rows = []
    for r in report.rows:
        item: dict[str, Any] = {
            "file": r.name,
            "n_obs": r.n_obs,
            "plain_state": r.state,
            "pass_fail": r.verdict,
            "corrected_p": _num(r.corrected_p),
            "warnings_count": r.warnings_count,
            "error": r.error,
        }
        if is_bh:
            item["q_value"] = _num(r.q_value)
        rows.append(item)

    payload: dict[str, Any] = {
        "schema_version": JSON_SCHEMA_VERSION,
        "command": "batch",
        "parapix_version": __version__,
        "folder": str(report.folder),
        "metric": report.metric,
        "plain_state": None,
        "pass_fail": None,
        "corrected_p": None,
        "alpha": _num(report.alpha),
        "n_obs": None,
        "correction": report.correction,
        "correction_note": _correction_note(report.correction),
        "warnings": [],
        "reasons": [],
        "declaration": {
            "trials": report.trials,
            "search_space": report.search_space,
            "metric": report.metric,
            "minimum_effect": _num(report.minimum_effect),
        },
        "evaluated_count": report.evaluated_count,
        "counts": dict(report.counts),
        "rows": rows,
        "reproduce_command": report.reproduce_command,
    }
    if getattr(report, "reality_check", None) is not None:
        rc = report.reality_check
        payload["reality_check"] = {
            "evaluated": rc.evaluated,
            "skip_reason": rc.skip_reason,
            "alignment_rule": rc.alignment_rule,
            "n_candidates": rc.n_candidates,
            "n_obs_aligned": rc.n_obs_aligned,
            "best_file": rc.best_file,
            "best_mean": _num(rc.best_mean),
            "rc_p": _num(rc.rc_p),
            "spa_p": _num(rc.spa_p),
            "n_boot": rc.n_boot,
            "seed": rc.seed,
        }
    return payload

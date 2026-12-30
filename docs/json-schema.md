# Parapix JSON Output Schema (`schema_version` `"1.0"`)

All four CLI front doors (`check`, `review`, `batch`, `watch`) accept `--json`.

- `check`, `review`, and `batch` emit **one** pretty-printed JSON object to `stdout`.
- `watch --json` emits **JSON Lines (JSONL)** — one compact JSON object per line to `stdout`:
  - `watch --once --json` emits one JSON line (`"event": "initial"`).
  - Continuous `watch --json` emits one JSON line for the initial evaluation and one JSON line whenever `plain_state` or `pass_fail` changes (`"event": "verdict_changed"`).
- In `--json` mode, no plain-text prose is written to `stdout`. Any diagnostics (such as `watch` mode detection, unchanged heartbeats, or errors) are written to `stderr`.
- Non-finite floats (`NaN`, `Inf`, `-Inf`) are serialized as `null`.

## Common top-level fields

| Field | Type | Description |
|-------|------|-------------|
| `schema_version` | `string` | Always `"1.0"` for this schema. |
| `command` | `string` | `"check"`, `"review"`, `"batch"`, or `"watch"`. |
| `parapix_version` | `string` | Installed Parapix package version (e.g. `"0.9.1"`). |
| `plain_state` | `string \| null` | `"STRONG"`, `"PROMISING"`, `"NO_EVIDENCE"`, `"UNDERPOWERED"`, `"INSUFFICIENT_DATA"`, or `null` (top-level `batch`, where each entry in `rows` has its own `plain_state`). |
| `pass_fail` | `string \| null` | `"PASS"`, `"FAIL"`, or `null` (top-level `batch`). |
| `corrected_p` | `number \| null` | Multiple-testing corrected p-value (or BH q-value in `--correction bh` mode), or `null` when non-finite / `batch` top-level. |
| `alpha` | `number` | Significance level in `(0, 1)`. |
| `n_obs` / `n_trades` | `integer \| null` | `n_obs` for `check` and `watch` (`check` mode); `n_trades` for `review` and `watch` (`review` mode); `null` at `batch` top-level (per-file `n_obs` is in `rows[]`). |
| `warnings` | `string[]` | Non-gating warnings (e.g. autocorrelation, zero fraction, small-N sample-V). |
| `reasons` | `string[]` | Reasons for `FAIL` or state caps. |
| `declaration` | `object` | Trial / search-space declaration (`trials`, `search_space`, `metric`, `minimum_effect`) for `check`/`batch`/`watch`, or computed test counts (`type: "computed"`, `overall_tests`, `segment_tests`, `bleed_tests`, `total_tests`, `search_space`) for `review`. |
| `reproduce_command` | `string` | Non-interactive CLI command to reproduce the evaluation. |

## Command-specific fields

- **`check`**: adds `file`, `metric`, `p_raw`, `p_method`, `estimate`, `ci_low`, `ci_high`, `ci_level`, `mde`, `prereg_hash`, `run_id`.
- **`review`**: adds `file`, `p_raw`, `mean_pnl`, `total_pnl`, `win_rate`, `correction` (`"bonferroni"` or `"bh"`), `correction_note`, `q_value` (when `correction == "bh"`), `skipped_families[]`, `segments[]`, and `segment_tables` (`tested`, `insufficient_data`, `where_evidence_is`, `where_you_bleed`, `do_not_build_rules`).
- **`batch`**: adds `folder`, `metric`, `correction` (`"bonferroni"` or `"bh"`), `correction_note`, `evaluated_count`, `counts`, `rows[]` (each row has `file`, `n_obs`, `plain_state`, `pass_fail`, `corrected_p`, optional `q_value` in `bh` mode, `warnings_count`, `error`), and optional `reality_check` (present when `--reality-check` is passed: `evaluated`, `skip_reason`, `alignment_rule`, `n_candidates`, `n_obs_aligned`, `best_file`, `best_mean`, `rc_p`, `spa_p`, `n_boot`, `seed`).
- **`watch`**: adds `event` (`"initial"` or `"verdict_changed"`), `timestamp` (UTC ISO-8601), `mode` (`"check"` or `"review"`), `file`, and on `"verdict_changed"` events `previous_state` and `previous_pass_fail`.

## Example payloads (from actual runs)

### `parapix check examples/sample-data/returns.csv --trials 5 --search-space "5 MA windows" --yes --json`

```json
{
  "schema_version": "1.0",
  "command": "check",
  "parapix_version": "0.9.1",
  "file": "examples/sample-data/returns.csv",
  "metric": "sharpe",
  "plain_state": "STRONG",
  "pass_fail": "PASS",
  "corrected_p": 0.0,
  "p_raw": null,
  "p_method": "deflated_sharpe",
  "alpha": 0.05,
  "n_obs": 300,
  "estimate": 1.1015712332492424,
  "ci_low": 0.9720234838682372,
  "ci_high": 1.2594232428270615,
  "ci_level": 0.95,
  "mde": 0.17180983636719518,
  "prereg_hash": "c06f0ef48c871403ce86d3c6764a8680b22c09930638c291c4d8445cfc18c453",
  "run_id": "returns-20261230T065132Z",
  "warnings": [],
  "reasons": [],
  "declaration": {
    "trials": 5,
    "search_space": "5 MA windows",
    "metric": "sharpe",
    "minimum_effect": 0.05,
    "column": 0
  },
  "reproduce_command": "parapix check examples/sample-data/returns.csv --trials 5 --search-space '5 MA windows' --minimum-effect 0.05 --alpha 0.05 --metric sharpe --column 0 --yes"
}
```

### `parapix batch examples/sample-data/candidates --trials 4 --search-space "4 candidate strategies" --minimum-effect 0.2 --yes --json`

```json
{
  "schema_version": "1.0",
  "command": "batch",
  "parapix_version": "0.9.1",
  "folder": "examples/sample-data/candidates",
  "metric": "sharpe",
  "plain_state": null,
  "pass_fail": null,
  "corrected_p": null,
  "alpha": 0.05,
  "n_obs": null,
  "correction": "bonferroni",
  "correction_note": "Bonferroni controls the Family-Wise Error Rate (FWER) across all tested hypotheses.",
  "warnings": [],
  "reasons": [],
  "declaration": {
    "trials": 4,
    "search_space": "4 candidate strategies",
    "metric": "sharpe",
    "minimum_effect": 0.2
  },
  "evaluated_count": 3,
  "counts": {
    "STRONG": 1,
    "PROMISING": 0,
    "UNDERPOWERED": 1,
    "NO_EVIDENCE": 1,
    "INSUFFICIENT_DATA": 0,
    "ERROR": 1
  },
  "rows": [
    {
      "file": "strat_a.csv",
      "n_obs": 200,
      "plain_state": "STRONG",
      "pass_fail": "PASS",
      "corrected_p": 0.0,
      "warnings_count": 0,
      "error": null
    },
    {
      "file": "strat_c.csv",
      "n_obs": 35,
      "plain_state": "UNDERPOWERED",
      "pass_fail": "FAIL",
      "corrected_p": 0.9159050059672191,
      "warnings_count": 0,
      "error": null
    },
    {
      "file": "strat_b.csv",
      "n_obs": 200,
      "plain_state": "NO_EVIDENCE",
      "pass_fail": "FAIL",
      "corrected_p": 0.9865563804098079,
      "warnings_count": 0,
      "error": null
    },
    {
      "file": "broken.csv",
      "n_obs": null,
      "plain_state": "ERROR",
      "pass_fail": null,
      "corrected_p": null,
      "warnings_count": null,
      "error": "broken.csv: no column is numeric in every row"
    }
  ],
  "reproduce_command": "parapix batch examples/sample-data/candidates --trials 4 --search-space '4 candidate strategies' --minimum-effect 0.2 --alpha 0.05 --metric sharpe --yes"
}
```

### `parapix watch examples/sample-data/candidates/strat_a.csv --once --trials 4 --search-space "4 candidate strategies" --yes --json`

```json
{"schema_version":"1.0","command":"watch","parapix_version":"0.9.1","timestamp":"2026-12-30T06:51:35Z","mode":"check","metric":"sharpe","file":"examples/sample-data/candidates/strat_a.csv","plain_state":"STRONG","pass_fail":"PASS","corrected_p":0.0,"alpha":0.05,"n_obs":200,"warnings":[],"reasons":[],"declaration":{"trials":4,"search_space":"4 candidate strategies","metric":"sharpe","minimum_effect":0.05},"reproduce_command":"parapix watch examples/sample-data/candidates/strat_a.csv --mode check --metric sharpe --trials 4 --search-space '4 candidate strategies' --minimum-effect 0.05 --alpha 0.05 --once --yes","event":"initial"}
```

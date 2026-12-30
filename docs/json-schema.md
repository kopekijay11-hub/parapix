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
| `parapix_version` | `string` | Installed Parapix package version (e.g. `"0.8.0"`). |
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

### `parapix check returns.csv --trials 5 --search-space "5 MA windows" --yes --json`

```json
{
  "schema_version": "1.0",
  "command": "check",
  "parapix_version": "0.8.0",
  "file": "returns.csv",
  "metric": "sharpe",
  "plain_state": "STRONG",
  "pass_fail": "PASS",
  "corrected_p": 6.050715484207103e-14,
  "p_raw": null,
  "p_method": "deflated_sharpe",
  "alpha": 0.05,
  "n_obs": 120,
  "estimate": 0.8927404834148708,
  "ci_low": 0.6791194935712829,
  "ci_high": 1.1644700611559884,
  "ci_level": 0.95,
  "mde": 0.2993362213450678,
  "prereg_hash": "0b389ba79c3e2e88c3fae63ad390733c4a1cd994fbb883bed418211417aaeaf7",
  "run_id": "returns-20261230T033045Z",
  "warnings": [],
  "reasons": [],
  "declaration": {
    "trials": 5,
    "search_space": "5 MA windows",
    "metric": "sharpe",
    "minimum_effect": 0.05,
    "column": 0
  },
  "reproduce_command": "parapix check returns.csv --trials 5 --search-space '5 MA windows' --minimum-effect 0.05 --alpha 0.05 --metric sharpe --column 0 --yes"
}
```

### `parapix batch batch_dir --trials 2 --search-space "2 strategies" --yes --json`

```json
{
  "schema_version": "1.0",
  "command": "batch",
  "parapix_version": "0.8.0",
  "folder": "batch_dir",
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
    "trials": 2,
    "search_space": "2 strategies",
    "metric": "sharpe",
    "minimum_effect": 0.05
  },
  "evaluated_count": 2,
  "counts": {
    "STRONG": 1,
    "PROMISING": 0,
    "UNDERPOWERED": 1,
    "NO_EVIDENCE": 0,
    "INSUFFICIENT_DATA": 0,
    "ERROR": 0
  },
  "rows": [
    {
      "file": "alpha.csv",
      "n_obs": 120,
      "plain_state": "STRONG",
      "pass_fail": "PASS",
      "corrected_p": 1.1102230246251565e-15,
      "warnings_count": 0,
      "error": null
    },
    {
      "file": "noise.csv",
      "n_obs": 120,
      "plain_state": "UNDERPOWERED",
      "pass_fail": "FAIL",
      "corrected_p": 0.8020672920649876,
      "warnings_count": 0,
      "error": null
    }
  ],
  "reproduce_command": "parapix batch batch_dir --trials 2 --search-space '2 strategies' --minimum-effect 0.05 --alpha 0.05 --metric sharpe --yes"
}
```

### `parapix watch returns.csv --once --trials 2 --search-space "2 variants" --yes --json`

```json
{"schema_version":"1.0","command":"watch","parapix_version":"0.8.0","timestamp":"2026-12-30T03:30:49Z","mode":"check","metric":"sharpe","file":"returns.csv","plain_state":"STRONG","pass_fail":"PASS","corrected_p":1.1102230246251565e-15,"alpha":0.05,"n_obs":120,"warnings":[],"reasons":[],"declaration":{"trials":2,"search_space":"2 variants","metric":"sharpe","minimum_effect":0.05},"reproduce_command":"parapix watch returns.csv --mode check --metric sharpe --trials 2 --search-space '2 variants' --minimum-effect 0.05 --alpha 0.05 --once --yes","event":"initial"}
```

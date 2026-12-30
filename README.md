Parapix — `parapix check returns.csv` asks whether a strategy's edge is real or noise; `parapix review trades.csv` audits your trade history. A toolkit for testing the statistical significance of trading strategy returns. It provides block-bootstrap confidence intervals for mean and Sharpe ratio (with iid and dependent data), a permutation test for the null of zero skill, and the Deflated Sharpe Ratio (DSR) for multiple-testing correction.

[![PyPI version](https://img.shields.io/pypi/v/parapix.svg)](https://pypi.org/project/parapix/)

## Install

```
pip install parapix
```

Requires Python >= 3.12.

## Quick start (no code)

```
pip install parapix
parapix check returns.csv
```

CSV format: one row per period, an optional header row, and the chosen column holds per-period returns as decimals (`0.01` means 1%).

The wizard reads the CSV, asks a few plain-English questions (how many strategy variants you tried, what search you did, the smallest effect that would matter), and prints a plain verdict plus the full report. Every question can also be answered with a flag for scripts: `parapix check --help` lists them.

Sample session (verbatim from an actual run on a 300-row synthetic returns file):

```
Using column 0 ('returns'): the first column that is numeric in every row.
How many strategy variants did you try before picking this one?
Count everything, including the ones that failed.
Number of variants tried: 3
Describe the search you did: which strategies, parameters, or ideas you compared.
This is recorded with the verdict (empty caps a STRONG result at PROMISING).
Search space (one line): 3 moving-average windows
Smallest effect that would matter to you, in per-period Sharpe.
Press Enter to accept the suggested default 0.05.
Minimum effect [0.05]: 

Parapix check: returns.csv

Plain verdict: STRONG - the evidence for a real edge is strong
PASS/FAIL: PASS
Reasons:
  - (none)
Warnings:
  - (none)

# Verdict: STRONG

State is a plain-language reading of evidence strength; PASS/FAIL is the prereg-gated conjunction, and the two can disagree.

- State: STRONG
- Verdict (PASS/FAIL): PASS
- prereg_hash: a7f422a07d3efd97a2600768f05031a6d6029a59c8792c21bfa487e5d6f83b0b
- git_sha: None
- threshold_version: 1.2.0
- warnings: []

Threshold table (PLAIN_VERDICT_VERSION=1.2.0):
- INSUFFICIENT_N_OBS_MIN = 30 (n_obs < 30 -> INSUFFICIENT_DATA)
- STRONG: corrected_p <= 0.2 * alpha
- PROMISING: 0.2 * alpha < corrected_p <= alpha
- NO_EVIDENCE: corrected_p > alpha
- MDE_POWER = 0.8 (minimum detectable effect at power 0.80; mean path at alpha/n_candidates_tried, Sharpe path at alpha, on the estimate scale, conditional on observed volatility)
- UNDERPOWERED: corrected_p > alpha and mde > prereg.minimum_effect and prereg.minimum_effect > 0
- INSUFFICIENT_DATA also if sample-V small-N warning present

## Reasons
- (none)

## Details
- estimate: 1.0779454410608384
- ci_low: 0.9483986221780197
- ci_high: 1.2221936824168023
- ci_level: 0.95
- n_obs: 300
- corrected_p: 0.0
- mde: 0.17921310313025515
- p_method: deflated_sharpe
- p_raw: None
- sr_raw: 1.1272643984780277
- sr0: 0.04931895741718929
- dsr: 1.0
- ci_raw_low: 0.997717579595209
- ci_raw_high: 1.2715126398339915
- trial_sr_std: 0.05783149319662402
- trial_sr_rule: null_theoretical
- skew: 0.0883144365731161
- kurtosis: 3.054915110904961
- warnings: ()
- data_fingerprint: 5eab99a2390665e1a73bb95343f10b517ff46f6feb5c65e30c8092c03ef2b985
- parapix_version: 0.7.1
- prereg.alpha: 0.05
- prereg.minimum_effect: 0.05

Recorded settings (what went into the preregistration):
  run_id: returns-20261229T213545Z
  created_utc: 2026-12-29T21:35:45Z
  metric: sharpe
  column: 0
  alpha: 0.05 (default; pass --alpha to change)
  minimum_effect: 0.05 (suggested default accepted with Enter)
  trials: 3 (used as n_trials and n_candidates_tried; answered at the prompt)
  search_space: '3 moving-average windows' (answered at the prompt)
  seeds: data=20261216, permutation=20261217, split=20261218 (fixed defaults)
  bars: ci_level=0.95
  code_version: parapix_version='0.7.1', git_sha=None, dirty=None (git sha and dirty are not determinable from an installed package)
  n_boot: 1999

Reproduce this run non-interactively:
  parapix check returns.csv --trials 3 --search-space '3 moving-average windows' --minimum-effect 0.05 --alpha 0.05 --metric sharpe --column 0 --yes
```

The last line of every run is the exact non-interactive command that reproduces it.

## Review your trade history

```
parapix review trades.csv
```

Review reports evidence about your past trades, and which improvements the data supports — it never recommends picks, entries, or future trades. Parapix stays the referee.

The trade log is a CSV with a header row, one row per trade. The pnl column is required and is auto-detected from `pnl`, `profit`, `pl` or `net` (a missing or ambiguous pnl column is a plain-English error, exit 2, no traceback); pass `--pnl-column NAME` to name it yourself. Symbol (`symbol`/`ticker`/`instrument`), direction (`direction`/`side`/`type`), entry time (`entry_time`/`open_time`/`time`/`date`) and exit time (`exit_time`/`close_time`) columns are auto-detected when present (`--symbol-column`, `--direction-column`, `--time-column`, `--exit-time-column` override), and the chosen columns are stated in the output. Optional columns that are absent are not silent: those segment families are listed as skipped.

Segment families, where the columns support them: symbol, direction, entry hour-of-day (0-23, times taken as given — timezone as-given, no conversion), weekday, and holding-time bucket (`<1h`, `1-4h`, `4-24h`, `>24h`, only when both entry and exit time columns exist). Segments with fewer than 10 trades are listed as `INSUFFICIENT_DATA` and are never tested or ranked. Every tested segment reports n, mean pnl, total pnl, win rate, corrected p and a plain state.

The overall verdict comes first (plain verdict, PASS/FAIL and warnings, as with `check`), from an auto-built preregistration: `trials = 1 + total segments tested`, with the segment search declared in `search_space`. Review never prompts for trials or a search space — the count is computed. The Bonferroni correction covers the overall test, every positive-side segment test, and every negative-side (bleed, sign-flipped) test, and the total is printed. One plain limit: undeclared searching before this review (strategies you tried to produce these trades) is NOT corrected for here — only the segment search computed in the review is. Exit 0 on a completed review regardless of verdict; exit 2 on input errors.

Sample session (verbatim from an actual run on a 160-trade synthetic log with a planted symbol edge; run `parapix review trades.csv --help` for flags):

```
Parapix review: trades.csv
This review reports evidence about your past trades; it does not recommend picks, entries, or future trades.

Columns used:
  pnl column: 1 ('pnl') — auto-detected by name
  symbol column: 0 ('symbol') — auto-detected by name
  direction column: (none found)
  entry time column: (none found)
  exit time column: (none found)

Plain verdict: STRONG - the evidence for a real edge is strong
PASS/FAIL: PASS
Reasons:
  - (none)
Warnings:
  - (none)

(a) Overall verdict
  Trades reviewed: n=160, mean pnl=4.92216, total pnl=787.546, win rate=0.7, corrected p=0.00030000000000000003 (raw p=0.0001), trials=3, alpha=0.05.
  Bonferroni correction: 1 overall test + 2 segment test(s) + 0 bleed (negative-side, sign-flipped) test(s) = 3 tests in total; every corrected p multiplies its raw p by 3.
  Computed count: this review computed and tested 2 segment(s) on the positive side and 0 on the negative (bleed) side, 2 segment-side tests in all, and that computed count is the correction above.
  Undeclared searching before this review (strategies you tried to produce these trades) is NOT corrected for here — only the segment search computed above is corrected for.
  search_space: 'auto: review of trades.csv: 1 overall test + 2 segment test(s) + 0 bleed (negative-side) test(s) = 3 test(s) in the Bonferroni correction; segment families searched: symbol (2 segment(s))'
  run_id: trades-review-20261223T221137Z
  n_perm: 9999

Skipped segment families:
  - direction segments: skipped — no direction column was found (looked for direction, side or type; pass --direction-column NAME to use one)
  - entry hour-of-day segments: skipped — no entry time column was found (looked for entry_time, open_time, time or date; pass --time-column NAME to use one)
  - weekday segments: skipped — no entry time column was found (pass --time-column NAME to use one)
  - holding-time segments (<1h, 1-4h, 4-24h, >24h): skipped — both an entry time column and an exit time column are needed (looked for exit_time or close_time; pass --exit-time-column NAME to use one)

Every tested segment (n >= 10; smaller segments are listed separately below):
  - symbol=EDGE: n=80, mean pnl=8.37437, total pnl=669.95, win rate=0.825, raw p=0.0001, corrected p=0.00030000000000000003, plain state=STRONG
  - symbol=FLAT: n=80, mean pnl=1.46995, total pnl=117.596, win rate=0.575, raw p=0.0946, corrected p=0.2838, plain state=NO_EVIDENCE

Segments with too few trades (INSUFFICIENT_DATA — never tested, never ranked):
  - (none)

(b) Where the evidence is
  Segments whose corrected p <= alpha, ranked by corrected p:
  - symbol=EDGE: n=80, mean pnl=8.37437, total pnl=669.95, win rate=0.825, raw p=0.0001, corrected p=0.00030000000000000003, plain state=STRONG

(c) Where you bleed
  Negative-mean segments with at least 10 trades, ranked by total loss (largest loss first); 'supported' means the negative-side corrected p (sign-flipped pnl, counted in the same Bonferroni total) is <= alpha:
  No negative-mean segment with at least 10 trades was found.

(d) Do not build rules on these
  Best-looking (positive-mean) segments that do NOT survive correction, ranked by mean pnl (best-looking first):
  - symbol=FLAT: n=80 (n=80), mean pnl=1.46995, total pnl=117.596, win rate=0.575, corrected p=0.2838 — does not survive correction; do not build a rule on this segment

(e) Reproduce this run non-interactively:
  parapix review trades.csv --pnl-column pnl --symbol-column symbol --alpha 0.05 --yes
```

The sections after the overall verdict are: (b) "Where the evidence is" — segments whose corrected p <= alpha; (c) "Where you bleed" — negative-mean segments ranked by total loss, each labelled supported (negative-side corrected p <= alpha, sign-flipped, counted in the same Bonferroni total) or not distinguishable from noise; (d) "Do not build rules on these" — best-looking segments that do not survive correction; (e) the reproduce line with all flags.

## Batch: grade a folder

`parapix batch <folder>` evaluates every `*.csv` in a folder (non-recursive, sorted by name) through the same evaluation as `parapix check`, declares trials once for the batch, ranks the results by plain evidence state and corrected p-value, and continues past individual file failures. Parapix judges what it is fed; it never searches for or recommends picks.

Sample session (verbatim from an actual run):

```
$ parapix batch candidates --trials 4 --search-space "4 candidate strategies" --minimum-effect 0.2 --yes
Parapix batch: /tmp/tmpoajr78sb/candidates
Metric: sharpe | alpha: 0.05 | minimum_effect: 0.2
Trials declared once for the batch: 4 (search_space='4 candidate strategies'); per-file searching beyond this declaration is not corrected for.

file         n_obs  state         PASS/FAIL  corrected_p  warnings
-----------  -----  ------------  ---------  -----------  --------
strat_a.csv  200    STRONG        PASS       0            0       
strat_c.csv  35     UNDERPOWERED  FAIL       0.99703      0       
strat_b.csv  200    NO_EVIDENCE   FAIL       0.99745      0       
broken.csv   -      ERROR         -          -            -         error: broken.csv: no column is numeric in every row

Summary by state (4 total): STRONG: 1, PROMISING: 0, UNDERPOWERED: 1, NO_EVIDENCE: 1, INSUFFICIENT_DATA: 0, ERROR: 1

Reproduce this run non-interactively:
  parapix batch /tmp/tmpoajr78sb/candidates --trials 4 --search-space '4 candidate strategies' --minimum-effect 0.2 --alpha 0.05 --metric sharpe --yes
```

## Reality Check (White RC & Hansen SPA)

`parapix batch <folder> --reality-check` runs a joint best-of-N test across the folder's aligned return series using **White's (2000) Reality Check** and **Hansen's (2005) Superior Predictive Ability (SPA)** test with **Politis & Romano (1994) stationary bootstrap** resampling (available directly via `parapix.reality_check` / `RealityCheckResult`). Return series are aligned by common length truncation (first N observations across valid files); if fewer than 2 valid series or fewer than 10 aligned observations are available, the joint test prints a plain skip message and the batch still succeeds.

Sample session (verbatim from an actual run on 4 null noise candidates):

```
$ parapix batch null_candidates --trials 4 --search-space "4 noise candidates" --reality-check --yes
Parapix batch: /tmp/tmps_1rmonj/null_candidates
Metric: sharpe | alpha: 0.05 | minimum_effect: 0.05
Trials declared once for the batch: 4 (search_space='4 noise candidates'); per-file searching beyond this declaration is not corrected for.

file        n_obs  state         PASS/FAIL  corrected_p  warnings
----------  -----  ------------  ---------  -----------  --------
cand_0.csv  250    UNDERPOWERED  FAIL       0.719581     0       
cand_3.csv  250    UNDERPOWERED  FAIL       0.878662     0       
cand_1.csv  250    UNDERPOWERED  FAIL       0.899839     0       
cand_2.csv  250    UNDERPOWERED  FAIL       0.902944     0       

Summary by state (4 total): STRONG: 0, PROMISING: 0, UNDERPOWERED: 4, NO_EVIDENCE: 0, INSUFFICIENT_DATA: 0, ERROR: 0

Joint Reality Check / SPA (best-of-N across aligned folder returns):
  alignment: common length truncation to first 250 observations (4 candidates)
  best candidate: cand_0.csv (mean=0.00028022)
  White's Reality Check p = 0.790895 | Hansen's SPA p = 0.782391 (n_boot=1999, seed=20261217)
  plain meaning: joint test does NOT reject the null at alpha=0.05: the best-of-4 result is consistent with data-snooping luck

Reproduce this run non-interactively:
  parapix batch /tmp/tmps_1rmonj/null_candidates --trials 4 --search-space '4 noise candidates' --minimum-effect 0.05 --alpha 0.05 --metric sharpe --reality-check --yes
```

## Stamping: hash & optional OpenTimestamps

`parapix stamp <file>` computes the SHA-256 digest of `<file>` and writes `<file>.stamp.json` containing `{file, sha256, utc, parapix_version}`. `parapix stamp <file> --verify` recomputes the digest and reports plainly whether `<file>` matches its stamp. Network is **never** touched by default; passing `--ots` explicitly submits the raw 32-byte digest to an OpenTimestamps calendar via stdlib HTTPS and writes `<file>.ots` (if the calendar request fails, the failure is reported and `<file>.stamp.json` is still written).

Sample session (verbatim from an actual run):

```
$ parapix stamp prereg.json
Stamped: /tmp/tmps_1rmonj/prereg.json
  stamp_file: /tmp/tmps_1rmonj/prereg.json.stamp.json
  sha256: b4ff704e2db5622bbfc1926ee84ef2478299789d700ef0191283d4e8b596c6ac
  utc: 2026-12-30T05:25:04Z
  parapix_version: 0.9.0

$ parapix stamp prereg.json --verify
VERIFIED: /tmp/tmps_1rmonj/prereg.json matches /tmp/tmps_1rmonj/prereg.json.stamp.json (sha256: b4ff704e2db5622bbfc1926ee84ef2478299789d700ef0191283d4e8b596c6ac, stamped: 2026-12-30T05:25:04Z)
```

## Watch: re-grade as data lands

`parapix watch <file>` polls a CSV file's `mtime` and `size` every `--interval` seconds (default `60`, minimum `5`) using stdlib polling — no daemonizing, no background service, no network. It auto-detects `review` (when a `pnl` header column is present) or `check` unless `--mode` is given, supports `--metric {sharpe,mean}` in `check` mode (default `sharpe`; passing `--metric` in `review` mode is a plain error with exit code 2), prints the full verdict summary on the first run, and prints a timestamped line on re-checks only when the plain verdict state or `PASS/FAIL` changes (or a quiet heartbeat stating the metric unless `--quiet`). Use `--once` for a single evaluation. Parapix judges what it is fed; it never searches for or recommends picks.

Sample session (verbatim from an actual `--once` run):

```
$ parapix watch strat_a.csv --once --trials 4 --search-space "4 candidate strategies" --yes
Mode: check (auto-detected: check (no pnl column in header))
Parapix watch (check): /tmp/tmpoajr78sb/candidates/strat_a.csv
Plain verdict: STRONG - the evidence for a real edge is strong
PASS/FAIL: PASS
Reasons:
  - (none)
Warnings:
  - (none)

# Verdict: STRONG

State is a plain-language reading of evidence strength; PASS/FAIL is the prereg-gated conjunction, and the two can disagree.

- State: STRONG
- Verdict (PASS/FAIL): PASS
- prereg_hash: 197024d0669acb41cad16741c62a03e51c18df2dddb247257f56449b20611863
- git_sha: None
- threshold_version: 1.2.0
- warnings: []
```

## JSON output (`--json`)

All four CLI front doors (`check`, `review`, `batch`, `watch`) support `--json` for machine-readable output (`schema_version` `"1.0"`). `check`, `review`, and `batch` emit one JSON object to `stdout`; `watch --json` emits JSONL (one JSON object per line for `--once` and each verdict change). Diagnostics go to `stderr` so `stdout` stays pure JSON. See [docs/json-schema.md](docs/json-schema.md) for the full schema and all command examples.

Sample payload (verbatim from `parapix check returns.csv --trials 5 --search-space "5 MA windows" --yes --json`):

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

## Choosing a multiple-testing correction (`--correction`)

`parapix review` and `parapix batch` accept `--correction {bonferroni,bh}` (default `bonferroni`; `check` and `watch` are single-test paths and are unchanged):

- **`bonferroni` (default)**: controls the **Family-Wise Error Rate (FWER)** — the probability of making even one false discovery across the whole family of tests. Conservative; best when any single false positive is costly.
- **`bh` (Benjamini-Hochberg, 1995)**: controls the **False Discovery Rate (FDR)** — the expected proportion of false discoveries among rejected hypotheses — and **does not** control FWER. Reports `q`-values (via `parapix.fdr.bh_qvalues`) and applies the plain-verdict state thresholds (`STRONG <= 0.2 * alpha`, `PROMISING <= alpha`) to `q`. Best for exploratory screening across many segments (`review`) or many files (`batch`) where you can tolerate a bounded fraction of false leads.

## v0.1 validation bars

Every number below comes from a bound artifact with its settings recorded.

| Bar | Target | Measured | Settings (bound artifact) |
|-----|--------|----------|---------------------------|
| False-positive rate, iid null, nominal 0.05 — DSR | within 2 SE of nominal | **0.05035** | n_series=20000, n_obs=1000, sigma=0.01, master_seed=20261125, Phase B rider artifact: `results/selfvalidation_phaseb_20261126T061103Z.json` |
| False-positive rate, iid null, nominal 0.05 — permutation test | within 2 SE of nominal | **0.0575** | n_series=2000, n_obs=1000, n_perm=999, iid, WO-002 artifact: `results/selfvalidation_20261125T081205Z.json` |
| CI coverage, iid, nominal 0.95 | >= 0.93 | **0.940–0.9485** (across all five methods) | n_series=2000, n_obs=1000, sigma=0.01, phi=0.3, n_boot=999, master_seed=20261125, artifact: same as above |
| Power floor: true Sharpe 0.5 at n_obs=1000 | PASSes at >= 0.99 | **1.000** | Power curve artifact: `results/selfvalidation_phaseb_power_20261126T064743Z.json` |
| Minimum detectable effect (MDE) | — | **0.10** (smallest grid SR with PASS >= 0.80) | iid, N=1, CI-rejection power (PASS fraction averaged across percentile, bootstrap-SE normal, studentized, BCa-block, HAC delta-method), n_obs=1000, sigma=0.01, n_series=1000 per grid point, SR grid {0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50}, level=0.95, n_boot=999, master_seed=20261126 |

**Documented limitation (not a bar):** CI coverage under AR(1) phi=0.3 dependence is 0.92–0.93 at nominal 0.95 across all five methods (Phase B artifact, same as above). This is an expected limitation of block bootstrap with automatic block length at this n_obs; not a library defect. WO-015 extends this: Sharpe CI coverage under volatility clustering measured **0.8915** at nominal 0.95 (below the AR(1) range; see WO-015 section), while under Student-t df=4/df=5 it measured 0.9465/0.9430. The permutation FPR under volatility clustering measured 0.0440 at nominal 0.05 — calibrated, because clustering in magnitudes does not make signs dependent (WO-015 bound artifact `results/selfvalidation_wo015_20261216T002646Z.json`).

## Power curve detail

CI-rejection power: PASS fraction per grid point, averaged across the five CI methods (percentile, bootstrap-SE normal, studentized, BCa-block, HAC delta-method):

| True Sharpe | PASS fraction |
|-------------|---------------|
| 0.00 | 0.0502 |
| 0.05 | 0.3642 |
| 0.10 | 0.8846 |
| 0.15 | 0.9986 |
| 0.20 | 1.0000 |
| 0.30 | 1.0000 |
| 0.50 | 1.0000 |

Monotone non-decreasing ✓. Size at SR 0.00 = 0.0502 (within 2 SE of 0.05) ✓. Power at SR 0.50 = 1.000 (>= 0.99) ✓. MDE = 0.10.

The power-floor bar itself rests on the WO-003 positive control (evaluate_sharpe, true SR 0.5, PASS 1.000).

## Scope

Parapix tests statistical significance, not backtest correctness; it cannot detect lookahead bias, survivorship bias, unrealistic fills, or omitted costs. Returns must be per-period (the Sharpe Parapix computes is per-period, not annualized), and any trial Sharpes supplied must be on the same per-period scale.

## Known gaps

- Timing permutation (circular shift of signal vs returns)
- Block sign-flip / wild bootstrap
- Walk-forward splitter (cut for v0.1)
- The autocorrelation warning can also fire on volatility-clustered returns with no serial correlation; it flags dependence the tests were not calibrated under, not proof of autocorrelation.
- Absence of the autocorrelation warning does not rule out clustering problems: Sharpe CI coverage under volatility clustering measured 0.8915 at nominal 0.95 (WO-015 bound artifact `results/selfvalidation_wo015_20261216T002646Z.json`).

## Deflated Sharpe Ratio (WO-003)

The Deflated Sharpe Ratio (DSR) corrects for two sources of performance inflation: selection bias across multiple trials and non-Normality of returns. It is a Probabilistic Sharpe Ratio (PSR) whose benchmark is SR₀, the expected maximum Sharpe of N independent zero-skill trials:

    SR₀ = √V · ((1 − γ_E) · Φ⁻¹(1 − 1/N) + γ_E · Φ⁻¹(1 − 1/(N·e)))
    DSR  = Φ((SR − SR₀) · √(n−1) / √(1 − γ₃·SR + ((γ₄−1)/4)·SR²))

where V is the variance across trials of estimated per-period Sharpes, γ_E ≈ 0.5772 is the Euler-Mascheroni constant, γ₃ is skewness, γ₄ is raw kurtosis (3 for a Normal), and n is the number of return observations.

Assumptions, plainly stated:
- Trials are independent draws from a common distribution. Correlated trials (e.g. a grid search over a smooth parameter surface) violate this; the effective N is smaller than the raw count. The rho=0.3 arm in the DSR calibration rider read 0.0081 vs the 0.05 nominal (WO-003 bound artifact) — correlated trials deflate **less** than independence implies, with the effective-N caveat.
- Returns are iid. The analytic SE understates the true SE under autocorrelation: at AR(1) φ=0.3 the variance inflation is ~1.857×, so the SE is understated by ~1.36× (first order). DSR against SR₀ is therefore not a size-calibrated FWER test under dependence.

Sources: Bailey & López de Prado, "The Deflated Sharpe Ratio" (2014), Eq. (1)-(2); Bailey & López de Prado, "The Sharpe Ratio Efficient Frontier" (2012), Eq. (11). Implementation: src/parapix/dsr.py.

## Permutation test assumption

The sign-flip permutation test assumes exchangeability: under the null the returns are symmetric about zero and signs are independent of magnitudes. Symmetric fat tails and volatility clustering did not inflate it in the measured arms; skew breaks the symmetry assumption (see WO-021). WO-015 measured FPRs 0.0520 (t4) / 0.0565 (t5) / 0.0440 (vol_cluster) at nominal 0.05. It is not robust to autocorrelation/dependence of signs. Under serial sign dependence its false-positive rate inflates, because permuting the series destroys the dependence structure the null relies on; a nominal level (e.g. 5%) can therefore be exceeded under dependence (AR(1) phi=0.3 measured 0.111). See src/parapix/permtest.py.

## Conjunction semantics (v0.2)

**Mean path:** The confidence interval is **uncorrected for multiplicity** (n_candidates_tried) and guards effect size; the Bonferroni correction lives entirely in `corrected_p`. A PASS requires both `ci_low > minimum_effect` AND `corrected_p <= alpha`.

**Sharpe path:** The deflation (SR₀ shift) lives entirely in `corrected_p` (via DSR). The CI condition tests the **raw-scale** interval (`ci_raw_low`, `ci_raw_high`) against `minimum_effect`. A PASS requires both `ci_raw_low > minimum_effect` AND `corrected_p <= alpha`. The deflated CI (`ci_low`, `ci_high`) is reported for provenance but does not gate the verdict.

## How to misuse this

- **Peeking before registering:** If you look at results before writing the pre-registration, the n_candidates_tried and n_trials you report are fictitious. The prereg hash binds results to a prereg, but it cannot detect that the prereg was written *after* the fact.
- **Undercounting n_candidates_tried / n_trials:** These are self-reported. If you tried 50 strategies but report 1, the Bonferroni/DSR correction is meaningless. This is the real weak link.
- **Feeding non-exchangeable returns to the permutation test:** The sign-flip test assumes exchangeability under the null. Autocorrelated returns (serially dependent signs) will inflate the false-positive rate. Volatility clustering alone did not inflate it in the WO-015 bound measurement (0.0440 vs 0.05 nominal) because signs remain independent of magnitudes under clustering — do not generalize that to dependent signs.
- **Ignoring the effective-N caveat:** Correlated trials (e.g., a smooth grid search) have an effective N smaller than the raw count. Reporting the raw count overstates the correction.

## API stability statement

**v0.x:** The pre-registration / verdict contracts (PreReg, Results, verdict() return) are the stable core. Other surfaces (bootstrap internals, simulation helpers, self-validation runner) may change without deprecation cycles. All breaking changes are recorded in the CHANGELOG.

Top-level exports (`parapix/__init__.py`), one line each:

- `content_hash(prereg)` — SHA-256 of the `PreReg` canonical JSON (sorted keys, compact separators); the hash that binds results to a preregistration.
- `data_fingerprint(returns)` — SHA-256 over the observation count and the float64 bytes of the returns array; identifies the data without storing it.
- `VerdictState` (`parapix.plain`) — the plain-language states: STRONG, PROMISING, NO_EVIDENCE, UNDERPOWERED, INSUFFICIENT_DATA.
- `VerdictReport` (`parapix.plain`) — dataclass returned by `render_report()`: state, verdict, reasons, prereg_hash, git_sha, warnings, threshold_version, rendered.
- `reality_check(candidates, benchmark=None, ...)` (`parapix.reality`) — White (2000) Reality Check and Hansen (2005) SPA joint test with Politis & Romano (1994) stationary bootstrap.
- `RealityCheckResult` (`parapix.reality`) — frozen dataclass holding `rc_p`, `spa_p`, `rc_stat`, `spa_stat`, `best_index`, `best_mean`, `n_obs`, `n_candidates`, `n_boot`, `block_length`, and `seed`.

## WO-003b Phase B: Sharpe CI Under Dependence — Coverage Reconciliation

### (a) Corrected AR(1) Sharpe coverage (supersedes 0.925 figure)

The previously reported 0.925 AR(1) Sharpe coverage figure was measured against the wrong truth: the generator's `sigma` is the innovation std dev, but `ci_sharpe` computes Sharpe against the marginal std dev. The old truth basis (`true = mu / sigma`) overstated the true Sharpe by ~4.8% at phi=0.3.

Corrected basis: true Sharpe = mu * sqrt(1-phi^2) / sigma (marginal-sd basis). Fix committed in src/parapix/selfvalidate.py (commit 2ee7405: "WO-003b: fix AR(1) Sharpe truth to marginal-sd basis (validation defect)").

Bound artifact: results/selfvalidation_phaseb_20261126T061103Z.json
Settings: n_series=2000, n_obs=1000, sigma=0.01, phi=0.3, n_boot=999, master_seed=20261125, levels={0.80,0.90,0.95,0.99}, runner=tools/run_phase_b.py (commit d6583cb), git_sha=d6583cb, dirty=false.

Results at 0.95 level (sharpe_ar1_mu0.002, true=0.190788):
- percentile: 0.9275, bootstrap-SE normal: 0.9290, HAC delta: 0.9335, BCa-block: 0.9285, studentized: 0.9275
All methods under-cover vs 0.95 nominal under AR(1) dependence — EXPECTED LIMITATION, not a library defect. iid configs cover near nominal (0.941-0.9485 at 0.95).

### (b) Reconciled CI coverage table

Shared-draws design: one bootstrap resample set (n_boot=999) per series; percentile, bootstrap-SE normal, studentized, BCa-block, and HAC delta-method all derived from the same resample set. HAC delta-method is analytic (no resampling). Settings: n_series=2000, n_obs=1000, sigma=0.01, phi=0.3, n_boot=999, master_seed=20261125. Coverage at each level; full per-series data in the bound artifact.

Coverage at 0.95 level (true values: mean_iid=mu, mean_ar1=mu, sharpe_iid=mu/sigma, sharpe_ar1=mu*sqrt(1-phi^2)/sigma):

| arm | true | percentile | bootstrap_se_normal | studentized | bca_block | hac_delta |
|-----|------|------------|---------------------|-------------|-----------|-----------|
| mean_iid_mu0.0 | 0.000000 | 0.9440 | 0.9435 | 0.9415 | 0.9410 | 0.9400 |
| mean_iid_mu0.002 | 0.002000 | 0.9440 | 0.9435 | 0.9415 | 0.9410 | 0.9400 |
| mean_ar1_mu0.0 | 0.000000 | 0.9215 | 0.9225 | 0.9235 | 0.9205 | 0.9300 |
| mean_ar1_mu0.002 | 0.002000 | 0.9215 | 0.9225 | 0.9235 | 0.9205 | 0.9300 |
| sharpe_iid_mu0.0 | 0.000000 | 0.9440 | 0.9450 | 0.9425 | 0.9415 | 0.9405 |
| sharpe_iid_mu0.002 | 0.200000 | 0.9475 | 0.9485 | 0.9425 | 0.9455 | 0.9435 |
| sharpe_ar1_mu0.0 | 0.000000 | 0.9215 | 0.9245 | 0.9245 | 0.9220 | 0.9300 |
| sharpe_ar1_mu0.002 | 0.190788 | 0.9275 | 0.9290 | 0.9275 | 0.9285 | 0.9335 |

Mean interval width at 0.95 (same arm order):
0.001231 / 0.001231 / 0.001678 / 0.001678 / 0.123356 / 0.124579 / 0.160531 / 0.161494

McNemar discordant counts and studentized degenerate-resample fraction (0.0000 for all arms) are in the bound artifact. No LIBRARY DEFECT found; all under-coverage under dependence is classified as EXPECTED LIMITATION.

### (c) DSR small-N warning

DSR calibration rider: iid null + AR(1) null, N=1, n_series=20000, n_obs=1000, sigma=0.01, phi=0.3, trial_sr_std=1/sqrt(n_obs-1), trial_sr_rule=null_theoretical, bound artifact above.

Results (fraction DSR > 0.95 vs prediction):
- iid: 0.05035 (prediction 0.05) — size-calibrated under iid null
- AR(1): 0.11525 (prediction ~0.114) — over-rejects under dependence, consistent with variance inflation ~1.857x at phi=0.3 (SE understated ~1.36x)

Warning: the sample-V estimate requires N>1 and is unstable for small N. The null-theoretical V (1/(n_obs-1)) is the recommended default when N is small; DSR against SR0 is not a size-calibrated FWER test under dependence.

## WO-003c Phase B: Sample-V Over-Deflation

The DSR's trial-variance estimate V can be taken two ways: the **null-theoretical** V = 1/(n_obs−1) (a fixed constant), or the **sample** V = variance across the N trial Sharpes (ddof=1). The sample V is itself an estimate and, at small N, is a noisy, *deflated* estimate of the true trial-SR dispersion. This section measures the finite-sample consequence with a bound simulation.

Settings (bound artifact `results/wo003c_20261126T135642Z.json`, git_sha `cf7d51f`, dirty=false, BOUND): n_obs=1000, sigma=√(1/999)=0.03164, alpha=0.05, DSR>0.95 (z=1.644854), N grid {5,10,20,50,100,250}; R=2,000,000 per independent cell, 200,000 per rho/power cell, 400,000 return-series bridge, 10,000 per pass-fraction cell (n_boot=99, diagnostic); master_seed=20261126; 8 workers, 3.71 h wall. The driver `tools/sim_wo003c.py` calls the library `expected_max_sharpe`/`psr` and never re-derives the DSR (the `psr`/`dsr` linearity identity is asserted at start-up).

### (B1) Library formula pinned + independent re-derivation

`src/parapix/dsr.py` sha256 `d63517b0…`, scipy 1.18.1. `tools/verify_wo003c_b1b2.py` re-implements `expected_max_sharpe`/`psr`/`dsr` from the paper equations in a fresh process (own normal CDF/PPF, no `parapix.dsr` in the re-derivation path) and matches the library to **0.0 (≤1e-6) over 29,408 grid points**.

### (B2) Non-normality / estimated-statistic correction (direct, no dsr call)

Computed by direct threshold/root evaluation (no `dsr`, no Monte Carlo). The exact denominator (1 + ½·SR²) vs the linear (denominator = 1) threshold shifts the exceedance by ≈ **−3.5e-5 abs** at N=250, i.e. **≈0.11% of the per-trial SR std** se=0.03164 — matching the registered 3.8e-5 / 0.12% pin.

### (B3) Independent-trials sweep — sample-V over-deflation

Exceedance P(DSR>0.95) under the iid null; (a) sample-V, (b) null-theoretical, (d) leave-selected-out V; corr = corr(SR_max, sample std).

| N | (a) sample-V | (b) null-theo | (d) leave-out | (a)/(b) | corr(SR_max, std) |
|---|---|---|---|---|---|
| 5 | 0.001147 | 0.011499 | 0.029416 | 0.100 | +0.631 |
| 10 | 0.000490 | 0.006555 | 0.014908 | 0.075 | +0.626 |
| 20 | 0.000608 | 0.004014 | 0.007836 | 0.151 | +0.581 |
| 50 | 0.000795 | 0.002283 | 0.003554 | 0.348 | +0.490 |
| 100 | 0.000788 | 0.001560 | 0.002056 | 0.505 | +0.416 |
| 250 | 0.000661 | 0.000931 | 0.001138 | 0.711 | +0.323 |

(b) reproduces the Phase A closed form. (a)/(b) rises from ~0.08 at N=10 to ~0.71 at N=250: sample-V over-deflation is severe at small N and vanishes by N≈250. Decomposition (b)/(a) = [(b)/(c)]·[(c)/(a)]: the two factors are reported separately — (b)/(a) = 13.4 at N=10 (10.0/6.6/2.9/2.0/1.4 at N=5/20/50/100/250). (a) at N=5 (0.00115) sits marginally above the Phase A band [1e-4,1e-3]; all other (a) cells and the (d) N=10 cell (0.0149) are inside their registered ranges. The mechanism correlation is **higher than Phase A's 0.30–0.45 (N=10) / 0.15–0.25 (N=50) guess** (measured +0.63 / +0.49) but falls with N as predicted — reported as a falsified-high hand estimate, not a defect.

### (A2) Correlated trials (shared factor) — sample-V vs oracle-V

Sample-V exceedance vs the oracle comparator V=(1−rho)sigma² (the wrong benchmark for correlated trials):

| N | rho | sample-V | oracle-V |
|---|---|---|---|
| 10 | 0.3 | 0.00751 | 0.01412 |
| 10 | 0.6 | 0.02422 | 0.02782 |
| 10 | 0.9 | 0.04369 | 0.04378 |
| 50 | 0.3 | 0.00630 | 0.00871 |
| 50 | 0.6 | 0.02235 | 0.02396 |
| 50 | 0.9 | 0.04277 | 0.04284 |

All six sample-V cells are inside their Phase A ranges. For correlated trials the null-theoretical V is the wrong benchmark (oracle-V ≠ sample-V except as rho→1).

### (B5) Power cost and conjunction

DSR-only power (theoretical-V minus sample-V) at the registered SR grid {0.10,0.15,0.20} × N {10,50,100,250} is **saturated at ≈1.0 for both rules (gap ≈0)** at n_obs=1000 — the A3 hand-predictions (0.48/0.94/0.998) are falsified; the power branch of the warning ladder does not fire. The evaluate_sharpe conjunction pass-fraction is likewise 1.000 at N∈{10,50}, SR∈{0.10,0.15,0.20}.

### (B6) Convergence and budget

Return-series bridge: N=10 sample-V exceedance at 2M (0.0004895) vs 400k (0.00055), z=−1.50 — agree within 2σ. Counts/seeds are the registered A6 values; total wall 3.71 h on 8 workers.

### (A4) Floor rule and (A5) warning ladder

A4 floor (paired common-random-number draws, one-sided 99% lower bound on (a)/(b) ≥ 0.5): **floor N = 250** (lwr99 0.680 at N=250; 0.482 at N=100 is below 0.5), gap 150 to the next grid point below. A5 ladder: the floor branch fires → **a warnings entry ships, applying below N=250**; direction: *under sample-V at small N a PASS is conservative and a FAIL is weak evidence.* The power branch does not fire. The `Results.warnings` / `verdict()` pass-through (v0.2, B4) is the channel that carries this caution to callers.
## WO-015 Phase B: validation widening (fat tails + volatility clustering)

Existing generators through the full path, measured against predictions registered before any run (Phase A grade PASS, 2026-12-15; the registered table is embedded verbatim in the bound artifact). Arms: Student-t df=4 (infinite kurtosis), Student-t df=5 (raw kurtosis 9), and vol_cluster at shipped defaults (GARCH(1,1)-form, α=0.08, β=0.90). In all three, `sigma` is the marginal/unconditional sd (`sim.py`), so the Sharpe CI arm (shift mu=0.002) has true SR = 0.2. Settings (bound artifact `results/selfvalidation_wo015_20261216T002646Z.json`, git_sha `f7184a3`, dirty=false, BOUND, wall 14308.4s): n_obs=1000, sigma=0.01, master_seed=20261215 with per-cell disjoint SeedSequence namespaces, permutation n_series=2000 (n_perm=999), DSR n_series=20000 at N=1, Sharpe CI n_series=2000 (n_boot=999, level 0.95). DSR path deviation, disclosed in the artifact: dsr_path = "direct via dsr.py functions, equivalence-tested against evaluate_sharpe (WO-015 amendment 2026-12-15); diagnostic CI not computed in DSR cells" — the equivalence test asserts exact float equality with `evaluate_sharpe(...).dsr` (`tests/test_selfvalidate.py`). NaN DSR count was 0 in every DSR cell.

| Arm × path | Nominal | Registered band | Measured (MCSE) | Hit/miss |
|---|---|---|---|---|
| t4 × permutation FPR | 0.05 | [0.040, 0.060] | 0.0520 (0.00496) | HIT |
| t5 × permutation FPR | 0.05 | [0.040, 0.060] | 0.0565 (0.00516) | HIT |
| vol_cluster × permutation FPR | 0.05 | [0.040, 0.060] | 0.0440 (0.00459) | HIT |
| t4 × DSR (N=1) | 0.05 | [0.035, 0.065] | 0.0481 (0.00151) | HIT |
| t5 × DSR (N=1) | 0.05 | [0.043, 0.057] | 0.0502 (0.00154) | HIT |
| vol_cluster × DSR (N=1) | 0.05 | [0.040, 0.075] | 0.0474 (0.00150) | HIT |
| t5 × Sharpe CI (SR=0.2) | 0.95 | [0.925, 0.955] | 0.9430 (0.00518) | HIT |
| t4 × Sharpe CI (SR=0.2) | 0.95 | [0.80, 0.96] (UNINFORMED) | 0.9465 (0.00503) | HIT |
| vol_cluster × Sharpe CI (SR=0.2) | 0.95 | [0.82, 0.93] | 0.8915 (0.00695) | HIT |

All nine measured values fall inside their registered bands — no misses. Claims, using only the outcome classes registered in Phase A:

- **Permutation, calibrated:** "Under t4/t5/vol_cluster at n_obs=1000 the sign-flip permutation FPR measured 0.0520/0.0565/0.0440 against nominal 0.05 (registered band [0.040, 0.060], n_series=2000, bound artifact as above): calibrated. Symmetric fat tails and volatility clustering do not inflate this test; serial dependence of signs does (AR(1) measured 0.111)."
- **DSR, calibrated:** "DSR at N=1 under t4/t5/vol_cluster measured 0.0481/0.0502/0.0474 vs 0.05 nominal (registered bands [0.035, 0.065]/[0.043, 0.057]/[0.040, 0.075], n_series=20000): calibrated at n_obs=1000 despite raw kurtosis infinite/9/≈4.43. The kurtosis plug-in term is inert at SR≈0 as registered."
- **Sharpe CI under t5, mildly below nominal (hit):** "Sharpe CI coverage under t5 measured 0.9430 at nominal 0.95 — registered band [0.925, 0.955]: inside the band, below nominal. Finite-sample undercoverage of the percentile ratio interval, now measured."
- **Sharpe CI under t4 (UNINFORMED row):** "No point prediction was registered for t4 Sharpe CI coverage (UNINFORMED, band [0.80, 0.96]); the measured value 0.9465 at nominal 0.95 stands on its own and falls inside the honesty band. It is not a calibration claim beyond this measurement at n_obs=1000."
- **Sharpe CI under vol_cluster, undercovering (hit):** "Sharpe CI coverage under vol_cluster measured 0.8915 at nominal 0.95 — registered band [0.82, 0.93]: **undercovers**, below even the AR(1) 0.92–0.93 range. Block-bootstrap Sharpe intervals are not calibrated under volatility clustering at n_obs=1000; this is now a measured limitation, not an assumption."

## WO-016 Phase B: MDE power-grid validation

The minimum detectable effect (MDE) stamped on `Results.mde` claims: at a true effect equal to the population MDE (normal approximation at the observed scale), the test (`corrected_p <= alpha` through the real evaluate path) rejects with probability 0.80. This was validated before any run against predictions registered in Phase A (embedded verbatim in the bound artifact). Settings (bound artifact `results/selfvalidation_wo016_20261216T030132Z.json`, git_sha `7439a11`, dirty=false, BOUND, wall 4341.1s): both paths (permutation mean, DSR Sharpe at N=1) × n_obs {100, 150, 250, 1000} × effect multiplier k {0.8, 1.0, 1.25} of population MDE, n_series=2000/cell, sigma=0.01, alpha=0.05, master_seed=20261216, n_perm=999, n_boot=99 diagnostic (CI not tallied); nan_count=0 in every cell. Predicted power: 0.6347 at k=0.8, 0.8000 at k=1.0, 0.9283 at k=1.25. The accuracy of the stamped, sample-based MDE and of UNDERPOWERED assignment was not measured.

| Path | n_obs | k=0.8 measured (MCSE) | k=1.0 measured (MCSE) | k=1.25 measured (MCSE) |
|------|-------|-----------------------|-----------------------|------------------------|
| permutation mean | 100 | 0.6200 (0.01085) HIT | 0.7970 (0.00899) HIT | 0.9305 (0.00569) HIT |
| permutation mean | 150 | 0.6200 (0.01085) HIT | 0.8110 (0.00875) HIT | 0.9340 (0.00555) HIT |
| permutation mean | 250 | 0.6205 (0.01085) HIT | 0.8015 (0.00892) HIT | 0.9210 (0.00603) HIT |
| permutation mean | 1000 | 0.6290 (0.01080) HIT | 0.7895 (0.00912) HIT | 0.9215 (0.00601) HIT |
| DSR Sharpe | 100 | 0.6505 (0.01066) HIT | 0.8045 (0.00887) HIT | 0.9340 (0.00555) HIT |
| DSR Sharpe | 150 | 0.6325 (0.01078) HIT | 0.8155 (0.00867) HIT | 0.9280 (0.00578) HIT |
| DSR Sharpe | 250 | 0.6330 (0.01078) HIT | 0.8075 (0.00882) HIT | 0.9295 (0.00572) HIT |
| DSR Sharpe | 1000 | 0.6395 (0.01074) HIT | 0.8150 (0.00868) HIT | 0.9260 (0.00585) HIT |

All 24 measured values fall inside their registered bands — no misses. Band definitions and per-cell details are in the bound artifact (`registered_predictions`, `cells`).

## WO-021: Skewed-null validation

Every generator above is symmetric, so sign-flip validity is close to construction; skewed returns are the likeliest real-user failure mode and were unmeasured. The skewed null is a standardized lognormal arm (draw `Y ~ LogNormal(0, s)`, then `X = sigma*(Y - E[Y])/SD[Y]`, so `E[X] = 0` and `SD[X] = sigma` exactly). Skewness `gamma1 = +1.0` (`skew_pos`, trend/long-option-like) and `-1.0` (`skew_neg`, the exact mirror, short-vol/crash-risk-like); native raw kurtosis ~4.85 is bundled because skew and kurtosis travel together in this family, so the claim is bounded as **skew-dominant** — WO-015 t5 (excess kurtosis 6, raw 9) is the calibrated kurtosis control (its DSR measured 0.0502).

Settings (bound artifact `results/selfvalidation_wo021_20261216T092531Z.json`, git_sha `ef82fc4`, dirty=false, BOUND, wall 10240.5s): n_obs=1000, sigma=0.01, alpha=0.05, master_seed=20261216; permutation n_series=4000/arm (n_perm=999, one-sided), DSR n_series=20000/arm (N=1, direct dsr.py, null-theoretical trial_sr_std), Sharpe CI n_series=2000/arm (planted edge mu=0.2*sigma, true SR 0.2, n_boot=999). Predictions were registered before the run (embedded verbatim in the artifact).

| arm | path | measured (MCSE) | registered | result |
|---|---|---|---|---|
| skew_pos | permutation | 0.0460 (0.00331) | [0.046, 0.066], point 0.056 | HIT |
| skew_pos | DSR (N=1) | 0.0488 (0.00152) | [0.040, 0.060], point 0.050 | HIT |
| skew_pos | Sharpe CI | 0.9480 (0.00496) | [0.82, 0.96] (UNINFORMED) | HIT |
| skew_neg | permutation | 0.0553 (0.00361) | [0.034, 0.054], point 0.044 | **MISS** |
| skew_neg | DSR (N=1) | 0.0498 (0.00154) | [0.040, 0.060], point 0.050 | HIT |
| skew_neg | Sharpe CI | 0.9420 (0.00523) | [0.82, 0.96] (UNINFORMED) | HIT |

Five of six cells hit; **one miss, reported as a miss**: the mirror arm's one-sided permutation FPR measured 0.0553, outside the registered band's upper edge 0.054. The registered permutation predictions had the wrong sign. A post-run first-order Edgeworth calculation for the self-normalized mean (Johnson 1978) gives about 0.047 (positive skew) and 0.054 (negative skew) at n=1000, consistent with the measurements (0.0460 / 0.0553). Negative skew is expected to make this one-sided test mildly liberal, more so at smaller n or stronger skew (effect ~1/sqrt(n)); neither was measured. The HIT/MISS record above stands as registered. DSR stayed within its INFORMED bands (0.0488 / 0.0498 vs [0.040, 0.060]). The Sharpe CI figures (0.9480 / 0.9420) are reported as measurements against an UNINFORMED band 14 points wide ([0.82, 0.96]), not as confirmed predictions.

## WO-036: Validation widening II (regime-shift + skew x autocorrelation)

Two additional null arms, mean zero throughout (`src/parapix/selfvalidate.py --wo036`, `sim.py` untouched):
- **`regime_shift`** (`n_obs=1000`): two-state symmetric Markov volatility (`sigma_low=0.005`, `sigma_high=0.02`, stay probability `0.98`, expected regime duration 50 periods), standardized so unconditional `sigma=0.01` (raw kurtosis ~5.34, zero return autocorrelation).
- **`skew_ar`** (`n_obs=1000` and `n_obs=250`): negative-skew lognormal (`gamma1=-1.0`, WO-021 construction) with AR(1) `phi=0.3` dependence, preserving exact marginal `sigma=0.01` and `gamma1=-1.0` via `gamma1_eta = -1.1209` and 100-step burn-in.

Settings (bound artifact `results/selfvalidation_wo036_20261230T050736Z.json`, git_sha `1adf30979f12f58d9fb3151d762e6f5f4d46095a`, dirty=false, BOUND, wall 4130.5s): sigma=0.01, alpha=0.05, master_seed=20261229; permutation n_series=2000 (n_perm=999, one-sided), DSR n_series=20000 (N=1, direct dsr.py, null-theoretical trial_sr_std), Sharpe CI n_series=2000 (planted edge mu=0.2*sigma, true SR 0.2, n_boot=999). `nan_count=0` in every cell. Predictions were registered before any run (embedded verbatim in the artifact).

| arm | n_obs | path | measured (MCSE) | registered | result |
|---|---|---|---|---|---|
| regime_shift | 1000 | permutation | 0.0515 (0.00494) | [0.035, 0.065], point 0.050 | HIT |
| regime_shift | 1000 | DSR (N=1) | 0.0512 (0.00156) | [0.040, 0.060], point 0.050 | HIT |
| regime_shift | 1000 | Sharpe CI | 0.8925 (0.00693) | [0.78, 0.93] (UNINFORMED) | HIT |
| skew_ar | 1000 | permutation | 0.0945 (0.00654) | [0.096, 0.140], point 0.118 | **MISS** |
| skew_ar | 1000 | DSR (N=1) | 0.1149 (0.00226) | [0.100, 0.128], point 0.114 | HIT |
| skew_ar | 1000 | Sharpe CI | 0.9355 (0.00549) | [0.85, 0.95] (UNINFORMED) | HIT |
| skew_ar | 250 | permutation | 0.1240 (0.00737) | [0.095, 0.150], point 0.123 | HIT |
| skew_ar | 250 | DSR (N=1) | 0.1124 (0.00223) | [0.095, 0.130], point 0.112 | HIT |
| skew_ar | 250 | Sharpe CI | 0.9190 (0.00610) | [0.80, 0.95] (UNINFORMED) | HIT |

Eight of nine cells hit; **one miss, reported as a miss**: `skew_ar` at `n_obs=1000` permutation FPR measured `0.0945`, 0.0015 below the registered lower edge `0.096` (while `skew_ar` at `n_obs=250` permutation measured `0.1240` vs `0.123`, and DSR measured `0.1149` at `n=1000` and `0.1124` at `n=250`). Mechanism: under `regime_shift`, signs remain iid ±1 independent of magnitudes, so permutation (`0.0515`) and DSR (`0.0512`) stay calibrated while `_auto_block_length` selects short blocks on uncorrelated returns and undercovers Sharpe CI (`0.8925`, matching `vol_cluster`'s `0.8915`). Under `skew_ar`, AR(1) `phi=0.3` inflates `Var(mean)` by `(1+phi)/(1-phi) = 1.8571` (`n_eff ~ 0.538*n`), inflating both permutation (`0.0945`/`0.1240`) and DSR (`0.1149`/`0.1124`) above 0.05, with negative skew adding small-`n` exposure in the self-normalized permutation test at `n=250` (`0.1240`) and mild Sharpe CI undercoverage (`0.9355` at `n=1000`, `0.9190` at `n=250`; UNINFORMED bands, reported as measurements).

## Reading the verdict (plain-language layer)

Parapix also ships a presentation-only layer (`parapix.plain`) that maps a
`(prereg, results)` pair to one of five evidence-strength states: `STRONG`,
`PROMISING`, `NO_EVIDENCE`, `UNDERPOWERED`, `INSUFFICIENT_DATA`. It never
changes any statistic, test, seed, or Results field and never enters a hash.

- `INSUFFICIENT_DATA` overrides every other state on thin data (n_obs < 30, or
  the sample-V small-N warning is present).
- Otherwise the state bands on `corrected_p` vs `prereg.alpha`:
  `STRONG` if `corrected_p <= 0.2 * alpha`, `PROMISING` if
  `0.2 * alpha < corrected_p <= alpha`.
- On a non-rejection (`corrected_p > alpha`), the state is `UNDERPOWERED` if
  `Results.mde > prereg.minimum_effect` and `prereg.minimum_effect > 0` —
  the minimum detectable effect at power 0.80, conditional on the observed
  volatility and n_obs, exceeds the effect declared to matter, so the
  non-rejection is uninformative about effects of the declared size.
  Otherwise it is `NO_EVIDENCE`. `MDE` is stamped on `Results` by both
  evaluators at evaluation time (mean path at level
  `alpha / n_candidates_tried`, Sharpe path at `alpha` on the
  net-of-selection estimate scale) and rendered in every plain report;
  `STRONG`/`PROMISING` are never demoted by it.
- All thresholds live in one table, `parapix.plain.THRESHOLDS`, versioned
  `PLAIN_VERDICT_VERSION = "1.2.0"`, printed in every rendered report.
- Raw numbers remain under a `## Details` section; the verdict never replaces them.
- State and PASS/FAIL can disagree: "State is a plain-language reading of
  evidence strength; PASS/FAIL is the prereg-gated conjunction, and the two
  can disagree."
- `STRONG` rests on the honesty of the `search_space` declaration: the cap
  checks only that a declaration exists (`search_space="x"` passes), and no
  library can verify it — an understated or dishonest declaration reads as
  `STRONG`.

Usage:

    from parapix.plain import plain_verdict, render
    state = plain_verdict(prereg, results)
    report = render(prereg, results)   # markdown, includes the threshold table

## Worked example

Run:

    python examples/worked_example.py

What it shows: a deterministic, synthetic (no network) end-to-end pass over Parapix —
the uncorrected best-of-N trap, the prereg/DSR correction that rejects it, a planted
edge that passes, and the small-N sample-V warning.

Output (verbatim from an actual run of the committed script):

```
========================================================================
Parapix worked example (synthetic data)
planted true Sharpe = 0.5
N candidates = 20 (19 null + 1 planted), n_obs = 1000
========================================================================

(a) THE TRAP
    best-of-19 nulls raw Sharpe = 0.0661
    naive read: a positive raw Sharpe among the best of many nulls
    looks like an edge, even though every series is pure noise.

(b) THE CORRECTION
    prereg n_trials = 20 (written before evaluation)
    corrected_p = 0.4247, DSR = 0.5753, SR0 = 0.0601
    verdict = FAIL  (null best must FAIL)

(c) THE REAL ONE
    planted raw Sharpe = 0.5257 (true 0.5)
    corrected_p = 0.0000, DSR = 1.0000, SR0 = 0.0601
    verdict = PASS  (planted edge must PASS)

(d) THE WARNING
    sample-V rule, n_trials = 5 (small N)
    verdict = FAIL
    warnings = ['small-N sample-V: PASS conservative', 'under sample-V at small N a PASS is conservative and a FAIL is weak evidence']

elapsed = 6.3s
```

## License

MIT — see [LICENSE](LICENSE).

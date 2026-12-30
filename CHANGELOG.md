# Changelog

## 0.9.0 — 2026-12-30

### Added
- **White (2000) Reality Check & Hansen (2005) SPA (`src/parapix/reality.py`, WO-037)**: joint best-of-N test against zero or a supplied benchmark series using Politis & Romano (1994) stationary bootstrap resampling, deterministic given `seed`. Exported as `reality_check` and `RealityCheckResult` in `parapix`.
- **`parapix batch --reality-check` (WO-037)**: appends joint RC/SPA p-values over the folder's aligned returns (common length truncation, stated in output; skips plainly if misaligned/insufficient while still succeeding) and includes `reality_check` in `--json` output.
- **`parapix stamp <file>` (`src/parapix/stamp.py`, WO-037)**: computes SHA-256 and writes `<file>.stamp.json` (`{file, sha256, utc, parapix_version}`); `--verify` checks the file against its stamp; optional `--ots` submits the digest to an OpenTimestamps calendar via stdlib HTTPS only when explicitly requested (network never called by default; failure reported while still writing `<file>.stamp.json`).
- **Tests & docs**: added `tests/test_reality.py`, `tests/test_batch_reality.py`, and `tests/test_stamp.py`; documented Reality Check and Stamping in `README.md`, updated `docs/threat-model.md` (wired vs documented), and documented `reality_check` in `docs/json-schema.md`.

### Changed
- Version bump 0.8.1 → 0.9.0 (`pyproject.toml`, `src/parapix/__init__.py`, `src/parapix/evaluate.py` fallback). Additive only: default paths unchanged; pinned math files (`sim.py`, `dsr.py`, `permtest.py`, `bootstrap.py`) untouched.

## 0.8.1 — 2026-12-29

### Added
- **WO-036 validation widening II (`--wo036` mode of `src/parapix/selfvalidate.py`)**: two new zero-mean null arms (`regime_shift`: two-state Markov volatility `sigma 0.005/0.02`, stay prob `0.98`, standardized to unconditional `sigma=0.01`; `skew_ar`: negative-skew lognormal `gamma1=-1.0` with AR(1) `phi=0.3` preserving exact marginal skew and `sigma=0.01`) across permutation FPR (`n_series=2000`), DSR at `N=1` (`n_series=20000`), and Sharpe CI coverage (`n_series=2000`), including `skew_ar` at `n_obs=250` as well as `1000` (9 cells, master seed `20261229`). Bound artifact `results/selfvalidation_wo036_20261230T050736Z.json` (`git_sha` `1adf30979f12f58d9fb3151d762e6f5f4d46095a`, `dirty=false`, `BOUND`, `nan_count=0` in every cell): **8/9 cells inside registered bands, 1 miss reported as a miss** (`skew_ar` `n=1000` permutation `0.0945` vs `[0.096, 0.140]`). Unit tests in `tests/test_wo036_validation.py`.

### Changed
- **Calibration docs (`README.md`)**: added WO-036 measurement-only section documenting all 9 cells, the `skew_ar` `n=1000` permutation miss, and mechanisms.
- Version bump 0.8.0 → 0.8.1 (`pyproject.toml`, `src/parapix/__init__.py`, `src/parapix/evaluate.py` fallback). Additive validation/docs release only; pinned math files (`sim.py`, `dsr.py`, `permtest.py`, `bootstrap.py`) untouched.

## 0.8.0 — 2026-12-29

### Added
- **`--json` machine-readable output (WO-035)**: added `--json` (`schema_version` `"1.0"`) to `check`, `review`, `batch`, and `watch` (`--once` and verdict-change JSONL lines). Diagnostics go to `stderr` so `stdout` stays pure JSON. Documented in [docs/json-schema.md](docs/json-schema.md) and `README.md`.
- **Benjamini-Hochberg FDR correction (WO-035)**: added `bh_qvalues(pvalues)` in `src/parapix/fdr.py` (Benjamini & Hochberg 1995 step-up procedure with monotonicity, tie handling, and non-finite/out-of-range validation) and wired `--correction {bonferroni,bh}` (default `bonferroni`) into `review` and `batch`. BH mode reports q-values, applies state thresholds to `q`, and states plainly that BH controls FDR rather than FWER.
- Tests: `tests/test_fdr.py`, `tests/test_json_output.py`, and `tests/test_bh_cli.py` covering BH textbook values, monotonicity, edge cases, planted-segment comparison, JSON schema parsing across all 4 commands, and JSONL watch events.

### Changed
- Version bump 0.7.1 → 0.8.0 (`pyproject.toml`, `src/parapix/__init__.py`, `src/parapix/evaluate.py` fallback). Additive only: default text output and Bonferroni behavior are unchanged; pinned math files (`sim.py`, `dsr.py`, `permtest.py`, `bootstrap.py`) untouched.

## 0.7.1 — 2026-12-29

### Added
- **`parapix watch --metric {sharpe,mean}` (WO-034)**: `check` mode now supports `--metric {sharpe,mean}` (default `sharpe`), stating the metric on check summaries and heartbeat/verdict-change lines. Passing `--metric` in `review` mode exits with a plain-English error (exit 2).
- **`src/parapix/__main__.py` (WO-034)**: enables `python -m parapix` (delegates to `parapix.cli:main`).

### Fixed
- **Audit follow-ups from WO-033 (now shipping in 0.7.1)**: fixed duplicate `n=` in `review.py` segment output and refreshed the `README.md` `check` sample session.
- **Prereg validation hardening (WO-034)**: `prereg.validate()` now rejects `bool` values wherever `int` or `float` is expected (`n_trials`, `n_candidates_tried`, `alpha`, `minimum_effect`, `bars.ci_level`, and `seeds` values), and `prereg.from_json()` runs `validate()` and raises `ValueError` naming the defect on invalid payloads.

### Changed
- **Shared CSV loader (WO-034)**: extracted `load_returns_csv` into `src/parapix/csv_loader.py` so `cli.py`, `batch.py`, and `watch.py` share one implementation with no duplicate CSV loader.
- **SPDX license metadata (WO-034)**: added `license = "MIT"` in `pyproject.toml` (`License-Expression: MIT` in wheel `METADATA`).
- Version bump 0.7.0 → 0.7.1 (`pyproject.toml`, `src/parapix/__init__.py`, `src/parapix/evaluate.py` fallback). Additive/hardening only: no math change, no change to `check`/`review`/`batch` default behavior; pinned math files (`sim.py`, `dsr.py`, `permtest.py`, `bootstrap.py`) untouched.

## 0.7.0 — 2026-12-29

### Added
- **`parapix batch <folder>` folder evaluation (WO-031)** (`src/parapix/batch.py` plus the `batch` subcommand in `cli.py`): evaluates every `*.csv` in `<folder>` (non-recursive, sorted by name) through the same evaluation as `parapix check`. Honesty: `--trials` and `--search-space` are prompted interactively when missing and error with exit 2 non-interactively; trials are declared once for the batch and output states that per-file searching beyond the declaration is not corrected for. Individual file parse/evaluation errors are listed with plain-English messages and the batch continues. Output: ranked evidence table (`STRONG`, `PROMISING`, `UNDERPOWERED`, `NO_EVIDENCE`, `INSUFFICIENT_DATA`, errors last; within state by corrected p), summary counts by state, and reproduce line. Exit 0 if at least one file evaluated; exit 2 if folder is missing/empty/no CSVs or honesty flags missing non-interactively.
- **`parapix watch <file>` polling re-evaluator (WO-031)** (`src/parapix/watch.py` plus the `watch` subcommand in `cli.py`): stdlib `os.stat` (`mtime` + `size`) and `time.sleep` polling every `--interval` seconds (default `60`, minimum `5` enforced with plain error; no daemonizing, no background service, no network, no new dependencies). Mode is auto-detected from headers (`pnl` column present = `review`, else `check`) unless `--mode` is given, with choice stated. First run prints full verdict summary; subsequent re-checks print a timestamped line only when plain verdict state or `PASS/FAIL` changes (one quiet heartbeat line per re-check at most, or silent with `--quiet`). Unreadable/mid-write files report once and keep watching; `Ctrl-C` exits cleanly with `(runs, verdict changes)` summary; `--once` runs once and exits.
- `tests/test_batch.py` and `tests/test_watch.py`: 14 hermetic tests covering ranking order, bad-file resilience, honesty flags, empty/missing folders, reproduce line, `watch --once` in both modes, mtime-based change detection with injected clock/sleep, verdict-change-only output, unreadable-file resilience, and interval floor.

### Changed
- Version bump 0.6.0 → 0.7.0 (`pyproject.toml`, `src/parapix/__init__.py`, `src/parapix/evaluate.py` fallback). Additive only: no math change, no change to `check`/`review`/library behavior; pinned math files (`sim.py`, `dsr.py`, `permtest.py`, `bootstrap.py`) untouched.

## 0.6.0 — 2026-12-23

### Added
- **`parapix review <trades.csv>` trade-history audit (WO-028)** (`src/parapix/review.py` plus the `review` subcommand in `cli.py`): reports evidence about the user's own past trades — never picks, entries, or future trades. The pnl column is required (auto-detected from `pnl`/`profit`/`pl`/`net`, `--pnl-column NAME` overrides; missing/ambiguous is a plain-English error, exit 2, no traceback); symbol/direction/entry-time/exit-time columns are auto-detected (`--symbol-column`, `--direction-column`, `--time-column`, `--exit-time-column`) and absent optional columns skip their segment families with the skip stated, never silently. Segment families: symbol, direction, entry hour-of-day (times as-given), weekday, and holding-time buckets (`<1h`, `1-4h`, `4-24h`, `>24h`, only with both entry and exit times); segments below 10 trades are `INSUFFICIENT_DATA`, never tested or ranked. The overall verdict is `evaluate_mean` over per-trade pnl under an auto-built prereg (`trials = 1 + total segments tested`, the segment search declared in `search_space`); one Bonferroni total covers the overall test, all positive-side segment tests, and all negative-side bleed tests (same sign-flip machinery on sign-flipped pnl), and the count is printed — review never prompts for trials/search space, and the output states in one sentence that undeclared searching before the review is NOT corrected for. Report: (a) overall verdict, (b) "Where the evidence is", (c) "Where you bleed", (d) "Do not build rules on these", (e) the reproduce line with all flags. Exit 0 on a completed review regardless of verdict, 2 on input errors.
- `tests/test_review.py`: 21 hermetic tests on synthetic trade logs (planted edge survives correction, pure noise yields nothing, small segments insufficient, skipped families, column detection/override, Bonferroni count equals segments tested, bleed sign-flip counting, reproduce line, exit codes).

### Changed
- Version bump 0.5.1 → 0.6.0 (`pyproject.toml`, `src/parapix/__init__.py`, `src/parapix/evaluate.py` fallback). Additive only: no math change, no change to `check`/library behavior; pinned math files (`sim.py`, `dsr.py`, `permtest.py`, `bootstrap.py`) untouched.

## 0.5.1 — 2026-12-21

### Fixed
- **Prereg validation at the evaluator boundary (WO-027, audit finding 1)**: `evaluate_mean` and `evaluate_sharpe` now call `prereg.validate()` before computing. `alpha` outside (0, 1) (including `alpha=0`, which previously reached a `ZeroDivisionError`), `n_trials < 1`, `n_candidates_tried < 1`, a non-finite `minimum_effect`, and a `bars.ci_level` outside (0, 1) raise a `ValueError` naming the defect. Valid preregs compute exactly as before.
- **CLI provenance honesty (WO-027, audit finding 2)**: `parapix check` no longer stamps `git_sha=<version string>` with an unconditional `dirty=False`. `code_version` now records `parapix_version` and sets `git_sha`/`dirty` to null when they are not determinable from an installed package; the rendered report shows `git_sha: None` instead of claiming a git SHA it does not have.
- **Non-finite guards in the standalone helpers (WO-027, audit finding 5)**: `permtest.permutation_pvalue`, `bootstrap.ci_mean` and `bootstrap.ci_sharpe` raise `ValueError` on NaN/inf input instead of returning garbage. Entry guards only; no computation changes. `permtest.py` and `bootstrap.py` content pins change accordingly (`sim.py`/`dsr.py` pins unchanged).

### Changed
- **Unused `pandas` runtime dependency removed (WO-027, audit finding 3)**: no source or example imports it. `constraints-ci.txt` no longer pins it.
- **README documents `content_hash`, `data_fingerprint`, `VerdictState` and `VerdictReport` (WO-027, audit finding 4)**, one line each in the API area.
- **Test hygiene**: the sensitive-string/path scan now skips `docs/audit-*.md` audit reports, which quote the scanner's own banned strings and absolute paths by nature (the audit report commit had turned main's CI red).
- Version bump 0.5.0 → 0.5.1 (`pyproject.toml`, `src/parapix/__init__.py`, `src/parapix/evaluate.py` fallback). No math change for valid inputs; `PLAIN_VERDICT_VERSION` unchanged (`1.2.0`).

## 0.5.0 — 2026-12-16

### Added
- **`parapix check` command-line wizard (WO-024)**: new `src/parapix/cli.py` (stdlib `argparse` only, no new dependencies) and the `parapix = "parapix.cli:main"` console script. `parapix check <csv>` reads a CSV of per-period returns (header auto-detected, default column = first numeric column, `--column NAME|INDEX` to override) and asks plain-English questions for anything it cannot know: `--trials` (how many strategy variants you tried, failures included) and `--search-space` are prompted in a terminal and are hard errors when missing in non-interactive use (no TTY or `--yes`) — never silent defaults. `--minimum-effect` is prompted with a suggested default (0.05 per-period Sharpe, 0.0005 mean), `--alpha` defaults to 0.05, seeds are fixed defaults, and every recorded answer is printed. Percent-looking data (median |value| > 0.5) is never rescaled silently: the wizard asks, and non-interactive runs require `--percent` (or `--no-percent`). Output starts with the plain-language state and PASS/FAIL with reasons, then warnings verbatim and the full `render()` report, and ends with the exact non-interactive command that reproduces the run. Exit 0 on a completed evaluation (whatever the verdict), 2 on input/usage errors.
- `tests/test_cli.py`: 39 hermetic tests (tmp CSV fixtures, monkeypatched prompts).

### Changed
- Version bump 0.4.3 → 0.5.0 (`pyproject.toml`, `src/parapix/__init__.py`, `src/parapix/evaluate.py` fallback). Additive front end only: no math change, no behavior change to the library API; `PLAIN_VERDICT_VERSION` unchanged (`1.2.0`); pinned math files untouched.

## 0.4.3 — 2026-12-16

### Changed
- **Docs correction (WO-023)**: skew-direction note in the WO-021 README summary (the registered permutation predictions had the wrong sign; a post-run first-order Edgeworth calculation for the self-normalized mean (Johnson 1978) gives ~0.047 positive / ~0.054 negative at n=1000, consistent with the 0.0460 / 0.0553 measurements; the HIT/MISS record stands as registered; Sharpe CI figures are reported as measurements against a 14-point-wide UNINFORMED band, while the DSR within-band claim stands on its INFORMED bands), the permutation-test robustness sentence (skew breaks the symmetry assumption), and an MDE-scope sentence (accuracy of the stamped, sample-based MDE and of UNDERPOWERED assignment was not measured). No code behavior change; artifact and registered record untouched.

## 0.4.2 — 2026-12-16

### Added
- **WO-021 skewed-null validation (additive `--skew` mode of `src/parapix/selfvalidate.py`)**: standardized-lognormal null arms at `gamma1 = +1.0` (`skew_pos`) and `-1.0` (`skew_neg`, exact mirror), `sigma` marginal, native raw kurtosis ~4.85 bundled (claim bounded as skew-dominant; WO-015 t5 raw kurtosis 9 is the calibrated control). Six cells at n_obs=1000, master_seed 20261216: one-sided permutation FPR (n_series=4000/arm), DSR at N=1 via direct dsr.py (n_series=20000/arm), Sharpe CI coverage at true SR 0.2 (n_series=2000/arm). Bound artifact `results/selfvalidation_wo021_20261216T092531Z.json` (git_sha `ef82fc4`, dirty=false, BOUND): measured permutation 0.0460/0.0553, DSR 0.0488/0.0498, Sharpe CI 0.9480/0.9420 for skew_pos/skew_neg; **5/6 cells inside their registered bands, 1 miss stated as a miss** (skew_neg permutation 0.0553 vs band [0.034, 0.054] — the mirror did not deflate as the Edgeworth direction predicted). Generator unit tests in `tests/test_skew_validation.py`. Pinned math files (`sim.py`, `dsr.py`, `bootstrap.py`, `permtest.py`) unchanged. No version bump, no tag, no publish.

## 0.4.1 — 2026-12-15

### Changed
- **PyPI description**: added `readme = "README.md"` to `[project]` in `pyproject.toml` so the long description embeds on the PyPI project page (0.4.0 shipped with an empty description).
- **Autocorrelation warning wording**: softened "returns show serial dependence" to "returns show dependence inconsistent with the calibrated null" in `src/parapix/evaluate.py` — the warning flags dependence the tests were not calibrated under, not proof of autocorrelation. Stable prefix "autocorrelation warning" and both measured figures (AR(1) permutation FPR 0.111; vol-cluster Sharpe CI coverage 0.8915) unchanged.
- **README limitations**: two honesty sentences — the warning can fire on volatility-clustered returns with no serial correlation, and absence of the warning does not rule out clustering problems (Sharpe CI coverage under vol clustering 0.8915 at nominal 0.95).
- **README plain verdict**: `STRONG` rests on the honesty of the `search_space` declaration; the cap checks only that a declaration exists, and no library can verify it.

### Fixed
- Version bump 0.4.0 → 0.4.1 (`pyproject.toml`, `src/parapix/__init__.py`, `src/parapix/evaluate.py` fallback). `PLAIN_VERDICT_VERSION` unchanged (`1.2.0`); plain-language layer untouched; pinned math files unchanged.

## 0.4.0 — 2026-12-15

### Added
- **MDE + UNDERPOWERED reporting, autocorrelation warning (WO-016, BEHAVIOR CHANGE)**: both evaluators stamp `Results.mde` (additive field, default `None`, appended last) — the minimum detectable effect at power 0.80, conditional on observed volatility: mean path `(z_{1-alpha/N} + z_{0.80}) * sigma_hat/sqrt(n)` at level `alpha/n_candidates_tried`, Sharpe path the analogous net-of-selection (estimate-scale) figure from the Wald SE at observed `sr_raw`/skew/kurtosis (`None` when the denominator guard trips). The plain layer gains an `UNDERPOWERED` state: a non-rejection with `mde > minimum_effect` and `minimum_effect > 0` reads as uninformative about effects of the declared size rather than `NO_EVIDENCE`; `INSUFFICIENT_DATA` still overrides everything, `STRONG`/`PROMISING` are never demoted, and `mde` renders in every report (`PLAIN_VERDICT_VERSION` `1.1.0` → `1.2.0`). Both evaluators also emit a non-gating Ljung–Box autocorrelation warning (`p < 0.01`, m=10; m=5 below n=20) in `Results.warnings` when serial dependence is detected, naming the measured consequences (AR(1) permutation FPR 0.111; vol-cluster Sharpe CI coverage 0.8915). `verdict()`, its return dict, and all hashes are untouched; no pinned math files changed; no version bump. Companion bound power-grid validation (`--power-grid` in `src/parapix/selfvalidate.py`, artifact `results/selfvalidation_wo016_20261216T030132Z.json`, git_sha `7439a11`, dirty=false, BOUND): both paths × n_obs {100,150,250,1000} × k {0.8,1.0,1.25} of population MDE at n_series=2000/cell — **24/24 measured rejection rates inside their pre-registered bands, no misses** (k=1.0 power 0.7895–0.8155 vs predicted 0.80; nan_count=0 in every cell).
- **WO-015 validation widening**: Student-t df=4, df=5, and vol_cluster (shipped defaults) run through the full evaluate paths (permutation FPR via `evaluate_mean`, DSR calibration at N=1, Sharpe CI coverage) at n_obs=1000 against predictions registered before any run. Bound artifact `results/selfvalidation_wo015_20261216T002646Z.json` (git_sha `f7184a3`, dirty=false, BOUND): permutation FPRs 0.0520/0.0565/0.0440 and DSR rates 0.0481/0.0502/0.0474 at nominal 0.05 (all nine cells inside their registered bands, no misses); Sharpe CI coverage 0.9465 (t4, UNINFORMED band)/0.9430 (t5)/0.8915 (vol_cluster, undercovering) at nominal 0.95. Runner is the additive `--widening` mode of `src/parapix/selfvalidate.py`; DSR cells use the direct dsr.py computation, equivalence-tested for exact float equality against `evaluate_sharpe` (amendment 2026-12-15, disclosed as `dsr_path` in the artifact). README permutation-test wording corrected for volatility clustering per the measurement. No pinned math files changed; no version bump.

### Changed
- **Input contract (WO-014, BEHAVIOR CHANGE)**: `evaluate_mean` and `evaluate_sharpe` now validate returns up front (`_validate_returns` in `evaluate.py`, with `MIN_N_OBS = 10`). Non-numeric or non-1-D input, empty input, any NaN or infinite value, `n_obs < 10`, and constant series (including all-zeros) now raise `ValueError` naming the defect (and the count, where countable) — inputs that previously produced silent garbage now raise. A series with at least half exact zeros (`ZERO_FRACTION_WARN = 0.5`) is not rejected but carries a non-gating warning in `Results.warnings` ("zero fraction … — series is mostly flat; check for zero-filled data gaps"); warnings never gate, and the sample-V warning behavior is unchanged.
- **Plain-language declaration cap (WO-013)**: `plain.py` caps a STRONG band at PROMISING when `prereg.search_space` is empty or whitespace-only, appending `"search_space not declared — state capped at PROMISING (declared N may understate the real search)"` to the report reasons. PROMISING / NO_EVIDENCE bands and the INSUFFICIENT_DATA override are unaffected; `verdict()`, `Results`, and all hashes are untouched. `PLAIN_VERDICT_VERSION` bumped from `1.0.0` to `1.1.0`.

## 0.3.0 — 2026-11-28

### Added
- **Pre-reg search-space declaration**: `PreReg` gains `search_space: str = ""`, declared alongside `n_candidates_tried` / `n_trials`. It participates in `content_hash`, so new preregs' hashes differ from 0.2.x; the binding still only requires evaluate-time == verdict-time consistency on the same object.
- **Data fingerprint**: `Results` gains `data_fingerprint` (SHA-256 over dtype/shape-normalized evaluated values), stamped by `evaluate_mean` and `evaluate_sharpe`.
- **Look counter**: `verdict()` accepts `prior_results=`; when the same fingerprint appears under more than one prereg hash, a warning is appended (`"this data has been evaluated under K prereg hashes"`). Same-hash re-runs stay silent; warnings never gate the verdict.
- **Version stamp**: `Results` gains `parapix_version`, stamped at evaluation time and echoed by `verdict()`.
- **Verdict conditional line**: PASS verdicts include a `search_space` key — the declared description, or an explicit "not declared" line so silence cannot read as completeness.
- **Plain-language verdict layer (WO-011)**: new module `src/parapix/plain.py` with `plain_verdict(prereg, results, prior_results=None) -> VerdictState` and `render(...) -> str`, plus `VerdictState` enum and `VerdictReport` dataclass. States: STRONG / PROMISING / NO_EVIDENCE / INSUFFICIENT_DATA. Presentation only; no statistic, test, seed, or Results field changed; state is not stored in Results and never enters any hash. Thresholds in one versioned table `THRESHOLDS` (`PLAIN_VERDICT_VERSION = "1.0.0"`), printed in every rendered report.

### Changed
- `verdict()` signature is now `verdict(prereg, results, prior_results=None)` (additive).

## 0.2.1 — 2026-11-27

### Changed
- **Python floor**: `requires-python` lowered from `>=3.14` to `>=3.12` (3.11 was the original target but numpy 2.5.3 and scipy 1.18.1 require Python >=3.12; fallback applied per WO-009 STOP rule).
- **Dependency ranges**: numpy, scipy, pandas, pytest are now ranges with the current pins as lower bounds (`numpy>=2.5.3,<3`, `scipy>=1.18.1,<2`, `pandas>=3.0.5,<4`, `pytest>=9.1.1,<10`); pytest moved to an optional `test` extra.
- **Validated-environment pins** moved to `constraints-ci.txt` (`numpy==2.5.3`, `scipy==1.18.1`, `pandas==3.0.5`, `pytest==9.1.1`); the 3.14 CI jobs install with `-c constraints-ci.txt`.

### Added
- **PyPI metadata**: project URLs (Source, Issues, Changelog), classifiers (Development Status :: 4 - Beta, MIT License, Python 3.12/3.13/3.14), keywords (deflated sharpe, multiple testing, backtesting, strategy validation).
- Empty `py.typed` marker in the package.


## 0.2.0 — 2026-11-27

### New features
- **Worked example (WO-007)**: `examples/worked_example.py` runs end-to-end on synthetic data — the best-of-N trap (FAIL), the prereg/DSR correction, a planted edge (PASS, true Sharpe 0.5), and the small-N sample-V warning. README "Worked example" section reproduces its output verbatim.

### Breaking changes
- **Typed Results**: `evaluate_mean` and `evaluate_sharpe` now return a `Results` dataclass instead of a plain dict. `verdict()` requires a `Results` object and raises `TypeError` if passed a dict.
- **Verdict return**: `verdict()` now returns `{"verdict": "PASS|FAIL", "reasons": [...], "prereg_hash": str, "git_sha": str}`.

### New features
- **Prereg-hash binding**: `evaluate_mean`/`evaluate_sharpe` include `prereg_hash = content_hash(prereg)` in results. `verdict()` recomputes the hash and FAILs with `"prereg_hash mismatch or missing"` unless it matches exactly.
- **Verdict semantics fix (Sharpe path)**: The CI condition now tests the **raw-scale** CI (`ci_raw_low`, `ci_raw_high`) against `minimum_effect`, mirroring the mean path's logic. Deflation (SR₀ shift) lives only in `corrected_p` (via DSR). The deflated CI is reported for provenance but does not gate the verdict.
- **Additive warnings pass-through (WO-003c B4)**: `Results` gains a `warnings: tuple = ()` field and `verdict()` echoes `list(results.warnings)` under a new `"warnings"` key on every return path (PASS, FAIL, hash-mismatch). Purely additive: the PASS/FAIL logic and all existing keys are unchanged; `warnings` never alters the verdict. This carries the WO-003c small-N sample-V caution (A5 ladder) from the evaluation layer to the caller.

### Documentation
- README: Added "Conjunction semantics" section explaining mean vs Sharpe path logic; "How to misuse this" section; "API stability statement".
- New file `docs/threat-model.md`: What the prereg lock does/doesn't defend against.
- DSR assumptions updated: rho=0.3 arm read 0.0081 vs 0.05 nominal (WO-003 artifact) — correlated trials deflate less than independence implies.
- **WO-003c Phase B (sample-V over-deflation)**: bound sweep (R=2M/cell, n_obs=1000, artifact `results/wo003c_20261126T135642Z.json`). Sample-V exceedance is ~13× below null-theoretical at N=10 (a/b=0.075), rising to 0.71 at N=250. A4 floor = N=250 (paired one-sided 99% bound on a/b ≥ 0.5); A5 warning ladder fires on the floor branch → a small-N sample-V caution ships (applies below N=250; a PASS is conservative, a FAIL is weak evidence). Power is saturated at the registered SR grid (no power-branch firing). B1 re-derivation matches the library to ≤1e-6; B2 non-normality correction ≈3.5e-5 abs / 0.11% of se.

### Tests
- New tests: hash match/mismatch/missing, dict rejection, Sharpe raw-CI pinning test, Results round-trip.
- All existing tests migrated to `Results` dataclass.

### CI
- GitHub Actions workflow (`.github/workflows/ci.yml`): suite runs on every push/PR; `tests-arch` job installs `arch==9.0.0` so the block-length comparison test runs and passes.

## Unreleased
- Foundation: repo, pre-registration machinery, verdict logic, seeded synthetic data, self-validation skeleton.
- Project renamed Parallax -> Parapix.
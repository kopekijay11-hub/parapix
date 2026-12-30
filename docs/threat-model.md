# Threat Model: Pre-registration Lock

## What the prereg lock defends against

The pre-registration mechanism in Parapix provides **binding** between a `PreReg` and its `Results` via a SHA-256 content hash (`prereg_hash`). This defends against:

1. **Accidental drift**: A user modifies the pre-registration after seeing results (e.g., tweaking `minimum_effect`, `alpha`, `n_candidates_tried`, or `n_trials` to make a FAIL into a PASS). The hash mismatch causes `verdict()` to return FAIL with reason `"prereg_hash mismatch or missing"`.

2. **Result substitution**: Swapping results from one pre-registration into another. The hash binds each result to exactly one pre-registration.

3. **Silent parameter changes**: Any field change in the `PreReg` (hypothesis, metric, seeds, bars, code_version, etc.) changes the hash.

## What the prereg lock does NOT defend against

1. **Committer-date backdating**: Git commit timestamps (author/committer dates) are user-controlled. A determined user can write a pre-registration, backdate its commit, then write results, and the `check_prereg_precedes_results` check will pass. The lock stops *accidental* drift, not *intentional* history rewriting.

2. **Post-hoc pre-registration**: If a user runs experiments, picks the best outcome, and *then* writes a pre-registration matching that outcome (with matching `n_candidates_tried`/`n_trials` honestly reported), the hash will match and the verdict will reflect the reported parameters. The system cannot distinguish this from a genuine pre-commitment.

3. **Undercounting multiplicity**: `n_candidates_tried` (mean path) and `n_trials` (Sharpe path) are self-reported integers. If a user tries 100 strategies but reports 1, the Bonferroni/DSR correction is defeated. This is the fundamental weak link — no cryptographic binding can fix self-reported parameters.

4. **Non-exchangeable data**: The permutation test assumes exchangeability under the null. Feeding autocorrelated, volatility-clustered, or otherwise dependent returns inflates the false-positive rate. The prereg hash does not validate data properties.

5. **Code substitution**: `code_version.git_sha` is recorded but not enforced by the library at runtime. A user can report any SHA.

## External timestamping: wired vs documented

- **Wired in CLI (`parapix stamp <file>`)**:
  - Local SHA-256 stamp: `parapix stamp <file>` writes `<file>.stamp.json` (`{file, sha256, utc, parapix_version}`) with zero network calls; `parapix stamp <file> --verify` checks the file against its stamp.
  - OpenTimestamps (opt-in): `parapix stamp <file> --ots` submits the raw 32-byte SHA-256 digest to an OpenTimestamps calendar over stdlib HTTPS and writes `<file>.ots` (never called unless `--ots` is explicitly passed; if submission fails, the failure is reported and `<file>.stamp.json` is still written).
- **Parameter validation**: Cross-referencing `n_candidates_tried`/`n_trials` against experiment logs or a trial registry would close the self-reporting gap. Out of scope for the core library.

## External timestamping of a preregistration (routes & trust assumptions)

`parapix stamp` wires local SHA-256 stamping and opt-in OpenTimestamps (`--ots`) with zero new dependencies. Public git commits and RFC 3161 TSAs remain documented-only external routes. Timestamp the `content_hash(prereg)` hex value (or the prereg JSON file), taken **before** seeing results. Any route below proves only that this exact hash existed by an attested time. None of them proves that the self-reported `n_candidates_tried`/`n_trials` are honest, or that the preregistration was not constructed after the fact from an already-seen outcome — those gaps (items 2 and 3 above) are untouched by timestamping.

### Route A: public git commit (documented only)

Commit the preregistration (or a file containing its hash) and push it to a public host before running anything. What it proves: the hash existed by the push, as attested by the host's receipt record outside your committer dates. What it does not prove: author/committer dates inside the commit object (user-controlled), authorship beyond control of the account or signing key, or anything if the host is self-operated or colludes. SSH/GPG signing binds a key to the commit; it is not a clock. Retain the host URL/commit reference alongside the prereg JSON.

### Route B: OpenTimestamps (wired via `parapix stamp <file> --ots`)

Submit the hash to an OpenTimestamps calendar (`parapix stamp <file> --ots`); once anchored, the `.ots` proof binds the hash to a public ledger block time, verifiable offline. What it proves: existence by the block time. What it does not prove: anything before anchoring completes, or parameter honesty. Retain the `.ots` proof file alongside the prereg JSON; without it the anchor is unverifiable.

### Route C: RFC 3161 timestamp authority (documented only)

Send the hash as the message imprint to a timestamp authority (TSA) and receive a signed token carrying its asserted time and certificate chain. What it proves: a TSA attested the hash at that time. What it does not prove: the correctness of that TSA's clock or keys — trust is concentrated in one authority and its certificate chain. Retain the token alongside the prereg JSON.

| Route | Proves existence by | Trust assumption | Retention |
|-------|---------------------|------------------|-----------|
| Public git commit | Host push/receipt time | Public host acts as recorder | Host reference/commit |
| OpenTimestamps | Ledger block time (after anchoring) | Calendar operator, then the ledger | `.ots` proof file |
| RFC 3161 TSA | TSA-asserted signed time | Single TSA, its clock and keys | Signed token |

## Summary

| Threat | Defended? | Mechanism |
|--------|-----------|-----------|
| Accidental prereg drift | Yes | `prereg_hash` in Results, verified by `verdict()` |
| Result substitution | Yes | `prereg_hash` binds 1:1 |
| Committer-date backdating | No | Git dates are user-controlled |
| Post-hoc preregistration | No | Cannot distinguish from genuine pre-commitment |
| Undercounting multiplicity | No | Self-reported integers |
| Non-exchangeable data | No | Not validated |
| Code substitution | No | `git_sha` recorded, not enforced |
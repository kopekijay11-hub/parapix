"""False Discovery Rate (FDR) adjustment via Benjamini & Hochberg (1995).

Reference:
    Benjamini, Y., & Hochberg, Y. (1995). "Controlling the false discovery
    rate: a practical and powerful approach to multiple testing." Journal of
    the Royal Statistical Society: Series B (Methodological), 57(1), 289-300.

Note on interpretation:
    The Benjamini-Hochberg procedure controls the False Discovery Rate (FDR) --
    the expected proportion of false discoveries among rejected hypotheses --
    rather than the Family-Wise Error Rate (FWER, the probability of making at
    least one false discovery), which Bonferroni controls.
"""

from __future__ import annotations

import math
from typing import Iterable


def bh_qvalues(pvalues: Iterable[float]) -> list[float]:
    """Compute Benjamini-Hochberg (1995) step-up FDR-adjusted p-values (q-values).

    Given *m* p-values in ``[0, 1]``, sorts them in ascending order
    ``p_(1) <= p_(2) <= ... <= p_(m)`` and computes:

        q_(m) = min(1.0, p_(m))
        q_(i) = min(q_(i+1), (m / i) * p_(i))   for i = m-1, ..., 1

    Tied p-values receive the same adjusted q-value because the backward
    cumulative minimum propagates the smallest upper-rank ratio leftward.
    Returns q-values in the original input order.

    Raises ``ValueError`` if any element is a ``bool``, non-numeric, non-finite
    (NaN or +/-inf), or outside ``[0.0, 1.0]``.
    """
    validated: list[float] = []
    for idx, raw in enumerate(pvalues):
        if isinstance(raw, bool):
            raise ValueError(f"pvalues[{idx}] is a bool ({raw!r}); expected a float in [0, 1]")
        try:
            val = float(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"pvalues[{idx}] is not numeric ({raw!r}): {exc}"
            ) from None
        if not math.isfinite(val):
            raise ValueError(f"pvalues[{idx}] is non-finite ({val!r}); expected a finite float in [0, 1]")
        if val < 0.0 or val > 1.0:
            raise ValueError(f"pvalues[{idx}]={val!r} is out of range [0, 1]")
        validated.append(val)

    m = len(validated)
    if m == 0:
        return []

    order = sorted(range(m), key=lambda i: validated[i])
    q_sorted = [0.0] * m
    running_min = 1.0
    for rank_idx in range(m - 1, -1, -1):
        rank = rank_idx + 1  # 1-based rank i in 1..m
        raw_bh = (m / rank) * validated[order[rank_idx]]
        running_min = min(running_min, raw_bh)
        q_sorted[rank_idx] = running_min

    q_out = [0.0] * m
    for rank_idx, orig_idx in enumerate(order):
        q_out[orig_idx] = q_sorted[rank_idx]
    return q_out

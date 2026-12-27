"""What can be supplied before purchases, and how much is covered afterwards?"""
from collections import Counter

import numpy as np


def collect(counts, detail, budget, current, previous, failed, shortfall):
    """Update sums for one actual turn per person, not a counterfactual path."""
    before = np.asarray(detail["gap_time"], dtype=float) / budget
    saved = np.asarray(detail["covered_by_trade"], dtype=float) / budget
    shortfall = np.asarray(shortfall)
    if (budget <= 0 or len(current) == 0 or len(current) % 5
            or any(t.shape != current.shape or not np.isfinite(t).all()
                   for t in (before, saved, shortfall, previous, failed, detail["missed"]))
            or np.min(current) < 1. or not np.isfinite(current).all()
            or np.min(previous) < 1. or np.min(before) < 0.
            or np.min(shortfall) < 0 or np.max(shortfall) > 1):
        raise ValueError("Invalid affordability data")
    # Own consumption is reserved before trade. Payments may not use it.
    if np.min(saved) < -1e-8 or np.min(before - saved) < -1e-8:
        raise ValueError("Invalid direct purchase coverage")
    after = before - saved
    missed = shortfall > .01
    np.testing.assert_array_equal(detail["missed"], missed)
    if np.any((after <= 1. - 1e-5) & missed):
        raise ValueError("Affordable but missed a material part of the basket")
    if np.any((after > 1. + 1e-5) & (shortfall == 0)):
        raise ValueError("An unaffordable residual was fully supplied")
    # Exclude f32 boundary cases from both clear states, not the population.
    funded = before <= 1. - 1e-5
    exposed = before > 1. + 1e-5
    recovered = exposed & (after <= 1. - 1e-5)
    rise, cut = current > previous, current < previous
    groups = dict(all=np.ones_like(missed), raised=rise, kept=~(rise | cut),
                  cut=cut, cut_after_failure=cut & failed, cut_other=cut & ~failed,
                  first=np.arange(len(current)) < len(current) // 5,
                  last=np.arange(len(current)) >= 4 * (len(current) // 5))
    fields = dict(funded=funded, exposed=exposed, recovered=recovered, missed=missed,
                  not_exposed_miss=~exposed & missed,
                  still_short=after > 1. + 1e-5,
                  raised=rise, kept=~(rise | cut), cut=cut,
                  repeated=missed & failed, severe=shortfall > .2,
                  before=before, after=after, displaced=saved, shortfall=shortfall,
                  no_direct=exposed & (saved == 0), more_than_two=before > 2.,
                  missed_more_than_two=missed & (before > 2.))
    for label, mask in groups.items():
        rec = counts.setdefault(label, Counter())
        rec.update(n=int(mask.sum()))
        for key, x in fields.items():
            value = x[mask].sum()
            rec[key] += int(value) if x.dtype == bool else float(value)


def describe(groups):
    if (groups["all"]["n"] != sum(groups[v]["n"] for v in ("raised", "kept", "cut"))
            or groups["cut"]["n"] != groups["cut_after_failure"]["n"] + groups["cut_other"]["n"]):
        raise ValueError("Gaps in affordability breakdown")
    return {k:dict(totals=rec, shares={key:v / rec["n"] if rec["n"] else None
                                     for key, v in rec.items() if key != "n"},
                   rescued_among_exposed=rec["recovered"] / rec["exposed"] if rec["exposed"] else None)
            for k, rec in groups.items()}

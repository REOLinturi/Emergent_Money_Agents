"""Does being chosen precede prosperity or vice versa? Descriptive, not causal.

Use completed GPU snapshots only. B's number of incoming nominations counts
owners who selected B, never the number of people B selected or traded with.
The same individual IDs are held out at each date. No ID or individual wealth
table leaves the machine. None of this is available to an agent.
"""
import argparse
from pathlib import Path
import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.analytics import _distribution_snapshot
from emergent_money.long_run import _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.benchmark_price_search import priority
from scripts.parallel_lab import day, directed_reach
from scripts.parallel_lab.budget import read


def account(folder, info, shapes):
    """Read only the fields needed here from a digest-verified checkpoint."""
    offset = 0
    data = {}
    with (folder/"body.bin").open("rb") as f:
        for key, shape, dtype in info["schema"]:
            if dtype not in ("<f4", "<i4", "<f8", "|b1") or not all(isinstance(s,int) and s >= 0 for s in shape):
                raise ValueError("Invalid snapshot field")
            size = int(np.prod(shape, dtype=np.int64))
            offset += size * np.dtype(dtype).itemsize
            if size < 0 or offset > info["base_bytes"]:
                raise ValueError("Mismatched snapshot lengths")
            if key not in shapes:
                f.seek(offset)
                continue
            if key in data or (tuple(shape), dtype) != shapes[key]:
                raise ValueError("Unexpected field: "+key)
            x = np.fromfile(f, dtype, count=size).reshape(shape)
            if not np.isfinite(x).all():
                raise ValueError("Nonfinite field: "+key)
            data[key] = x
    if set(data)!=set(shapes) or offset!=info["base_bytes"]:
        raise ValueError("Missing or incomplete account data")
    return data


def realised(base, level, elastic, outstanding):
    """Same as the household readout, not the value of goods in the wallet."""
    weights = base.astype(np.float64)
    need = weights + np.maximum(level.astype(np.float64)-1., 0.)[:,None] * elastic
    return np.maximum(need-outstanding,0.).sum(1)/weights.sum(1)


def corr(x, y):
    if np.ptp(x)==0 or np.ptp(y)==0:
        return None
    return float(np.corrcoef(x, y)[0,1])


def sample(folder, expected, row):
    links, info = directed_reach.frame(folder, expected)
    n, k = links.shape
    if info["cycle"]!=row["cycle"] or k!=100 or info["config"]["goods"]!=k:
        raise ValueError("Missing period or wrong product set")
    data = account(folder, info, {
        "period": ((n,len(day.CALENDAR)), "<f4"),
        "live": ((n,day.WIDE,k), "<f4"),
        "pending": ((n,k), "<f4"),
        "market.elastic_need": ((k,), "<f4"),
        "innate_efficiency": ((n,k), "<f4"),
    })
    live = data["live"]
    base = live[:,day.FIELDS.index("base_need"),:]
    mask = live[:,day.FIELDS.index("talent_mask"),:].copy()
    innate = data["innate_efficiency"]
    if not np.array_equal(innate, info["config"]["initial_efficiency"] +
                         mask*info["config"]["gifted_efficiency_bonus"]):
        raise ValueError("Initial ability is not invariant")
    living = realised(base, data["period"][:,day.CALENDAR.index("needs_level")],
                      data["market.elastic_need"], data["pending"])
    computed = _distribution_snapshot(living)
    actual = [row["living_standard_"+m] for m in ("gini","top_decile_share","mean","median")]
    np.testing.assert_allclose(computed, actual, rtol=2e-12, atol=1e-10)
    incoming = np.bincount(links.ravel(), minlength=n)
    if incoming.sum() != n*k:
        raise ValueError("Directed degree mismatch")
    stats = dict(cycle=row["cycle"], archive=expected, living_mean=float(living.mean()),
                 gini=float(computed[0]), living_vs_incoming=corr(living, incoming),
                 living_vs_initial_count=corr(living, mask.sum(1)),
                 incoming_vs_initial_count=corr(incoming, mask.sum(1)),
                 zero_incoming=int(np.sum(incoming==0)), above_capacity=int(np.sum(incoming>k)),
                 max_incoming=int(incoming.max()))
    return incoming, living, mask, stats


def prediction(outcome, previous, other, talent, test, perm):
    """Linear controls with curvature for the lagged outcome; no training on the test set."""
    n = len(outcome)
    train = ~test
    a = previous.astype(np.float64)
    b = other.astype(np.float64)
    centered = (a - a[train].mean())/max(1e-12,a[train].std())
    extra = (b - b[train].mean())/max(1e-12,b[train].std())
    origin = np.column_stack((np.ones(n),talent))
    controls = np.column_stack((origin, centered, centered**2))
    denominator = np.square(outcome[test]-outcome[train].mean()).sum()
    if not denominator>0 or not train.any() or not test.any():
        raise ValueError("Non-varying response or empty holdout")

    def fit(x):
        beta = np.linalg.lstsq(x[train],outcome[train],rcond=None)[0]
        error = outcome[test] - x[test]@beta
        return float(1.-(error@error)/denominator), float(beta[-1])

    talent_only = fit(origin)[0]
    prior_only = fit(controls)[0]
    augmented, shift = fit(np.column_stack((controls, extra)))
    shuffled = fit(np.column_stack((controls, extra[perm])))[0]
    return dict(r2_initial_abilities=talent_only, r2_with_prior=prior_only,
                r2_with_both=augmented, extra_r2=augmented-prior_only,
                shuffled_extra_r2=shuffled-prior_only, change_per_sd=shift)


def deciles(values):
    """Fractional inclusion for ties at either boundary, not a tie break by ID."""
    n = len(values)
    size = n/10.
    def tail(x):
        cutoff = np.partition(x, int(np.ceil(size))-1)[int(np.ceil(size))-1]
        lower = x<cutoff
        equal = x==cutoff
        weight = (size-lower.sum())/equal.sum()
        return lower.astype(float) + weight*equal
    return tail(values), tail(-values.astype(float))


def link(before, after, test, perm):
    degree, living, innate, prev = before
    future, welfare, same, curr = after
    if not np.array_equal(innate,same) or prev["cycle"]>=curr["cycle"]:
        raise ValueError("Mismatched identities across dates")
    low_d, high_d = deciles(degree)
    low_l, high_l = deciles(living)
    _, final_l = deciles(welfare)
    _, final_d = deciles(future)
    groups = {}
    for key, w in (("few_incoming",low_d),("many_incoming",high_d),
                   ("low_living",low_l),("high_living",high_l)):
        groups[key] = {m:float(np.average(arr,weights=w)) for m, arr in
            (("before_living",living),("after_living",welfare),
             ("before_incoming",degree),("after_incoming",future),
             ("later_living_top10",final_l),("later_incoming_top10",final_d))}
    return dict(start=prev["cycle"], end=curr["cycle"], deciles=groups,
                same_living=corr(living,welfare), same_incoming=corr(degree,future),
                incoming_to_living=corr(degree,welfare), living_to_incoming=corr(living,future),
                forecast_living=prediction(welfare,living,degree,innate,test,perm),
                forecast_incoming=prediction(future,degree,living,innate,test,perm))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--long", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=22489)
    args = parser.parse_args()
    if args.out.exists() or args.seed<0:
        parser.error("Choose a fresh output and nonnegative seed")
    _worker_setup(8)
    with AwakeGuard():
        deps = {}
        source = read(args.long, deps)
        p = source["panels"][0]
        n = p["config"]["population"]
        if len(p["archives"])<2 or p["mode"]!="Both" or n<1024:
            raise ValueError("Need at least two usable snapshots")
        rng = np.random.default_rng(args.seed)
        index = np.arange(n)
        test = rng.permutation(n)%5==0
        permutation = index.copy()
        for subset in (test, ~test):
            permutation[subset] = rng.permutation(index[subset])
        result = dict(scope=__doc__, deps=deps, script=digest(Path(__file__)), workers=8,
                      priority=priority(), seed=args.seed, simulation_seed=p["config"]["seed"],
                      n=n, holdout=int(test.sum()), dates=[], intervals=[])
        previous = first = None
        for saved in p["archives"]:
            i = saved["day"]
            folder = Path(source["path"])/f"gpu_{i:07d}"
            point = sample(folder, saved["sha256"], p["rows"][i-1])
            snap = next(x for x in p["samples"] if x["cycle"]==i)
            np.testing.assert_allclose(snap["in_vs_living"],point[3]["living_vs_incoming"],atol=1.e-11)
            result["dates"].append(point[3])
            if previous is not None:
                result["intervals"].append(link(previous,point,test,permutation))
            else:
                first = point
            previous = point
        result["whole"] = link(first,previous,test,permutation)
        result["complete"] = True
        _atomic_write_json(args.out,result)
        print([(r["end"],round(r["forecast_living"]["extra_r2"],4),
                round(r["forecast_incoming"]["extra_r2"],4)) for r in result["intervals"]])


if __name__=="__main__":
    main()

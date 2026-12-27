"""Descriptive and fixed-history transparency audit for actual payments."""
from collections import Counter, deque
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import AGENTS, GOODS, SIZE, observe, summarize
from scripts.equal_capture import BEGIN, OUT, SEEDS, TRACE
from scripts.mature_capture import FIRST, LAST


def signal(seller, scale):
    e, v, b = seller.astype(float).T
    return .5*(e/(e+scale)+np.sqrt(b*v/(v+scale)))


def sensitivity(loss, seller, ratio):
    # A reset is at 0.70 until the next end-of-turn update. Even a new link
    # with zero reputation receives a positive pair activity adjustment then.
    reset = loss >= .299999
    s = np.where(reset, 0., signal(seller, np.maximum(1., 4*np.sqrt(ratio))))
    neutral = np.where(reset, 0., signal(seller, 4.))
    before = loss/(1-.5*s)
    if np.max(before) > .300002:
        raise AssertionError("Inconsistent stored reputation")
    return dict(reset=reset, signal=s, no_signal=before, stronger=before*(1-.75*s),
                strongest=before*(1-s), neutral=before*(1-.5*neutral),
                neutral_strong=before*(1-.75*neutral))


def matched(out, key, group, wide, narrow, loss):
    """Same directed dyad, turn and recipient talent; one vote per stratum."""
    if not np.any(group):
        return
    _, code = np.unique(key[group], return_inverse=True)
    stats = []
    for select in (wide, narrow):
        n = np.bincount(code, weights=select[group])
        stats.append(np.bincount(code, weights=loss[group]*select[group])/np.maximum(n, 1))
    w, z = stats
    ok = (w > 0) & (z > 0)
    out.update(dict(strata=int(ok.sum()), broad=float(w[ok].sum()), narrow=float(z[ok].sum()),
                    lower=int((w[ok] < z[ok]).sum())))


def audit(seed):
    name = f"{seed}_inventory_bid"
    trace, dest = TRACE/name, OUT/name
    talent = np.load(dest/"talent.npy")
    base = np.load(dest/"base.npy").astype(float)
    ratio = base/base.mean(axis=1, keepdims=True)
    past = deque(maxlen=5)
    dates = np.zeros(AGENTS**2, np.int16)
    swaps = np.zeros(SIZE*GOODS, np.int16)
    groups = {}
    for n in range(BEGIN, LAST+1):
        with np.load(trace/f"trade_{n}.npz") as f:
            t, unique = f["trades"], f["good_none"]
        day = observe(t, n, dates, swaps)
        if n >= FIRST:
            hist = summarize(past)
            use = ~t["inventory"]
            a, b, x, y = [t[k][use] for k in ("actor", "peer", "x", "y")]
            idx = a*GOODS+y
            active = (hist["count"][idx] >= 10) & (hist["breadth"][idx] >= 2)
            wide = hist["kinds"][idx] >= 6
            persistent = hist["days"][idx] == 5
            new = day["pair"] < n-5
            rare = y < 8
            gifted = talent[b, y] > 0
            loss = 1-t["y_net"][use]/t["y_gross"][use]
            other = 1-t["x_net"][use]/t["x_gross"][use]
            with np.load(dest/f"q_{n}.npz") as f:
                missing = f["meta"][use, 0] < 0
            with np.load(dest/f"pre_{n}.npz") as f:
                seller = f["seller"][use]
            np.testing.assert_allclose(loss[missing], .3, atol=1e-6)
            values = sensitivity(loss, seller, ratio[a, y])
            values.update(loss=loss, other=other, new=new, missing=missing, gifted=gifted, unique=unique,
                          below10=loss < .10, below5=loss < .05, breadth=seller[:, 2],
                          twice=(1-loss)**2, twice_strong=(1-values["stronger"])**2,
                          twice_neutral_strong=(1-values["neutral_strong"])**2)
            media = active & wide & persistent
            receiver = b*GOODS+y
            experienced = ((hist["count"][receiver] >= 10) & (hist["breadth"][receiver] >= 2)
                           & (hist["kinds"][receiver] >= 6) & (hist["days"][receiver] == 5))
            for label, scope in (("any", media), ("new", media & new),
                                 ("new_ungifted", media & new & ~gifted),
                                 ("new_known", media & new & ~gifted & ~missing),
                                 ("new_missing", media & new & missing)):
                for tag, cond in (("familiar", experienced), ("other", ~experienced)):
                    mask = scope & cond
                    out = groups.setdefault("receiver_"+label+"_"+tag, Counter())
                    out["n"] += int(mask.sum())
                    for k, v in values.items():
                        out[k] += float(v[mask].sum(dtype=float))
            # Within the same barter compare one broad and one other leg;
            # neither inventory acquisition nor a payment label proves motive.
            keys = np.c_[t["actor"]*GOODS+t["y"], t["peer"]*GOODS+t["x"]]
            broad = ((hist["count"][keys] >= 10) & (hist["breadth"][keys] >= 2)
                     & (hist["kinds"][keys] >= 6) & (hist["days"][keys] == 5))
            mixed = broad[:, 0] != broad[:, 1]
            legs = 1-np.c_[t["y_net"]/t["y_gross"], t["x_net"]/t["x_gross"]]
            comparable = (talent[t["peer"], t["y"]] == talent[t["actor"], t["x"]])
            for label, selection in (("mixed_barter", mixed), ("same_skill", mixed & comparable),
                                     ("inventory_skill", mixed & comparable & ~use),
                                     ("consumption_skill", mixed & comparable & use)):
                rows = legs[selection]
                same = broad[selection]
                out = groups.setdefault(label, Counter())
                out.update(dict(strata=len(rows), broad=float(rows[same].sum()),
                                narrow=float(rows[~same].sum()), lower=int((rows[same] < rows[~same]).sum())))
            for tag, scope in (("all", np.ones(len(a), bool)), ("rare", rare), ("common", ~rare)):
                for label, mask in (("payments", scope), ("media", media), ("rest", ~media),
                                    ("new_media", media & new), ("new_rest", ~media & new),
                                    ("pivotal_media", media & unique),
                                    ("active_narrow", active & ~wide), ("active_wide", active & wide),
                                    ("ungifted_media", ~gifted & media), ("ungifted_rest", ~gifted & ~media),
                                    ("long_media", (hist["breadth"][idx] >= 10) & media)):
                    m = scope & mask
                    out = groups.setdefault(tag+"_"+label, Counter())
                    out["n"] += int(m.sum())
                    for k, v in values.items():
                        out[k] += float(v[m].sum(dtype=float))
                key = (a*AGENTS+b)*2+gifted
                matched(groups.setdefault(tag+"_matched", Counter()), key, scope, media, ~media, loss)
                matched(groups.setdefault(tag+"_active_matched", Counter()), key, scope & active,
                        wide, ~wide, loss)
                # Same dyad, prior activity bin and different goods.
                bin_id = np.floor(np.log2(np.maximum(1, hist["count"][idx]))).astype(int)
                matched(groups.setdefault(tag+"_bin_matched", Counter()), key*32+bin_id,
                        scope & active, wide, ~wide, loss)
        past.append(day)
    return groups


if __name__ == "__main__":
    _worker_setup(8)
    with AwakeGuard():
        results = {seed: audit(seed) for seed in SEEDS}
    Path("experiment_results/equal_transparency.json").write_text(json.dumps(
        dict(units="Sums over actual consumption payments (divide by n) or paired strata "
             "(divide by strata); conditional estimates not simulated paths.", arms=results),
        indent=1, allow_nan=False))

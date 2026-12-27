"""Pair two dates of one agent-good, with explicit controls for history overlap."""
import argparse
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.power_guard import AwakeGuard
from scripts.necessity_forecast import SOURCE, TRACE, SEEDS, FIRST, LAST, GOODS, SIZE, experience

BANDS = {"adjacent":list(range(3, 8)), "apart":list(range(8, 21)),
         "distant":list(range(21, LAST-FIRST+1))}
FIELDS = ("use","none","stranger_none","tight")


def accumulate(row, choose, first_critical, i, j, d):
    a,b = i[choose],j[choose]
    earlier = first_critical[choose]
    hi = np.where(earlier,a,b)
    lo = np.where(earlier,b,a)
    row["n"] = row.get("n",0)+len(a)
    for k in FIELDS:
        yes, no = d[k][hi], d[k][lo]
        for tag,mask in (("plus",yes),("minus",no),("plus_only",yes & ~no),("minus_only",no & ~yes)):
            label = k+"_"+tag
            row[label] = row.get(label,0)+int(mask.sum())


def compare_dates(d, lag, dest):
    # Fixed-lag pairs; report both temporal directions. A record may recur across pairs.
    idx = np.full((LAST-FIRST+1,SIZE), -1, np.int32)
    day = d["cycle"] - FIRST
    idx[day, d["key"]] = np.arange(len(day))
    cover = np.floor(np.log2(np.maximum(1.e-10,d["cover"])))
    for a in range(len(idx)-lag):
        both = (idx[a]>=0) & (idx[a+lag]>=0)
        i,j = idx[a,both],idx[a+lag,both]
        same = (d["paid"][i] == d["paid"][j]) & (d["paid"][i]>0)
        same &= (d["critical"][i] > 0) != (d["critical"][j] > 0)
        i,j = i[same],j[same]
        if not len(i):
            continue
        rare = (d["key"][i] % GOODS) < 8
        earlier = d["critical"][i] > 0
        count = d["count"][i] == d["count"][j]
        exact = count & (cover[i] == cover[j])
        role = d["role"][i] == d["role"][j]
        relaxed = np.floor(np.log2(d["count"][i])) == np.floor(np.log2(d["count"][j]))
        for good, mask in (("rare",rare),("other",~rare)):
            rows = dest.setdefault(good,{})
            for label, cond in (("paid",True), ("counts",count), ("main",exact),
                                ("same_role",exact & role), ("coarse",relaxed & role & (cover[i]==cover[j])),
                                ("first",exact & earlier), ("second",exact & ~earlier)):
                accumulate(rows.setdefault(label,{}),mask & cond,earlier,i,j,d)


def run(seed):
    with np.load(SOURCE/f"{seed}_inventory_bid"/"holdings.npz") as src:
        eligible = src["paid"] > 0
        d = {k:src[k][eligible] for k in ("key","cycle","paid","role","cover","count",*FIELDS)}
    past = experience(TRACE,seed)
    t = d["cycle"]-FIRST
    for i,k in enumerate(("count","paid")):
        np.testing.assert_array_equal(past[t,i,d["key"]],d[k])
    d["critical"] = past[t,2,d["key"]]
    result = {}
    for band,lags in BANDS.items():
        dest = result[band] = {}
        for lag in lags:
            compare_dates(d, lag, dest)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    args = p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        report = dict(lags=BANDS, arms={s:run(s) for s in SEEDS})
    args.out.write_text(json.dumps(report,indent=1))

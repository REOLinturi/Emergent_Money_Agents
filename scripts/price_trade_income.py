"""Separate delivered quantities, stock changes and valued net trade; no behavioral changes."""
import argparse
import json
from pathlib import Path
import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.long_run import _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.continue_price_network import verified_states, schedule
from scripts.price_network_stats import compare, corr, distribution, ranks, tails


FIELDS = ("living fixed target production output income equal_units assets stock_units "
          "spending net_transfers skill retail volume").split()
SPLITS = ("income","living","fixed","production","assets","volume","retail","output")


def subgroups(data, weight):
    n = len(weight)
    if np.any((weight<0)|(weight>1)) or not np.isclose(weight.sum(),.1*n):
        raise ValueError("Invalid group")
    out = {k:float(weight@v/weight.sum()) for k,v in data.items()}
    for k in ("living","spending","output","production","income","assets","volume"):
        all_mean = data[k].mean()
        out[k+"_share"] = float(out[k]*.1/all_mean) if all_mean>0 else None
    if out["living"]>0:
        out["value_per_living"] = out["spending"]/out["living"]
    return out


def contrast(high,low):
    diff = {k:high[k]-low[k] for k in ("income","production","net_transfers","balance_residual",
                                       "spending","stored","living","fixed")}
    np.testing.assert_allclose(diff["income"],diff["production"]+diff["net_transfers"]-diff["balance_residual"],
                               rtol=2.e-10,atol=1.e-7)
    np.testing.assert_allclose(diff["income"],diff["spending"]+diff["stored"],rtol=2.e-10,atol=1.e-7)
    return diff


def interval(measures,previous=None):
    vals = dict(measures)
    vals["stored"] = vals["income"]-vals["spending"]
    # This includes the small f32 reporting residual. Independent aggregate spoilage
    # and physical inventory checks at the simulator boundary are in the journals.
    vals["balance_residual"] = vals["production"]+vals["net_transfers"]-vals["income"]
    if min(vals["living"])<=0 or not np.isfinite(list(vals.values())).all():
        raise ValueError("Incomplete material accounts")
    result = dict(state={k:distribution(v) for k,v in vals.items()},
                  associations={},current={},lagged={},mobility={})
    for k in SPLITS:
        result["associations"][k] = {m:corr(ranks(vals[k]),ranks(vals[m])) for m in SPLITS}
        for label,groups in (("current",vals),("lagged",previous)):
            if groups is None:
                continue
            endpoints = {side:subgroups(vals,tails(sign*groups[k])) for side,sign in (("low",1),("high",-1))}
            endpoints["differences"] = contrast(endpoints["high"],endpoints["low"])
            result[label][k] = endpoints
        if previous is not None:
            result["mobility"][k] = compare(previous[k],vals[k])
    return result


def report(folder):
    config = json.loads((folder/"trial.json").read_bytes())
    doc = verified_states(folder,config)
    start,end = config["start"],config["end"]
    if doc["cycles"]!=end or end%500:
        raise ValueError("Incomplete or unbalanced series")
    n = config["config"]["population"]
    ans = dict(complete=digest(folder/"complete.json"),n=n,start=start,end=end,periods={})
    block_edges = schedule(start,end)
    previous = None
    for first in range(start+1,end+1,500):
        frames = {k:np.zeros(n) for k in FIELDS}
        count = 0
        residual = 0.
        for limit in block_edges:
            if not first<=limit<first+500:
                continue
            rows = json.loads((folder/f"rows_{limit}.json").read_bytes())
            with np.load(folder/f"block_{limit}.npz") as f:
                if [x["cycle"] for x in rows]!=list(range(first+count,first+count+len(rows))):
                    raise ValueError("Noncontiguous blocks")
                charts = [z["checks"] for z in rows]
                for name in FIELDS:
                    data = f[name]
                    if data.shape!=(len(rows),n):
                        raise ValueError("Missing complete agent outcomes")
                    if name in ("income","production","net_transfers"):
                        key = {"income":"income","production":"output","net_transfers":"tce"}[name]
                        expected = np.array([z[key] for z in charts])
                        np.testing.assert_allclose(data.sum(axis=1),(-1 if key=="tce" else 1)*expected,
                                                   rtol=1.e-9,atol=1.e-6)
                    frames[name] += data.sum(axis=0,dtype=float)
                for z in charts:
                    gap = z["output"]-z["tce"]-z["spoiled"]-z["income"]
                    residual = max(residual,abs(gap)/max(z["output"],1.))
                count += len(rows)
        if count!=500 or residual>1.e-5:
            raise ValueError("Invalid period accounts")
        frames = {k:v/500 for k,v in frames.items()}
        result = interval(frames,previous)
        result["max_residual_fraction"] = residual
        ans["periods"][str(first+499)] = result
        previous = frames
    return ans


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folders",type=Path,nargs="+",required=True)
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        results = {d.as_posix():report(d) for d in args.folders}
        if len(results)!=len(args.folders):
            raise ValueError("Duplicate trial")
        _atomic_write_json(args.out,dict(reports=results,script=digest(Path(__file__))))

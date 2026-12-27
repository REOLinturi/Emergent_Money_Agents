"""Audit small negative private surpluses. Replay only missing exception detail."""
import argparse
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.engine import SimulationEngine
from emergent_money.long_run import _metrics_payload, load_checkpoint, _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.mature_capture import as_trades
from scripts.run_price_trials import configuration, ROOT, ARMS, SEEDS, diagnostics


def verify(item):
    u,v = item["x_net"],item["y_net"]
    tx,ty = item["tx"],item["ty"]
    bid,ask,peer,other = [item[k] for k in ("bid_x","ask_y","bid_y","ask_x")]
    # In the actual units of Y delivered for X, not score units.
    low, high = other/(peer*tx), bid*ty/ask
    np.testing.assert_allclose([v/u,bid*u-ask*v/ty,peer*v-other*u/tx],
                               [(low+high)/2,item["gain_a"],item["gain_b"]],rtol=1.e-10,atol=1.e-8)
    return dict(item,lower=low,upper=high,
                explained_by_f32=item["score32"]>0>=item["score64"],
                loss_per_own_tce_a=ratio(-item["gain_a"],ask*(v/ty-v)),
                loss_per_own_tce_b=ratio(-item["gain_b"],other*(u/tx-u)))


def ratio(num, denom):
    return max(0.,num)/denom if denom>0 else None


def audit(root, seed, arm):
    folder = root/f"{seed}_{arm}"
    prices = [json.loads(r) for r in (folder/"prices.jsonl").read_bytes().splitlines()]
    stats = (folder/"metrics.jsonl").read_bytes().splitlines()
    if [r["cycle"] for r in prices]!=list(range(1,501)) or len(stats)!=len(prices):
        raise ValueError(f"Incomplete run {folder}")
    e = None
    data = {}
    for p in prices:
        if p["negative"]==0:
            continue
        n = p["cycle"]
        path = folder/f"border_{n}.json"
        if not path.exists():
            start = max(i for i in (0,40,150,300,490) if i<n)
            if e is None or e.cycle<start:
                cfg = configuration(seed,arm)
                e = load_checkpoint(folder/f"state_{start}") if start else SimulationEngine.create(cfg)
                if e.config!=cfg or e.cycle!=start:
                    raise ValueError("Wrong boundary checkpoint")
                e._inventory_choice_stride = 1_000_000
            print(folder, "recovering", e.cycle, n, flush=True)
            while e.cycle<n:
                before = e.state.purchase_price.copy(),e.state.sales_price.copy()
                m = _metrics_payload(e.step(),e)
                if m!=json.loads(stats[e.cycle-1]):
                    raise ValueError(f"Different trajectory: {folder} {e.cycle}")
            exceptions = []
            row = diagnostics(before,as_trades(e),e.state,exceptions)
            if any(row[k]!=p[k] for k in row):
                raise ValueError("Different transaction trace")
            _atomic_write_json(path,dict(cycle=n,exceptions=exceptions,replay=digest(native_binary_path())))
        values = json.loads(path.read_bytes())
        if values["cycle"]!=n or len(values["exceptions"])!=p["negative"]:
            raise ValueError("Exception count mismatch")
        if max(-min(i["gain_a"],i["gain_b"]) for i in values["exceptions"])!=p["loss_max"]:
            raise ValueError("Largest loss mismatch")
        data[n] = [verify(i) for i in values["exceptions"]]
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=tuple(ARMS))
    parser.add_argument("--out",type=Path,default=Path("experiment_results/price_borders.json"))
    args = parser.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        results = {f"{s}_{a}":audit(args.root,s,a) for s in args.seeds for a in args.arms}
    all_cases = [item for run in results.values() for rows in run.values() for item in rows]
    print("exceptions",len(all_cases),"f32",sum(r["explained_by_f32"] for r in all_cases))
    args.out.write_text(json.dumps(results,indent=1,allow_nan=False)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()

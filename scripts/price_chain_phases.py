"""Cross-check inferred flow chronology against historical *intermediate* inventories."""
import argparse
from pathlib import Path
import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.long_run import _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.price_material_audit import flows


def compare(r, trained):
    t = r["trades"]
    a,b,x,y = (t[k] for k in ("actor","peer","x","y"))
    own = ~t["inventory"]
    delta,begin = flows(r["opening"],t)
    used = begin-r["after_prepare"]
    after_buy = r["after_prepare"].copy()
    np.add.at(after_buy,(a[own],y[own]),-t["y_gross"][own])
    added = r["after_production"]-after_buy
    after_sell = r["after_production"].copy()
    np.add.at(after_sell,(a[~own],x[~own]),t["x_net"][~own])
    np.add.at(after_sell,(a[~own],y[~own]),-t["y_gross"][~own])
    leisure = r["after_close"]-after_sell+r["spoilage"]
    direct = np.zeros_like(used)
    np.add.at(direct,(a[own],x[own]),t["x_net"][own])
    observed = r["closing"]-r["opening"]-delta+direct+used+r["spoilage"]
    late = a>b
    closing = r["after_close"].copy()
    # Both legs must retain chronological order even for repeated directions.
    np.add.at(closing,(b[late].repeat(2),np.column_stack((x[late],y[late])).ravel()),
              np.column_stack((-t["x_gross"][late],t["y_net"][late])).ravel())
    eps = 2.e-8+1.e-7*r["spoilage"]
    np.testing.assert_allclose(closing,r["closing"],atol=2.e-8,rtol=1.e-10)
    if np.min(used)<-2.e-8 or np.min(added)<-2.e-8 or (leisure < -eps).any():
        raise ValueError("Negative source")
    err1 = np.abs(added-trained*observed)
    err2 = np.abs(leisure-~trained*observed)
    if np.any((err1>eps)|(err2>eps)):
        raise ValueError("Wrong order of production")
    tce = sum(np.bincount(t[k],weights=t[k+"_gross"]-t[k+"_net"],minlength=used.shape[1])
              for k in ("x","y"))
    np.testing.assert_allclose(tce,r["tce"],atol=2.e-8,rtol=1.e-10)
    return dict(cells=used.size,trades=len(t),taken=float(used.sum()),trained=float(added.sum()),
                leisure=float(leisure.sum()),max_production_error=float(np.maximum(err1,err2).max()),
                max_allowance_used=float((np.maximum(err1,err2)/eps).max()),
                max_end_error=float(np.abs(closing-r["closing"]).max()))


def check(folder,first,last):
    with np.load(folder/"checkpoint_latest.npz") as x:
        skill = x["state__talent_mask"]>0
    data = {}
    closing = None
    for cycle in range(first,last+1):
        path = folder/f"{cycle}.npz"
        with np.load(path) as x:
            row = dict(x)
        if closing is not None:
            np.testing.assert_array_equal(closing,row["opening"])
        data[cycle] = dict(sha=digest(path),**compare(row,skill))
        closing = row["closing"]
    return data


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("runs/inventory_circulation_20_50_2039_2053"))
    p.add_argument("--out",type=Path,default=Path("experiment_results/price_chain_phases.json"))
    args = p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        results = {d.name:check(d,20,50) for d in sorted(args.root.glob("*_inventory_bid"))}
        if len(results)!=2:
            raise ValueError("Expected the two independent historical ledgers")
        _atomic_write_json(args.out,dict(trace=digest(args.root/"experiment.json"),
                                      root=str(args.root),script=digest(Path(__file__)),results=results))
        for name,rows in results.items():
            print(name,sum(x["trades"] for x in rows.values()),max(x["max_end_error"] for x in rows.values()))

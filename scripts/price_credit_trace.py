"""Identify the first economically visible divergence in the held-out credit correction."""
from pathlib import Path
import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path, array_fields
from emergent_money.long_run import load_checkpoint, _metrics_payload, _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.audit_price_search import FIELDS
from scripts.compare_price_decisions import read
from scripts.mature_capture import as_trades
from scripts.price_observation_audit import credits
from scripts.price_credit_boundary import details, first_difference
from scripts.run_price_trials import journal_rows, decision_hashes, configuration


def first_row(a,b):
    common = min(len(a),len(b))
    mask = a[:common]!=b[:common]
    pos = np.flatnonzero(mask.any(axis=1) if mask.ndim==2 else mask)
    if not len(pos) and len(a)==len(b):
        return None
    i = int(pos[0]) if len(pos) else common
    def describe(arr):
        if i>=len(arr):
            return None
        row = arr[i]
        if arr.dtype.names:
            return {k:row[k].item() for k in arr.dtype.names}
        return dict(zip(FIELDS,row.tolist(),strict=True))
    return dict(order=i, original=describe(a), complete=describe(b))


def trace(root,seed,first,last):
    models, logs = [], []
    for arm in ("delivery","retail"):
        folder = root/f"{seed}_{arm}"
        source = read(folder/"verified.json")
        e = load_checkpoint(folder/f"state_{first}")
        if e.cycle!=first or e.config!=configuration(seed,arm):
            raise ValueError("Wrong checkpoint")
        e._inventory_choice_stride = 1_000_000
        e._trace_price_attempts = True
        models.append(e)
        files = (folder/"metrics.jsonl",folder/"prices.jsonl")
        if any(digest(k)!=source[k.stem+"_sha256"] for k in files):
            raise ValueError("Altered journal")
        logs.append([journal_rows(k,500) for k in files])
    a,b = models
    def differences():
        changes = {}
        right = dict(array_fields(b.state))
        for k,x in array_fields(a.state):
            y = right[k]
            if not np.array_equal(x,y):
                changes[k] = int((x!=y).sum())
        return changes
    if differences():
        raise ValueError("Need equal initial states")
    result = dict(seed=seed,first=first,last=last,rounded=[],price=None,
                  changes={},different_attempt=None,different_trade=None,matched_trades=0)
    for n in range(first+1,last+1):
        before = a.state.purchase_price.copy(), a.state.sales_price.copy()
        pairs = []
        for e,(ms,ps) in zip(models,logs):
            m = _metrics_payload(e.step(),e)
            t = as_trades(e)
            digests = decision_hashes(e,t)
            if m!=ms[n-1] or any(ps[n-1][k]!=v for k,v in digests.items()):
                raise ValueError(f"Different journal for period {n}")
            pairs.append((e._price_attempts.reshape(-1,len(FIELDS)),t))
        if not result["different_attempt"]:
            first_attempt = first_row(pairs[0][0],pairs[1][0])
            if first_attempt:
                result["different_attempt"] = dict(cycle=n,**first_attempt)
        if not result["different_trade"]:
            first_trade = first_row(pairs[0][1],pairs[1][1])
            if first_trade:
                result["different_trade"] = dict(cycle=n,**first_trade)
                result["matched_trades"] += first_trade["order"]
            else:
                result["matched_trades"] += len(pairs[0][1])
        if not result["price"]:
            t = pairs[0][1]
            _,_,ok,_,_ = credits(t,before,(a.state.purchase_price,a.state.sales_price))
            for idx in np.flatnonzero(~ok):
                result["rounded"].append(dict(cycle=n,**details(t,before,a.state,idx)))
            diff = first_difference(a.state,b.state)
            if diff:
                j = diff["agent"],diff["good"]
                result["price"] = dict(cycle=n, **diff, old=[float(v[j]) for v in before],
                    memory=[e.state.price_observations[j].tolist() for e in models])
        d = differences()
        if d:
            result["changes"][n] = d
    return result


if __name__=="__main__":
    _worker_setup(8)
    root = Path("runs/price_holdout")
    with AwakeGuard():
        result = trace(root,2113,300,378)
        if result["price"]["cycle"]!=377 or result["different_attempt"]["cycle"]!=378:
            raise ValueError("Expected first difference in 377-378")
        _atomic_write_json(Path("experiment_results/price_holdout_credit.json"),
                           dict(script=digest(Path(__file__)), binary=digest(native_binary_path()), **result))
        print(result["price"],result["different_attempt"])

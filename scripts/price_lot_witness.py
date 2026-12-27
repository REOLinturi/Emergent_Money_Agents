"""Reproduce the first apparent negative production on the large shelf and test the forward ledger."""
import argparse
import json
from math import fsum
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.long_run import _metrics_payload, _atomic_write_json, load_checkpoint
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.mature_capture import as_trades
from scripts.observe_price_chains import history
from scripts.price_chain_events import events, MADE
from scripts.price_lot_sources import KEYS, forward
from scripts.run_price_trials import decision_hashes


def audit(witness):
    first = json.loads(witness.read_bytes())
    folder = Path(first["trial"].replace("\\","/"))
    case = first["examples"][0]
    if first["bad"]!=1 or case["sales"]!=0 or case["used"]!=0. or case["produced"]!=0.:
        raise ValueError("This audit is for an unambiguous no-production credit case")
    if digest(folder/"complete.json")!=first["source"]:
        raise ValueError("Wrong transaction history")
    e = load_checkpoint(folder/"state_300")
    e._inventory_choice_stride = 1_000_000
    e._trace_price_attempts = True
    ref = history(folder,301,first["cycle"])
    for tick in range(301,first["cycle"]+1):
        pre = {key:getattr(e.state,key).copy() for key in KEYS}
        metrics = _metrics_payload(e.step(),e)
        t = as_trades(e)
        if not (e.cycle==tick and metrics==ref[tick][0] and decision_hashes(e,t)==ref[tick][1]):
            raise ValueError(f"Different history at {tick}")
        del e._price_attempts
        try:
            events(e.config,pre["stock"],pre["efficiency"],e.state,t,tick==301)
        except ValueError as err:
            if first["msg"]!=str(err) or tick!=first["cycle"]:
                raise
            break
    else:
        raise ValueError("The prior failure could not be reproduced")
    ledger,_,report = forward(e.config,pre,e.state,t,tick,False)
    k,g = case["who"], case["good"]
    item = ledger[ledger["good"]==g]
    transfers = item[(item["target"]==k)|(item["source"]==k)]
    stock = float(pre["stock"][k,g])
    start = stock
    changes = []
    for r in transfers:
        if r["source"]==k:
            if r["kind"]==MADE or r["target"]!=k or r["gross"]!=case["taken"]:
                raise ValueError("Unexpected production or shipment")
            changes.append(-float(r["gross"]))
        else:
            changes.append(float(r["net"]))
        stock += changes[-1]
    incoming = [q for q in changes if q>0.]
    stable = fsum([stock,-start,*(-q for q in changes)])
    if (stock!=case["end"] or stock!=e.state.stock[k,g] or start!=case["initial"]
            or stable!=case["other"] or len(incoming)!=case["receipts"]
            or report["minimum"]!=case["made"] or report["negative"]!=1):
        raise ValueError("The archived witness is not on this path")
    return dict(cycle=tick,agent=k,good=g,old_residual=case["made"],compensated=stable,
                opening=start,closing=stock,forward_error=stock-case["end"],deltas=changes,
                check=report, native=digest(native_binary_path()),source=first["source"],
                scripts={k:digest(Path(__file__).with_name(k)) for k in
                         (Path(__file__).name,"price_lot_sources.py","price_chain_events.py")},
                witness=digest(witness))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--source",type=Path,default=Path("experiment_results/price_assortment_first_mismatch.json"))
    args = p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        _atomic_write_json(args.out,audit(args.source))

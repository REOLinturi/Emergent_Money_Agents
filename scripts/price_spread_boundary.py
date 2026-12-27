"""Reproduce the observed f32 quote collapse and check its first causal boundary."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path, array_fields
from emergent_money.long_run import _metrics_payload, load_checkpoint, _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.benchmark_price_search import read_control
from scripts.mature_capture import as_trades
from scripts.price_policy_panel import ADDITIONAL

STOPPED = Path("runs/price_confirmation/2063_personal")
FIXED = ADDITIONAL/"2063_personal"


def replay(module):
    e = load_checkpoint(STOPPED)
    e._inventory_choice_stride = 1_000_000
    if e.cycle != 475:
        raise ValueError("Expected c475 recovery point")
    with (patch("emergent_money.legacy_cycle_native._load_native_search_module",return_value=module),
          patch("emergent_money.legacy_search_backend._load_native_search_module",return_value=module)):
        observed = []
        for _ in range(4):
            observed.append((_metrics_payload(e.step(),e),as_trades(e).copy()))
    return e,observed


def check(old):
    from emergent_money.legacy_cycle_native import _load_native_search_module
    path = old.resolve()
    if digest(path) != json.loads((STOPPED/"trial.json").read_bytes())["binary"]:
        raise ValueError("Expected the original pre-spread build")
    left,x = replay(read_control(path))
    right,y = replay(_load_native_search_module())
    journals = {}
    for key in ("metrics","prices"):
        a = [json.loads(row) for row in (STOPPED/(key+".jsonl")).read_bytes().splitlines()]
        b = [json.loads(row) for row in (FIXED/(key+".jsonl")).read_bytes().splitlines()]
        if len(a)!=478 or len(b)!=500:
            raise ValueError("Incomplete source")
        for i, row in enumerate(a):
            if key=="prices":
                row.pop("seconds")
                b[i].pop("seconds")
            if row!=b[i]:
                raise ValueError(f"{key} diverged at {i+1}")
        journals[key] = dict(cycles=len(a),fields=len(a[0]),prior=digest(STOPPED/(key+".jsonl")),
                             corrected=digest(FIXED/(key+".jsonl")))
        if key=="metrics":
            if [r[0] for r in x[:3]]!=a[475:] or [r[0] for r in y]!=b[475:479]:
                raise AssertionError("Replay metrics differ")
    for (_,t),(_,u) in zip(x,y,strict=True):
        np.testing.assert_array_equal(t,u)
    diffs = {}
    before = dict(array_fields(left.state))
    for k,v in array_fields(right.state):
        ids = np.argwhere(before[k]!=v)
        if ids.size:
            diffs[k] = dict(count=int(len(ids)),positions=ids[:5].tolist())
    i,g = 1146,25
    def quotes(s):
        return dict(bid=float(s.purchase_price[i,g]),ask=float(s.sales_price[i,g]),
                    stock=float(s.stock[i,g]),limit=float(s.stock_limit[i,g]))
    s = left.state
    a,b = quotes(s),quotes(right.state)
    mask = (s.role==11) & (s.purchase_price>=s.sales_price)
    np.testing.assert_array_equal(np.argwhere(mask),[[i,g]])
    if b["bid"]>=b["ask"] or b["ask"]!=a["ask"] or a["bid"]!=a["ask"]:
        raise ValueError("Unexpected boundary")
    t = x[-1][1]
    if (((t["actor"]==i)|(t["peer"]==i))&((t["x"]==g)|(t["y"]==g))).any():
        raise ValueError("Unexpected trade of affected good")
    cfg = left.config
    floor = a["limit"]/(1.-float(np.float32(cfg.spoilage_rate)))**cfg.history
    floor /= a["stock"]+float(s.spoilage[i,g])
    floor /= float(s.efficiency[i,g])
    if not (floor/cfg.price_reduction>a["bid"] and np.float32(floor/cfg.price_reduction)==a["bid"]):
        raise AssertionError("Wrong threshold")
    return dict(seed=2063,arm="personal",cycle=479,agent=i,good=g,old=digest(path),
                new=digest(native_binary_path()),before=a,after=b,ask_floor_estimate=floor/cfg.price_reduction,
                journals=journals,equal_trade_events=sum(len(r[1]) for r in x),
                changed_arrays=diffs,matching_checkpoint_prefix=478)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--control",type=Path,required=True)
    args = p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        report = check(args.control)
    print(report["changed_arrays"],report["equal_trade_events"])
    _atomic_write_json(Path("experiment_results/price_spread_boundary.json"),report)

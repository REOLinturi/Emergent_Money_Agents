"""Shadow-only measurement of scarce inventory under different quantity conventions."""
from collections import Counter
import argparse
import json
from pathlib import Path
import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.long_run import _metrics_payload, load_checkpoint, _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.mature_capture import as_trades, check_state
from scripts.replay_personal_prices import STARTS, flows, pricing
from scripts.run_price_trials import configuration, ROOT, SEEDS


def ledger(t, shape):
    a,b,x,y = (t[k] for k in ("actor", "peer", "x", "y"))
    late = a > b

    def accumulate(i, g, amounts):
        result = np.zeros(shape)
        np.add.at(result,(i,g),amounts)
        return result

    # A initiates during its own turn, so only B can trade after its price decision.
    lost_y = t["y_gross"] - t["y_net"]
    lost_x = t["x_gross"] - t["x_net"]
    actor_loss = accumulate(a,y,lost_y)
    peer_loss = accumulate(b[~late],x[~late],lost_x[~late])
    carry_loss = accumulate(b[late],x[late],lost_x[late])
    return actor_loss,peer_loss,carry_loss


def gates(actor_loss, sold, bought, peer_loss, eps):
    net = sold - peer_loss
    gross = sold + actor_loss
    test = lambda qty: (qty > 0) & (qty+eps >= bought)
    return test(net), test(sold), test(gross)


def audit(folder, seed, arm, start):
    if arm not in ("personal", "window", "step"):
        raise ValueError("Requires a personal interval with the original mixed sale quantities")
    rows = (folder/"metrics.jsonl").read_bytes().splitlines()
    e = load_checkpoint(folder/f"state_{start}")
    if e.config != configuration(seed,arm) or e.cycle != start:
        raise ValueError("Source mismatch")
    e._inventory_choice_stride = 1_000_000
    prior, counts = None, Counter()
    for _ in range(10):
        s = e.state
        ask = s.sales_price.copy()
        prior_role = s.role.copy()
        elastic = s.market.elastic_need.copy()
        metrics = _metrics_payload(e.step(), e)
        if metrics != json.loads(rows[e.cycle-1]):
            raise ValueError(f"Different step: {folder} {e.cycle}")
        t = as_trades(e)
        if len(t) != metrics["accepted_trade_count"]:
            raise ValueError("Incomplete trace")
        now, after, late_cost = flows(t,s)
        outgoing, returned, carry = ledger(t,s.stock.shape)
        if prior is not None:
            v = pricing(e.config,s,ask,elastic,prior,now,after,late_cost,prior_role)
            stock = s.stock+s.spoilage+after["sold"]-after["bought"]
            need = s.base_need+(s.needs_level[:,None]-1).clip(min=0)*elastic
            sold = now["sold"]+prior["sold"]
            bought = now["bought"]+prior["bought"]
            bids = v["retail"] & (stock<=need+1.e-6)
            eligible = bids & (now["count"]+prior["count"]>1)
            net, recorded, gross = gates(outgoing,sold,bought,returned+previous,
                                          e.config.min_trade_quantity)
            np.testing.assert_array_equal(eligible & recorded, v["scarcity"])
            pending = dict(retail=v["retail"],scarce=bids,eligible=eligible, learned=v["learned"],
                           through=v["scarcity"], extra_gross=eligible & gross & ~recorded,
                           less_net=eligible & ~net & recorded, lost_learned=v["learned"] & ~net,
                           changed_bid_gross=bids & gross & ~recorded, changed_bid_net=bids & ~net & recorded,
                           producer=v["producer"],
                           producer_gross=v["producer"] & (sold<need) & (sold+outgoing>=need),
                           producer_net=v["producer"] & (sold>=need) & (sold-returned-previous<need))
            for key, arr in pending.items():
                counts[key] += int(arr.sum())
                counts["rare_"+key] += int(arr[:,:8].sum())
        prior, previous = after, carry
    if start==490:
        check_state(e,folder)
    return counts


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--seeds",type=int,nargs="+",default=SEEDS)
    p.add_argument("--arms",choices=("personal","window","step"),nargs="+",default=["personal","window","step"])
    p.add_argument("--out",type=Path,default=Path("experiment_results/price_flow_basis.json"))
    args = p.parse_args()
    _worker_setup(8)
    report = dict(binary=digest(native_binary_path()),script=digest(Path(__file__)),trials={})
    with AwakeGuard():
        for seed in args.seeds:
            for arm in args.arms:
                name = f"{seed}_{arm}"
                folder = args.root/name
                samples = {}
                for start in STARTS:
                    sample = audit(folder,seed,arm,start)
                    print(name, start, sample["through"],sample["extra_gross"],sample["less_net"], flush=True)
                    samples[start] = sample
                report["trials"][name] = dict(source=digest(folder/"metrics.jsonl"),samples=samples)
                _atomic_write_json(args.out,report)

"""Identify the option to hold the old basket separately from the form of the reserve."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.long_run import _metrics_payload, _atomic_write_json, load_checkpoint
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.benchmark_price_search import check_live, priority
from scripts.continue_price_network import schedule, verified_states
from scripts.mature_capture import as_trades, check_state
from scripts.observe_price_chains import history
from scripts.price_assortment_budgets import INITIAL, aggregate
from scripts.price_assortment_fills import measure, summarize
from scripts.price_assortment_focus import check_leaders
from scripts.price_assortment_households import read
from scripts.price_assortment_summary import SEEDS, POLICIES, audit_replay, table
from scripts.price_network_stats import compare, tails
from scripts.price_supplier_focus import collapse, OPENING
from scripts.run_assortment_pause import ARM, matched, start_proof, pause_vote
from scripts.run_price_trials import decision_hashes

ARMS = (POLICIES[0], ARM, POLICIES[1])
FIELDS = ("living","fixed","target","income","assets","volume","production")
COMPARISONS = (("A","P"), ("P","V"), ("A","V"))


def audit(folder, seed):
    e = load_checkpoint(folder/"state_450")
    if e.config != matched(seed) or e.cycle != 450:
        raise ValueError("Wrong middle case")
    ref = history(folder,451,500)
    e._inventory_choice_stride = 1_000_000
    e._trace_price_attempts = True
    reports, budgets, fills = [], [], []
    leaders = dict(earlier=e.state.recent_production.argmax(axis=0),
                   fastest=e.state.efficiency.argmax(axis=0))
    path = hashlib.sha256()
    count = 0
    while e.cycle < 500:
        pre = {k:getattr(e.state,k).copy() for k in (*OPENING,*INITIAL)}
        elasticity = e.state.market.elastic_need.copy()
        payload = _metrics_payload(e.step(),e)
        t = as_trades(e)
        metrics, decisions = ref[e.cycle]
        hashes = decision_hashes(e,t)
        del e._price_attempts
        if (payload!=metrics or decisions!=hashes or len(t)!=payload["accepted_trade_count"]
                or not check_live(e) or e._native_basket_execution["rayon_workers"]!=8):
            raise ValueError(f"{folder}: replay failed at {e.cycle}")
        path.update(json.dumps([metrics,hashes],sort_keys=True,allow_nan=False).encode())
        vote = pause_vote(e.config,pre,e.state.base_need,elasticity,t)
        np.testing.assert_array_equal(vote["actual"],e.state.needs_level)
        budgets.append(vote)
        reports.append(measure(e.config,pre,e.state,t,leaders,e.cycle,fills))
        count += len(t)
    check_state(e,folder/"state_500")
    data = dict(results=collapse(reports),trades=count,decisions=path.hexdigest(),
                budgets=aggregate(budgets),rounding=summarize(fills,500_000))
    if (data["budgets"]["turns"] != 500_000
            or data["budgets"]["counts"]["actual_up_not_funded"]):
        raise ValueError("Unfunded or missing promotion")
    rows = []
    for stop in (475,500):
        rows.extend(json.loads((folder/f"rows_{stop}.json").read_bytes()))
    data["persistence"] = check_leaders(data, rows, 100)
    return data


def complete(path):
    meta = json.loads((path/"trial.json").read_bytes())
    proof = verified_states(path,meta)
    if proof["cycles"] != 500 or meta["start"] != 0:
        raise ValueError("Incomplete trajectory")
    decisions = []
    values = {k:np.zeros(10_000) for k in FIELDS}
    prior = 0
    for end in schedule(0,500):
        records = json.loads((path/f"rows_{end}.json").read_bytes())
        if [r["cycle"] for r in records] != list(range(prior+1,end+1)):
            raise ValueError("Misaligned calendar")
        decisions.extend(records)
        if end > 400:
            with np.load(path/f"block_{end}.npz",allow_pickle=False) as data:
                for k,v in values.items():
                    a = data[k]
                    if a.shape != (end-prior,len(v)) or not np.isfinite(a).all():
                        raise ValueError("Unmatched person panel")
                    v += a.sum(axis=0,dtype=float)
        prior = end
    return {k:x/100 for k,x in values.items()}, decisions


def transition(first, second):
    """Report fractions in the same starting IDs, not welfare comparisons across prices."""
    n = len(first["living"])
    if (set(first) != set(second) or not n or n%10
            or any(v.shape != (n,) or not np.isfinite(v).all()
                   for v in [*first.values(),*second.values()])):
        raise ValueError("Not a balanced comparison")
    ranks = {k:compare(v,second[k]) for k,v in first.items()}
    l, f = (second[k]-first[k] for k in ("living","fixed"))
    a, b = l > 0, f > 0
    masks = {"all":np.ones(n), "bottom":tails(first["living"]), "top":tails(-first["living"])}
    changes = {}
    for key, w in masks.items():
        w = w/w.sum()
        changes[key] = dict(living=float(w@a),fixed=float(w@b),both=float(w@(a&b)),
                            lost_both=float(w@((l<0)&(f<0))),more_less=float(w@(a&(f<0))),
                            less_more=float(w@((l<0)&b)),living_change=float(w@l),fixed_change=float(w@f),
                            large_gain=float(w@(l>.1*first["living"])),
                            large_loss=float(w@(l<-.1*first["living"])))
    return dict(ranks=ranks,changes=changes)


def separation(a, b):
    if (len(a)!=len(b) or not len(a) or any(row["cycle"]!=i+1
            for seq in (a,b) for i,row in enumerate(seq))):
        raise ValueError("Incompatible decision histories")
    out = {}
    for field in ("attempts","settlements","published"):
        def columns(row):
            return tuple(row["decisions"][f"{field}_{j}"] for j in range(4))
        out[field] = next((i+1 for i,(l,r) in enumerate(zip(a,b)) if columns(l)!=columns(r)),None)
    out["metrics"] = next((i+1 for i,(l,r) in enumerate(zip(a,b)) if l["metrics"]!=r["metrics"]),None)
    return out


def report(args):
    native = digest(native_binary_path())
    summary, households = (args.results/f"price_assortment_{k}.json" for k in ("summary","households"))
    original, prior = [json.loads(p.read_bytes()) for p in (summary,households)]
    for doc in (original,prior):
        scripts = doc.get("methods",doc.get("scripts"))
        if native!=doc["native"] or any(digest(Path(__file__).with_name(k))!=v for k,v in scripts.items()):
            raise ValueError("Different observer or binary")
    paths = [args.root/f"{s}_{ARM}" for s in SEEDS]
    replay = audit_replay(args.restart,native,paths)
    results = {}
    for seed, folder in zip(SEEDS,paths):
        stamp = json.loads((folder/"matched.json").read_bytes())
        if stamp!=start_proof(args.control,matched(seed),native):
            raise ValueError("Different control or procedures")
        records, panels, journals = {}, {}, {}
        for label,arm in zip("APV",ARMS):
            f = (args.root if arm==ARM else args.control)/f"{seed}_{arm}"
            if arm==ARM:
                s = table(args.root,100,seed,arm,native,replay,None,None)
                h = read(f,100,seed,arm,native)
                d = audit(f,seed)
                evidence = dict(verification=digest(f/"matched.json"))
            else:
                s = original["pairs"][arm][str(seed)]["100"]
                h = prior["pairs"][arm][str(seed)]["100"]
                focus = args.results/"price_assortment_focus"/f"100_{f.name}.json"
                observed = json.loads(focus.read_bytes())
                if (observed["inputs"]["history"]!=s["meta"] or observed["inputs"]["native"]!=native
                        or any(digest(Path(__file__).with_name(k))!=v for k,v in observed["inputs"]["scripts"].items())):
                    raise ValueError("Different producer study")
                d = dict(**observed["observed"],persistence=observed["persistence"])
                evidence = dict(focus=digest(focus))
            if (s["meta"]!=digest(f/"complete.json") or h["history"]!=s["meta"]
                    or s["settings"]!=digest(f/"trial.json") or h["manifest"]!=s["settings"]):
                raise ValueError("Different paired histories")
            panels[label], journals[label] = complete(f)
            people = h["windows"]["401-500"]["indicators"]
            for k,v in panels[label].items():
                np.testing.assert_allclose(v.mean(),people[k]["mean"],rtol=1.e-10)
            records[label] = dict(source=f.as_posix(),stats=s,people=h,turns=d,**evidence)
        contrast = {i+j:dict(**transition(panels[i],panels[j]),
                             first=separation(journals[i],journals[j])) for i,j in COMPARISONS}
        results[str(seed)] = dict(cases=records,contrast=contrast)
        print(seed,"all matched and current",flush=True)
    scripts = {k:digest(Path(__file__).with_name(k)) for k in
               (Path(__file__).name,"price_assortment_focus.py","price_assortment_budgets.py",
                "price_assortment_fills.py","price_network_stats.py","price_supplier_focus.py",
                "price_assortment_households.py","price_assortment_summary.py","run_assortment_pause.py")}
    return dict(native=native,priority=priority(),methods=scripts,results=results,
                initial={p.name:digest(p) for p in (summary,households,args.restart)})


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/price_pause"))
    p.add_argument("--results", type=Path, default=Path("experiment_results"))
    p.add_argument("--control", type=Path, default=Path("runs/price_assortment"))
    p.add_argument("--restart", type=Path, default=Path("experiment_results/price_check_pause.json"))
    p.add_argument("--out", type=Path, required=True)
    opts = p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        _atomic_write_json(opts.out, report(opts))

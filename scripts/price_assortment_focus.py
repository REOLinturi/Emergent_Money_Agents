"""Compare leaders selected by past skill, recent output, and realized output.

The full-path replay has no policy changes. It is an independent observer:
never import it in a decision rule. Reuse the 30-good control's output checks.
"""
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
from scripts.continue_price_network import verified_states
from scripts.mature_capture import as_trades, check_state
from scripts.observe_price_chains import history
from scripts.price_assortment_view import top_frequencies
from scripts.price_assortment_budgets import INITIAL, aggregate, shadow
from scripts.price_assortment_summary import validate, SEEDS, POLICIES
from scripts.price_capacity import observed
from scripts.price_supplier_focus import collapse, OPENING
from scripts.price_assortment_fills import measure, summarize
from scripts.run_price_trials import decision_hashes


def inspect_turns(folder, cfg, start, end):
    e = load_checkpoint(folder/f"state_{start}")
    c = e.config
    if (c != cfg or e.cycle != start or not c.basic_round_elastic or c.legacy_extra_demand_round
            or c.experimental_consumption_rule != "baseline" or e.state.stock.dtype != np.float64):
        raise ValueError(f"{folder}: incompatible production decisions")
    ref = history(folder, start+1, end)
    e._inventory_choice_stride = 1_000_000
    e._trace_price_attempts = True
    reports, budgets, fills = [], [], []
    leaders = dict(earlier=e.state.recent_production.argmax(axis=0),
                   fastest=e.state.efficiency.argmax(axis=0))
    trajectory = hashlib.sha256()
    count = 0
    while e.cycle < end:
        pre = {k:getattr(e.state,k).copy() for k in (*OPENING,*INITIAL)}
        elasticity = e.state.market.elastic_need.copy()
        payload = _metrics_payload(e.step(),e)
        t = as_trades(e)
        metrics, decisions = ref[e.cycle]
        hashes = decision_hashes(e,t)
        del e._price_attempts
        if (payload!=metrics or any(decisions[k]!=v for k,v in hashes.items())
                or len(t)!=payload["accepted_trade_count"] or not check_live(e)
                or e._native_basket_execution["rayon_workers"]!=8):
            raise ValueError(f"{folder}: different serial history on {e.cycle}")
        trajectory.update(json.dumps([metrics,hashes],sort_keys=True,allow_nan=False).encode())
        try:
            vote = shadow(c,pre,e.state.base_need,elasticity,t)
            np.testing.assert_array_equal(vote["actual"],e.state.needs_level)
            budgets.append(vote)
            reports.append(measure(c,pre,e.state,t,leaders,e.cycle,fills))
        except (ValueError, AssertionError) as err:
            raise ValueError(f"{folder}: mismatched private budget or production at {e.cycle}") from err
        count += len(t)
    check_state(e,folder/f"state_{end}")
    return dict(results=collapse(reports),trades=count,decisions=trajectory.hexdigest(),
                budgets=aggregate(budgets),rounding=summarize(fills,(end-start)*c.population))


def check_leaders(data, rows, m):
    if (len(rows)!=50 or [r["cycle"] for r in rows] != list(range(451,501)) or
            data["trades"] != sum(r["prices"]["trades"] for r in rows)):
        raise ValueError("Wrong producer time window")
    path = hashlib.sha256()
    for r in rows:
        path.update(json.dumps([r["metrics"],r["decisions"]],sort_keys=True,allow_nan=False).encode())
    if data["decisions"] != path.hexdigest():
        raise ValueError("Different chronological trace")
    arrays = {k:np.array([r["products"][k] for r in rows]) for k in ("top","output","focus","share")}
    if any(v.shape!=(50,m) for v in arrays.values()) or np.any(arrays["output"] <= 0):
        raise ValueError("Check missing products before interpreting leadership")
    leaders = top_frequencies(arrays["top"],arrays["output"])
    for kind in ("earlier","fastest","actual"):
        if [r["good"] for r in data["results"][kind]] != list(range(m)):
            raise ValueError("Incomplete leader records")
    for g, item in enumerate(data["results"]["actual"]):
        if (item["agents"]!=leaders[g]["lead_people"]
                or item["first_agent"]!=arrays["top"][0,g]
                or item["most_frequent"]!=leaders[g]["lead_frequency"]):
            raise ValueError(f"Different production leader g{g}")
        np.testing.assert_allclose([item["market_share"],item["time_share"]],
                                   [arrays["share"][:,g].mean(),arrays["focus"][:,g].mean()],
                                   rtol=2.e-7,atol=1.e-10)
    return leaders


def run(one, destination, old):
    from scripts.measure_price_cycles import scaled_config

    metadata = json.loads((one/"trial.json").read_bytes())
    seed, arm, m = metadata["seed"], metadata["arm"], metadata["config"]["goods"]
    native = digest(native_binary_path())
    if seed not in SEEDS or arm not in POLICIES or m not in (30,100) or one.name != f"{seed}_{arm}":
        raise ValueError("Unexpected trial")
    validate(metadata,m,seed,arm,native)
    info = verified_states(one,metadata)
    if info["cycles"]!=500:
        raise ValueError("Only completed comparisons")
    for t in (300,450,500):
        for suffix, code in info["archives"][f"state_{t}"].items():
            if digest(one/f"state_{t}"/f"checkpoint_latest.{suffix}")!=code:
                raise ValueError(f"Wrong historical checkpoint at {t}")
    files = ("price_supplier_focus.py","price_material_audit.py","observe_price_chains.py",
             "run_price_trials.py","price_capacity.py","price_assortment_summary.py",
             "price_assortment_view.py","price_assortment_budgets.py","price_network_stats.py",
             "price_welfare_audit.py","price_assortment_fills.py",Path(__file__).name)
    stamp = dict(source=one.as_posix(),dimensions=[10000,m,100],native=native,
                 seed=seed,arm=arm,history=digest(one/"complete.json"),priority=priority(),
                 scripts={k:digest(Path(__file__).with_name(k)) for k in files})
    target = destination/f"{m}_{one.name}.json"
    prior = None
    if m == 30:
        file = old/f"10000_{one.name}_451_500.json"
        prior = json.loads(file.read_bytes())
        stamp["original"] = digest(file)
        if (prior["native"]!=native or prior["checkpoint"]!=info["archives"]["state_450"]["npz"]
                or prior["verified"]!=info["archives"]["state_500"]["npz"]
                or prior["script"]!=stamp["scripts"]["price_supplier_focus.py"]):
            raise ValueError("Wrong 30-product reference")
    saved = None
    if target.exists():
        saved = json.loads(target.read_bytes())
        if saved["inputs"]!=stamp:
            raise ValueError("Use a new folder for a different procedure")
        data = saved["observed"]
    else:
        data = inspect_turns(one, scaled_config(seed,arm,10000,m,100),450,500)
    if prior and any(data[k]!=prior[k] for k in ("results","trades","decisions")):
        raise ValueError("Producer evidence differs from the original replay")
    if data["budgets"]["turns"] != 500_000 or data["budgets"]["counts"]["actual_up_not_funded"] != 0:
        raise ValueError("Incomplete or unfunded promotion")
    rows = []
    for stop in (475,500):
        rows.extend(json.loads((one/f"rows_{stop}.json").read_bytes()))
    leaders = check_leaders(data,rows,m)
    capacity = {str(t):observed(one/f"state_{t}",10000) for t in (300,500)}
    for t, c in capacity.items():
        latest = json.loads((one/f"rows_{t}.json").read_bytes())[-1]["products"]
        np.testing.assert_allclose(c["produced"],latest["output"],rtol=1.e-11)
        np.testing.assert_allclose(np.array(c["per"])*10000,latest["need"],rtol=1.e-11)
    result = dict(inputs=stamp,observed=data,persistence=leaders,capacity=capacity)
    if saved is not None:
        if result!=saved:
            raise ValueError("Archived producer evidence changed")
    else:
        _atomic_write_json(target,result)
    print(target.name,data["trades"],"decisions verified",flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folders",type=Path,nargs="+",required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--old",type=Path,default=Path("experiment_results/price_supplier_focus"))
    args = p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    _worker_setup(8)
    with AwakeGuard():
        for path in args.folders:
            run(path,args.out,args.old)

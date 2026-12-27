"""Cross initial talent and early contact opportunities without changing decisions."""
import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import os

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path, array_fields
from emergent_money.engine import SimulationEngine
from emergent_money.long_run import save_checkpoint, load_checkpoint, _metrics_payload, _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.benchmark_price_search import check_live
from scripts.mature_capture import as_trades
from scripts.price_network_accounts import account, symmetric_edges
from scripts.run_price_trials import configuration, decision_hashes

PAIRS = ((2129, 2131), (2141, 2143), (2153, 2161))
POLICIES = ("buffer-hold", "stocked-hold")
CHANGE = 40
END = 500
WINDOWS = ((1,40),(41,100),(101,200),(201,300),(301,400),(401,500))


@dataclass(frozen=True)
class Case:
    arm: str
    talent: int
    early: int
    late: int

    @property
    def name(self):
        return f"{self.arm}_t{self.talent}_e{self.early}_l{self.late}"

    def config(self, cycle):
        # The seed is used only for the next new-friend draw after initialization.
        return configuration(self.early if cycle <= CHANGE else self.late, self.arm)

    def fresh(self):
        e = SimulationEngine.create(configuration(self.talent, self.arm))
        e.config = self.config(1)
        return e


def cases(pairs, arms=POLICIES):
    return [Case(arm, t, f, u) for u, v in pairs for arm in arms
            for t, f in ((u,u),(u,v),(v,u),(v,v))]


def cutoffs(end):
    return sorted({x for x in [CHANGE, *range(25, END+1, 25), end] if x <= end})


def assign(e, case):
    if e.cycle == CHANGE:
        e.config = case.config(CHANGE+1)
    if e.config != case.config(e.cycle+1):
        raise ValueError("Unexpected change to contact seed")


def put_arrays(path, data):
    if path.exists():
        with np.load(path,allow_pickle=False) as saved:
            if set(saved.files) != set(data):
                raise ValueError("Incompatible panel")
            for key, value in data.items():
                np.testing.assert_array_equal(saved[key],value,strict=True,err_msg=str(path))
    else:
        tmp = path.with_suffix(".writing")
        with tmp.open("wb") as file:
            np.savez(file, **data)
        os.replace(tmp,path)


def committed(folder, manifest):
    # Publish a separate marker only after state and observables both exist.
    marker = folder/"complete.json"
    if not marker.exists():
        return dict(manifest=manifest, cycles=0, blocks={})
    row = json.loads(marker.read_bytes())
    if row["manifest"] != manifest or row["cycles"] not in cutoffs(manifest["end"]):
        raise ValueError("Wrong trial or unexpected period")
    if set(row["blocks"]) != {str(x) for x in cutoffs(row["cycles"])}:
        raise ValueError("Unexpected schedule")
    for record in row["blocks"].values():
        for name, value in record.items():
            if digest(folder/name) != value:
                raise ValueError(f"Bad panel or audit {name}")
    checkpoint = folder / row["resume"]
    for ext in ("json","npz"):
        if digest(checkpoint / f"checkpoint_latest.{ext}") != row[ext]:
            raise ValueError("Corrupt committed state")
    return row


def verify(ref, folder, cycle):
    if not ref:
        return None
    d = ref / folder
    if not (d/"verified.json").exists():
        return None
    manifest = json.loads((d/"verified.json").read_bytes())
    metrics, decisions = d/"metrics.jsonl", d/"prices.jsonl"
    if (digest(metrics) != manifest["metrics_sha256"] or digest(decisions) != manifest["prices_sha256"]
            or manifest["binary"] != digest(native_binary_path()) or manifest["cycles"] < cycle):
        raise ValueError("Mismatched independent trajectory")
    return {i+1:(json.loads(m), json.loads(p)) for i,(m,p) in enumerate(zip(
        metrics.read_bytes().splitlines(),decisions.read_bytes().splitlines(),strict=True)) if i < cycle}


def measure(e, reference, reverse=False):
    before = e.state.stock.copy()
    snapshot = e.step()
    payload = _metrics_payload(snapshot,e)
    trades = as_trades(e)
    mode = e._native_basket_execution
    if not (check_live(e) and mode["selected"] == "optimized" and mode["rayon_workers"] == 8
            and len(trades) == snapshot.accepted_trade_count):
        raise ValueError("Wrong execution mode or lost trades")
    hashes = decision_hashes(e, trades)
    del e._price_attempts
    if reference and e.cycle in reference:
        m, p = reference[e.cycle]
        if m != payload or any(p[k]!=v for k,v in hashes.items()):
            raise ValueError(f"Not the same decision path at cycle {e.cycle}")
    if reverse and getattr(e, "_mirrored_turn_cycle", None) != e.cycle:
        raise ValueError("Native build did not confirm reversed complete turns")
    outcomes, checks = account(e.config,e.state,before,trades,reverse=reverse)
    np.testing.assert_allclose(checks["output"],payload["production_time_value"],rtol=2e-6)
    if e.cycle <= 100:
        pairs = symmetric_edges(trades,e.config.population)
    else:
        pairs = None
    return outcomes, pairs, dict(cycle=e.cycle,checks=checks,metrics=payload,decisions=hashes)


def write_block(folder, n, results, log, edges, fields):
    data = {k:np.stack([r[k] for r in results]) for k in results[0]}
    if edges:
        ids = np.concatenate([r[0] for r in edges])
        counts = np.concatenate([r[1] for r in edges])
        pairs, indices = np.unique(ids, return_inverse=True)
        weights = np.bincount(indices,weights=counts,minlength=len(pairs))
        data.update(edges=pairs,weights=weights)
        if int(weights.sum())*2 != int(data["volume"].sum()):
            raise ValueError("Incomplete weighted trade network")
    if n == CHANGE or n == 100:
        data.update(friends=fields.friend_id, talent=fields.talent_mask)
    out = folder / f"block_{n}.npz"
    journal = folder / f"rows_{n}.json"
    put_arrays(out, data)
    if journal.exists():
        if json.loads(journal.read_bytes()) != log:
            raise ValueError("Uncommitted log disagrees with replay")
    else:
        _atomic_write_json(journal, log)
    return {f.name:digest(f) for f in (out,journal)}


def run(root, case, ref=None, end=END, *, reverse=False):
    if end not in cutoffs(END):
        raise ValueError("Finish on an existing checkpoint boundary")
    folder = root/case.name
    manifest = dict(case=asdict(case),end=end,change=CHANGE,reverse=reverse,configuration=asdict(case.config(1)),
                    native=digest(native_binary_path()), script=digest(Path(__file__)),
                    accounts=digest(Path(__file__).with_name("price_network_accounts.py")))
    file = folder / "trial.json"
    if file.exists():
        if json.loads(file.read_bytes()) != manifest:
            raise ValueError(f"Refusing different setup in {folder}")
    else:
        folder.mkdir(parents=True,exist_ok=False)
        _atomic_write_json(file,manifest)
    done = committed(folder, manifest)
    if done["cycles"] == end:
        print("Verified",case.name,end,flush=True)
        return
    e = load_checkpoint(folder/done["resume"]) if done["cycles"] else case.fresh()
    if e.cycle != done["cycles"] or e.config != case.config(e.cycle):
        raise ValueError("Wrong resume point")
    if e.cycle:
        np.testing.assert_array_equal(e.state.talent_mask,case.fresh().state.talent_mask)
    common = end if case.early == case.late else min(CHANGE,end)
    refkey = f"{case.talent}_{case.arm}"
    reference = verify(ref, refkey, common) if not reverse and case.early == case.talent else None
    if reverse:
        e._audit_reverse_turns = True
    e._inventory_choice_stride = 1_000_000
    e._trace_price_attempts = True
    for limit in cutoffs(end):
        if limit <= e.cycle:
            continue
        data, log, edges = [], [], []
        while e.cycle < limit:
            assign(e, case)
            values, edge, row = measure(e,reference,reverse)
            data.append(values)
            log.append(row)
            if edge is not None:
                edges.append(edge)
        done["blocks"][str(limit)] = write_block(folder,limit,data,log,edges,e.state)
        # Alternate slots so an interrupted two-file write never invalidates the last marker.
        slot = "resume_b" if done.get("resume") == "resume_a" else "resume_a"
        point = folder/slot
        save_checkpoint(e,point,compressed=False)
        other = load_checkpoint(point)
        if other.cycle != e.cycle or other.config != e.config or other.history != e.history:
            raise ValueError("Restart would change trial metadata")
        fields = dict(array_fields(other.state))
        for key,x in array_fields(e.state):
            np.testing.assert_array_equal(fields[key],x,strict=True,err_msg=key)
        if reference and limit==END and common==END:
            control = load_checkpoint(ref/refkey)
            if control.config!=e.config or control.history!=e.history or control.cycle!=END:
                raise ValueError("Independent history mismatch")
            for key,x in array_fields(control.state):
                np.testing.assert_array_equal(fields[key],x,strict=True,err_msg=key)
        done.update(cycles=limit,resume=slot,reference=refkey if reference else None,
                    reference_length=min(limit,common) if reference else 0,
                    json=digest(point/"checkpoint_latest.json"),npz=digest(point/"checkpoint_latest.npz"))
        _atomic_write_json(folder/"complete.json",done)
        print(case.name,limit,round(values["living"].mean(),3),
              round(values["income"].mean(),2),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--ref", type=Path)
    p.add_argument("--arms", nargs="+", choices=POLICIES, default=POLICIES)
    p.add_argument("--pairs", type=int,nargs="+",default=[0,1,2],choices=range(len(PAIRS)))
    p.add_argument("--end", type=int, default=END)
    p.add_argument("--mirror", action="store_true", help="Reverse complete turns for the all-first case in each group")
    args = p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        for item in cases([PAIRS[j] for j in args.pairs],args.arms):
            if not args.mirror or item.early==item.talent==item.late:
                run(args.root,item,args.ref,args.end,reverse=args.mirror)

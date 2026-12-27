"""Reconstruct missing product-level payment statistics; never rewrite the 30-good control."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.engine import SimulationEngine
from emergent_money.long_run import _atomic_write_json, load_checkpoint
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.continue_price_network import schedule, verified_states
from scripts.mature_capture import as_trades
from scripts.measure_price_cycles import scaled_config, verify_checkpoint
from scripts.price_matched_scale import SEEDS, POLICIES
from scripts.run_price_assortment import observations, SOURCES, verify_row
from scripts.run_price_network import measure

EXTRA = ("pay_value", "pay_diverse", "pay_people", "pay_pairs")
STOPS = (0, 40, 150, 300, 450, 500)


def augment(prior, more, mask):
    if (prior["cycle"] != more["cycle"] or set(more) != {"cycle", *EXTRA}
            or set(EXTRA).intersection(prior["products"])):
        raise ValueError("Invalid payment supplement")
    combined = {**prior["products"], **{k: more[k] for k in EXTRA}}
    verify_row(prior["prices"], combined, mask)
    return {**prior, "products": combined}


def contract(folder, seed, policy, meta):
    cfg = scaled_config(seed,policy,10000,30,100)
    if (meta["config"] != asdict(cfg) or meta["start"] != 0 or meta["end"] != 500
            or meta["seed"] != seed or meta["arm"] != policy
            or any(digest(Path(__file__).with_name(k)) != v for k,v in meta["scripts"].items())):
        raise ValueError("Wrong baseline")
    return dict(native=meta["native"], source=digest(folder/"complete.json"),
                origin=folder.as_posix(), settings=digest(folder/"trial.json"),
                methods={s:digest(Path(__file__).with_name(s)) for s in (*SOURCES, Path(__file__).name)})


def read_segment(file, signature, start, end, rows, record):
    import numpy as np
    bundle = json.loads(file.read_bytes())
    if (bundle["inputs"] != signature or (bundle["start"],bundle["end"]) != (start,end)
            or bundle["verified"] != record["archives"][f"state_{end}"]
            or bundle["fields"] != record["fields"]):
        raise ValueError(f"{file}: different restart")
    window = rows[start:end]
    mask = np.arange(30) < 8
    return [augment(old,addition,mask) for old,addition in zip(window,bundle["rows"],strict=True)]


def replay(folder, out, seed, policy):
    meta = json.loads((folder/"trial.json").read_bytes())
    signature = contract(folder,seed,policy,meta)
    cfg = scaled_config(seed,policy,10000,30,100)
    status = verified_states(folder,meta,deep=True)
    if status["cycles"] != 500 or signature["native"] != digest(native_binary_path()):
        raise ValueError("Different execution environment or incomplete trial")
    out.mkdir(parents=True,exist_ok=True)
    rows = []
    for stop in schedule(0,500):
        rows.extend(json.loads((folder/f"rows_{stop}.json").read_bytes()))
    if [q["cycle"] for q in rows] != list(range(1,501)):
        raise ValueError("Invalid original sequence")
    hashes = {}
    for start, end in zip(STOPS, STOPS[1:]):
        file = out/f"{start}_{end}.json"
        if not file.exists():
            e = load_checkpoint(folder/f"state_{start}") if start else SimulationEngine.create(cfg)
            if e.config != cfg or e.cycle != start:
                raise ValueError("Unmatched restart")
            e._inventory_choice_stride = 1_000_000
            e._trace_price_attempts = True
            output = []
            for prior in rows[start:end]:
                s = e.state
                before = s.purchase_price.copy(), s.sales_price.copy()
                speed = s.efficiency.copy()
                _, _, row = measure(e,None)
                row.update(observations(cfg, e.state, before, speed, as_trades(e)))
                extra = {k:row["products"].pop(k) for k in EXTRA}
                if row != prior:
                    raise ValueError(f"{folder} differs at {e.cycle}")
                output.append(dict(cycle=e.cycle,**extra))
            count = verify_checkpoint(e,folder/f"state_{end}")
            _atomic_write_json(file,dict(inputs=signature,start=start,end=end,fields=count,
                                         verified=status["archives"][f"state_{end}"],rows=output))
        read_segment(file,signature,start,end,rows,status)
        hashes[file.name] = digest(file)
        print(folder.name,start+1,end,"payment history matched",flush=True)
    return dict(inputs=signature,files=hashes,cycles=len(rows),
                trades=sum(r["prices"]["trades"] for r in rows),
                purchases=sum(r["prices"]["consume"] for r in rows))


def load(root, folder, seed, policy, meta, status, rows):
    index = json.loads((root/"verified.json").read_bytes())[folder.name]
    signature = contract(folder,seed,policy,meta)
    if (signature != index["inputs"] or index["cycles"] != len(rows)
            or index["trades"] != sum(r["prices"]["trades"] for r in rows)
            or index["purchases"] != sum(r["prices"]["consume"] for r in rows)):
        raise ValueError("Supplement refers to a different history")
    output = []
    for start, end in zip(STOPS, STOPS[1:]):
        file = root/folder.name/f"{start}_{end}.json"
        if digest(file) != index["files"][file.name]:
            raise ValueError("Changed payment history")
        output.extend(read_segment(file,signature,start,end,rows,status))
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("runs/price_ten"))
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        results = {}
        for seed in SEEDS:
            for policy in POLICIES:
                name = f"{seed}_{policy}"
                results[name] = replay(args.root/name,args.out/name,seed,policy)
        _atomic_write_json(args.out/"verified.json", results)

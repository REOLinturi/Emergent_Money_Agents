"""Join pre-specified assembly bounds to the exact repeated shipments, offline.

This runs a full replay from cycle 300, never uses a shortened opening, and
keeps separate the two interpretations of the route and the physical bounds.
"""
import argparse
import csv
import json
from pathlib import Path
import tempfile

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.long_run import _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.observe_price_chains import replay
from scripts.price_chain_repeats import (
    BOUND_FIELDS, CHANNELS, classify, overlap, read_assembly, summarize_sales,
)
from scripts.price_chain_routes import CUTS
from scripts.price_chain_events import RETURN, UNKNOWN, LONG
from scripts.price_distribution_report import GROUPS
from scripts.price_collection_proof import both_bounds

START, FIRST, MID, END = 300, 451, 475, 500


def sales(lots, n):
    ok = ((lots["flags"] & (LONG | RETURN | UNKNOWN)) == 0) & (lots["length"] >= 4)
    a = lots[ok & (lots["birth"] >= FIRST) & (lots["tick"] <= MID)]
    b = lots[ok & (lots["birth"] > MID)]
    old, _ = classify(a, n, CUTS["strict"])
    new, merged = classify(b, n, CUTS["strict"])
    records = {}
    for role in CHANNELS:
        first = a[old[role]]
        rec = summarize_sales(first, b, new[role], merged, n)
        ids, idx = np.unique(first["second"], return_index=True)
        rec["old_ids"] = ids
        rec["old_links"] = (first["route"][idx,1].astype(np.int64)*n
                            + first["route"][idx,2])
        records[role] = rec
    return records


def common(x, y, ref):
    """Also require an identical directed *earlier* transfer, not only the same link."""
    checked, selected = overlap(x, y)
    if any(v != ref[k] for k, v in checked.items()):
        raise ValueError("Shared sale summary differs from control")
    if selected is not None and selected != ref["lifo_path"]["serial"]:
        raise ValueError("Different chosen example")
    prior_ids, p, q = np.intersect1d(x["old_ids"], y["old_ids"], return_indices=True,
                                     assume_unique=True)
    links = x["old_links"][p]
    if np.any(links != y["old_links"][q]):
        raise ValueError("Conflicting prior transactions")
    ids, i, j = np.intersect1d(x["ids"], y["ids"], return_indices=True, assume_unique=True)
    same = np.isin(x["links"][i], links, kind="sort")
    regular = x["prior"][i] & y["prior"][j]
    grouped = x["pooled"][i] & y["pooled"][j]
    if np.any(same & ~regular) or (len(prior_ids) and len(ids) and prior_ids.max() >= ids.min()):
        raise ValueError("Non-disjoint sale periods")
    return dict(ids=ids, links=x["links"][i], pooled=grouped, repeated=regular, exact=same,
                prior_ids=prior_ids, prior_links=links, gross=x["gross"][i], net=x["net"][i],
                fifo=x["qty"][i], lifo=y["qty"][j])


def select(rows, flags, ref, n):
    ids = rows["ids"].astype(np.int64)
    if len(ids) != ref["sales"] or np.any((ids < 1) | (ids > len(flags))):
        raise ValueError("Mismatched direction IDs")
    flags = flags[ids-1]
    bounded = {k:(flags & (1 << j))!=0 for j,k in enumerate(BOUND_FIELDS[1:])}
    active = dict(shared=np.ones(len(ids), bool), pooled=rows["pooled"],
                  repeated=rows["repeated"], pooled_repeat=rows["pooled"] & rows["repeated"],
                  same_prior=rows["exact"], pooled_same_prior=rows["pooled"] & rows["exact"])
    data = {}
    for key, keep in active.items():
        count = int(keep.sum())
        if key in ref and count != ref[key]:
            raise ValueError("Mismatch in pooled / repeated counts")
        if len(ids) and key in ("pooled","repeated","pooled_repeat"):
            code = dict(pooled=ref["pooled_example"],repeated=ref["repeat_example"])
            code["pooled_repeat"] = all(code.values())
        result = dict(count=count, links=len(np.unique(rows["links"][keep])),
                      net=float(rows["net"][keep].sum()))
        for requirement, ok in bounded.items():
            value = int((ok & keep).sum())
            if key=="shared" and value!=ref[requirement]:
                raise ValueError("Different physical bounds")
            if len(ids) and key in ("pooled","repeated","pooled_repeat"):
                low, high = both_bounds(len(ids), count, ref[requirement],
                                        (code[key], requirement in ref["required"]))
                if not low <= value <= high:
                    raise ValueError("Incompatible joint distribution")
            result[requirement] = value
        data[key] = result
    examples = []
    for i in np.flatnonzero(active["pooled_repeat"]):
        link = int(rows["links"][i])
        old = rows["prior_ids"][rows["prior_links"] == link]
        row = dict(id=int(ids[i]), sender=link//n, receiver=link%n,
                   gross=float(rows["gross"][i]), net=float(rows["net"][i]),
                   past_common=len(old), previous=int(old[0]) if len(old) else None,
                   fifo=float(rows["fifo"][i]), lifo=float(rows["lifo"][i]),
                   required=[k for k,ok in bounded.items() if ok[i]])
        examples.append(row)
    return dict(counts=data, examples=examples)


class Pairing:
    def __init__(self, archive, reference):
        self.archive = archive
        self.ref = reference
        self.early = {}
        self.agree = {}

    def before(self, ids):
        self.n = len(ids)

    def stratify(self, panels, network, cutoff):
        if cutoff != MID or len(panels["living"]) != END-FIRST+1:
            raise ValueError("Wrong pairing period")

    def consume(self, label, rows, *_):
        order = np.argsort(rows["good"], kind="stable")
        borders = np.searchsorted(rows["good"], np.arange(31), sorter=order)
        for g in range(30):
            panel = rows[order[borders[g]:borders[g+1]]]
            rec = sales(panel, self.n)
            if label == "fifo":
                self.early[g] = rec
            elif label == "lifo" and g in self.early:
                control = self.early.pop(g)
                self.agree[g] = {r:common(control[r], rec[r], self.ref[g][r]) for r in CHANNELS}
            else:
                raise ValueError("Wrong order of paired ledgers")

    def finish(self, exe, trades):
        if self.early or len(self.agree)!=30:
            raise ValueError("Two orders required")
        masks, _ = read_assembly(exe,self.archive,30,trades)
        return [{r:select(self.agree[g][r],masks,self.ref[g][r],self.n)
                 for r in CHANNELS} for g in range(30)]


def measure(file, out, tmp):
    extra = json.loads(file.read_bytes())
    folder = Path(extra["source"])
    chain = file.parent.with_name(file.parent.name.replace("price_channels_","price_chains_"))/file.name
    if extra["reference"] != digest(chain):
        raise ValueError(f"Unmatched reference {file}")
    source = json.loads(chain.read_bytes())
    n, m, peers = extra["dimensions"]
    history, assembly = tmp/"price_chain.exe", tmp/"price_assembly.exe"
    code = {**source["scripts"],**extra["scripts"]}
    if (n not in (3000,10000) or (m,peers)!=(30,100) or
            (extra["start"],extra["begin"],extra["end"])!=(START,FIRST,END) or
            extra["checkpoint"]!=digest(folder/"state_300"/"checkpoint_latest.npz") or
            any(digest(Path(__file__).with_name(k)) != v for k,v in code.items()) or
            digest(assembly)!=extra["assembly_exe"] or digest(history)!=source["ledger"] or
            extra["native"]!=digest(native_binary_path()) or source["source"]!=folder.as_posix()):
        raise ValueError(f"Different method or initial state {file}")
    marker = out/f"{n}_{folder.name}.json"
    key = dict(channel=digest(file), method=digest(Path(__file__)),
               proof=digest(Path(__file__).with_name("price_collection_proof.py")))
    if marker.is_file():
        result = json.loads(marker.read_bytes())
        if key!=result["identifier"]:
            raise ValueError(f"Existing check is from a different version: {marker}")
    else:
        with tempfile.TemporaryFile(dir=tmp) as archive:
            watch = Pairing(archive,[p["consensus"] for p in extra["fifo"]])
            report = replay(history,folder,START,FIRST-START-1,END-FIRST+1,tmp,observer=watch)
            if (report["matched_cycles"]!=END-START or report["checkpoint"]!=extra["checkpoint"]
                    or report["verification"]!=source["verification"] or report.get("end_state")!="matched"
                    or report["settled"]!=source["settled"]):
                raise ValueError("Mismatch in decisions, ending state or trades")
            outcome = watch.finish(assembly,report["settled"])
        result = dict(identifier=key,verification=report["verification"],
                      source=file.as_posix(),settled=report["settled"],goods=outcome)
        _atomic_write_json(marker,result)
    print(marker.name, result["settled"], "matched pairs", flush=True)
    seed, rule = folder.name.split("_",maxsplit=1)
    return dict(seed=int(seed),policy=rule,population=n),result


def aggregate(key, result):
    for group,(lo,hi) in GROUPS.items():
        for role in CHANNELS:
            all_rows = [g[role]["counts"] for g in result["goods"][lo:hi]]
            for cond in all_rows[0]:
                totals = {k:sum(c[cond][k] for c in all_rows) for k in all_rows[0][cond]}
                yield dict(**key,group=group,role=role,condition=cond,**totals)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--channels",nargs="+",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--tmp",type=Path,default=Path("tmp"))
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    seen=set()
    rows=[]
    _worker_setup(8)
    with AwakeGuard():
        for directory in args.channels:
            files=sorted(directory.glob("*_300_150_50.json"))
            if not files:
                raise ValueError(f"No paired histories in {directory}")
            for file in files:
                key,result=measure(file,args.out,args.tmp)
                name=tuple(key.values())
                if name in seen:
                    raise ValueError(f"Duplicate observation {name}")
                seen.add(name)
                rows.extend(aggregate(key,result))
    dest=args.out.with_suffix(".csv")
    with dest.open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0].keys(),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "paired continuity checks", digest(dest))


if __name__=="__main__":
    main()

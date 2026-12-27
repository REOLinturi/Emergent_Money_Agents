"""Audit one replay in both physical ledgers and the independent forced-transfer observer."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.long_run import _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.observe_price_chains import replay
from scripts.price_chain_channels import accounts, onward
from scripts.price_collection import opening_links
from scripts.price_chain_people import earlier_groups, follow
from scripts.price_chain_events import POLICIES


class Channels:
    def __init__(self, archive):
        self.archive = archive
        self.splits = {}
        self.volume = []
        self.totals = None
        self.opening = None
        self.strata = None

    def before(self, ids):
        self.opening = opening_links(ids)

    def stratify(self, panels, network, cutoff):
        self.strata = earlier_groups(panels,network)
        self.cutoff = cutoff

    def consume(self, label, rows, totals, contacts, meetings, reference):
        if label in self.splits:
            raise ValueError("Duplicate convention")
        m = len(reference)
        n = len(contacts)
        by_good = rows["good"]
        order = np.argsort(by_good,kind="stable")
        offsets = np.searchsorted(by_good,np.arange(m+1),sorter=order)
        route = rows["length"]
        delivered = np.stack([np.bincount(by_good[route>j],weights=rows["qty"][route>j],minlength=m)
                              for j in range(1,5)])
        products = []
        for g,old in enumerate(reference):
            lots = rows[order[offsets[g]:offsets[g+1]]]
            item = onward(lots,n,contacts,meetings,self.opening)
            if self.strata is not None:
                item["who"] = follow(lots,n,self.cutoff,self.strata)
            np.testing.assert_allclose([item["observed"],item["via_two"]],
                                      [old["traced"],old["two"]+old["three_plus"]],rtol=1.e-9)
            products.append(item)
        self.splits[label] = products
        self.volume.append(delivered)
        self.totals = {k:v.sum(axis=0) for k,v in totals.items()}

    def finish(self, exe, report):
        if set(self.splits)!=set(POLICIES):
            raise ValueError("Incomplete material accounting")
        self.archive.flush()
        self.archive.seek(0)
        raw = json.loads(subprocess.check_output([exe.resolve()],stdin=self.archive))
        return dict(**self.splits,bounds=accounts(raw,self.volume,self.totals),
                    source=report["source"],dimensions=report["dimensions"],start=report["first"]-1,
                    begin=report["sample"],end=report["end"],trades=report["settled"],
                    checkpoint=report["checkpoint"],native=report["binary"],
                    binaries=[report["ledger"],digest(exe)],
                    scripts={name:digest(Path(__file__).with_name(name)) for name in
                             ("price_chain_combined.py","price_collection.py","price_chain_bounds.rs",
                              "price_chain_channels.py","price_chain_routes.py","price_chain_people.py",
                              "price_network_stats.py")})


def compare(old, new, *, secondary=False):
    """Metadata can change; every prior scientific field must remain comparable."""
    except_keys = {"scripts","reference","bounds","binaries"} if secondary else {"scripts","ledger"}
    if secondary and "binaries" in old and new["binaries"][1]!=old["binaries"][1]:
        raise ValueError("The forced-transfer observer changed")
    for k in old.keys()-except_keys:
        if secondary and k in POLICIES:
            for a,b in zip(old[k],new[k],strict=True):
                if a!={key:b[key] for key in a}:
                    raise ValueError(f"Different channel result: {k}")
        elif old[k]!=new[k]:
            raise ValueError(f"Different reference result: {k}")
    if secondary:
        for k in old["bounds"]:
            if old["bounds"][k]!=new["bounds"][k]:
                raise ValueError(f"Different bound calculation: {k}")


def trial(folder,start,warm,size,tmp,chains,channels,verify=None):
    key = f"{folder.name}_{start}_{warm}_{size}.json"
    main,other = chains/key,channels/key
    if main.exists() and other.exists():
        a = json.loads(main.read_bytes())
        b = json.loads(other.read_bytes())
        if (b["reference"]!=digest(main) or a["source"]!=folder.as_posix() or
                b["binaries"]!=[digest(tmp/"price_chain.exe"),digest(tmp/"price_bound.exe")] or
                a["matched_cycles"]!=warm+size or a["sample"]!=start+warm+1 or
                a["end"]!=start+warm+size or
                a["checkpoint"]!=digest(folder/f"state_{start}"/"checkpoint_latest.npz") or
                any(digest(Path(__file__).with_name(k))!=v for k,v in
                    {**a["scripts"],**b["scripts"]}.items())):
            raise ValueError("Stale, incompatible or inconsistent audit")
    else:
        with tempfile.TemporaryFile(dir=tmp) as file:
            audit = Channels(file)
            a = replay(tmp/"price_chain.exe",folder,start,warm,size,tmp,observer=audit)
            b = audit.finish(tmp/"price_bound.exe",a)
        if main.exists() and json.loads(main.read_bytes())!=a:
            raise ValueError("Refusing to overwrite an incompatible replay")
        if other.exists():
            raise ValueError("Missing original paired data")
    if verify:
        first,second = (d/key for d in verify)
        compare(json.loads(first.read_bytes()),a)
        previous = json.loads(second.read_bytes())
        if previous["reference"]!=digest(first):
            raise ValueError("Unpaired previous measurements")
        compare(previous,b,secondary=True)
    if not main.exists():
        _atomic_write_json(main,a)
    if not other.exists():
        b["reference"] = digest(main)
        _atomic_write_json(other,b)
    print(key,a["settled"],a.get("end_state","decisions"),"verified" if verify else "paired",flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folders",nargs="+",type=Path,required=True)
    p.add_argument("--starts",nargs="+",type=int,required=True)
    p.add_argument("--warm",type=int,default=20)
    p.add_argument("--size",type=int,default=20)
    p.add_argument("--tmp",type=Path,default=Path("tmp"))
    p.add_argument("--out",type=Path,nargs=2,required=True,metavar=("ROUTES","CHANNELS"))
    p.add_argument("--check",type=Path,nargs=2,metavar=("OLD_ROUTES","OLD_CHANNELS"))
    args = p.parse_args()
    for path in args.out:
        path.mkdir(parents=True,exist_ok=True)
    _worker_setup(8)
    with AwakeGuard():
        for d in args.folders:
            for start in args.starts:
                trial(d,start,args.warm,args.size,args.tmp,*args.out,args.check)

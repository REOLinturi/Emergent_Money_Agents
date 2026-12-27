"""Audit streaming storage of repeated *exact* nonzero directed-history values.

For each sampled day count distinct nonzero f32 patterns and sizes needed
for a daily 16-bit codebook plus exact escapes. No quantization or
change to agent memory. The reference histories are updated on the actual
device and then read back; an observation is not a new simulation run.
"""
from pathlib import Path
from hashlib import sha256
import argparse
import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.long_run import _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.parallel_lab import day
from scripts.parallel_lab.private_nvrtc import options
from scripts.measure_price_cycles import scaled_config
from emergent_money.engine import SimulationEngine

def encoding(array, budget=65534):
    """Bit-exact daily dictionary. Zero default, code 65535 is a literal."""
    raw = array.view(np.uint32)
    patterns, counts = np.unique(raw,return_counts=True)
    mask = patterns!=0
    nonzeros = int(counts[mask].sum())
    live, count = patterns[mask],counts[mask]
    hot = np.sort(live[np.argsort(-count,kind="stable")[:budget]])
    table = np.r_[np.uint32(0),hot]
    rows = len(raw)
    h = sha256()
    escapes = 0
    for lo in range(0,rows,1024):
        values = raw[lo:lo+1024]
        idx = np.minimum(np.searchsorted(table,values),len(table)-1)
        spill = table[idx]!=values
        code = idx.astype(np.uint16)
        code[spill]=65535
        absolute = values[spill]
        escapes += absolute.size
        decoded = table[np.minimum(code,len(table)-1)]
        decoded[code==65535]=absolute
        np.testing.assert_array_equal(values,decoded)
        h.update(np.ascontiguousarray(decoded))
    return dict(cells=raw.size,nonzero=nonzeros,distinct=len(live),table=len(table),
                escapes=escapes,encoded_bytes=nonzeros*2+4*(escapes+len(table)),
                digest=h.hexdigest())


def measure(e, d):
    s = e.state
    n,k,g = s.friend_sold.shape
    counts, widths, used = np.zeros(201,np.int64), np.zeros(101,np.int64), 0
    for lo in range(0,n,128):
        b = s.friend_purchased[lo:lo+128].view(np.uint32)!=0
        a = s.friend_sold[lo:lo+128].view(np.uint32)!=0
        counts += np.bincount((b.sum(2)+a.sum(2)).ravel(),minlength=201)
        widths += np.bincount((a|b).sum(2).ravel(),minlength=101)
        used += int(np.count_nonzero(s.friend_id[lo:lo+128]>=0))
    pages=int(counts@((np.arange(201)+15)//16))
    if pages!=d.pages.check():
        raise AssertionError("Inconsistent history page use")
    buy, sell = (encoding(v) for v in (s.friend_purchased,s.friend_sold))
    inside = int(counts@np.arange(201))
    if buy["nonzero"]+sell["nonzero"]!=inside:
        raise AssertionError("Stored count mismatch")
    touched = int(widths@np.arange(101))
    return dict(day=e.cycle,pages=pages,used=used,arcs=n*k,active=inside,engaged=touched,
                pages_per_arc=pages/(n*k),hist=counts.tolist(),union=widths.tolist(),
                buy=buy,sell=sell,projected_daily_both_bytes=buy["encoded_bytes"]+sell["encoded_bytes"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--population",type=int,default=10_000)
    parser.add_argument("--seed",type=int,default=2161)
    parser.add_argument("--sample",nargs="+",type=int,default=[20,60,100,150,200,300,450])
    parser.add_argument("--pages",type=int,default=7)
    parser.add_argument("--width",type=int,default=512)
    args = parser.parse_args()
    if args.out.exists() or min(args.sample)<1 or args.sample!=sorted(set(args.sample)):
        parser.error("Use a new report and increasing sample dates")
    _worker_setup(8)
    import cupy as cp
    with AwakeGuard():
        e = SimulationEngine.create(scaled_config(args.seed,"retail",args.population,100,100))
        kernel = day.Kernels(cp,args.pages,True)
        d = day.Day(cp,kernel,e,width=args.width,both=True,fast_schedule=True,device_report=True)
        doc = dict(scope=__doc__, script=sha256(Path(__file__).read_bytes()).hexdigest(),
                   runtime=sha256(Path(day.__file__).read_bytes()).hexdigest(), kernel=kernel.sha256,
                   flags=options(cp),population=args.population,seed=args.seed,
                   width=args.width,cap=args.pages, samples=[], daily=[])
        for i in range(1,max(args.sample)+1):
            full = i in args.sample
            snap,clock=d.step(e,full=full)
            doc["daily"].append(dict(day=i,pages=clock["page_count"],accepted=snap.accepted_trade_count))
            if full:
                report=measure(e,d)
                doc["samples"].append(report)
                print(i,report["pages_per_arc"],report["engaged"],report["active"],
                      report["buy"]["escapes"],report["sell"]["escapes"],flush=True)
                _atomic_write_json(args.out,doc)
        doc["complete"]=True
        _atomic_write_json(args.out,doc)


if __name__=="__main__":
    main()

"""Translate a verified serial trajectory into dated physical transfers (observer only)."""
from pathlib import Path
import json
import struct
import subprocess

import numpy as np

from scripts.price_material_audit import allocation, flows

EVENT = np.dtype([("source","<u4"), ("target","<u4"), ("good","<u4"),
                  ("kind","<u4"), ("gross","<f8"), ("net","<f8")])
PATH = np.dtype([("qty","<f8"), ("birth","<u4"), ("tick","<u4"), ("good","<u2"),
                 ("length","<u2"), ("flags","<u2"), ("pay","<u2"), ("route","<u2",(12,)),
                 ("second","<u4"), ("penultimate","<u4"), ("latest","<u4")])
DETAIL = np.dtype(PATH.descr+[("first","<u4"),("first_net","<f8"),
                    ("second_gross","<f8"),("second_yield","<f8"),("retained","<f8")])
UNKNOWN, RETURN, LONG, PAYMENT, DIRECT = 1, 2, 4, 8, 16
OPEN, MADE, USE, SPOIL, STORE, DIRECT_USE, PAY = range(7)
POLICIES = ("fifo", "lifo")


def route_records(rows):
    """Preserve the historical field stride: NumPy's reduction of 60- and 96-byte records differs."""
    if rows.dtype==PATH:
        return rows
    if rows.dtype!=DETAIL or not rows.flags.c_contiguous:
        raise ValueError("Invalid extended parcel layout")
    return rows.view("u1").reshape(len(rows),DETAIL.itemsize)[:,:PATH.itemsize].copy().view(PATH).ravel()


def domestic(qty, kind, phase):
    who, g = np.nonzero(qty)
    row = np.empty(len(who), EVENT)
    row["source"] = row["target"] = who
    row["good"] = g
    row["kind"] = kind
    row["gross"] = qty[who,g]
    row["net"] = row["gross"] if kind != SPOIL else 0
    return (who*6+phase if kind != OPEN else np.full(len(who), -1)), row


def settlements(t):
    a,b,x,y = (t[k] for k in ("actor","peer","x","y"))
    inv = t["inventory"]
    if np.any((a[1:]==a[:-1]) & (inv[:-1]>inv[1:])) or np.any(x==y):
        raise ValueError("Unexpected barter phases")
    order = np.repeat(a*6 + np.where(inv,3,1),2)
    result = np.empty(len(order), EVENT)
    for sl, src, dest, good, flag, key in (
            (slice(None,None,2),b,a,x,np.where(inv,STORE,DIRECT_USE),"x"),
            (slice(1,None,2),a,b,y,np.where(inv,STORE,PAY),"y")):
        result["source"][sl],result["target"][sl] = src,dest
        result["good"][sl],result["kind"][sl] = good,flag
        result["gross"][sl] = t[key+"_gross"]
        result["net"][sl] = t[key+"_net"]
    return order,result


def events(cfg, initial, efficiency, s, t, opening):
    """Infer time of stock production from eligibility, not from end-of-period roles."""
    if (initial.dtype!=np.float64 or cfg.legacy_extra_demand_round or not cfg.basic_round_elastic or
            cfg.experimental_consumption_rule != "baseline"):
        raise ValueError("Requires precise inventories and one baseline-first consumption phase")
    delta, start = flows(initial,t)
    base = s.base_need
    target = base+(s.needs_level[:,None]-np.float32(1)).clip(min=0)*s.market.previous_elastic_need
    low = s.needs_level < np.float32(cfg.small_needs_increase)
    target[low] = base[low]
    taken = np.minimum(start,target)
    a,b,x,y = (t[k] for k in ("actor","peer","x","y"))
    basic = ~t["inventory"]
    cells = (a[basic],x[basic])
    direct = np.zeros_like(initial)
    np.add.at(direct,cells,t["x_net"][basic])
    pending = target-taken.astype(np.float32)
    np.subtract.at(pending,cells,t["x_net"][basic].astype(np.float32))
    np.maximum(pending,0,out=pending)
    own = allocation(pending,base,target,np.maximum(efficiency,np.float32(1e-6)),
                     np.float32(cfg.cycle_time_budget),True)[0].astype(float)
    np.testing.assert_allclose(pending-own,s.need,rtol=3e-6,atol=2e-5)

    # Spoilage is assessed at the agent's close, not after later peer trades.
    # Solve S_after = S_before - rate*(S_before-limit) only for spoiled cells.
    late = a>b
    after = s.stock.copy()
    np.add.at(after,(b[late],x[late]),t["x_gross"][late])
    np.add.at(after,(b[late],y[late]),-t["y_net"][late])
    rate = np.asarray(cfg.storage_spoilage_rates(),dtype=np.float32).astype(float)
    if np.min(rate)<0 or np.max(rate)>=1:
        raise ValueError("Spoilage inversion unavailable")
    spoiled = np.where(s.spoilage>0, (after-s.stock_limit)*(rate/(1-rate)), 0.)
    np.testing.assert_allclose(spoiled,s.spoilage,rtol=2e-7,atol=1e-8)
    # Net receipts for immediate use never entered the shelf. The post-turn
    # f32 production counter is an independent check, not a source of lots.
    made = s.stock - initial - delta + direct + taken + spoiled
    allowance = 1e-5 + 2e-6*(s.produced_this_period.astype(float)+spoiled)
    if ((made < -1e-7).any() or (spoiled<0).any() or
            (np.abs(own+made-s.produced_this_period)>allowance).any()):
        raise ValueError("Stock source incompatible with production or spoilage")
    made[made<1e-9] = 0.
    trained = s.talent_mask>0
    stages = ([domestic(initial,OPEN,-1)] if opening else []) + [
        domestic(taken,USE,0), settlements(t),
        domestic(made*trained,MADE,2), domestic(made*~trained,MADE,4), domestic(spoiled,SPOIL,5)]
    k,rows = map(np.concatenate,zip(*stages))
    ledger = rows[np.argsort(k,kind="stable")]
    return ledger, dict(own=own.sum(axis=0),stock=taken.sum(axis=0),direct=direct.sum(axis=0),
                        production=made.sum(axis=0),spoiled=spoiled.sum(axis=0),
                        received=direct.sum(axis=0)+taken.sum(axis=0))


class Recorder:
    """One bounded replay; both conventions see the same unaltered serial history."""
    def __init__(self, exe, folder, initial, first, sample, last, archive=None):
        n,self.goods = initial.shape
        self.first,self.sample,self.last = first,sample,last
        if not (1<=first<=sample<=last and n<=65535 and self.goods<=65535):
            raise ValueError("Unsupported window or dimensions")
        self.paths = [Path(folder)/(key+".dat") for key in POLICIES]
        if any(f.exists() for f in self.paths):
            raise ValueError("Refusing to overwrite an existing trace")
        self.rows = []
        self.archive = archive
        self.layout = PATH if archive is None else DETAIL
        opts = ["--parcel-costs"] if archive is not None else []
        self.proc = subprocess.Popen([str(Path(exe).resolve()),*map(str,self.paths),*opts],
                                     stdin=subprocess.PIPE,stdout=subprocess.PIPE)
        try:
            self.write(struct.pack("<4s5I",b"DCH2",n,self.goods,first,sample,last))
        except BaseException:
            self.abort()
            raise

    def write(self, data):
        self.proc.stdin.write(data)
        if self.archive is not None:
            self.archive.write(data)

    def append(self, engine, initial, efficiency, t):
        n = engine.cycle
        if n!=self.first+len(self.rows) or n>self.last:
            raise ValueError("Out-of-order cycle")
        rows,counts = events(engine.config,initial,efficiency,engine.state,t,n==self.first)
        self.rows.append(counts)
        self.write(struct.pack("<II",n,len(rows)))
        self.write(rows.tobytes())
        self.write(engine.state.stock.astype("<f8",copy=False).tobytes())

    def close(self):
        results,_ = self.proc.communicate()
        if self.proc.returncode or len(self.rows)!=self.last-self.first+1:
            raise ValueError("Unbalanced or incomplete lot ledger")
        records = [json.loads(row) for row in results.splitlines()]
        if [x["lifo"] for x in records]!=[False,True]:
            raise ValueError("Wrong accounting conventions")
        totals = {k:np.stack([r[k] for r in self.rows]) for k in self.rows[0]}
        for rec in records:
            stats = np.asarray(rec["by_good"])
            for index,col in ((1,"production"),(3,"spoiled"),(4,"received"),(11,"received")):
                start = self.sample-self.first if index==11 else 0
                np.testing.assert_allclose(stats[:,index],totals[col][start:].sum(axis=0),
                                           rtol=2e-9,atol=1e-6)
        np.testing.assert_allclose(np.asarray(records[0]["by_good"])[:,1:7],
                                   np.asarray(records[1]["by_good"])[:,1:7],rtol=2e-9,atol=1e-5)
        return records,{k:v[self.sample-self.first:] for k,v in totals.items()}

    def abort(self):
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.communicate()

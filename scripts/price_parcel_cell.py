"""Replay the archived single-cell failure without recreating other agents' economies."""
import argparse
import io
import json
from math import fsum
from pathlib import Path
import struct
import subprocess
import tempfile

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.long_run import _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.price_chain_events import OPEN, MADE, USE, SPOIL, STORE, DIRECT_USE, PAY


def extract(info):
    """Preserve every credit and debit, replacing peers with a source/sink.

    Peers' stock splits cannot be recovered from this one shelf. Thus compare
    the exact scalar state and dust, not their roles or the path of any unit.
    """
    days = info["changes"]
    who = info["actor"]
    start, stop = days[0]["day"],info["day"]
    stream = io.BytesIO()
    stream.write(struct.pack("<4s5I",b"DCH2",2,1,start,stop,stop))
    current = 0.
    deltas = []
    high = 0.
    if [r["day"] for r in days] != list(range(start,stop+1)):
        raise ValueError("Incomplete shelf history")
    for day in days:
        events = []
        for a,b,kind,gross,net,delta in day["events"]:
            if not (0.<=net<=gross and gross>0. and who in (a,b) and (a==b)==(kind<STORE)):
                raise ValueError("Invalid shelf event")
            if kind in (OPEN,MADE,USE,SPOIL):
                expected = gross if kind in (OPEN,MADE) else -gross
                events.append((0,0,0,kind,gross,net))
            elif kind in (STORE,DIRECT_USE,PAY) and a==who:
                expected = -gross
                events.append((0,1,0,DIRECT_USE,gross,net))
            elif kind in (STORE,PAY):
                expected = net
                events.extend(((1,1,0,MADE,gross,gross),(1,0,0,kind,gross,net)))
            elif kind==DIRECT_USE:
                expected=0.
            else:
                raise ValueError("Invalid movement kind")
            if expected!=delta:
                raise ValueError("Changed source or debit")
            deltas.append(delta)
            current += delta
            if current<0:
                raise ValueError("Impossible debit")
            high = max(current,high)
        if current!=day["end"]:
            raise ValueError("Wrong closing shelf")
        stream.write(struct.pack("<II",day["day"],len(events)))
        for r in events:
            stream.write(struct.pack("<4I2d",*r))
        stream.write(struct.pack("<dd",current,0.))
    return stream.getvalue(),dict(closing=current,peak=high,movements=len(deltas),
                                  net_difference=fsum(deltas)-current)


def replay(exe,trace,tmp):
    with tempfile.TemporaryDirectory(dir=tmp) as d:
        result = subprocess.run([str(exe.resolve()),str(Path(d)/"f"),str(Path(d)/"l"),"--parcel-costs"],
                                input=trace,capture_output=True,timeout=60)
    if result.returncode:
        reason=result.stderr.decode("utf-8","replace")
        if "Stock mismatch:" not in reason:
            raise ValueError(reason)
        return dict(error=reason.split("Stock mismatch:")[-1].splitlines()[0].strip())
    rows = [json.loads(x) for x in result.stdout.splitlines()]
    if [r["lifo"] for r in rows]!=[False,True]:
        raise ValueError("Incomplete physical books")
    return dict(books=rows)


def check(src,tmp):
    info=json.loads(src.read_bytes())
    original,precise=tmp/"price_chain.exe",tmp/"price_precise.exe"
    if digest(original)!=info["executable"]:
        raise ValueError("Wrong initial parcel binary")
    trace,check = extract(info)
    old = replay(original,trace,tmp)
    new = replay(precise,trace,tmp)
    # Replacing counterparties must not suppress the original rounding discrepancy.
    error = old.get("error","")
    known = info["message"].split("Stock mismatch:")[-1].strip().splitlines()[0]
    if (not error or error.split(", wanted")[-1]!=known.split(", wanted")[-1]
            or check["closing"]!=0. or "books" not in new
            or any(r["by_good"][0][6]!=0. for r in new["books"])):
        raise ValueError("Depleted shelf not empty")
    return dict(original=old,current=new,raw=check,
                inputs={p.name:digest(p) for p in (src,original,precise,Path(__file__))})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tmp",type=Path,default=Path("tmp"))
    p.add_argument("--source",type=Path,default=Path("experiment_results/price_parcel_first_mismatch.json"))
    p.add_argument("--out",type=Path,required=True)
    opt=p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        _atomic_write_json(opt.out,check(opt.source,opt.tmp))

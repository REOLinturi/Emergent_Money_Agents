"""Reproduce the earliest parcel error and extract the original movements of that single shelf."""
import argparse
import json
import re
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.long_run import load_checkpoint, _metrics_payload, _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.mature_capture import as_trades
from scripts.observe_price_chains import history
from scripts.price_chain_events import EVENT
from scripts.price_lot_sources import KEYS,forward
from scripts.run_price_trials import decision_hashes


def inspect(f, actor, g, tick):
    f.seek(0)
    magic,n,m,start,sample,_ = struct.unpack("<4s5I",f.read(24))
    seen = []
    stock = 0.
    for day in range(start,tick+1):
        t,count = struct.unpack("<II",f.read(8))
        if t!=day or magic!=b"DCH2":
            raise ValueError("Invalid ledger")
        r = np.frombuffer(f.read(count*EVENT.itemsize),dtype=EVENT)
        use = r[(r["good"]==g)&((r["source"]==actor)|(r["target"]==actor))]
        entries = []
        for x in use:
            kind = int(x["kind"])
            a,b = int(x["source"]),int(x["target"])
            plus = kind<=1 or (b==actor and kind in (4,6))
            amount = float(x["net"] if plus else -x["gross"] if a==actor else 0.)
            stock += amount
            entries.append([a,b,kind,float(x["gross"]),float(x["net"]),amount])
        target = np.frombuffer(f.read(8*n*m),dtype="<f8")[actor*m+g]
        seen.append(dict(day=t,end=float(target),reconstructed=stock,error=stock-target,events=entries))
    return seen


def probe(opt):
    e=load_checkpoint(opt.folder/"state_300")
    n,m = e.state.stock.shape
    sample,last = 451,500
    ref = history(opt.folder,301,last)
    e._inventory_choice_stride=1_000_000
    e._trace_price_attempts=True
    with tempfile.TemporaryFile(dir=opt.tmp) as f, tempfile.TemporaryDirectory(dir=opt.tmp) as stage:
        path=Path(stage)
        exe=opt.tmp/"price_chain.exe"
        with subprocess.Popen([str(exe.resolve()),str(path/"f"),str(path/"l"),"--parcel-costs"],
                              stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE) as p:
            def write(data):
                f.write(data)
                p.stdin.write(data)
            write(struct.pack("<4s5I",b"DCH2",n,m,301,sample,last))
            try:
                for tick in range(301,last+1):
                    pre = {key:getattr(e.state,key).copy() for key in KEYS}
                    step = _metrics_payload(e.step(),e)
                    t=as_trades(e)
                    if ref[tick]!=(step,decision_hashes(e,t)):
                        raise ValueError("Decisions changed")
                    del e._price_attempts
                    rows,_,info=forward(e.config,pre,e.state,t,tick,tick==301)
                    write(struct.pack("<II",tick,len(rows)))
                    write(rows.tobytes())
                    write(e.state.stock.astype("<f8",copy=False).tobytes())
                    if tick%10==0:
                        print(tick,"verified",flush=True)
            except BrokenPipeError:
                pass
            finally:
                try:
                    p.stdin.close()
                except BrokenPipeError:
                    pass
                p.wait()
            error=p.stderr.read().decode("utf-8","replace")
            print(error,flush=True)
            msg=re.search(r"Stock mismatch: tick (\d+), cell (\d+)",error)
            alt=re.search(r"Overdraw: tick (\d+), actor (\d+), g(\d+)",error)
            if msg:
                day=int(msg[1])
                who,g=divmod(int(msg[2]),m)
            elif alt:
                day,who,g=map(int,alt.groups())
            else:
                raise ValueError(f"No reproducible balance error ({p.returncode})")
            log=inspect(f,who,g,day)
            result=dict(history=digest(opt.folder/"complete.json"),source=opt.folder.as_posix(),
                        executable=digest(exe),script=digest(Path(__file__)),actor=who,good=g,
                        day=day,message=error,changes=log)
            _atomic_write_json(opt.out,result)
            print(day,who,g,log[-1]["end"],log[-1]["error"],"largest",
                  max(abs(row["error"]) for row in log),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder",type=Path,required=True)
    p.add_argument("--tmp",type=Path,default=Path("tmp"))
    p.add_argument("--out",type=Path,required=True)
    _worker_setup(8)
    with AwakeGuard():
        probe(p.parse_args())

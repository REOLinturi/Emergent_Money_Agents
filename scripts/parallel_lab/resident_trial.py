"""Fresh GPU economies with an independent, directed, day-end address choice.

One complete checkpoint in a new scratch generation; reload after releasing
the first engine. Validate the entire stored state against a dense expansion
in audit mode and a resumed serial day against an ordinary uninterrupted day.
Timing includes summaries and any scheduled save, not verification, restart,
initialisation, warmup (reported separately) or the graph diagnostics.
"""
import argparse
from dataclasses import asdict, fields
import gc
import json
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, array_fields
from emergent_money.long_run import _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.benchmark_price_search import priority
from scripts.measure_price_cycles import scaled_config
from scripts.parallel_lab import day, network, book_checkpoint, resident
from scripts.parallel_lab.ensembles import memory_windows
from scripts.parallel_lab.phenomena import observe
from scripts.parallel_lab.private_nvrtc import options


def clear(cp):
    gc.collect()
    cp.get_default_memory_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()


def audit(original, restored):
    ok = book_checkpoint.verify(original,restored)
    for name in (*resident.METRICS, "_desk_revisions"):
        if getattr(original,name)!=getattr(restored,name):
            raise AssertionError("Mismatched private day totals "+name)
    for f in fields(original.state.market):
        value = getattr(original.state.market,f.name)
        if not isinstance(value,np.ndarray) and value!=getattr(restored.state.market,f.name):
            raise AssertionError("Market scalar "+f.name)
    return ok


def trial(cp, kernels, codec, args, folder, n, doc):
    clear(cp)
    setup = perf_counter()
    c = scaled_config(args.seed, "retail", n, 100, 100)
    e = resident.fresh(c)
    raw = sum(x.nbytes for _,x in array_fields(e.state))
    if any(getattr(e.state,key).size for key in resident.CONTACT):
        raise AssertionError("Host allocated the 3 contact cubes")
    dev = day.Day(cp,kernels,e,width=args.width,both=True,fast_schedule=True,device_report=True)
    launched = perf_counter()
    before = cp.cuda.runtime.memGetInfo()[0]
    panel = dict(config=asdict(c), width=dev.width, host=raw, allocation=dev.allocated,
                 startup=launched-setup, memory=memory_windows(), free_after_init=int(before),
                 rows=[], clocks=[], checks=[], samples=[], readout=dev.readout.sha256)
    doc["panels"].append(panel)
    with (folder/"metrics.jsonl").open("x", encoding="utf-8") as file:
        for i in range(1,args.days+1):
            t = perf_counter()
            snap, info = dev.step(e,full=False)
            advanced = perf_counter()
            record = dev.readout.record(e,snap)
            file.write(json.dumps(record,allow_nan=False)+"\n")
            file.flush()
            shown = perf_counter()
            save = 0.
            if i==args.save:
                where, stats = codec.save(e,dev,folder)
                save = perf_counter()-shown
                panel["archive"] = stats
            end = perf_counter()
            info.update(wall=end-t, report=shown-advanced, step=advanced-t, save=save,
                        free=int(cp.cuda.runtime.memGetInfo()[0]),memory=memory_windows())
            panel["clocks"].append(info)
            panel["rows"].append(observe(e,snap,record))
            if not np.isfinite(e.state.stock).all() or e.state.stock.min()<0:
                raise ValueError("Invalid wallet")
            if i==args.save or i==args.days or i % args.sample==0:
                sample = network.graph_stats(e.state.friend_id)
                sample.update(cycle=i, posted=e._desk_revisions)
                panel["samples"].append(sample)
            if i==1 or i%10==0 or i in (args.save,args.days):
                _atomic_write_json(args.out,doc)
                print(n,i,round(info["wall"],3),round(info["page_count"]/(100*n),3),
                      round(record["living_standard_mean"],2),info["accepted"],flush=True)
            if i!=args.save:
                continue
            check = dict(cycle=e.cycle)
            if args.audit:
                resident.full_for_test(e,dev)
                gold = e
            del dev, e
            clear(cp)
            load = perf_counter()
            e, dev = codec.restore(where,kernels)
            cp.cuda.get_current_stream().synchronize()
            check["restore"] = perf_counter()-load
            if (e.history[-1]!=snap or e._desk_revisions!=sample["posted"] or
                    network.graph_stats(e.state.friend_id)!=
                    {key:value for key,value in sample.items() if key not in ("cycle","posted")}):
                raise AssertionError("Different headline or private network at resume")
            if args.audit:
                resident.full_for_test(e,dev)
                check["arrays"] = audit(gold,e)
                # Same order from the original (normal initial quotes) and
                # from the compact dated backing. Distinct from timing runs.
                branch = day.Day(cp,kernels,gold,width=1,both=True,fast_schedule=True,device_report=True)
                dev.width = 1
                branch.step(gold, full=True)
                dev.step(e,full=True)
                check["next_serial"] = audit(gold,e)
                del branch, gold
                # The control day must not change the main trajectory.
                del dev, e
                clear(cp)
                e, dev = codec.restore(where,kernels)
            panel["checks"].append(check)
    timed = panel["clocks"][args.warm:]
    panel["means"] = {key:float(np.mean([x[key] for x in timed])) for key in
                      ("wall","step","device","setup","export","market","report","save",
                       "accepted","proposed","stale","directed_trades")}
    panel["peak_pages"] = max(info["page_count"] for info in panel["clocks"])/(n*100)
    panel["min_free"] = min(info["free"] for info in panel["clocks"])
    panel["final"] = network.graph_stats(e.state.friend_id)
    _atomic_write_json(args.out,doc)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--sizes",type=int,nargs="+",default=[128])
    parser.add_argument("--pages",type=int,default=6)
    parser.add_argument("--seed",type=int,default=2161)
    parser.add_argument("--width",type=int,default=512)
    parser.add_argument("--days",type=int,default=130)
    parser.add_argument("--warm",type=int,default=1)
    parser.add_argument("--sample",type=int,default=50)
    parser.add_argument("--save",type=int,default=125)
    parser.add_argument("--audit",action="store_true")
    parser.add_argument("--half",action="store_true")
    args = parser.parse_args()
    if (args.out.exists() or not 1<=args.pages<=13 or not 100<min(args.sizes)<=max(args.sizes)<=100_000
            or args.warm<0 or not args.warm<args.save<args.days or args.sample<1 or args.seed<0 or
            not 1<=args.width<=4096 or (args.audit and max(args.sizes)>10_000)):
        parser.error("Use a new report and verify sizes and schedule")
    _worker_setup(8)
    import cupy as cp
    with AwakeGuard():
        kernels = day.Kernels(cp,args.pages,True,True,args.half)
        codec = resident.Archive(cp,args.half)
        device = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
        doc = dict(scope=__doc__, script=digest(Path(__file__)), runtime=digest(Path(day.__file__)),
                   archive=digest(Path(resident.__file__)), kernels=kernels.sha256, storage=codec.digest,
                   flags=options(cp), gpu=device["name"].decode(), sm=int(device["multiProcessorCount"]),
                   pages=args.pages, half=args.half, priority=priority(), audit=args.audit, days=args.days, warm=args.warm,
                   save=args.save, panels=[])
        for n in args.sizes:
            with tempfile.TemporaryDirectory(dir="tmp") as work:
                trial(cp,kernels,codec,args,Path(work),n,doc)
        doc["complete"] = True
        _atomic_write_json(args.out,doc)


if __name__=="__main__":
    main()

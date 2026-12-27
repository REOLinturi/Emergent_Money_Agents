"""RTX workstation handoff for the isolated Both/100/100 laboratory.

Never loads a production Rust extension as an alternative. One active worker
per checkout, read-only status, stop at a completed day, new directory for
every trial or continuation. The target denotes the absolute last cycle.
"""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import shutil
import sys
from time import perf_counter

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.long_run import _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.benchmark_price_search import priority
from scripts.measure_price_cycles import scaled_config
from scripts.parallel_lab import budget, day, money_flow, money_journal, network, private_nvrtc, resident
from scripts.parallel_lab.phenomena import describe, observe
from scripts.parallel_lab.ensembles import memory_windows


ROOT=Path(__file__).resolve().parents[2]
VERIFY=ROOT/"tmp"/"tower_verified.json"
LAB=Path(__file__).parent
VERSIONS=("numpy","cupy-cuda12x","cuda-pathfinder","nvidia-cuda-runtime-cu12","nvidia-cuda-nvrtc-cu12")
MAX=100_000


def now():
    return datetime.now(timezone.utc).isoformat()


def say(obj):
    print(json.dumps(obj,ensure_ascii=True,allow_nan=False),flush=True)


def save(path,obj):
    json.dumps(obj,allow_nan=False)
    _atomic_write_json(path,obj)


def read(path):
    return json.loads(path.read_bytes())


def restricted(run):
    """Callers can only create named children of the run directory."""
    if not run or not all(c.isascii() and (c.isalnum() or c in "-_") for c in run) or len(run)>84:
        raise ValueError("Choose a short run id: letters, digits, underscore or hyphen")
    path=ROOT/"runs"/run
    if path.is_reserved() or path.resolve()!=(ROOT/"runs").resolve()/run:
        raise ValueError("Invalid run directory")
    return path


@contextmanager
def worker_lock(path):
    """Only the live process owns the byte, even after an abnormal exit."""
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("a+b") as f:
        if f.tell()==0:
            f.write(b"0")
            f.flush()
        f.seek(0)
        if os.name=="nt":
            import msvcrt
            acquire=lambda:msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            release=lambda:msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
        else:
            import fcntl
            acquire=lambda:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            release=lambda:fcntl.flock(f,fcntl.LOCK_UN)
        try:
            acquire()
        except OSError as exc:
            raise RuntimeError("An RTX laboratory worker already owns this checkout") from exc
        try:
            yield
        finally:
            f.seek(0)
            release()


def sources():
    """Fingerprint code after newline conversion, not the paths on this PC."""
    paths={f for d in (ROOT/"src"/"emergent_money", LAB) for f in d.rglob("*")
           if f.suffix in (".py",".cu",".rs",".patch")}
    paths.update(ROOT/"scripts"/name for name in (
        "measure_price_cycles.py","run_stock_comparison.py","run_price_trials.py",
        "benchmark_price_search.py","acceptance_history.py"))
    sha=sha256()
    for path in sorted(paths,key=lambda p:p.relative_to(ROOT).as_posix()):
        sha.update(path.relative_to(ROOT).as_posix().encode()+b"\0")
        sha.update(path.read_bytes().replace(b"\r\n",b"\n")+b"\0")
    return sha.hexdigest()


def native():
    import emergent_money
    import _legacy_native_search
    if Path(emergent_money.__file__).resolve().parent != ROOT/"src"/"emergent_money":
        raise RuntimeError("The simulation source is not from this checkout")
    binary=native_binary_path()
    expected=Path(os.environ["EM_TOWER_NATIVE"]).resolve()
    if (expected.parent!=(ROOT/"tmp").resolve() or not binary.is_relative_to(expected)
            or not hasattr(_legacy_native_search,"lab_directed_groups")):
        raise RuntimeError("Unexpected Rust binary: build the isolated laboratory only")
    return digest(binary)


def environment(cp):
    if sys.version_info[:2]!=(3,11) or sys.maxsize<2**32:
        raise RuntimeError("Use 64-bit CPython 3.11")
    props=cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    from cupy_backends.cuda.libs import nvrtc
    return dict(python=platform.python_version(),machine=platform.machine(),
                gpu=props["name"].decode(), sm_count=int(props["multiProcessorCount"]),
                total_device_bytes=int(props["totalGlobalMem"]),
                compute_capability=cp.cuda.Device().compute_capability,
                driver_api=cp.cuda.runtime.driverGetVersion(),
                runtime=cp.cuda.runtime.runtimeGetVersion(),nvrtc=list(nvrtc.getVersion()),
                versions={x:version(x) for x in VERSIONS}, flags=list(private_nvrtc.options(cp)),
                native=native(), runtime_source=digest(LAB/"day.py"), code=sources())


def kernel_sources():
    base=day.program(1,True,True)
    return dict(day=base,
                archive=base+"\n"+LAB.joinpath("resident.cu").read_text(encoding="utf-8"),
                report=day.program(False)+"\n"+LAB.joinpath("readout.cu").read_text(encoding="utf-8"))


def cross_compile(cp):
    """NVRTC to a Blackwell cubin, no attempt to load it on Ada."""
    from cupy_backends.cuda.libs import nvrtc
    flags=(*private_nvrtc.OPTIONS,"--gpu-architecture=sm_120")
    records={}
    for name,src in kernel_sources().items():
        program=nvrtc.createProgram(src,name+".cu",(),())
        try:
            try:
                nvrtc.compileProgram(program,flags)
            except Exception as exc:
                raise RuntimeError(nvrtc.getProgramLog(program)) from exc
            binary=nvrtc.getCUBIN(program)
            if not binary:
                raise RuntimeError("Empty Blackwell module")
            records[name]=dict(source=sha256(src.encode()).hexdigest(),
                               bytes=len(binary),cubin=sha256(binary).hexdigest())
        finally:
            nvrtc.destroyProgram(program)
    return dict(scope="NVRTC compile only; no Blackwell execution or performance measurement",
                target="sm_120",flags=flags,environment=environment(cp),modules=records,complete=True)


def requirements(n,days,save_every,pages=8,width=512,begin=0,money=False):
    if not (102<n<=MAX and 0<=begin<days<=3000 and 1<=save_every<=3000 and 6<=pages<=13):
        raise ValueError("Use 103..100000 people, 6..13 pages and an absolute target up to 3000")
    amounts=budget.projected(n,pages,width=width)
    generations=days//save_every-begin//save_every+int(days%save_every!=0)
    # Reserve one more generation for an explicit day-end stop. Actual
    # compact snapshots use only live cells, never the capacity of the pool.
    peak=26000*n+28*n*100+132*pages*n*100+24_000_000
    extra=money_flow.extra_bytes(n,width) if money else 0
    return dict(population=n,active=100,goods=100,from_day=begin,target=days,
                pages=pages,width=width,device_bytes=amounts["total"],
                money=money,money_device_bytes=extra,
                free_device_needed=amounts["preflight_min_free"]+(11*extra+9)//10,
                base_host_tables=23258*n+5600,free_host_needed=3_000_000_000+47500*n,
                save_every=save_every,generations=generations,
                free_disk_needed=(generations+1)*peak+2_000_000_000+(days-begin)*100_000*int(money))


def preflight(cp,plan):
    free,total=map(int,cp.cuda.runtime.memGetInfo())
    host=memory_windows()
    disk=shutil.disk_usage(ROOT/"runs").free
    issues=[]
    if free<plan["free_device_needed"]:
        issues.append("free VRAM")
    if host and min(host.values())<plan["free_host_needed"]:
        issues.append("free RAM or Windows commit")
    if disk<plan["free_disk_needed"]:
        issues.append("disk")
    data=dict(plan=plan,free_device=free,device_total=total,host=host,free_disk=disk,issues=issues)
    say(data)
    if issues:
        raise RuntimeError("Insufficient headroom: "+", ".join(issues))
    return data


def relative_check(root, manifest):
    if not root.is_dir():
        raise ValueError("Source run must exist")
    data=read(manifest)
    if data["manifest_sha256"]!=resident.fingerprint(data):
        raise ValueError("Invalid checkpoint metadata")
    if manifest.is_symlink() or manifest.parent.resolve()!=root.resolve()/manifest.parent.name:
        raise ValueError("Expected a checkpoint under the specified run")
    c=data["config"]
    shape=(c["goods"],c["acquaintances"],c["active_acquaintances"])
    if (not 6<=data["pages"]<=13 or data["version"]!=1 or data["mode"]!="Both" or shape!=(100,100,100) or
            not 102<c["population"]<=MAX or not 1<=data["cycle"]<=3000 or
            manifest.parent.name!=f'gpu_{data["cycle"]:07d}' or data["width"]!=512):
        raise ValueError("Not a 100/100 Both width-512 checkpoint")
    path=manifest.parent/"body.bin"
    if path.is_symlink() or path.stat().st_size!=data["bytes"] or digest(path)!=data["sha256"]:
        raise ValueError("Invalid checkpoint payload")
    return data


def latest(root,cycle=None):
    if cycle is not None:
        if not 1<=cycle<=3000:
            raise ValueError("Invalid source day")
        candidates=[root/f"gpu_{cycle:07d}"/"manifest.json"]
    else:
        candidates=sorted(root.glob("gpu_???????/manifest.json"),reverse=True)
    for path in candidates:
        try:
            return path.parent,relative_check(root,path)
        except (OSError,ValueError,TypeError,KeyError) as err:
            if cycle:
                raise
            say(dict(skipped=path.parent.name,why=str(err)))
    raise ValueError("No complete checkpoint with valid digest in the specified run")


def preserve_prefix(src,dst,upto,history=None):
    """Copy only complete days covered by the checkpoint. The rest are speculative."""
    if history is not None and len(history)!=upto:
        raise ValueError("Checkpoint does not contain the expected day history")
    with src.open("rb") as f, dst.open("xb") as out:
        for i in range(1,upto+1):
            line=f.readline()
            if not line.endswith(b"\n"):
                raise ValueError("Incomplete or discontinuous metrics before the checkpoint")
            row = json.loads(line)
            if row["cycle"]!=i:
                raise ValueError("Incomplete or discontinuous metrics before the checkpoint")
            # Resident snapshots have placeholders for household inequalities.
            # Only compare the exact aggregate fields the checkpoint stores.
            if history is not None and any(row[key]!=history[i-1][key] for key in
                    ("cycle","production_total","stock_total",
                     "accepted_trade_count","accepted_trade_volume")):
                raise ValueError("Metrics from a different run or a damaged source")
            out.write(line)


def guard_verified(env,proof):
    if (not proof.get("complete") or proof.get("environment")!=env or
            not all(proof.get(item) for item in ("bank","serial","resume","unit"))):
        raise RuntimeError("Run Verify on this device and exact laboratory version first")


def seal(cp,work):
    """Check independent output instead of accepting an old success stamp."""
    from xml.etree import ElementTree
    tests=ElementTree.parse(work/"unit.xml").findall(".//testcase")
    if len(tests)<60 or any(t.find(tag) is not None for t in tests for tag in ("error","failure","skipped")):
        raise ValueError("Incomplete laboratory regression suite")
    proofs={k:read(work/(k+".json")) for k in ("bank","serial","resume","money")}
    if not all(q["complete"] for q in proofs.values()):
        raise ValueError("Incomplete laboratory probes")
    test=proofs["bank"]
    if not (test["roundtrip"] and test["dated"]["rejected_next"] and test["half"]["rejected_next"]):
        raise ValueError("No counter overflow test")
    check=proofs["serial"]["panels"]
    if {(p["config"]["population"],p["width"]) for p in check}!={(128,1),(128,32)}:
        raise ValueError("Need both serial and concurrent trials")
    for p in check:
        if p["mode"]!="Both" or len(p["checks"])!=10 or not p["check_history"]:
            raise ValueError("Missing complete day verification")
        if any("history" not in q or (p["width"]==1 and q["arrays"]!=71) for q in p["checks"]):
            raise ValueError("Missing private state parity tests")
    q=proofs["resume"]["panels"][0]["checks"][0]
    if q["arrays"]!=71 or q["next_serial"]!=71:
        raise ValueError("Missing continuation control")
    env=environment(cp)
    serial=proofs["serial"]
    observed=proofs["money"]
    observer=sha256(money_flow.SOURCE.read_text(encoding="utf-8").encode()).hexdigest()
    if not (observed["fixture"] and observed["observer"]==observer and
            observed["fields"]==len(money_flow.DAILY)+1 and observed["routes"]==2*len(money_flow.ROUTE)
            and {(q["width"],q["days"],q["restart"],q.get("arrays")) for q in observed["trials"]}
            =={(1,20,13,71),(32,20,13,None)}):
        raise ValueError("Missing daily payment, route or continuation evidence")
    if (serial["binary"]!=env["native"] or
            any(t["flags"]!=env["flags"] for t in proofs.values()) or
            any(t["gpu"]!=env["gpu"] for t in (serial, proofs["resume"])) or
            serial["kernel"]!=proofs["resume"]["kernels"]):
        raise ValueError("Verification ran on a different device, kernel or extension")
    record=dict(complete=True,verified=now(),unit=len(tests),environment=env,
                **{k:digest(work/(k+".json")) for k in proofs})
    save(VERIFY,record)
    say(record)


def plan_run(args):
    folder,meta=None,None
    money=getattr(args,"money",False)
    if args.resume:
        folder,meta=latest(restricted(args.resume),args.from_day)
        config=meta["config"]
        if ((args.population is not None and args.population!=config["population"]) or
                (args.seed is not None and args.seed!=config["seed"])):
            raise ValueError("A continuation cannot change population or seed")
        seed=config["seed"]
        plan=requirements(config["population"],args.target,args.save,meta["pages"],meta["width"],meta["cycle"],money)
    else:
        if args.from_day is not None:
            raise ValueError("Specify a source run for a continuation")
        seed=2161 if args.seed is None else args.seed
        plan=requirements(100000 if args.population is None else args.population,args.target,args.save,money=money)
    if not 0<=seed<=2**31-1:
        raise ValueError("Unsupported seed")
    return seed,plan,folder,meta


def reference_window(data):
    """The measured 20k control, never a projection from a different kernel."""
    if not data.get("complete") or len(data["panels"])!=1 or data["days"]!=3000:
        raise ValueError("Incomplete 20k control")
    p = data["panels"][0]
    c = p["config"]
    if (p["mode"]!="Both" or p["width"]!=512 or data["pages"]!=8 or data["half"] or
            len(p["clocks"])!=3000 or c["population"]!=20_000 or
            any(t["layout"]["mean_friends"]!=100 for t in p["clocks"][100:210])):
        raise ValueError("Not the directed 20k control")
    return dict(kernel=data["device"],archive=data["archive"],readout=p["readout"],
                config=c, width=p["width"], pages=data["pages"], seed=c["seed"],
                gpu=data["gpu"], native=data["library"], runtime=data["runtime"],
                flags=data["flags"][:-1], interval=budget.daily(p,101,210))


def compare(control, trial):
    base = reference_window(control)
    plan = trial["plan"]
    if (trial["schema"]!=1 or trial["status"]!="complete" or plan.get("money") or
            trial["start"]!=1 or trial["through"]<210 or trial["from_body"] is not None or
            plan["from_day"]!=0 or plan["population"]!=20_000 or
            plan["active"]!=100 or plan["goods"]!=100 or
            plan["pages"]!=base["pages"] or plan["width"]!=base["width"] or
            trial["provenance"]["flags"][:-1]!=base["flags"] or
            trial["provenance"]["runtime_source"]!=base["runtime"] or
            any(trial[k]!=base[k] for k in ("seed","config","kernel","readout","archive"))):
        raise ValueError("Compare only a fresh, complete 20000/100/100 control, same code and seed")
    after = trial["intervals"].get("compare_101_210", {})
    if (after.get("begin"),after.get("end"),after.get("count"))!=(101,210,110):
        raise ValueError("Need the complete days 101..210")
    if len(trial["rows"])!=trial["through"] or any(
            row["cycle"]!=i+1 for i,row in enumerate(trial["rows"])):
        raise ValueError("Incomplete result rows")
    days = np.asarray(trial["seconds"])[100:210] - np.asarray(trial["saved_seconds"])[100:210]
    if len(days)!=110 or not np.isfinite(days).all() or days.min()<=0 or abs(
            days.mean()-after["day_without_disk"])>1.e-8:
        raise ValueError("Invalid trial timing")
    before = base["interval"]
    return dict(scope="End-to-end host + GPU, not isolated card speed; no snapshots or graph audit",
                baseline=base["gpu"], trial=trial["provenance"]["gpu"],
                native_binary_matches=(base["native"]==trial["provenance"]["native"]),
                seed=base["seed"], population=20_000, start=101, end=210,
                seconds_before=before["day_without_disk"], seconds_after=after["day_without_disk"],
                speedup=before["day_without_disk"]/after["day_without_disk"],
                device_stage_speedup=before["device"]/after["device"],
                delta_accepted_fraction=after["mean_accepted"]/before["mean_accepted"]-1.,
                delta_means={k:after["means"][k]-v for k,v in before["means"].items()})


def compact_result(report, rows, clocks, networks):
    """Return one small, shareable file. Never mix the source machine's clock in."""
    first = report["plan"]["from_day"]
    last = report["last_completed"]
    if not (last > first and last-first == len(rows) == len(clocks)):
        raise ValueError("Incomplete local interval")
    for day_no, (row, t) in enumerate(zip(rows, clocks), first+1):
        if row["cycle"] != day_no or t["start"]+1 != day_no:
            raise ValueError("Non-contiguous return packet")
    panel = dict(rows=rows, clocks=clocks)
    periods = {"this_run": (first+1, last)}
    if last >= 101:
        periods["full_lists"] = (max(101, first+1), last)
    if first < 101 and last >= 210:
        periods["compare_101_210"] = (101, 210)
    intervals = {name: budget.daily(panel, start, end) for name, (start, end) in periods.items()}
    for stats in intervals.values():
        selected = [q for q in clocks if stats["begin"] <= q["start"]+1 <= stats["end"]]
        stats["seconds_including_saves"] = sum(q["wall"] for q in selected)
        stats["save_seconds"] = sum(q["save"] for q in selected)
        stats["network_seconds_separate"] = sum(q["network_seconds"] for q in selected)
    economic = describe(rows, max(0, 100-first)) if last-max(first, 100) >= 100 else None
    return dict(schema=1, scope="New local days only; no setup, graph audit or restart in daily comparisons",
                run=report["run"], status=report["status"], seed=report["seed"],
                plan=report["plan"], config=report["config"], through=last, start=first+1, from_body=report["from_body"],
                provenance=report["environment"], kernel=report["kernel"], archive=report["archive"],
                readout=report["readout"], allocation=report["allocation"], startup=report["startup"],
                elapsed=report["seconds_since_start"], intervals=intervals, networks=networks,
                economy=economic, checkpoints=report["archives"], rows=rows,
                seconds=[q["wall"] for q in clocks], saved_seconds=[q["save"] for q in clocks],
                unilateral_trades=[q["directed_trades"] for q in clocks],
                choices=[q["private_choices"] for q in clocks])


def execute(cp,args,env):
    if not VERIFY.is_file():
        raise RuntimeError("Run Verify before starting a simulation")
    proof=read(VERIFY)
    guard_verified(env,proof)
    if args.money and not proof.get("money"):
        raise RuntimeError("Run Verify for the money observer first")
    root=restricted(args.run)
    if root.exists():
        raise FileExistsError("Use a new run id. Existing files are never overwritten.")
    seed,plan,folder,meta=plan_run(args)
    check=preflight(cp,plan)
    start=perf_counter()
    first=plan["from_day"]
    n=plan["population"]
    kernels=day.Kernels(cp,plan["pages"],True,True)
    codec=resident.Archive(cp)
    if folder:
        e,dev=codec.restore(folder,kernels)
        if e.cycle!=first or e.config.population!=n:
            raise ValueError("Wrong restart state")
    else:
        c=scaled_config(seed,"retail",n,100,100)
        e=resident.fresh(c)
        dev=day.Day(cp,kernels,e,width=plan["width"],both=True,fast_schedule=True,device_report=True)
    cp.cuda.get_current_stream().synchronize()
    if abs(plan["device_bytes"]-dev.allocated)>128000:
        raise ValueError("Unexpected device allocation. Review sizing before continuing.")
    root.mkdir()
    log=root/"metrics.jsonl"
    if folder:
        preserve_prefix(folder.parent/log.name,log,first,meta["history"])
    ledger=money_journal.Journal(dev,root) if args.money else None
    info=dict(started=now(),status="running",plan=plan,run=args.run,seed=seed,config=asdict(e.config),
              from_run=args.resume,from_body=meta["sha256"] if meta else None,
              environment=env,allocation=dev.allocated,preflight=check,
              kernel=kernels.sha256,archive=codec.digest,readout=dev.readout.sha256,
              startup=perf_counter()-start)
    if ledger:
        info.update(observer=ledger.book.sha,money_verification=proof["money"])
    save(root/"parameters.json",info)
    snaps=[]
    report=dict(info,last_completed=first,latest_saved=None,archives=snaps,complete=False)
    save(root/"progress.json",report)
    rows, clocks, networks = [], [], []
    day_times=[]
    ready=perf_counter()
    try:
        with log.open("a" if folder else "x",encoding="utf-8") as file, (root/"days.jsonl").open("x",encoding="utf-8") as events:
            for i in range(first+1,args.target+1):
                begin=perf_counter()
                if ledger:
                    ledger.book.begin(e)
                snap,stat=dev.step(e,full=False)
                if (e.cycle!=i or stat["start"]+1!=i or
                        stat["layout"]["mean_friends"]!=min(100,i-1)):
                    raise ValueError("Wrong day or contact coverage")
                record=dev.readout.record(e,snap)
                stop=(root/"stop.request").is_file()
                if ledger:
                    report["money_last"]=ledger.record(e,record,stat,stop or i==args.target)
                file.write(json.dumps(record,allow_nan=False)+"\n")
                file.flush()
                elapsed=perf_counter()-begin
                if not np.isfinite(e.state.stock).all() or e.state.stock.min()<0.:
                    raise ValueError("Invalid stock")
                save_time=0.
                if i%args.save==0 or i==args.target or stop:
                    t=perf_counter()
                    _,saved=codec.save(e,dev,root)
                    snaps.append(saved)
                    report["latest_saved"]=i
                    save_time=perf_counter()-t
                elapsed+=save_time
                rows.append(observe(e, snap, record))
                network_start = perf_counter()
                if save_time or i == 100:
                    networks.append(dict(day=i, **network.graph_stats(e.state.friend_id)))
                stat["network_seconds"] = perf_counter()-network_start
                clocks.append(stat)
                stat.update(cycle=i,wall=elapsed,save=save_time,private_choices=e._desk_revisions,
                            free=int(cp.cuda.runtime.memGetInfo()[0]))
                events.write(json.dumps(stat,allow_nan=False)+"\n")
                events.flush()
                day_times.append(elapsed)
                report.update(last_completed=i,last_seconds=elapsed,updated=now(),
                    mean_seconds=float(np.mean(day_times)),recent_seconds=float(np.mean(day_times[-25:])),
                    seconds_since_start=perf_counter()-ready,accepted=stat["accepted"],
                    living_standard_mean=record["living_standard_mean"],
                    living_standard_gini=record["living_standard_gini"],
                    pages_per_address=stat["page_count"]/(100*n),
                    incoming_only_trades=stat["directed_trades"])
                save(root/"progress.json",report)
                if i==first+1 or i%5==0 or save_time:
                    print(f'{args.run}: {i}/{args.target}  {elapsed:.3f}s  trades={stat["accepted"]}  saved={report["latest_saved"]}',flush=True)
                if stop:
                    break
    except BaseException as ex:
        report.update(status="interrupted",error=type(ex).__name__,updated=now())
        if isinstance(ex,ValueError) and ex.args and ex.args[0]=="Incomplete or unsafe settlement":
            failed=np.argwhere(dev.counts[:,:,0]<0)
            report["settlement_rejection"]=dict(day=i,count=len(failed),
                reasons={"-1":"attempt limit","-2":"unbookable","-3":"lock timeout","-10":"not executed"},
                first=[dict(stage=int(stage),actor=int(actor),status=dev.counts[stage,actor].tolist())
                       for stage,actor in failed[:10]])
            say(report["settlement_rejection"])
        save(root/"progress.json",report)
        raise
    reached=e.cycle==args.target
    report.update(status="complete" if reached else "paused",complete=reached,updated=now())
    try:
        packet=compact_result(report, rows, clocks, networks)
        if ledger:
            packet["money"]=ledger.packet(e.cycle)
        save(root/"result.json",packet)
    except BaseException as ex:
        report.update(status="summary_failed",complete=False,error=type(ex).__name__,updated=now())
        save(root/"progress.json",report)
        raise
    save(root/"progress.json",report)
    say(dict(status=report["status"],cycle=e.cycle,saved=report["latest_saved"],run=args.run))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("check","compile","seal","run","status","stop","compare"))
    parser.add_argument("--out",type=Path)
    parser.add_argument("--work",type=Path)
    parser.add_argument("--run")
    parser.add_argument("--population",type=int)
    parser.add_argument("--seed",type=int)
    parser.add_argument("--resume")
    parser.add_argument("--from-day",type=int)
    parser.add_argument("--target",type=int,default=225)
    parser.add_argument("--save",type=int,default=100)
    parser.add_argument("--money",action="store_true",help="Measure payment legs and 10-day routes")
    args=parser.parse_args()
    if ROOT!=Path.cwd():
        parser.error("Start in the repository root")
    if args.action=="compare":
        if not args.run:
            parser.error("Provide a run id")
        result=compare(read(ROOT/"experiment_results"/"parallel_g60main.json"),
                       read(restricted(args.run)/"result.json"))
        say(result)
        return
    if args.action in ("status","stop","run") and not args.run:
        parser.error("Provide a run id")
    if args.action in ("status","stop"):
        root=restricted(args.run)
        record=read(root/"progress.json")
        if args.action=="status":
            say({k:record.get(k) for k in ("run","updated","status","last_completed","latest_saved",
                 "last_seconds","recent_seconds","accepted","living_standard_mean","living_standard_gini","money_last")})
        elif record["status"]=="running":
            (root/"stop.request").touch(exist_ok=True)
            print("Requested save and stop at the next completed day.")
        else:
            print("Not running.")
        return
    _worker_setup(8)
    priority()
    (ROOT/"runs").mkdir(exist_ok=True)
    lock=ROOT/"tmp"/"tower.lock"
    with worker_lock(lock), AwakeGuard():
        import cupy as cp
        if args.action=="seal":
            if not args.work:
                parser.error("Expected verification directory")
            seal(cp,args.work)
        elif args.action=="compile":
            if not args.out or args.out.exists():
                parser.error("Choose a fresh output file")
            result=cross_compile(cp)
            save(args.out,result)
            say(result)
        else:
            env=environment(cp)
            if args.action=="check":
                say(env)
                say(dict(million="Projection only: not enabled",profiles={
                    name:budget.projected(1_000_000,6,half=half)["preflight_min_free"]
                    for name,half in (("normal",False),("four_bit",True))}))
                preflight(cp,plan_run(args)[1])
            else:
                execute(cp,args,env)


if __name__=="__main__":
    main()

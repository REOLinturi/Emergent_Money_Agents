"""Private CUDA inventory plans reconstructed solely from live opening data.

No simulation writes, population clearing or perfect-foresight signal. The
session packets belong to different turns of a real ordered economy. The
benchmark measures potential parallel work, not an end-to-end speedup.
"""
import argparse
from dataclasses import asdict, replace
import hashlib
import os
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.engine import SimulationEngine
from emergent_money.long_run import _atomic_write_json, load_checkpoint
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.audit_price_search import assert_decisions, step, reason_counts
from scripts.benchmark_price_search import check_live, priority
from scripts.measure_price_cycles import scaled_config
from scripts.parallel_lab.live_edges import CPU
from scripts.parallel_lab.owner import measure
from scripts.parallel_lab.private_nvrtc import precise, options
from scripts.parallel_lab.screen import set_variant


KERNEL=Path(__file__).with_suffix(".cu")
EDGES=((17,64,16,"retail"), (67,65,33,"buffer-hold"), (131,127,33,"stocked-hold"),
       (129,128,128,"stocked-hold"), (132,100,100,"retail"))


def constants(c):
    if (c.experimental_exchange_media_reserve_bias!=0 or c.experimental_standardization_strength!=0
            or not c.experimental_stock_f64 or c.experimental_local_liquidity_stock_bias<=1.e-6
            or c.acquaintances!=c.active_acquaintances or not c.experimental_inventory_bid_limit):
        raise ValueError("This test requires private live, unmodified terms and f64 stock")
    return np.array([c.history,c.experimental_local_liquidity_min_sales,
                    c.experimental_liquidity_single_inflow,c.experimental_local_liquidity_stock_bias,
                    c.experimental_aspirational_stock_target,c.min_trade_quantity,
                    c.trade_rounding_buffer],np.float64)


def trace_parts(ids,trace):
    """The oracle is not sent to the device or used to select participants."""
    inventory = trace[trace[:,1]==1]
    starts=np.searchsorted(inventory[:,0],ids)
    stops=np.searchsorted(inventory[:,0],ids,side="right")
    return [inventory[a:b] for a,b in zip(starts,stops)]


def settlements(opening, logs, n, k):
    """Independent application of both gross debits and net receipts."""
    count=len(logs)
    balances=opening.copy().reshape(count,k+1,n)
    for i,log in enumerate(logs):
        ok=log[log[:,6]==0]
        if not len(ok):
            continue
        x,s,y=ok[:,3:6].astype(np.int64).T
        if np.any((x==y)|(s>=k)|(s<0)):
            raise ValueError("Invalid terms")
        q=ok[:,9]
        gift=q*ok[:,10]
        # add.at applies interleaved credits/debits in actual receipt order.
        owner=np.column_stack((x,y)).ravel()
        peer=np.column_stack(((s+1)*n+x,(s+1)*n+y)).ravel()
        movements=np.column_stack((q,-gift/ok[:,12])).ravel()
        counterpart=np.column_stack((-q/ok[:,11],gift)).ravel()
        np.add.at(balances[i].ravel(),owner,movements)
        np.add.at(balances[i].ravel(),peer,counterpart)
    if np.min(balances)<0 or not np.isfinite(balances).all():
        raise ValueError("Invalid settlement")
    return balances


def schema(ids,cfg,info,opening,n,k):
    total=len(ids)
    if not (total and 0<n<=128 and 0<k<=128 and len(cfg)==7 and
            info.size==total*(9*n+k*(1+8*n)) and opening.size==total*n*(k+1)
            and info.dtype==np.float32 and ids.dtype==np.int32 and opening.dtype==cfg.dtype==np.float64
            and np.all(ids>=0) and np.all(ids[1:]>ids[:-1]) and all(
                a.flags.c_contiguous and np.isfinite(a).all() for a in (cfg,info,ids,opening))):
        raise ValueError("Invalid opening layout")


def check_trace(ids, gold, counts, log):
    for i,(ident, expected) in enumerate(zip(ids,gold)):
        if counts[i]<0:
            raise ValueError(f"{ident} requires fallback: {counts[i]}")
        actual=log[i,:counts[i]]
        common=min(len(actual),len(expected))
        try:
            assert_decisions(expected[:common],actual[:common])
            if len(expected)!=len(actual):
                raise AssertionError(f"Different counts {len(expected)} vs {len(actual)}: "
                                     f"{expected[common:common+1]} vs {actual[common:common+1]}")
        except AssertionError as exc:
            raise AssertionError(f"Owner {ident}: {exc}") from exc


STAGES=("preparation","row_heads","selection","settlement","observations",
        "target_and_payment_changes","replacement","stale")


def phase_costs(ticks,counts):
    if (ticks.shape!=(len(counts),len(STAGES)) or np.any(ticks<0) or not np.isfinite(ticks).all()
            or np.any(ticks.sum(axis=1)<=0) or np.any(counts<0)):
        raise ValueError("Invalid kernel profile")
    work=ticks.sum(axis=0,dtype=float)
    owner=ticks.sum(axis=1,dtype=float)
    longest=int(np.argmax(owner))
    return dict(block_weighted=dict(zip(STAGES,(work/work.sum()).tolist())),
                max_ticks_block=dict(zip(STAGES,(ticks[longest]/owner[longest]).tolist())),
                owner_mean=float(owner.mean()),owner_median=float(np.median(owner)),
                owner_max=float(owner[longest]),longest_attempts=int(counts[longest]),
                counts=counts.tolist(),ticks=ticks.tolist())


def trial(cp,kernel,n,k,arrays,gold,cap,repeats,*,profile=False):
    ids,cfg,info,opening=arrays
    schema(*arrays,n,k)
    count=len(ids)
    capacity=min(n*k,cap)
    if capacity<=0 or len(gold)!=count:
        raise ValueError("Invalid capacity or gold data")
    inbound=sum(a.nbytes for a in arrays)
    # No hidden truncation. Capacity is fixed before inspecting the answers.
    need=2*inbound+count*(17*8*capacity+4*k*n+8)
    cp.get_default_memory_pool().free_all_blocks()
    if cp.cuda.runtime.memGetInfo()[0]<need*1.1+256_000_000:
        raise RuntimeError(f"Need {need} bytes; sample fewer agents")
    device=[cp.asarray(a) for a in arrays]
    stock=cp.empty_like(device[3])
    observed=cp.empty(count*k*n,np.float32)
    quantities=cp.empty(count,np.int32)
    settled=cp.empty_like(quantities)
    log=cp.empty((count,capacity,13),np.float64)
    plans=cp.empty((count,capacity,4),np.float64)
    times=cp.empty((count,len(STAGES)),np.uint64) if profile else None
    extra=(times,) if profile else ()
    def run(mode):
        kernel((count,),(128,),(np.int32(n),np.int32(k),np.int32(capacity),np.int32(mode),
                               *device,stock,observed,quantities,log,settled,plans,*extra))
    run(1)
    sizes=quantities.get()
    check_trace(ids,gold,sizes,log.get())
    expected=settlements(opening,gold,n,k)
    np.testing.assert_array_equal(stock.get(),expected.ravel())
    success=np.array([np.sum(t[:,6]==0) for t in gold])
    np.testing.assert_array_equal(settled.get(),success)
    # Four-word reply per attempt for the bandwidth experiment. It is not
    # intended as a full receipt stream for accounting or learning.
    run(2)
    np.testing.assert_array_equal(quantities.get(),sizes)
    np.testing.assert_array_equal(settled.get(),success)
    np.testing.assert_array_equal(stock.get(),expected.ravel())
    packet=plans.get()
    for i,t in enumerate(gold):
        codes=t[:,3].astype(int)*65536+t[:,4].astype(int)*256+t[:,5].astype(int)
        np.testing.assert_array_equal(packet[i,:len(t),0],codes)
        np.testing.assert_array_equal(packet[i,:len(t),1],t[:,6]==0)
    all_rows=np.concatenate(gold)
    out=dict(owners=count,cap=capacity,max_attempts=int(max(sizes)),attempts=len(all_rows),
             accepted=int(success.sum()),trace=hashlib.sha256(all_rows.tobytes()).hexdigest(),
             balances=int(expected.size),reasons=reason_counts(all_rows)["inventory"],
             inbound=inbound,outbound=packet.nbytes+sizes.nbytes)
    if profile:
        out["phases"]=phase_costs(times.get(),sizes)
    if repeats:
        def full():
            for dev,host in zip(device,arrays):
                dev.set(host)
            run(2)
            plans.get(out=packet)
            quantities.get(out=sizes)
        out["resident"]=measure(cp,repeats,lambda:run(2))
        out["roundtrip"]=measure(cp,repeats,full)
        if np.any(sizes<0):
            raise ValueError("Overflow in timed path")
        np.testing.assert_array_equal(stock.get(),expected.ravel())
    return out



VARIANTS = {
    "base": "",
    "clock": "#define PHASES 1\n#define PRESERVE 1\n#define COOP_EVIDENCE 1\n#define GROUP_ROWS 1\n",
    "delta": "#define LOCAL_REFRESH 1\n#define PRESERVE 1\n#define COOP_EVIDENCE 1\n#define GROUP_ROWS 1\n",
    "keep": "#define PRESERVE 1\n#define COOP_EVIDENCE 1\n",
    "keepwarp": "#define PRESERVE 1\n#define COOP_EVIDENCE 1\n#define GROUP_ROWS 1\n",
    "warp": "#define GROUP_ROWS 1\n",
    "evidence": "#define COOP_EVIDENCE 1\n",
    "both": "#define GROUP_ROWS 1\n#define COOP_EVIDENCE 1\n",
}


def evaluate_packs(cp,kernels,arrays,gold,config,args,timed):
    """Use identical openings and return orders for all tested work splits."""
    total=len(gold)
    trials={}
    n,k=config.goods,config.acquaintances
    for name in kernels:
        trial_data=trial(cp,kernels[name],n,k,arrays,gold,args.capacity,args.repeats if timed else 0,profile=name=='clock')
        if trials and any(trial_data[key]!=next(iter(trials.values()))[key] for key in
                          ("owners","attempts","trace","accepted","max_attempts","balances","inbound","outbound")):
            raise AssertionError("Mismatched sampling")
        trials[name]=trial_data
    if not timed or not args.batches:
        return trials,{}
    stats={}
    a,c,info,opening=arrays
    for width in args.batches:
        if width>total or total%width:
            raise ValueError(f"{width} does not divide {total}")
        # Independent slates selected by index, not lengths or outcomes.
        groups=total//width
        jobs={key:[] for key in kernels}
        for rep in range(args.batch_repeats):
            for i in range(groups):
                seq=np.arange(i*width,(i+1)*width)
                picked=(a[seq],c,info.reshape(total,-1)[seq].ravel(),opening.reshape(total,-1)[seq].ravel())
                names=list(kernels)
                offset=(rep*groups+i)//2 % len(names)
                order=names[offset:]+names[:offset]
                if (rep*groups+i)%2:
                    order.reverse()
                for key in order:
                    x=trial(cp,kernels[key],n,k,picked,gold[seq[0]:seq[-1]+1],args.capacity,1,profile=key=="clock")
                    jobs[key].append(dict(first=int(a[seq[0]]),n=x["attempts"],longest=x["max_attempts"],
                                          resident=x["resident"]["median"], roundtrip=x["roundtrip"]["median"]))
        stats[width]={}
        for key,rows in jobs.items():
            value=dict(groups=groups,repeats=args.batch_repeats,samples=rows)
            for timing in ("resident","roundtrip"):
                times=np.array([r[timing] for r in rows])
                value[timing]=dict(mean=float(np.mean(times)),median=float(np.median(times)),
                                   per_owner=float(np.mean(times)/width),max=float(np.max(times)))
            stats[width][key]=value
    return trials,stats


def cases():
    for index,(agents,n,k,rule) in enumerate(EDGES):
        c=scaled_config(7200+index,rule,agents,n,k)
        if index==1:
            c=replace(c,initial_transparency=1.)
        if index==2:
            c=replace(c,use_value_price_floor_fraction=0.)
        yield index,c


def experiment(cp,kernel,args,engine,timed,path):
    c=engine.config
    cfg=constants(c)
    panel=dict(config=asdict(c),path=str(path) if path else None,start=engine.cycle,
               source=digest(path/"checkpoint_latest.npz") if path else str(c.seed),records=[])
    for _ in range(args.steps if timed else args.edge_steps):
        snap,trace=step(engine,"optimized",args.workers)
        if not check_live(engine):
            raise ValueError("Missing live Rust search")
        ids,info,opening=engine._desk_openings
        del engine._desk_openings
        del engine._price_attempts
        if len(ids)!=min(args.agents,c.population):
            raise ValueError("Incomplete owner sample")
        gold=trace_parts(ids,trace)
        samples,by_width=evaluate_packs(cp,kernel,(ids,cfg,info,opening),gold,c,args,timed)
        sample=dict(next(iter(samples.values())))
        if len(samples)>1 or by_width:
            sample["variants"]=samples
            sample["by_width"]=by_width
        sample.update(cycle=engine.cycle,all_attempts=snap.proposed_trade_count,
                      all_inventory=int(np.sum(trace[:,1]==1)))
        totals=[(k,d.get("resident",{}).get("median")) for k,d in samples.items()]
        print(c.seed,engine.cycle,len(ids),sample["attempts"],totals,flush=True)
        panel["records"].append(sample)
        del trace,gold
    return panel


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--checkpoints",nargs="*",type=Path,default=[])
    parser.add_argument("--agents",type=int,default=256)
    parser.add_argument("--repeats",type=int,default=7)
    parser.add_argument("--steps",type=int,default=1)
    parser.add_argument("--variants",nargs="+",choices=VARIANTS,default=["base"])
    parser.add_argument("--batches",nargs="*",type=int,default=[])
    parser.add_argument("--batch-repeats",type=int,default=1)
    parser.add_argument("--edge-steps",type=int,default=5)
    parser.add_argument("--capacity",type=int,default=2048)
    parser.add_argument("--workers",type=int,default=8)
    args=parser.parse_args()
    if (args.out.exists() or not 1<=args.agents<=1024 or not 1<=args.workers<=8 or args.steps<1
            or args.edge_steps<0 or args.repeats<0 or not 1<=args.capacity<=16384
            or len(args.variants)!=len(set(args.variants))
            or any(w<1 or args.agents % w for w in args.batches) or args.batch_repeats<1
            or not args.checkpoints and args.edge_steps==0):
        parser.error("Use a fresh destination and valid limits")
    _worker_setup(args.workers)
    set_variant(CPU)
    os.environ.update(EM_PRICE_LIVE="1",EM_NATIVE_BASKET_SEARCH="optimized", EM_LAB_TURNS=str(args.agents))
    import cupy as cp
    dev=cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    source=KERNEL.read_text(encoding="utf-8")
    modules={k:precise(cp,VARIANTS[k]+source) for k in args.variants}
    kernel={k:m.get_function("inventory") for k,m in modules.items()}
    data=dict(scope=__doc__,variants=args.variants,batches=args.batches,device=dev["name"].decode(),cupy=cp.__version__,compile=options(cp),
              script=digest(Path(__file__)),kernel=digest(KERNEL),priority=priority(),
              binary=digest(native_binary_path()),workers=args.workers,panels=[])
    with AwakeGuard():
        if args.edge_steps:
            for index,c in cases():
                data["panels"].append(experiment(cp,kernel,args,SimulationEngine.create(c),False,None))
                _atomic_write_json(args.out,data)
        for path in args.checkpoints:
            data["panels"].append(experiment(cp,kernel,args,load_checkpoint(path),True,path))
            _atomic_write_json(args.out,data)


if __name__=="__main__":
    main()

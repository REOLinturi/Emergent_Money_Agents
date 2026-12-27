"""Independent and concentrated directed calls at a fixed private-basket workload.

A stress test of parallel headroom, *not* how the economy chooses partners.
Every recipient has a separate account. An owner chooses from all original
offers at the template addresses. Change only which physical copy answers.
The directed trials reset mutual knowledge, so they cannot inherit an old
partner's sales history. Never use an artificial hub weight in a model day.
"""
import argparse
from dataclasses import asdict
import gc
import hashlib
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.long_run import _atomic_write_json, load_checkpoint
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.benchmark_price_search import priority
from scripts.parallel_lab import population, population_gpu
from scripts.parallel_lab.inventory import KERNEL, VARIANTS
from scripts.parallel_lab.private_nvrtc import options, precise


def assignment(base, copies, seed, share):
    """Hold offers fixed, sample customer -> supplier and reverse separately.

    At zero concentration destinations are i.i.d. uniform by replica. At
    nonzero concentration one supplier per template accepts that share of
    the traffic. Its replica number is independently random per template.
    The same random stream couples the variants. No incoming-list limit.
    """
    if copies < 2 or not (share == 0. or 1./copies <= share <= 1.) or len(base)*copies >= 1 << 24:
        raise ValueError("Invalid directed workload")
    n, k = base.shape
    inv = population.reverse_slots(base)
    if np.min(base) < 0:
        raise ValueError("Only mature full contact books")
    rng = np.random.default_rng(seed)
    links = np.empty((n*copies, k), np.int32)
    back = np.full_like(links, -1)
    leaders = rng.integers(0, copies, size=n, dtype=np.int32)
    advertised = leaders[base]
    threshold = share if share else 1./copies
    # Draw independently from the non-leading copies. No duplicate contact
    # within an address book because each base row has distinct targets.
    for i in range(copies):
        tail = rng.integers(1, copies, size=base.shape, dtype=np.int32)
        chosen = np.where(rng.random(base.shape) < threshold, 0, tail)
        replica = (chosen + advertised) % copies
        links[i*n:(i+1)*n] = base + replica*n
    a, s = np.nonzero(inv >= 0)
    reverse = inv[a,s]
    for i in range(copies):
        visitor = a + i*n
        answer = links[visitor,s]
        both = links[answer,reverse] == visitor
        back[visitor[both], s[both]] = reverse[both]
    return links, back, np.arange(n) + n*leaders


def counts(base, links, reverse, leaders, groups):
    n, k = links.shape
    pos = np.concatenate(groups)
    rank = np.empty(n, np.int32)
    if not np.array_equal(np.sort(pos), np.arange(n)):
        raise ValueError("An owner did not get exactly one turn")
    rank[pos] = np.repeat(np.arange(len(groups)), [len(x) for x in groups])
    d = np.zeros(n, np.int64)
    one = 0
    for lo in range(0,n,len(base)):
        r = slice(lo,lo+len(base))
        if not np.array_equal(links[r] % len(base), base):
            raise ValueError("Supply or demand class changed")
        if np.any(rank[links[r]] == rank[r,None]):
            raise ValueError("Direct conflict, including one-way")
        d += np.bincount(links[r].ravel(), minlength=n)
        one += int(np.sum(reverse[r] < 0))
    pairs = int(np.sum(d*(d-1)))
    by_id = np.sort(d)
    top = max(1,n//100)
    return dict(links=n*k, one_way=one, max_incoming=int(d.max()),
                top_one_percent=float(by_id[-top:].sum()/(n*k)),
                designated_share=float(d[leaders].sum()/(n*k)),
                no_incoming=int((d==0).sum()), overlap=pairs/(n*(n-1)),
                degree_quantiles=np.percentile(d, [50,95,99,99.9]).tolist())


def replay(cp, args, e, trials, kernels, work, copies, share):
    from scripts.parallel_lab import population_gpu as sim

    start = perf_counter()
    links, back, leaders = assignment(e.state.friend_id, copies, args.seed, share)
    built = perf_counter()
    if args.schedule == "fast":
        plan, graph = population.fast_batches(links, args.seed+1, args.width)
    else:
        plan, graph = population.lift_groups(e.state.friend_id, links, args.seed+1, args.width)
    arranged = perf_counter()
    structure = counts(e.state.friend_id, links, back, leaders, plan)
    proof = perf_counter()
    cp.get_default_memory_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()
    print(len(links), share, structure["max_incoming"], round(structure["overlap"],4),
          len(plan), round(arranged-built,3), flush=True)
    stats = sim.repeated(cp,e,work,copies,links,back,plan,args.capacity,kernels,
                         args.repeats,exhaustive=1,journal=args.journal)
    result = dict(people=len(links), copies=copies, share=share, schedule=args.schedule,
                  construction=built-start, partition=arranged-built, verification=proof-arranged,
                  layout=graph, graph=structure, **stats)
    result["median_sales"] = median(x["sales"] for x in stats["timings"])
    result["median_stale"] = median(x["stale"] for x in stats["timings"])
    result["median_stale_per_attempt"] = median(x["stale"]/max(1,x["total_attempts"])
                                                for x in stats["timings"])
    # The kernel adds one receipt per sale and one more per reciprocal sale.
    result["median_reciprocal_sales"] = median(x["posts"]-x["sales"] for x in stats["timings"])
    print(result["people"],result["median_sales"],result["median_stale"],result["median"],flush=True)
    trials["panels"].append(result)
    _atomic_write_json(args.out,trials)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--checkpoint",type=Path,required=True)
    parser.add_argument("--copies",type=int,nargs="+",default=[2,5,10,100])
    parser.add_argument("--share",type=float,nargs="+",default=[0.,.5])
    parser.add_argument("--width",type=int,default=1536)
    parser.add_argument("--journal",type=int,default=128)
    parser.add_argument("--capacity",type=int,default=3072)
    parser.add_argument("--seed",type=int,default=2281)
    parser.add_argument("--schedule",choices=("fast","matched"),default="matched")
    parser.add_argument("--repeats",type=int,default=3)
    args = parser.parse_args()
    if (args.out.exists() or min(args.copies)<2 or max(args.copies)>100 or
            not 1<=args.width<=4096 or args.journal<1 or args.capacity<1 or args.repeats<1 or
            any(not (0.<=p<=1.) for p in args.share) or len(set(args.share))!=len(args.share)):
        parser.error("Use a fresh destination and valid settings")
    _worker_setup(8)
    import cupy as cp
    src = ("#define LIFT_JOURNAL 1\n#define SHARED_COUNTER 1\n#define INVENTORY_PASS 1\n"+
           VARIANTS["delta"]+KERNEL.read_text(encoding="utf-8")+"\n"+
           population_gpu.ASSEMBLE.read_text(encoding="utf-8"))
    mod = precise(cp,src)
    kernels = [mod.get_function(key) for key in ("assemble","inventory")]
    with AwakeGuard():
        e = load_checkpoint(args.checkpoint)
        if max(args.copies)*e.config.population>1_000_000:
            raise ValueError("Unsupported workload size")
        work = population_gpu.inputs(e)
        e.state.friend_sold.fill(0.)
        e.state.friend_purchased.fill(0.)
        e.state.transparency.fill(e.config.initial_transparency)
        device = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
        trials = dict(scope=__doc__, script=digest(Path(__file__)), binary=digest(native_binary_path()),
                      graph_script=digest(Path(population.__file__)), gpu_script=digest(Path(population_gpu.__file__)),
                      kernel=hashlib.sha256(src.encode()).hexdigest(), flags=options(cp),
                      gpu=device["name"].decode(), sm=int(device["multiProcessorCount"]),
                      source=digest(args.checkpoint/"checkpoint_latest.npz"),
                      source_path=str(args.checkpoint),cycle=e.cycle,config=asdict(e.config),
                      width=args.width,seed=args.seed,journal=args.journal,capacity=args.capacity,
                      priority=priority(),panels=[])
        for i,copies in enumerate(args.copies):
            for share in args.share[::1 if i%2==0 else -1]:
                gc.collect()
                replay(cp,args,e,trials,kernels,work,copies,share)
        trials["complete"] = True
        _atomic_write_json(args.out,trials)


if __name__=="__main__":
    main()

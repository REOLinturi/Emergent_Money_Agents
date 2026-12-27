"""Time the same _metrics_payload with and without native report allocation."""
import argparse
from dataclasses import asdict
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

from emergent_money.agent_wave_probe import native_binary_path, _worker_setup
from emergent_money.legacy_search_backend import _load_native_search_module
from emergent_money.long_run import _metrics_payload, load_checkpoint, _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.benchmark_price_search import priority


def benchmark(folder, repeats):
    src = load_checkpoint(folder)
    reference = None
    samples = []
    calls = []
    module = _load_native_search_module()
    solve = module.planner_greedy_bound

    def counted(*args):
        t = perf_counter()
        result = solve(*args)
        calls.append(perf_counter()-t)
        return result

    # Load and reference switching are outside the timed region. The same
    # state, snapshot and arithmetic order are used for every comparison.
    with patch.object(module, "planner_greedy_bound", counted):
        for i in range(-1,repeats):
            first = ("native","python") if i%2 else ("python","native")
            values = {}
            n = len(calls)
            for label in first:
                backend = module if label=="native" else None
                with patch("emergent_money.legacy_search_backend._load_native_search_module",return_value=backend):
                    start = perf_counter()
                    observed = _metrics_payload(src.history[-1],src)
                    values[label] = perf_counter()-start
                if reference is None:
                    reference = observed
                elif observed != reference:
                    raise ValueError(f"{folder} differs: {[k for k in observed if observed[k]!=reference[k]]}")
            if len(calls)-n != 2:
                raise ValueError("Both reported capacities must have been calculated natively")
            if i>=0:
                samples.append(dict(first=first[0],**values,solve=sum(calls[n:]),
                                    ratio=values["python"]/values["native"]))
    return dict(folder=str(folder),cycle=src.cycle,config=asdict(src.config),
                state=digest(folder/"checkpoint_latest.npz"),metrics=reference,samples=samples,
                wins=sum(v["ratio"]>1 for v in samples),
                medians={k:median(r[k] for r in samples) for k in ("native","python","solve","ratio")})


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints",nargs="+",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--repeats",type=int,default=5)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    if args.repeats<1 or args.workers<1:
        parser.error("Expected positive repetitions and worker count")
    _worker_setup(args.workers)
    result = dict(priority=priority(),workers=args.workers,binary=digest(native_binary_path()),
                  scope="Complete _metrics_payload only; no step, file IO, loading, switching or warmup",panels=[])
    with AwakeGuard():
        for path in args.checkpoints:
            panel = benchmark(path,args.repeats)
            result["panels"].append(panel)
            _atomic_write_json(args.out,result)
            print(path,panel["medians"],flush=True)

"""Exercise the ordered market for consecutive cycles with isolated binaries.

Traces and clock samples are intentionally distinct. Any divergence aborts.
"""
import argparse
from contextlib import ExitStack
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import tempfile
from time import perf_counter, process_time
from unittest.mock import patch

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.long_run import _metrics_payload, _atomic_write_json, load_checkpoint, save_checkpoint
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.audit_price_search import FIELDS, assert_decisions, step, reason_counts
from scripts.benchmark_price_search import check_live, priority, read_control
from scripts.measure_price_cycles import verify_checkpoint
from scripts.price_search_continuity import MODULES, compare_engines, health


def run_one(e, module, args, folder, stream):
    t = e.cycle + 1
    with ExitStack() as context:
        loads = []
        if module is not None:
            def use():
                loads.append(1)
                return module
            for m in MODULES:
                context.enter_context(patch(f"emergent_money.{m}._load_native_search_module",use))
        if args.mode == "audit":
            snap, trace = step(e,"optimized",args.workers)
            record = _metrics_payload(snap,e)
            times = None
        else:
            trace = None
            cpu = process_time()
            start = perf_counter()
            snap = e.step()
            edge = perf_counter()
            record = _metrics_payload(snap,e)
            if args.mode == "full":
                stream.write(json.dumps(record,allow_nan=False)+"\n")
                stream.flush()
            published = perf_counter()
            if args.mode == "full" and t%5 == 0:
                save_checkpoint(e,folder,compressed=False)
            saved = perf_counter()
            times = dict(step=edge-start, report=published-edge, save=saved-published,
                         wall=(saved if args.mode == "full" else edge)-start, cpu=process_time()-cpu)
    meta = e._native_basket_execution
    if module is not None and not loads:
        raise RuntimeError("The chosen control did not load")
    if (e.cycle!=t or not check_live(e) or meta["rayon_workers"]!=args.workers or
            meta["selected"]!="optimized"):
        raise ValueError(f"Unexpected execution mode: {meta}")
    if module is None:
        if e._parallel_kernel != os.environ.get("EM_LAB_KERNEL","reference"):
            raise ValueError("Unexpected kernel")
        if os.environ.get("EM_LAB_WIDTH") and not e._parallel_window[0]:
            raise RuntimeError("Requested lookahead not used")
    return snap, trace, record, times


def shadow_counts(e, width):
    keys = ("sessions", "slots_held_fixed", "changed_inputs", "open_rows", "changed_rows",
            "sessions_with_changed_row", "live_choice", "old_choice", "changed_choice",
            "old_only", "live_only", "choice_held_fixed", "score", "rate", "reason",
            "effective_quantity")
    data = np.asarray(e._parallel_shadow).reshape(2, len(keys))
    out = {kind:dict(zip(keys,row.tolist())) for kind,row in zip(("needs","stock"),data)}
    if width == 1 and data[:,[2,4,5,8,9,10,12,13,14,15]].any():
        raise AssertionError(f"Zero-age shadow differs: {out}")
    return out


def paired(models, control, args, temp, streams, index):
    sequence = ["control","candidate"]
    if index % 2:
        sequence.reverse()
    out = {k:run_one(models[k],control if k=="control" else None,args,temp/k,streams[k])
           for k in sequence}
    (sa,a,ma,ta),(sb,b,mb,tb) = [out[k] for k in ("control","candidate")]
    candidate = models["candidate"]
    tick = candidate.cycle
    report = dict(cycle=tick, first=sequence[0], attempts=sa.proposed_trade_count,
                  accepted=sa.accepted_trade_count, tally=candidate._parallel_window)
    if os.environ.get("EM_LAB_HISTORY"):
        report["groups"]=candidate._parallel_groups
        if not report["groups"][0] or report["groups"][1]!=candidate.config.population:
            raise RuntimeError("Missing or repeated closures")
    if hasattr(candidate,"_parallel_expired"):
        report["expired"]=candidate._parallel_expired
    if hasattr(candidate,"_parallel_resets"):
        report["resets"]=candidate._parallel_resets
    if hasattr(candidate,"_parallel_bytes"):
        report["transfer"]=candidate._parallel_bytes
    if os.environ.get("EM_LAB_DRAFT"):
        report["draft"]=candidate._parallel_draft
    if os.environ.get("EM_LAB_SHADOW"):
        report["shadow"] = shadow_counts(candidate, int(os.environ["EM_LAB_WIDTH"]))
    if os.environ.get("EM_LAB_PATH"):
        keys = ("intact", "order", "score", "reason", "terms", "quantity", "attempts", "prefix",
                "intact_attempts","at_first","after_1_to_9","after_10_to_49","after_50")
        data = np.asarray(candidate._parallel_path).reshape(2, len(keys))
        report["prefixes"] = {name:dict(zip(keys,row.tolist())) for name,row in
                              zip(("needs","stock"),data)}
        if data[:,6].sum()!=report["attempts"] or (os.environ["EM_LAB_WIDTH"]=="1"
                and data[:,1:6].any()):
            raise AssertionError(f'Prefix mismatch: {report["prefixes"]}')
    if a is not None:
        if len(a)!=len(b):
            common = min(len(a),len(b))
            assert_decisions(a[:common],b[:common])
        assert_decisions(a,b)
        report.update(trace=hashlib.sha256(memoryview(a).cast("B") if a.size else b"").hexdigest(),
                      reasons=reason_counts(a))
        for e in models.values():
            del e._price_attempts
    else:
        report.update(control=ta,candidate=tb,ratio=ta["wall"]/tb["wall"])
    if sa!=sb or ma!=mb:
        raise AssertionError(f"Metrics divergence at {tick}")
    compare_engines(models["control"],candidate,tick)
    health(candidate)
    if args.mode == "full" and tick%5==0:
        for k,e in models.items():
            if verify_checkpoint(e,temp/k)!=71:
                raise RuntimeError("Incomplete checkpoint")
    return report


def group(source, control, args, temp):
    names = ("control","candidate")
    def fresh():
        return {k:load_checkpoint(source) for k in names}
    models = fresh()
    e = models["control"]
    result = dict(path=str(source), config=asdict(e.config), source=digest(source/"checkpoint_latest.npz"),
                  start=e.cycle, known_links=int(np.count_nonzero(e.state.friend_id>=0)), records=[])
    del e
    with ExitStack() as stack:
        streams = {k:stack.enter_context((temp/f"{k}.jsonl").open("x", encoding="utf-8")) for k in names}
        if args.mode!="audit":
            paired(models,control,args,temp,streams,-1)
            del models
            models = fresh()
        for i in range(args.steps):
            item = paired(models,control,args,temp,streams,i)
            result["records"].append(item)
            if args.restart and args.restart==i+1:
                save_checkpoint(models["candidate"],temp/"restart",compressed=False)
                models["candidate"] = load_checkpoint(temp/"restart")
                compare_engines(*models.values(), item["cycle"],saved=True)
                result["restart"] = item["cycle"]
            print(source,item["cycle"],item["attempts"],item["tally"],round(item.get("ratio",0),3),flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=["audit","step","full"], default="audit")
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--restart", type=int, default=0)
    args = parser.parse_args()
    if args.steps<1 or args.workers<1 or not 0<=args.restart<args.steps:
        parser.error("Use positive steps/workers, and restart before the last step")
    _worker_setup(args.workers)
    os.environ.update(EM_NATIVE_BASKET_SEARCH="optimized", EM_PRICE_LIVE="1")
    control = read_control(args.control.resolve())
    if digest(native_binary_path())==digest(args.control):
        raise ValueError("Choose different binaries")
    data = dict(scope=args.mode,fields=FIELDS,steps=args.steps,workers=args.workers,priority=priority(),
                settings={k:v for k,v in os.environ.items() if k.startswith("EM_LAB_")},
                binary=digest(native_binary_path()),control=digest(args.control),panels=[])
    with AwakeGuard():
        for path in args.checkpoints:
            with tempfile.TemporaryDirectory(dir="tmp") as work:
                data["panels"].append(group(path,control,args,Path(work)))
            _atomic_write_json(args.out,data)


if __name__=="__main__":
    main()

"""Audit one-way GPU days at actual decision and reporting boundaries.

Width one compares every attempted exchange and owner state to the
serialised Rust treatment. Wider groups intentionally change chronology;
audit receipts, contact choice, dual private gain and stock accounting.
"""
import argparse
from dataclasses import asdict
import gc
import hashlib
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, array_fields, native_binary_path
from emergent_money.engine import SimulationEngine
from emergent_money.long_run import load_checkpoint, _atomic_write_json, _metrics_payload
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.audit_price_search import step
from scripts.benchmark_price_search import priority
from scripts.measure_price_cycles import scaled_config
from scripts.parallel_lab import day, network, dated_receipts
from scripts.parallel_lab.phenomena import receipts, private_gain, observe
from scripts.parallel_lab.population_cpu import check_state, expand
from scripts.parallel_lab.screen import set_variant
from scripts.parallel_lab.private_nvrtc import options


def slips(data, tickets, order):
    """Order receipts for the audit, never for a decision."""
    if len(data) != len(tickets) or not np.array_equal(np.sort(tickets), np.arange(len(data))):
        raise AssertionError("Missing or repeated transaction ticket")
    active = data[:, 6] == 0
    deals = data[active]
    ids = deals[:, 0].astype(int)
    peers = deals[:, 2].astype(int)
    rank = np.empty(len(order), dtype=int)
    rank[order] = np.arange(len(order))
    local = np.arange(len(ids))-np.searchsorted(ids, ids)
    clock = np.argsort(tickets[active])
    return np.column_stack((ids, local, (rank[peers] < rank[ids]).astype(int)))[clock]


def journal(device):
    data = np.concatenate(device.journal) if device.journal else np.empty((0, 13))
    ticket = np.concatenate(device.ticket) if device.ticket else np.empty(0, dtype=np.int32)
    order = np.argsort(data[:, 0], kind="stable")
    data = data[order]
    return data, slips(data, ticket[order], device.ordered)


def compare_rows(left, right, order):
    if np.array_equal(left, right):
        return
    for a in order:
        source = left[left[:, 0] == a]
        trial = right[right[:, 0] == a]
        if np.array_equal(source, trial):
            continue
        overlap = min(len(source), len(trial))
        different = np.flatnonzero(np.any(source[:overlap] != trial[:overlap], axis=1))
        first = int(different[0]) if len(different) else overlap
        raise AssertionError(f"actor {a}, offer {first} of {len(source)} vs {len(trial)}: "
                             f"Rust {source[first:first+1].tolist()} GPU {trial[first:first+1].tolist()}")
    raise AssertionError("Unexpected attempt ordering")


def compare_state(ref, other, a, b):
    fields = dict(array_fields(ref.state))
    observed = dict(array_fields(other.state))
    if fields.keys() != observed.keys() or ref.cycle != other.cycle:
        raise AssertionError("State schema")
    close = {}
    for key, x in fields.items():
        y = observed[key]
        if x.dtype != y.dtype or x.shape != y.shape:
            raise AssertionError(key)
        if np.array_equal(x, y):
            continue
        # Absolute loss order is a report-only convention, never an input.
        if key in ("market.periodic_tce_cost", "market.cost_of_tce_in_time"):
            np.testing.assert_allclose(x, y, rtol=2.e-11, atol=1.e-10)
            close[key] = float(abs(x-y).max())
            continue
        j = next(zip(*np.nonzero(x != y)))
        raise AssertionError((key, j, x[j], y[j], int(np.sum(x != y))))
    if not np.array_equal(ref._desk_scores, other._desk_scores):
        raise AssertionError("Different private contact scores")
    for key, value in asdict(a).items():
        oth = getattr(b, key)
        if value == oth:
            continue
        if key in ("cycle", "proposed_trade_count", "accepted_trade_count"):
            raise AssertionError((key, value, oth))
        np.testing.assert_allclose(value, oth, rtol=2.e-11, atol=1.e-9, err_msg=key)
        close["metric."+key] = float(abs(value-oth))
    return dict(arrays=len(fields), report_deltas=close)


def contacts_evidence(old, new, previous, current, data, initial, goods, discount):
    """Audit the private right to recognise a past customer, not to call them."""
    before = previous.reshape(old.shape)
    updated = before.copy()
    after = current.reshape(old.shape)
    if np.any(~np.isfinite(before)) or np.any(before < 0.) or np.any(before[old < 0] != 0.):
        raise AssertionError("Invalid memory of a caller")
    actor, peer, slot = (data[:, i].astype(np.int32) for i in (0, 2, 4))
    if not np.array_equal(old[actor, slot], peer):
        raise AssertionError("An attempted counterparty has no outgoing address")
    reverse = network.reverse_slots(old)
    missing = reverse[actor, slot] < 0
    values = before[actor[missing], slot[missing]].astype(np.float64)
    t = float(np.float32(initial))
    offer = (t + ((1.-t)*.7)*(values/(values+goods))).astype(np.float32)
    np.testing.assert_array_equal(offer, data[missing, 12])
    traded = data[:, 6] == 0
    np.add.at(updated, (actor[traded], slot[traded]), np.float32(1.))
    updated *= np.float32(discount)
    updated[old != new] = 0.
    np.testing.assert_array_equal(updated, after)
    served = traded[missing]
    return dict(observed=int(served.sum()), repeated=int(np.sum(served & (values>0.))),
                mean_transparency=float(offer[served].mean(dtype=np.float64)) if served.any() else None,
                known_pairs=int(np.count_nonzero(after)))


def verify_history(opening, e, data, closed, back, old):
    """Rebuild each dated f32 counter independently from accepted receipts."""
    prior = opening[0]
    n, k = prior.shape
    g = e.config.goods
    accepted = data[data[:, 6]==0]
    actor, peer, x, slot, y = [accepted[:, j].astype(np.int64) for j in (0, 2, 3, 4, 5)]
    if not np.array_equal(prior[actor, slot], peer):
        raise AssertionError("Owner contacted someone off its list")
    rev = back[actor, slot]
    mutual = rev >= 0
    if not np.array_equal(prior[peer[mutual], rev[mutual]], actor[mutual]):
        raise AssertionError("Agent credited nonexistent reverse address")
    missing = (np.flatnonzero(~mutual))
    for lo in range(0, len(missing), 2048):
        ix = missing[lo:lo+2048]
        if np.any(prior[peer[ix]] == actor[ix, None]):
            raise AssertionError("Reciprocal address not found")
    start = (actor*k+slot)*g
    other = (peer*k+rev)*g
    early, late = mutual & ~closed, mutual & closed
    changed = e.state.friend_id != prior
    # Repeated settlements are not evidence of many distinct choices.
    # Inspect the busiest *single* directed payment at current terms.
    deal = ((start+x)*g+y)*2+(accepted[:,1]==1)
    pairs, counts = np.unique(deal, return_counts=True)
    peak = {}
    if len(pairs):
        row = np.flatnonzero(deal==pairs[counts.argmax()])
        i = row[0]
        q = accepted[row, 9]
        peak = dict(actor=int(actor[i]), peer=int(peer[i]), want=int(x[i]), pay=int(y[i]),
                    stage=int(accepted[i,1]), count=len(q), volume=float(q.sum()),
                    repeat_rows=int(counts[counts>=10].sum()), pairs=len(pairs),
                    first=q[:6].tolist(), last=q[-6:].tolist(),
                    first_target=accepted[row[:6], 8].tolist(),
                    same_rate=bool(np.all(accepted[row,10]==accepted[i,10])),
                    adjacent=int((np.diff(row)==1).sum()))
    result = dict(pair=peak)
    for kind, a, b, values in (("buy", x, y, e.state.friend_purchased),
                               ("sell", y, x, e.state.friend_sold)):
        table = old[kind]
        flat = table.reshape(-1)
        pre = np.concatenate((start+a, (other+b)[early]))
        post = (other+b)[late]
        np.add.at(flat, pre, np.float32(1.))
        table *= np.float32(e.config.activity_discount)
        np.add.at(flat, post, np.float32(1.))
        table[changed] = 0.
        for lo in range(0, n, 512):
            sel = slice(lo, lo+512)
            diff = (table[sel] != values[sel])
            if diff.any():
                owner, address, good = np.unravel_index(diff.argmax(), diff.shape)
                j = (lo+owner, address, good)
                raise AssertionError((kind, j, table[j], values[j]))
        result[kind] = dict(cells=int(values.size), early=int(len(pre)), late=int(len(post)),
                            peak_pre=int(np.unique(pre, return_counts=True)[1].max(initial=0)),
                            peak_post=int(np.unique(post, return_counts=True)[1].max(initial=0)))
    return result


def check(before, e, device, snap, data, times, history=None):
    opening, stock, old_efficiency, prices = before
    stale = data[:, 6] == 7
    if int(stale.sum()) != int(device.counts[:, :, 2].sum()):
        raise AssertionError("Uncounted retries")
    rows = receipts(data, e.config.trade_rounding_buffer)
    if len(rows) != snap.accepted_trade_count or len(data)-stale.sum() != snap.proposed_trade_count:
        raise AssertionError("Counters disagree")
    closed, proof = dated_receipts.verify(e, stock, old_efficiency, rows, device.ordered, times)
    proof["network"] = network.inspect(e, opening, rows, data, prices, closed)
    if history is not None:
        proof["history"] = verify_history(opening, e, data, closed, device.back.get(), history)
    if device.recognise:
        proof["caller_memory"] = contacts_evidence(
            opening[0], e.state.friend_id, device.prior_calls.get(), device.calls.get(), data,
            e.config.initial_transparency, e.config.goods, e.config.activity_discount)
    proof["gain"] = private_gain(rows, prices, e.state, closed)
    proof["log_sha"] = hashlib.sha256(data.tobytes()).hexdigest()
    proof["stale"] = int(stale.sum())
    # Buyer and seller side physical quantities for every successful receipt.
    losses = np.bincount(rows["x"], weights=rows["x_gross"]-rows["x_net"], minlength=e.config.goods)
    losses += np.bincount(rows["y"], weights=rows["y_gross"]-rows["y_net"], minlength=e.config.goods)
    np.testing.assert_allclose(losses, e.state.market.periodic_tce_cost, atol=1.e-9, rtol=2.e-11)
    check_state(e)
    return proof


def run(cp, kernels, args, source, width, store):
    def fresh():
        if isinstance(source, Path):
            original = load_checkpoint(source)
            return expand(original, args.copies, args.seed) if args.copies>1 else original
        return SimulationEngine.create(scaled_config(args.seed, "retail", source, args.goods, args.friends))

    set_variant(day.LOT.replace("+own", "+bothways") if args.both else day.LOT)
    e = fresh()
    c = e.config
    ref = fresh() if width == 1 else None
    if ref:
        ref._allow_cold_book = True
    trace = args.trace
    device = day.Day(cp, kernels, e, width=width, trace_limit=trace, both=args.both,
                     fast_schedule=args.fast_schedule, recognise=args.recognise,
                     device_report=args.device_report)
    panel = dict(config=asdict(c), start=e.cycle, width=width, trace=trace, allocation=device.allocated,
                 path=str(source), source=digest(source/"checkpoint_latest.npz") if isinstance(source, Path) else None,
                 mode=device.mode, copies=args.copies, seed=args.seed, pages=args.pages, compact=args.compact,
                 fast_schedule=args.fast_schedule, check_history=args.check_history, audit=args.audit, recognise=args.recognise,
                 readout=device.readout.sha256 if device.readout else None,
                 verify_compact=args.verify_compact, checks=[], clocks=[], rows=[])
    store["panels"].append(panel)
    for i in range(args.steps):
        trace = args.trace if not args.audit or i in (0, args.steps-1) or (i+1) % args.audit == 0 else 0
        device.trace_limit = trace
        if trace and not getattr(e, "_day_full", True):
            device.export(e, full=True, after_step=True)
        if trace:
            before = network.snapshot(e), e.state.stock.copy(), e.state.efficiency.copy(), (
                e.state.purchase_price.copy(), e.state.sales_price.copy())
        history = None
        if args.check_history and trace:
            history = dict(buy=e.state.friend_purchased.copy(), sell=e.state.friend_sold.copy())
        full = bool(trace) or not args.compact or (i+1) % args.compact == 0 or i == args.steps-1
        previous_total = e.state.market.total_stock_previous
        snap, clock = device.step(e, full=full, verify_compact=args.verify_compact and full)
        if device.readout and args.verify_compact:
            from scripts.parallel_lab.readout import check_payload, capacity
            compact = device.readout.record(e, snap)
            bounds = capacity(e)
            if not full:
                device.export(e, full=True, after_step=True)
            e.state.market.total_stock_previous = previous_total
            try:
                truth = e.snapshot_metrics()
                complete = _metrics_payload(truth, e)
                clock["readout_deltas"] = check_payload(compact, complete)
                check_payload({**compact, **bounds},complete)
                np.testing.assert_allclose(list(observe(e, snap, compact).values()),
                    list(observe(e, truth, complete).values()), rtol=2.e-11, atol=1.e-10)
            finally:
                e.state.market.total_stock_previous = snap.stock_total
        elif not full and args.verify_compact:
            # Exercise partial host export, not just the condensed statistic
            # computed from fully populated host mirrors.
            payload = _metrics_payload(snap, e)
            measure = observe(e, snap, payload)
            device.export(e, full=True, after_step=True)
            e.state.market.total_stock_previous = previous_total
            try:
                truth = e.snapshot_metrics()
            finally:
                e.state.market.total_stock_previous = snap.stock_total
            complete = _metrics_payload(truth, e)
            if payload != complete or measure != observe(e, truth, complete):
                raise AssertionError("Incomplete fields in compact transfer")
        if trace:
            data, times = journal(device)
        if ref:
            if trace:
                ref._trace_price_attempts = True
                truth, raw = step(ref, "optimized", 8)
                np.testing.assert_array_equal(device.ordered, ref._desk_calendar)
                compare_rows(raw, data, device.ordered)
                del ref._price_attempts
            else:
                truth = ref.step()
            info = compare_state(ref, e, truth, snap)
        else:
            info = {}
        if trace:
            info.update(check(before, e, device, snap, data, times, history))
        elif full and i in (0, args.steps-1):
            check_state(e)
        t = perf_counter()
        record = device.readout.record(e, snap) if device.readout else _metrics_payload(snap, e)
        clock["report"] = perf_counter()-t
        panel["clocks"].append(clock)
        panel["checks"].append(info)
        panel["rows"].append(observe(e, snap, record))
        if i in (0, args.steps-1) or i % 10 == 9:
            _atomic_write_json(args.out, store)
            print(c.population, width, e.cycle, clock["accepted"], clock["stale"],
                  round(clock["total"], 4), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sizes", nargs="*", default=[], type=int)
    parser.add_argument("--checkpoints", nargs="*", default=[], type=Path)
    parser.add_argument("--seed", type=int, default=2161)
    parser.add_argument("--pages", type=int, default=0, choices=range(14))
    parser.add_argument("--copies", type=int, default=1)
    parser.add_argument("--compact", type=int, default=0,
                        help="Export full tables every this many steps (0=every step)")
    parser.add_argument("--verify-compact", action="store_true")
    parser.add_argument("--half", action="store_true", help="4-bit pending updates with exception ledger")
    parser.add_argument("--dated", action="store_true", help="Derive the last transparency from dated books")
    parser.add_argument("--small-bank", action="store_true",
                        help="Lossless 24-bit transparency and rank-addressed visit counts")
    parser.add_argument("--device-report", action="store_true",
                        help="CUDA summaries, excluding the four counterfactual capacity bounds")
    parser.add_argument("--fast-schedule", action="store_true")
    parser.add_argument("--recognise", action="store_true",
                        help="Use forgotten/discounted completed calls for one-way transparency")
    parser.add_argument("--check-history", action="store_true", help="Rebuild all bilateral count histories from receipts")
    parser.add_argument("--audit", type=int, default=0,
                        help="Trace only the first, last and every Nth day (default every day)")
    parser.add_argument("--both", action="store_true", help="Also value personally served customers")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--goods", type=int, default=100)
    parser.add_argument("--friends", type=int, default=100)
    parser.add_argument("--width", type=int, nargs="+", default=[1])
    parser.add_argument("--trace", type=int, default=2048)
    args = parser.parse_args()
    if args.check_history and not args.trace:
        parser.error("History verification needs the receipt trace")
    if args.recognise and (args.checkpoints or 1 in args.width or not args.trace):
        parser.error("Experimental caller recognition is audited from scratch, GPU only")
    if (args.audit < 0 or args.compact < 0 or (args.audit and not args.trace)
            or (args.compact and 1 in args.width and not args.verify_compact)):
        parser.error("Serial comparison and audits require full data, including the private book")
    if args.copies not in range(1,11) or (args.copies!=1 and
            (args.sizes or 1 in args.width or args.trace)):
        parser.error("Lifting is just for timed runs, not trace checks")
    if args.out.exists() or not (args.sizes or args.checkpoints) or args.steps <= 0:
        parser.error("Use a new report and supply a starting economy")
    _worker_setup(8)
    os.environ.update(EM_NATIVE_BASKET_SEARCH="optimized", EM_PRICE_LIVE="1")
    set_variant(day.LOT)
    import cupy as cp
    kernels = day.Kernels(cp, args.pages, args.small_bank, args.dated, args.half)
    device = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    store = dict(scope=__doc__, script=digest(Path(__file__)), runtime=digest(Path(day.__file__)),
                 kernel=kernels.sha256, half=args.half, dated=args.dated, small_bank=args.small_bank, flags=options(cp), gpu=device["name"].decode(),
                 binary=digest(native_binary_path()), priority=priority(), controls=day.LOT.replace("+own","+bothways") if args.both else day.LOT, panels=[])
    with AwakeGuard():
        for source in [*args.sizes, *args.checkpoints]:
            for width in args.width:
                gc.collect()
                run(cp, kernels, args, source, width, store)
    store["complete"] = True
    _atomic_write_json(args.out, store)


if __name__ == "__main__":
    main()

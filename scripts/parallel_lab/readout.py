"""Read-only CUDA summaries of the R economy, calibrated against full reports.

Do not silently forward-fill a population-wide counterfactual. Four planner
bounds are intentionally only included when explicitly requested. Living
standards, real holdings, monetary diagnostics and inequality are daily.
"""
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import numpy as np

from emergent_money.analytics import (_EPSILON as EPS, _log_salience,
    _score_concentration_and_rare_share as shares, _distribution_snapshot,
    _safe_ratio)
from emergent_money.metrics import compute_metrics
from scripts.parallel_lab import day
from scripts.parallel_lab.private_nvrtc import precise


def balance(incoming, outgoing):
    return np.divide(np.minimum(incoming, outgoing), np.maximum(np.maximum(incoming, outgoing), EPS),
                     out=np.zeros_like(incoming), where=(incoming > EPS) | (outgoing > EPS))


def merchant(rare, count, buy, sell, stored, breadth):
    pos = buy[buy > EPS]
    if not pos.size:
        return 0., 0.
    acceptance = np.divide(stored, np.maximum(buy, EPS), out=np.zeros_like(buy), where=buy>EPS)
    score = acceptance*(breadth/count)*np.clip(buy/pos.mean(), 0., 1.)*balance(buy, sell)
    return shares(score, rare)


def money(products, circulation, count, base, friction):
    rare = np.zeros(len(base), dtype=bool)
    rare[np.argsort(base, kind="stable")[:(len(rare)+3)//4]] = True
    p = products
    quantity = merchant(rare, count, *p[9:13])
    value = merchant(rare, count, *(p[13:17] if p[7].sum()>EPS else p[17:21]))
    need = np.maximum(p[1], EPS)
    turnover = balance(p[2], p[3])
    trade = _log_salience((p[2]+p[3])*.5/need)
    loss = _log_salience(friction/need)
    stock = _log_salience(p[0]/need)
    visibility = np.maximum(np.sqrt((p[4]/count)*(p[5]/count)), .25*circulation)
    score = loss*np.sqrt(trade)*np.sqrt(circulation)*visibility*stock*turnover
    return (*quantity, *value, *shares(score, rare))


def snapshot(e, p):
    s, c = e.state, e.config
    m, rare, vm, vr, xm, xr = money(p, p[6]/c.population, c.population, s.base_need[0],
                                    s.market.periodic_tce_cost.astype(np.float64, copy=False))
    return compute_metrics(cycle=e.cycle, state=s, backend=e.backend,
        cycle_need_total=e._cycle_need_total, proposed_trade_count=e._proposed_trade_count,
        accepted_trade_count=e._accepted_trade_count, accepted_trade_volume=e._accepted_trade_volume,
        production_total=e._production_total, surplus_output_total=e._surplus_output_total,
        stock_consumption_total=e._stock_consumption_total, leisure_extra_need_total=e._leisure_extra_need_total,
        inventory_trade_volume=e._inventory_trade_volume, network_density=e._network_density(),
        monetary_concentration=m, rare_goods_monetary_share=rare,
        value_weighted_monetary_concentration=vm, value_weighted_rare_goods_monetary_share=vr,
        exchange_media_concentration=xm, rare_goods_exchange_media_share=xr)


def _values(record, prefix, items, percentiles=()):
    for key, value in zip(("gini", "top_decile_share", "mean", "median"), _distribution_snapshot(items)):
        record[prefix+"_"+key] = value
    _quantiles(record, prefix, items, percentiles)


def _quantiles(record, prefix, items, requested):
    if requested:
        q = np.quantile(items, np.asarray(requested)*.01)
        for label, x in zip(requested, q):
            record[f"{prefix}_p{label}"] = float(x)


def payload(e, snap, products, owners):
    record = asdict(snap)
    # MetricsSnapshot contains default zero placeholders for these.
    for key in CAPACITY_BOUNDS:
        del record[key]
    stock, living, smith, aspiration, fixed, direct = owners.T
    _values(record, "stock_value", stock)
    _values(record, "living_standard", living, (10,25,75,90,99))
    _values(record, "smith_cost", smith, (10,25,75,90,99))
    record["aspiration_balance_mean"] = float(aspiration.mean())
    record["aspiration_balance_median"] = float(np.median(aspiration))
    _quantiles(record, "aspiration_balance", aspiration, (10,90))
    shortfall = np.maximum(1.-aspiration, 0.)
    record.update(aspiration_shortfall_share=float((aspiration<1.).mean()),
                  aspiration_shortfall_mean=float(shortfall.mean()))
    _quantiles(record, "aspiration_shortfall", shortfall, (90,))
    m = e.state.market
    output = float(np.sum(products[8]*m.average_price.astype(np.float64)))
    avail = e.config.population*float(e.config.cycle_time_budget)
    worked = float(direct.sum())
    record.update(production_time_value=output, direct_production_time=worked,
                  production_time_share_of_budget=_safe_ratio(worked, avail))
    tce, spoiled = float(m.total_cost_of_tce_in_time), float(m.total_cost_of_spoilage_in_time)
    for name, value in (("tce",tce), ("spoilage",spoiled), ("friction", tce+spoiled)):
        record[name+"_share_of_output_value"] = _safe_ratio(value,output)
        record[name+"_share_of_time_budget"] = _safe_ratio(value,avail)
    standard = float(fixed.mean())
    record.update(fixed_basket_living_standard_mean=standard,
                  fixed_basket_living_standard_median=float(np.median(fixed)),
                  substitution_lift_mean=_safe_ratio(record["living_standard_mean"],standard))
    _quantiles(record, "fixed_basket_living_standard", fixed, (10,90))
    return record


CAPACITY_BOUNDS = {kind+"_basket_capacity_"+how+"_bound" for kind in ("fixed","elastic")
                   for how in ("upper","greedy")}


def capacity(e):
    from emergent_money.analytics import _planner_capacity_bounds
    s, c = e.state, e.config
    budget = np.full((c.population,), float(c.cycle_time_budget), dtype=np.float64)
    results = {}
    rate = s.efficiency.astype(np.float64, copy=False)
    for name, demand in (("fixed", np.sum(s.base_need, axis=0, dtype=np.float64)),
                         ("elastic", s.market.elastic_need.astype(np.float64)*c.population)):
        upper, greedy = _planner_capacity_bounds(efficiency=rate,time_budget=budget,demand_vector=demand)
        results[name+"_basket_capacity_upper_bound"] = upper
        results[name+"_basket_capacity_greedy_bound"] = greedy
    return results


def check_payload(record, full):
    omitted = set() if CAPACITY_BOUNDS <= record.keys() else CAPACITY_BOUNDS
    if full.keys()-record.keys()!=omitted or record.keys()-full.keys():
        raise AssertionError((sorted(full.keys()-record.keys()), sorted(record.keys()-full.keys())))
    diff = {}
    for key, value in record.items():
        ref = full[key]
        if value == ref:
            continue
        if key in ("cycle", "proposed_trade_count", "accepted_trade_count", "aspiration_shortfall_share"):
            raise AssertionError((key, value, ref))
        np.testing.assert_allclose(value, ref, rtol=2.e-11, atol=1.e-10, err_msg=key, equal_nan=False)
        diff[key] = abs(value-ref)
    return diff


class Reports:
    def __init__(self, dev):
        # Compile separately: a report experiment cannot alter the generated
        # trading kernel, its register use or the sequence of prices.
        cp = dev.cp
        models = day.program(False)
        source = models+"\n"+Path(__file__).with_suffix(".cu").read_text(encoding="utf-8")
        self.sha256 = sha256(source.encode()).hexdigest()
        self.module = precise(cp, source)
        self.goods = self.module.get_function("products")
        self.people = self.module.get_function("households")
        n, g = int(dev.p), int(dev.g)
        self.partials = cp.empty(((n+127)//128,22,g), cp.float64)
        self.people_table = cp.empty((n,6), cp.float64)
        self.quote = cp.empty(g, cp.float32)
        self.extra_bytes = self.partials.nbytes+self.people_table.nbytes+self.quote.nbytes
        self.last = None

    def snapshot(self, dev, e):
        s, c = e.state, e.config
        if s.market.average_price.dtype!=np.float32 or c.experimental_consumption_rule!="proportional":
            raise ValueError("This readout is specific to the R benchmark")
        dev.fun.circulation((int(dev.p),), (128,), (dev.g, dev.k, dev.links,
            dev.b, dev.h, dev.seen, *dev.extra))
        self.quote.set(s.market.average_price)
        inputs = (dev.p, dev.g, dev.live, dev.period, dev.elastic, dev.wallet)
        self.goods((len(self.partials),), (128,), (*inputs, dev.seen, self.partials))
        self.people((int(dev.p),), (128,), (*inputs, dev.pending, self.quote, np.float64(c.max_needs_increase),
                    np.float64(c.stock_limit_multiplier), np.float64(c.cycle_time_budget), self.people_table))
        self.last = (e.cycle, self.partials.get().sum(axis=0), self.people_table.get())
        return snapshot(e, self.last[1])

    def record(self, e, snap):
        if self.last is None or self.last[0]!=e.cycle or snap.cycle!=e.cycle:
            raise ValueError("Stale headline data")
        return payload(e, snap, *self.last[1:])

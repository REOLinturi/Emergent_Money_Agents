from copy import deepcopy
from pathlib import Path

import pytest

from scripts.price_ladder import labels, rungs
from scripts.price_ladder_report import (CHECKS, LEVELS, JOBS, POLICIES, RULE, SEEDS,
                                         categories, compact, flatten, trajectories, validate_decisions)
from scripts.price_assortment_view import embed


def evidence():
    observations = dict(turns=500_000, people=10_000, rise=.3, unchanged=.6, cut=.1,
                        covered=.8, ceiling_funded=.2, expense=.4, replacement=5., blocked=.21,
                        padded=.7, **{k:.3+.05*i for i,k in enumerate(labels().values())})
    groups = {k:observations[f] for f,k in CHECKS.items()}
    counters = dict(trades=710,decisions="aa",budgets=dict(days=50,n=10_000,turns=500_000,
                                                        groups=dict(all=groups)))
    counts = dict(start=10,end=15,left=5,arrived=10,ever_focal=20)
    tables = dict.fromkeys(LEVELS)
    tables["all"] = observations
    tables["focal"] = dict(observations,people=20,turns=30)
    cohorts = dict(constant=None, constant64=None, moved=dict(people=10000),all=dict(people=10000))
    all_events = dict(turns=5000,people=2500, funded=1.,sustained_all=.2, sustained=.6, retained=.9,
                      any_deep=.01,any_miss=.1)
    first = dict(all_events,turns=2500)
    groups = {k:dict(all=r, permitted=r, denied=None, ceiling=None, headroom=None)
              for k,r in (("first",first),("all",all_events))}
    details = dict(observed=dict(trades=710,decisions="aa"),
                   decisions=dict(first=float(rungs()[64]),counts=counts,modes=[{}]*50,samples=tables),
                   households=dict(cohorts=cohorts,days=50,people=10_000,horizon=4,eligible_days=46,
                                   promotions=groups))
    return details,counters


def test_decisions_match_separate_trace_and_empty_cells_are_null():
    d,b = evidence()
    validate_decisions(d,b)
    cells = list(flatten(dict(cases={"case":dict(d,goods=100,arm="pause-hold",seed=2129)})))
    assert len(cells)==9
    assert next(t for t in cells if t["sample"]=="held")["people"] is None
    assert next(t for t in cells if t["sample"]=="all")["step_50_margin_50"] == .3
    template = Path("scripts/price_ladder_view.html").read_text(encoding="utf-8")
    page = embed(template,dict(title="</script>", observations=cells))
    assert "__PRICE_EVIDENCE__" not in page
    assert page.count("</script>")==2


@pytest.mark.parametrize("reason",["ceiling","counts","prices","steps","end","sales","first","stock"])
def test_decisions_reject_unmatched_comparisons(reason):
    d,b = evidence()
    a = d["decisions"]["samples"]["all"]
    if reason=="ceiling":
        a["covered"] = .1
    elif reason=="counts":
        d["decisions"]["counts"]["arrived"]+=1
    elif reason=="prices":
        a["replacement"]+=1
    elif reason=="steps":
        a["step_10_margin_10"]=.12
    elif reason=="end":
        d["households"]["eligible_days"]-=1
    elif reason=="sales":
        d["observed"]["trades"]-=1
    elif reason=="first":
        d["households"]["promotions"]["first"]["all"]["turns"]-=1
    else:
        d["households"]["promotions"]["first"]["all"]["funded"]=.99
    with pytest.raises((ValueError, AssertionError)):
        validate_decisions(d,b)


def sale_list():
    for book in POLICIES:
        for cls in categories(100):
            for unit in ("person","link"):
                for weight in ("units","equal"):
                    for job in JOBS:
                        yield dict(book=book,group=cls,identity=unit,weight=weight,job=job,
                                   active=2, recurring=2, stable=1, share=.5, any=.4,
                                   observed=1,with_stable=1,products=1,prior_material_3=.3,
                                   both_material_3=.15,both_material_1=.2,both_material_5=.1,
                                   both_days_3=.3,qty_one=.2,stable_external=.075)


def test_same_person_is_required_for_same_link_and_missing_or_duplicate_keys_are_errors():
    rows=list(sale_list())
    assert len(compact(rows))==192
    for invalid in (rows[:-1],rows + rows[-1:]):
        with pytest.raises(ValueError):
            compact(invalid)
    pair = next(x for x in rows if x["identity"]=="link")
    pair["prior_material_3"]=.35
    with pytest.raises(ValueError):
        compact(rows)


def test_mixed_denominators_rejected_for_units_but_allowed_for_product_means():
    rows=list(sale_list())
    for r in rows:
        if r["weight"]=="equal":
            r["stable_external"] = .08
    compact(rows)
    rows[0]["stable_external"]=.01
    with pytest.raises(AssertionError):
        compact(rows)


def test_ten_known_histories_do_not_invent_narrow_pause_control():
    records={str(seed):{"cases":{}} for seed in SEEDS}
    macro, combined = dict(pairs={},native="same"), dict(results=records,native="same")
    for seed in records:
        for k,r in RULE.items():
            f = {str(m):dict(goods=m,source=f"runs/{seed}_{r}") for m in (30,100)}
            if k!="P":
                macro["pairs"].setdefault(r,{})[seed] = f
            records[seed]["cases"][k] = dict(stats=deepcopy(f["100"]))
    summary = list(trajectories(macro,combined))
    assert len(summary)==10 and all((m,k)!=(30,"P") for m,k,_,_ in summary)
    records["2129"]["cases"]["A"]["stats"]["goods"]=30
    with pytest.raises(ValueError):
        list(trajectories(macro,combined))


def test_sale_example_counts_sale_dates_and_includes_one_sided_days():
    from scripts.price_ladder_report import sale_example

    def product(day):
        sales = dict(earlier=2., total=257., first={"475":1.}, second={day:256.})
        return [None]*15 + [dict(good=15, unit=256, jobs={"collector_wholesale":{"link":sales}})]

    sample = dict(products={"fifo":product("476"), "lifo":product("500")})

    def expected():
        return {k:{name:q[15]["jobs"]["collector_wholesale"]["link"][name]
                   for name in ("first","second")} for k,q in sample["products"].items()}

    result = sale_example(sample, expected())
    assert result["amounts"] == [dict(day=475, fifo=1., lifo=1.), dict(day=476, fifo=256., lifo=0.),
                                 dict(day=500, fifo=0., lifo=256.)]
    prior = deepcopy(expected())
    detail = sample["products"]["lifo"][15]["jobs"]["collector_wholesale"]["link"]
    for invalid in ({"500":257.}, {"475":1.}, {"0476":1.}, {"501":1.}, {"480":-1.}, {"481":258.}):
        detail["second"] = invalid
        with pytest.raises(ValueError):
            sale_example(sample, prior)
        if invalid != {"500":257.}:
            with pytest.raises(ValueError):
                sale_example(sample, expected())

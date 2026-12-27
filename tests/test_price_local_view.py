from copy import deepcopy
import csv
import json

import pytest

from scripts import price_local_view as v


def row(t=110):
    d = dict(first=t-9,last=t,ls=20,gini=.35,effective=45,top=5,top_share=.1)
    for name,p in (("rare",.2),("common",.8),("first4",.1),("g0",.01)):
        for k in v.DISPLAY:
            d[f"{name}_totals_{k}"]=10.*p
            d[f"{name}_shares_{k}"]=p
        for k in v.RATES:
            d[f"{name}_rates_{k}"]=.5
    return d


def test_parse_fractions_and_missing_ratio():
    data = row()
    data["g0_rates_both"]=""
    r = v.pack(data)
    assert r["bands"]["g0"]["rates"]["both"] is None
    assert r["bands"]["rare"]["shares"]["pay"]==.2


@pytest.mark.parametrize("k,z",[("first",1),("last",113),("gini",float("inf")),("top",100),
                                ("common_shares_pay",.9),("rare_rates_both",-1.),
                                ("rare_totals_pay",float("nan")),("first4_shares_pay",.21)])
def test_bad_row(k,z):
    a = row()
    a[k]=z
    with pytest.raises(ValueError):
        v.pack(a)


def historic():
    records = [v.pack(row(t)) for t in range(110,3001,10)]
    events = [{k:dict(last=110+20*i+10*j,living_standard_median=20.,living_standard_gini=.35)
               for j,k in enumerate(v.NAMES)} for i in range(16)]
    phases = {str(r["last"]):deepcopy(r["bands"]) for r in records[:33]}
    stats = {tag:{field:{s:dict(n=16,up=0,down=0) for s in ("rare","share")}
                  for field in v.DISPLAY} for tag in ("peak_bottom","bottom_rebound","peak_rebound")}
    return records,phases,events,stats


def test_overlapping_recovery_and_next_peak():
    periods = v.check_windows(*historic())
    assert len(periods)==16 and periods[0][2]==periods[1][0]


@pytest.mark.parametrize("part",["level","block","phases","count","dates"])
def test_changed_event_or_count(part):
    records,phases,events,stats=historic()
    if part=="level":
        records[1]["ls"]=21.
    if part=="block":
        records.pop()
    if part=="phases":
        phases["110"]["rare"]["shares"]["pay"]=.3
    if part=="count":
        stats["peak_bottom"]["pay"]["rare"]["up"]=2
    if part=="dates":
        events[2]["rebound"]["last"]=110
    with pytest.raises(ValueError):
        v.check_windows(records,phases,events,stats)


@pytest.mark.parametrize("error", [None, "source", "csv", "date", "decomposition", "old", "new", "short"])
def test_verify_value_decomposition(tmp_path, error):
    records, phases, events, stats = historic()
    periods = v.check_windows(records, phases, events, stats)
    records[1]["bands"]["rare"]["shares"]["pay_value"] = .1
    rows = []
    for pos,(first,last,_) in enumerate(periods):
        row = dict(number=pos+1, start="peak", end="bottom", first=first, last=last,
                   old=.2, new=.2 if pos else .1)
        for group in ("rare", "common"):
            for term in ("count", "mix", "batch", "valuation"):
                row[f"{group}_{term}"] = 0.
        rows.append(row)
    rows[0].update(rare_count=-.15, common_valuation=.05)
    if error == "date":
        rows[0]["last"] += 10
    if error == "decomposition":
        rows[0]["rare_count"] *= -1
    if error in ("old", "new"):
        rows[0][error] = .3
    table = tmp_path / "price_payment_factors.csv"
    with table.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows * (2 if error == "short" else 3))
    source = tmp_path / "price_local_money.json"
    source.write_text("{}", encoding="utf-8")
    index = dict(source=v.digest(source), csv=v.digest(table), method=v.digest(v.WORK/"price_payment_factors.py"))
    if error in ("source", "csv"):
        index[error] = "stale"
    table.with_suffix(".json").write_text(json.dumps(index), encoding="utf-8")
    if error is not None:
        with pytest.raises(ValueError):
            v.value_effects(tmp_path, periods, records)
        return
    values, stamp = v.value_effects(tmp_path, periods, records)
    assert stamp == v.digest(table.with_suffix(".json"))
    assert values[0] == dict(old=.2, new=.1, rare=[-.15, 0., 0., 0.], common=[0., 0., 0., .05])

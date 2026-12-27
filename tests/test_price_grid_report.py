from copy import deepcopy

import numpy as np
import pytest

from scripts import price_grid_report as report
from scripts.price_relationships import by_presence, EVERY, rates


def mock_cells(seed):
    cells = {}
    values = {}
    for i,(n,m) in enumerate(report.DIMENSIONS):
        values[n,m] = {}
        for j,k in enumerate(report.RULE):
            x = i*j+1.
            values[n,m][k]=x
            fields = {a:x for a in report.MEASURES}
            cells[f"{n}_{m}_{k}"] = dict(summary={p:dict(fields) for p in report.WINDOWS})
    rows = [dict(seed=seed, period=p,metric=f,**q)
            for p in report.WINDOWS for f in report.MEASURES for q in report.compare(values)]
    return dict(cases=cells,comparisons=rows)


def test_changes_verify_each_source_observation_and_direction():
    x=mock_cells(2129)
    assert len(report.validate_cells(x,2129))==168
    with pytest.raises(ValueError):
        report.validate_cells(x,2131)
    x["cases"]["3000_30_A"]["summary"]["401-500"]["living_standard_median"]+=1
    with pytest.raises(ValueError):
        report.validate_cells(x,2129)
    del x["cases"]["3000_30_A"]
    with pytest.raises(ValueError):
        report.validate_cells(x,2129)


def trajectory():
    origin = np.arange(1,5)
    new = [np.array([1])]*2
    t = np.array([[1,1,1,0]]*2)
    s = np.array([[1,1,0,0]]*2)
    moved = dict(out=s, met=t, back=0*s)
    evidence = rates(origin, new, moved)
    link = np.array([[EVERY,EVERY,EVERY,0]]*2,dtype=np.uint64)
    evidence.update(network=by_presence(link,moved,origin==1),future=4,entrants=3)
    return evidence


def test_all_contact_counts_sum_and_volumes_are_never_combined():
    row=trajectory()
    report.validate_relationship(row,"joint")
    row["volume1"]=1.
    with pytest.raises(ValueError):
        report.validate_relationship(row,"joint")
    for day in "1234":
        row["volume"+day]=3.
        row["from_origin"+day]=2.
        row["from_retained"+day]=1.
    report.validate_relationship(row,"fifo")
    row["from_retained2"]=2.1
    with pytest.raises(ValueError):
        report.validate_relationship(row,"fifo")


@pytest.mark.parametrize("bad",["lapsed","dates","lost","entrant","prior","unmatched","abandoned"])
def test_missing_or_changed_history_cannot_be_a_valid_figure(bad):
    r = trajectory()
    if bad=="lapsed":
        r["network"]["lapsed"]["total"]=2
    if bad=="dates":
        r["network"]["kept_role"]["t525"]["buyer_only"]+=1
    if bad=="lost":
        r["network"]["all"]["t550"]["neither"]+=1
    if bad=="entrant":
        r["entrants"]=0
    if bad=="prior":
        r["origin"]=3
    if bad=="unmatched":
        r["network"]["all"]["t500"].update(neither=0,mutual=4)
    if bad=="abandoned":
        r["broken"]=5
    with pytest.raises(ValueError):
        report.validate_relationship(r,"joint")


def test_no_extrapolation_from_missing_witness_or_earlier_sample():
    r=trajectory()
    ex = dict(pair=[15,6031,6423],list_dates=dict(seller=[],buyer=[]),trades=dict(out=[[],[]]))
    for b in report.BOOKS:
        ex[b]=[dict(dates=list(range(451,457))),dict(dates=list(range(476,486))),
               dict(dates=[]),dict(dates=[])]
    panel = {}
    for role in report.JOBS:
        panel[role]={}
        for b in report.BOOKS:
            row=deepcopy(r)
            if b!="joint":
                for i in "1234":
                    row["volume"+i]=2.
                    row["from_origin"+i]=1.
                    row["from_retained"+i]=0.
            panel[role][b]={str(k):row for k in report.GATES}
    data=dict(early=dict(attempts=3,metrics=dict(start=450,cycles=50,trades=1)),
              later=dict(attempts=4,metrics=dict(start=500,cycles=50,trades=2),
                         restart=dict(start=525,end=550),fresh_external={}),
              example=ex,roles=panel)
    ref=report.selected(data,2129,"V")
    rows=list(report.make_rows({"selected":ref}))
    assert len(rows)==36 and rows[0]["kept_role_t500_mutual"]==1
    assert report.selected(data,2131,"V")["example"] is None
    data["later"]["metrics"]["start"]=450
    with pytest.raises(ValueError):
        report.selected(data,2129,"V")
    data["later"]["metrics"]["start"]=500
    ex["joint"][2]["dates"]=[505]
    with pytest.raises(ValueError):
        report.selected(data,2129,"V")


@pytest.mark.parametrize("bad",["date","mass","break","double","friction","start","end","cap"])
def test_witness_balance_and_graph_use_the_same_unrounded_days(bad):
    days=[dict(opening=30-i,closing=29-i,cycle=501+i,limit=20.,
               outgoing=2.,friction=.05,incoming=1.,production=0.,spoilage=0.,consumption=0.)
          for i in range(25)]
    r=dict(days=days,start=30.,end=5.,final_limit=20.,outgoing=50.,
           friction=sum(d["friction"] for d in days),incoming=25.,
           production=0.,spoilage=0.,consumption=0.)
    report.validate_stock(r,501)
    if bad=="date":
        days[6]["cycle"]-=1
    if bad=="mass":
        days[6]["closing"]+=.01
    if bad=="break":
        days[8]["opening"]+=1.
    if bad=="double":
        r["outgoing"]+=r["friction"]
    if bad=="friction":
        days[7]["friction"]=2.5
        r["friction"]=sum(d["friction"] for d in days)
    if bad=="cap":
        r["final_limit"]=15.
    if bad in ("start","end"):
        r[bad]+=1.
    with pytest.raises(ValueError):
        report.validate_stock(r,501)


@pytest.mark.parametrize("key",["neither","paths_left","buyers_left","route","future","same_customer"])
def test_delivery_ladder_rejects_non_nested_counts(key):
    d=dict(origin=10,future=6,continued=4,entrants=2,same_supplier=3,
           same_customer=2,both=2,route=1,neither=1,
           sources=6,sources_left=3,buyers=12,buyers_later=4,buyers_left=3,
           paths=7,paths_later=2,paths_left=1)
    report.validate_sources(d)
    d[key]=77
    with pytest.raises(ValueError):
        report.validate_sources(d)


@pytest.mark.parametrize("field",["newcomers","later_links","reciprocal","listed_and_sold",
                                  "listed_and_traded","reverse","both_short","different"])
def test_followup_requires_original_cohort_and_consistent_alternatives(field):
    prior = dict(origin=8, future=5, continued=3, same_supplier=1, sources=5, sources_left=1,
                 entrants=2)
    row = dict(people=8, final_people=5, retained=3, exits=5, newcomers=2, initial_regular=4,
               initial_mixed=4, stopped_regular=1, stopped_mixed=4, same=1, different=1,
               no_longer_regular=1, newly_regular=0, never_regular=0, links=5, later_links=4,
               new_links=3, kept=1, lost=4, both_switched=1, only_maker=1, only_intermediary=1,
               neither=1, same_product=2, different_trade=1, trade_gap=1, absent=0,
               moved_less=1, shorter=1, own=1, direct=0, both_short=0, shorter_any=2,
               listed_and_sold=2, listed_and_traded=3, listed=3, reciprocal=2, never_listed=0,
               reverse=1, inbound_missing=0, outbound_missing=0, both_missing=1, early_only=0,
               late_only=1, neither_period=0, both_weak=0, some_weak=1, no_days=0)
    report.checked_switch(row, prior, 4)
    row[field] = 4 if field != "later_links" else 3
    with pytest.raises(ValueError):
        report.checked_switch(row, prior, 4)
    row[field] = False
    with pytest.raises(ValueError):
        report.checked_switch(row, prior, 4)

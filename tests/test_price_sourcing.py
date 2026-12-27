from copy import deepcopy

import numpy as np
import pytest

from scripts import price_sourcing as p
from scripts.price_chain_events import DETAIL


ENDS=np.arange(1,51)*100


def material(links, days=(0,1,2), good=0, size=1., lag=0):
    entries=[(*link,day) for day in days for link in links]
    rows=np.zeros(len(entries),dtype=DETAIL)
    rows["length"]=4
    rows["good"]=good
    rows["qty"]=size
    for i,(a,b,c,day) in enumerate(entries):
        rows["route"][i,:4]=(a,b,c,9999)
        rows["first"][i]=day*100+10+i
        rows["second"][i]=(day+lag)*100+50+i
        rows["penultimate"][i]=rows["second"][i]
        rows["latest"][i]=rows["second"][i]+20
        rows["birth"][i]=p.FIRST+day
        rows["tick"][i]=p.FIRST+day+lag
    return rows


def decision(links):
    q=p.schedules(material(links),0,p.FIRST,10,ENDS)
    return p.accepted(q,3)


def test_same_in_and_out_partners_do_not_imply_same_path():
    a=decision([(0,2,4),(1,2,5)])
    b=decision([(0,2,5),(1,2,4)])
    z=p.link_counts([a,a,b,b],10)
    assert z["continued"]==z["same_customer"]==z["same_supplier"]==z["both"]==1
    assert z["route"]==z["paths_left"]==0
    assert z["paths"]==z["paths_later"]==2
    assert z["sources_left"]==z["buyers_left"]==2
    y=p.link_counts([a,a,a,a],10)
    assert y["route"]==1 and y["paths_left"]==2


def test_new_supplier_new_buyer_or_new_intermediary():
    a=decision([(0,2,4)])
    for new,supplied,served in [((1,2,4),0,1),((0,2,5),1,0),((1,2,5),0,0)]:
        b=decision([new])
        z=p.link_counts([a,a,b,b],10)
        assert (z["same_supplier"],z["same_customer"])==(supplied,served)
        assert z["neither"]==1-supplied-served and z["continued"]==1
    b=decision([(0,3,4)])
    z=p.link_counts([a,a,b,b],10)
    assert z["entrants"]==1 and z["continued"]==0 and z["future"]==1


def test_dates_come_from_both_transfer_serials_not_usage_or_production():
    rows=material([(0,2,4)],lag=6)
    rows["birth"]=451
    rows["tick"]=475
    d=p.schedules(rows,0,451,10,ENDS)
    assert int(d["in"][1][0])==7 and int(d["out"][1][0])==7<<6
    rows["first"]=1
    q=p.accepted(p.schedules(rows,0,451,10,ENDS),3)
    assert q["out"].size==1 and not q["in"].size and not q["via"].size


def test_threshold_once_per_day_after_adding_fragments():
    rows=material([(0,2,4),(1,2,5)],good=99,size=5000.)
    q=p.accepted(p.schedules(rows,99,451,10,ENDS),3)
    assert q["out"].size==q["in"].size==1
    assert q["customer"].size==q["supplier"].size==q["via"].size==0
    x=p.link_counts([q]*4,10)
    assert x["continued"]==x["neither"]==1
    assert x["route"]==0
    rows["qty"]-=.01
    assert not p.accepted(p.schedules(rows,99,451,10,ENDS),3)["in"].size


@pytest.mark.parametrize("kind",["birth","serial","order","good","back","zero","end"])
def test_invalid_legs_cannot_generate_an_assembly_day(kind):
    rows=material([(0,2,4)])
    if kind=="birth":
        rows["birth"][0]=452
    if kind=="serial":
        rows["first"][0]=0
    if kind=="order":
        rows["first"][0]=rows["second"][0]
    if kind=="good":
        rows["good"][0]=1
    if kind=="back":
        rows["route"][0,0]=4
    if kind=="zero":
        rows["qty"][2]=0
    if kind=="end":
        rows["second"][2]+=5000
    with pytest.raises(ValueError):
        p.schedules(rows,0,451,10,ENDS)


def test_consensus_requires_same_receipt_and_dispatch_days(tmp_path):
    panels={}
    for book,start in zip(p.POLICIES,(0,1)):
        days=[start+k+i for k in (0,25) for i in range(3)]
        rows=material([(0,2,4)],days)
        keys=p.describe(rows,0,ENDS)
        fn=tmp_path/(book+".npz")
        p.save_days(fn,keys)
        panels[book]=p.load_days(fn)*2
    out=p.statistics(panels,"onward")
    assert out["fifo"]["3"]["continued"]==out["lifo"]["3"]["continued"]==1
    assert out["joint"]["3"]["continued"]==0
    assert out["joint"]["1"]["route"]==1
    none=p.statistics(panels,"collector_wholesale")
    assert not any(none["joint"]["1"].values())
    jobs={r:out if r=="onward" else none for r in p.ROLES}
    broadcast=p.combine([jobs]*100,"extra")
    assert broadcast["onward"]["joint"]["1"]["continued"]==70
    with pytest.raises(ValueError):
        p.combine([jobs]*30,"extra")
    ref=deepcopy(broadcast)
    for tables in ref.values():
        for limits in tables.values():
            for d in limits.values():
                d.update(continued=d["buyers_left"],origin=d["buyers"],future=d["buyers_later"])
    p.check_prior(broadcast,ref)
    ref["onward"]["joint"]["1"]["continued"]+=1
    with pytest.raises(ValueError):
        p.check_prior(broadcast,ref)

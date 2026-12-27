from copy import deepcopy
from io import BytesIO
from struct import pack

import numpy as np
import pytest

from scripts.price_assortment_routes import compare_supply, paired, physical, reopen, slices
from scripts.price_chain_events import DETAIL, EVENT, MADE, OPEN, domestic, route_records
from scripts.price_supplier_routes import production
from scripts.price_chain_routes import TASKS
from scripts.observe_price_chains import classify
from scripts.price_collection_joint import sales


def receipts():
    a = np.zeros(9,dtype=DETAIL)
    a["good"] = [99,25,0,50,0,99,50,25,0]
    a["birth"] = a["tick"] = np.arange(460,487,3)
    a["length"] = 2
    a["qty"] = np.arange(1.,10.)
    a["retained"] = 1.
    a["route"][:,0] = 2
    a["route"][:,1] = 7
    a["first"] = a["latest"] = np.arange(1,10)
    return a


def test_catalogue_keeps_order_and_shipments_across_blocks(tmp_path):
    p = tmp_path/"ledger.dat"
    a = receipts()
    a.tofile(p)
    parts = list(slices(p, 100, chunk=2))
    assert len(parts) == 100
    for g, group in parts:
        np.testing.assert_array_equal(group,a[a["good"] == g],strict=True)
    with pytest.raises(ValueError):
        list(slices(p, 99))
    with p.open("ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError):
        list(slices(p, 100))


@pytest.mark.parametrize("field,value", [("birth",500),("tick",501),("qty",-1.),("qty",np.nan)])
def test_wrong_parcels_are_not_classifiable(tmp_path,field,value):
    a = receipts()
    a[0][field] = value
    p = tmp_path/"ledger.dat"
    a.tofile(p)
    with pytest.raises(ValueError,match="Invalid parcel"):
        list(slices(p,100))


def test_same_results_as_chronological_ledger():
    rows = receipts()
    rows["good"] = np.arange(len(rows))%2
    n,m = 13,2
    links = np.ones((n,n),dtype=bool)
    masks = {k:np.zeros((m,n),bool) for k in TASKS}
    own = np.ones((50,2))
    ref = classify(route_records(rows),451,500,dict(own=own),n,links,links,m)
    for g in range(2):
        subset = rows[rows["good"]==g]
        result = physical(subset,n,links,links,own[:,g],masks,g)
        for k,r in zip(("all","early","late"),result,strict=True):
            assert dict(good=g,**r) == ref[k][g]
        a = sales(subset,n)
        counts, joint = paired(a,a,subset,n,np.zeros(len(rows),dtype=np.uint8))
        for key in counts:
            assert counts[key]["sales"] == 0
            assert joint[key]["counts"]["shared"]["count"] == 0


def ledger():
    stock = np.array([[3.,0.],[0.,5.]])
    archive = BytesIO()
    archive.write(pack("<4s5I",b"DCH2",2,2,1,3,4))
    items = np.array([[0.,1.],[2.,0.]])
    for tick in range(1,5):
        row = domestic(stock if tick < 3 else items, OPEN if tick==1 else MADE, 0)[1]
        archive.write(pack("<II",tick,len(row)))
        archive.write(row.tobytes())
        archive.write(stock.tobytes())
    return archive,stock,items


def test_reopen_discards_old_parcels_without_changing_late_output():
    archive,stock,items = ledger()
    short = BytesIO()
    reopen(archive,short.write,stock,0,3,4)
    short.seek(0)
    assert short.read(24) == pack("<4s5I",b"DCH2",2,2,3,3,4)
    assert short.read(8) == pack("<II",3,4)
    assert short.read(2*EVENT.itemsize) == domestic(stock,OPEN,-1)[1].tobytes()
    assert short.read(2*EVENT.itemsize) == domestic(items,MADE,0)[1].tobytes()
    assert short.read(32) == stock.tobytes()
    assert short.read() == archive.getvalue()[-(8+2*EVENT.itemsize+32):]
    for f in (archive,short):
        np.testing.assert_array_equal(production(f,2,2,3,3,4),[items,items])


@pytest.mark.parametrize("case", ("inventory","incomplete","more","cycle","parameter"))
def test_reject_ambiguous_restart(case):
    archive,stock,_ = ledger()
    raw = archive.getvalue()
    if case=="inventory":
        stock[0,0] += 1.e-10
    elif case=="incomplete":
        archive = BytesIO(raw[:-1])
    elif case=="more":
        archive = BytesIO(raw+b"x")
    elif case=="cycle":
        archive = BytesIO(raw[:24]+pack("<I",2)+raw[28:])
    else:
        archive = BytesIO(raw[:8]+pack("<I",8)+raw[12:])
    with pytest.raises(ValueError):
        reopen(archive,BytesIO().write,stock,0,3,4)


def test_opening_sensitivity_reports_only_not_overwrites():
    a = {k:[{"small":dict(outside=1., production=2., traced=1.)}] for k in ("fifo","lifo")}
    b = deepcopy(a)
    b["fifo"][0]["small"].update(outside=0., traced=1.-1.e-13)
    audit = compare_supply(a,b)
    assert audit["changed"] == 2 and audit["cells"] == 6
    assert audit["largest"]["members"]["c300"] == 1.
    assert 0. < audit["largest"]["units"]["absolute"] < 1.e-12
    b["lifo"][0]["small"]["production"] += 1.e-13
    with pytest.raises(ValueError,match="Different production"):
        compare_supply(a,b)


def test_sorted_json_does_not_change_opening_examples_or_tied_maximum():
    import json

    earlier = {b:[{k:dict(outside=3., both=2., direct_only=1., traced=5.)
                      for k in ("middle","all")}] for b in ("fifo","lifo")}
    later = deepcopy(earlier)
    for book in later.values():
        for group in book[0].values():
            group.update(both=1., direct_only=2., traced=5.1)
    audit = compare_supply(earlier,later)
    assert audit["changed"] == 12 and len(audit["examples"]) == 5
    assert audit["largest"]["members"]["variable"] == "both"
    saved = json.loads(json.dumps([earlier,later],sort_keys=True))
    assert audit == compare_supply(*saved)

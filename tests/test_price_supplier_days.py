from copy import deepcopy

import numpy as np
import pytest

from scripts import price_supplier_days as p
from scripts.price_chain_events import DETAIL


ENDS = np.arange(1, 51)*100


def examples(shift=0):
    a = np.zeros(4, dtype=DETAIL)
    a["good"] = 0
    a["qty"] = [5., 7., .75, .25]
    a["birth"] = 451+shift
    a["tick"] = 459+shift
    a["length"] = [2,3,4,4]
    a["first"] = np.array([3,103,207,207])+100*shift
    a["second"] = np.array([0,151,511,511])+100*shift
    a["route"][:, :4] = [[3,5,0,0],[4,5,1,0],[2,5,4,1],[2,5,4,1]]
    return a


def test_separate_supplier_routes_and_date_by_actual_transfer():
    z = p.channels(examples(),0,451,ENDS,10)
    for k,item in {"own":(53,1,5), "direct":(54,2,7),"onward":(52,4,1),
                   "received":(5,4,1),"delivered":(5,32,1)}.items():
        assert tuple(a.tolist()[0] for a in z[k]) == item
    assert p.pair_keys(0, z["onward"][0], 10).tolist() == [25]


@pytest.mark.parametrize("bad", ["missing", "internal", "self", "future", "different"])
def test_malformed_parcels_rejected(bad):
    a = examples()
    if bad == "missing":
        a["first"][2] = 0
    if bad == "internal":
        a["length"][0] = 1
    if bad == "self":
        a["route"][0,0] = a["route"][0,1]
    if bad == "future":
        a["first"][0] = 1101
    if bad == "different":
        a["good"][0] = 1
    with pytest.raises(ValueError):
        p.channels(a,0,451,ENDS,10)


def test_all_nonempty_paths_are_countable_when_one_class_is_empty():
    a = examples()[:2]
    z = p.channels(a,0,451,ENDS,10)
    assert all(len(z[k][0]) == 0 for k in ("onward","received","delivered"))
    assert z["direct"][0].tolist() == [54]


def test_shorter_channels_keep_only_first_period_links(tmp_path):
    z = [p.channels(examples(i),0,451+i,ENDS,10) for i in (0,25)]
    for late in (False,True):
        for i,path in enumerate(p.files(tmp_path,0,late)):
            v = deepcopy(z)
            if i:
                v[0]["onward"][1][:] = 2
            np.savez(path, **p.reduce_days(v,np.array([54]) if late else None))
    assert p.risk_sets(tmp_path,1)[0].tolist() == [52]
    r = p.assignments(tmp_path,0,"joint")
    assert len(r) == 4 and "own" not in r[1]
    assert r[2]["own"][0].size == 0 and r[2]["direct"][0].tolist() == [54]
    assert p.qualified(r[0]["onward"],1).size == 0
    assert p.qualified(r[1]["onward"],1).tolist() == [52]


def test_invalid_day_cache_is_not_replayed(tmp_path):
    z = [p.channels(examples(i),0,451+i,ENDS,10) for i in (0,25)]
    v = p.reduce_days(z)
    v["0_onward_mask"][0] = 1<<25
    np.savez(tmp_path/"f.npz", **v)
    with pytest.raises(ValueError):
        p.read_days(tmp_path/"f.npz",False)

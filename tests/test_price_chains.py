from types import SimpleNamespace
import numpy as np
import pytest

from scripts.price_chain_events import (PATH, UNKNOWN, RETURN, LONG, PAYMENT, DIRECT,
                                        OPEN, MADE, USE, STORE, DIRECT_USE, PAY, events, settlements)
from scripts.price_chain_routes import diversity, good_routes
from scripts.observe_price_chains import classify
from scripts.trace_inventory_circulation import TRADE


def routes(edges, g=0, tick=5):
    rows = np.zeros(len(edges),dtype=PATH)
    rows["route"] = np.uint16(65535)
    rows["good"] = g
    rows["tick"] = tick
    rows["birth"] = 1
    for row,path in zip(rows,edges,strict=True):
        row["qty"] = 1.
        row["second"] = path[1]+1 if len(path)>2 else 0
        row["penultimate"] = (path[-2]+100 if len(path)>4 else row["second"])
        row["latest"] = 1000
        row["length"] = len(path)
        row["route"][:len(path)] = path
    return rows


def system():
    # 12 farms, 4 collectors, 2 wholesale, 4 retail, 12 households.
    return [[3*a+farmer,12+a,16+b,18+c,22+3*c+buyer]
            for a in range(4) for farmer in range(3) for b in range(2)
            for c in range(4) for buyer in range(3) if a//2==b and c//2==b]


def view(lots,n=40,**kwargs):
    no = np.zeros((n,n),dtype=bool)
    return good_routes(lots,n,no,no,0.,**kwargs)


def test_one_physical_chain_not_four_transactions():
    x = routes(system())
    r,h = view(x,save=True)
    s = r["strict"]
    assert s["people"]==dict(collector=4,distributor=4,wholesaler=2,combined=0)
    assert r["total"]==r["three_plus"]==s["full"]==s["full_no_payment"]==len(x)
    assert r["legs"]==4*len(x)
    assert r["mixed_split"]==s["full_mixed_split"]==len(x)
    assert r["origin"]["top_reach"]==6
    assert r["origin"]["not_linked"]==len(x)
    assert r["origin"]["effective"]==12
    x["pay"][0] = 2
    x["flags"][0] = PAYMENT
    b,_ = view(x,previous=h)
    assert b["strict"]["stable_full_edges"]==len(x)
    assert b["strict"]["full_no_relay_payment"]==len(x)-1
    x["route"][:,2] += 18
    b,_ = view(x,previous=h)
    assert b["strict"]["stable_ends"]==len(x)
    assert b["strict"]["stable_full"]==b["strict"]["stable_full_edges"]==0


def test_repeated_trades_are_not_repeated_suppliers():
    r,_ = view(routes([[0,1,2,3]]*50))
    assert r["strict"]["converge_diverge"]==0
    assert diversity(np.array([1]*3),np.array([2,2,3]),np.array([3,5,8]),5)[1]==2
    many = routes(system())
    many["qty"][many["route"][:,0]%3==0] = 200
    r,_ = view(many)
    assert r["strict"]["collector"]==r["loose"]["collector"]==0
    assert r["strict"]["distributor"]==r["total"]


def test_short_and_integrated_shapes():
    r,_ = view(routes([[a,3,4,c] for a in range(3) for c in range(5,8)]))
    assert r["strict"]["short"]==9 and r["strict"]["full"]==0
    r,_ = view(routes([[a,3,c] for a in range(3) for c in range(5,8)]))
    assert r["strict"]["combined"]==9 and r["strict"]["short"]==0


def test_two_products_do_not_make_a_whole():
    a,b = routes(system(),0,1),routes(system(),1,2)
    a["route"][:,4] = 34
    b["route"][:,0] = 35
    no = np.zeros((40,40),bool)
    result = classify(np.concatenate([a,b]),1,2,{"own":np.zeros((2,3))},40,no,no,3)
    for k in result.values():
        assert all(g["strict"]["full"]==0 for g in k)
        assert k[2]["traced"]==0
    assert result["all"][0]["strict"]["collector"]>0
    assert result["all"][1]["strict"]["distributor"]>0


def test_origins_coverage_and_no_extrapolation():
    lots = routes([[0],[2,1],[3,4,3],[2,0],[1,2],[4,2,1]])
    lots["flags"] = [0,UNKNOWN,RETURN,LONG,DIRECT,PAYMENT]
    lots["pay"][-1] = 1
    met = np.zeros((5,5),bool)
    met[1,2] = True
    seen = met.copy()
    seen[4,1] = True
    r,_ = good_routes(lots,5,seen,met,5.)
    assert r["total"]==11 and r["unknown"]==r["loop"]==r["unresolved_long"]==1
    assert r["traced"]==2 and r["own_shelf"]==r["one"]==r["direct"]==1
    assert r["any_payment"]==1 and r["relay_payment"]==0
    assert r["origin"]["not_linked"]==0 and r["origin"]["direct_outside"]==1
    with pytest.raises(ValueError,match="direct transfer"):
        view(lots)


def test_one_actual_payment_and_inventory_barter():
    t = np.zeros(2,dtype=TRADE)
    t["actor"],t["peer"],t["x"],t["y"] = 1,2,3,4
    t["inventory"] = [False,True]
    keys,rows = settlements(t)
    assert keys.tolist()==[7,7,9,9]
    assert rows["kind"].tolist()==[DIRECT_USE,PAY,STORE,STORE]
    assert rows["source"].tolist()==[2,1,2,1]
    with pytest.raises(ValueError):
        settlements(t[::-1])


def test_serial_use_earlier_receipt_and_phases():
    # 0 eats one, buys one directly, gives one, produces trained, trades to
    # inventory, then leisure. Agent 1 first sees both incoming payments.
    cfg = SimpleNamespace(legacy_extra_demand_round=False,basic_round_elastic=True,
                        experimental_consumption_rule="baseline",small_needs_increase=1.05,
                        cycle_time_budget=20., storage_spoilage_rates=lambda: np.array([.1,.1]))
    stock = np.array([[0.,2.],[5.,0.]])
    z = np.zeros((2,2),np.float32)
    s = SimpleNamespace(base_need=z+1,needs_level=np.ones(2,np.float32),
                        market=SimpleNamespace(previous_elastic_need=np.ones(2,np.float32)),
                        need=z.copy(),talent_mask=np.array([[0,1],[0,0]]),
                        stock=np.array([[3.,2.],[2.,1.]]),spoilage=z.copy(),stock_limit=z+20,
                        produced_this_period=np.array([[2.,3.],[0.,0.]],np.float32))
    t = np.zeros(2,dtype=TRADE)
    t["actor"],t["peer"],t["x"],t["y"] = 0,1,0,1
    t["inventory"] = [False,True]
    for k in ["x_net","x_gross","y_net","y_gross"]:
        t[k] = 1
    rows,sums = events(cfg,stock,z+1,s,t,True)
    assert rows["kind"].tolist()==[OPEN,OPEN,USE,DIRECT_USE,PAY,MADE,STORE,STORE,MADE,USE,USE]
    assert rows["good"][5]==1 and rows["good"][8]==0
    np.testing.assert_array_equal(sums["stock"],[1.,2.])
    np.testing.assert_array_equal(sums["direct"],[1.,0.])
    np.testing.assert_array_equal(sums["own"],[0.,0.])
    s.stock[0,0]+=1
    with pytest.raises(ValueError,match="Stock source"):
        events(cfg,stock,z+1,s,t,True)


def test_independence_preserves_product_length_and_payment_mix():
    from scripts.price_chain_routes import coincidence
    flags = {k:np.array([True,False,True,False,False,True]) for k in ("collector","distributor","wholesaler")}
    c = coincidence(np.array([4,4,4,4,3,3]),np.array([False,False,True,True,False,False]),
                    np.array([3.,1.,1.,1.,1.,1.]),flags)
    assert c["independent_ends"]==4*.75**2+1.
    assert c["independent_full"]==4*.75**3+.25
    r,h = view(routes(system()),save=True)
    b,_ = view(routes(system()),previous=h)
    assert b["strict"]["prior_full"]==r["total"]==b["strict"]["independent_full"]


def test_product_group_weights_once_at_consumption():
    from scripts.price_chain_summary import reduce_goods
    a,_ = view(routes(system()))
    b,_ = view(routes([[0,1,2]]*len(system())))
    g = reduce_goods([a,b])
    assert g["routes"]["legs"]==3
    assert g["strict"]["full"]==.5
    assert g["strict"]["full_of_eligible"]==1
    assert g["strict"]["products_full"]==1


def test_agent_specialization_does_not_imply_mixing():
    a = routes(system())
    a["second"] = np.arange(1,len(a)+1)
    a["penultimate"] = a["second"]+100
    r,_ = view(a)
    assert r["strict"]["full"]==len(a) and r["mixed_split"]==0
    a["penultimate"] = a["second"]
    with pytest.raises(ValueError,match="chronology"):
        view(a)


def test_forecast_does_not_count_goods_that_left_before_the_split():
    from scripts.observe_price_chains import trade_mix
    n = 40
    a,b,c = (routes(system(),tick=i) for i in [1,2,2])
    c["birth"]=2
    no = np.zeros((n,n),bool)
    ties = trade_mix(np.array([1,0,1]),np.array([0,1,2]),np.ones(3),n)
    assert ties["partners"][1]==2 and ties["effective"][1]==9/5
    future = np.ones((2,n))
    future[1,12:16] = 3.
    result = classify(np.concatenate([a,b,c]),1,2,{"own":np.zeros((2,1))},n,no,no,1,
                      {"living":future},ties)
    assert result["late"][0]["strict"]["prior_full"]==len(b)*2
    assert result["late"][0]["strict"]["fresh_full"]==len(c)
    assert result["career"]["collector"]["n"]==4
    assert result["career"]["collector"]["living_later"]["mean"]==3.
    assert result["career"]["collector"]["living_early"]["rank"]==.5


def test_outward_channels_can_coexist_with_retail():
    from scripts.price_chain_channels import onward
    combined = routes(system())
    minor = routes([[0,12,30]]*200)
    x = np.concatenate((combined,minor))
    no = np.zeros((40,40),bool)
    result = onward(x,40,no,no)
    base,_ = view(x)
    assert result["strict"]["full"]==len(combined)>base["strict"]["full"]
    assert result["reach"]["id"]==0 and result["reach"]["effective"]<2.
    assert result["reach"]["reached"]==7


def test_floors_are_checked_against_possible_allocations():
    from scripts.price_chain_channels import accounts
    doc = dict(threshold=[[7.],[4.],[1.],[0.]],source=[5.],consumed=[8.])
    parcels = [np.array([[8.],[6.],[3.],[1.]])]
    totals = dict(own=np.array([2.]),received=np.array([8.]))
    assert accounts(doc,parcels,totals)["shares"]==[.7,.5,.1,0.]
    doc["source"] = [7.]
    with pytest.raises(ValueError,match="Overclaimed"):
        accounts(doc,parcels,totals)

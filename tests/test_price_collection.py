import json
from pathlib import Path
import struct
import tempfile

import numpy as np
import pytest

from scripts.price_chain_combined import Channels, compare
from scripts.price_chain_events import PATH, PAYMENT, UNKNOWN, RETURN
from scripts.price_chain_channels import onward
from scripts.price_collection import farm_routes
from scripts.price_distribution_report import summary, COLLECTION


def build(routes):
    data = np.zeros(len(routes),dtype=PATH)
    data["route"].fill(65535)
    for r,path in zip(data,routes,strict=True):
        r["qty"] = 1.
        r["tick"] = 2
        r["birth"] = 1
        r["length"] = len(path)
        r["route"][:len(path)] = path
        if len(path)>2:
            r["second"] = path[1]*40+path[2]+1
        r["latest"] = 5000
        if len(path)>3:
            r["penultimate"] = r["second"] if len(path)==4 else 2000+path[-3]*40+path[-2]
    return data


def milk():
    # 6 producers -> 2 collectors -> 1 wholesaler -> 2 shops -> 6 homes.
    return [[f,6+f//3,8,9+k//3,11+k] for f in range(6) for k in range(6)]


def read(data):
    no = np.zeros((40,40),bool)
    fields = onward(data,40,no,no)["collection"]
    assert fields.keys()>=set(COLLECTION)
    return fields


def test_a_wholesale_step_distinct_from_collection():
    data = build(milk())
    data["flags"][0] = PAYMENT
    a = read(data)
    assert a["collector_trade_joint"]==a["collector_trade_batch"]==36.
    assert a["farm_hub"]==a["farm_overlap"]==a["collector_hub_retail"]==0.
    assert a["collector_trade_no_pay"]==35.
    assert a["farm_any"]==36.
    assert a["collector_trade_joint_example"]["path"]==milk()[0]
    assert a["collector_trade_joint_example"]["divided"]


def test_local_opportunity_is_not_a_completed_collection():
    from scripts.price_collection import availability, opening_links

    links = np.full((40,5),-1)
    links[6] = [0,1,2,2,6]
    links[7] = [3,4,4,4,7]
    links[30] = [0,1,5,30,-1]
    opened = opening_links(links)
    a = availability(build(milk()),40,opened)
    assert a["slots"]==8 and a["origins"]==6
    assert a["opportunity"]==a["opportunity_eff"]==2
    assert a["arrived"]["any"]==a["forward"]["effective"]==2
    assert a["arrived"]["available"]==a["sent"]["available"]==1
    assert a["forward"]["eff_weight"]==36.
    b = availability(build([[0,6],[1,6],[2,6]]),40,opened)
    assert b["arrived"]["effective"]==1 and not b["sent"]["three"]


def test_fresh_output_cannot_come_from_the_classification_period():
    from scripts.price_chain_people import earlier_groups, follow

    a = build(milk())
    old = a.copy()
    old["tick"] = 3
    old["qty"] = 100
    new = a.copy()
    new["birth"] = new["tick"] = 3
    prior = np.zeros((2,20))
    prior[0,6:8] = 10
    prior[1,9:11] = 20
    network = dict(partners=prior[0],effective=prior[0])
    groups = earlier_groups(dict(living=prior),network)
    mixed = np.concatenate((a,old,new,old))
    result = follow(mixed,20,2,groups)
    assert result["onward"]["total"]==result["onward"]["living_top"]==36.
    assert result["onward"]["again"]==result["onward"]["leader"]==36.
    assert result["onward"]["effective"]==2
    assert result["last_relay"]["living_top"]==result["consumer"]["living_top"]==0.
    assert result["consumer"]["participants"]==6
    assert result["consumer"]["total"]==36.


def test_unequal_intake_requires_the_separate_looser_threshold():
    x = build(milk())
    x["qty"][x["route"][:,0]>=3] = 1.5
    no = np.zeros((40,40),bool)
    a = onward(x,40,no,no)
    assert a["collection"]["collector_trade_joint"]==0.
    assert a["relaxed"]["collector_trade_joint"]==45.


def test_next_wholesaler_can_source_from_one_collector_and_another_trader():
    x = build(milk())
    # One upstream trader only buys from one farm; he is not a collector.
    x["route"][x["route"][:,0]>=3,0] = 4
    a = read(x)
    assert a["collector_trade_joint"]==0.
    assert a["collector_wholesale"]==a["collector_wholesale_batch"]==18.


def test_wholesaler_receives_both_direct_and_collected_lots():
    a = read(build([[f,6,8,9+k,20+k] for f in range(3) for k in range(2)]+
                   [[3+f,8,9+k,20+k] for f in range(3) for k in range(2)]))
    assert a["dual_source"]==12.
    assert a["dual_direct"]==a["dual_via"]==6.
    assert a["collector_trade_joint"]==a["collector_wholesale"]==0.


def test_hub_can_retail_without_downstream_wholesaler():
    a = read(build([[farm,6+farm//3,8,11+buyer] for farm in range(6) for buyer in range(6)]))
    assert a["collector_hub"]==a["collector_hub_retail"]==36.
    assert a["collector_trade"]==a["collector_hub_onward"]==a["farm_hub"]==0.


def test_wholesaler_collecting_directly_from_farms():
    a = read(build([[farm,8,9+buyer//3,11+buyer] for farm in range(6) for buyer in range(6)]))
    assert a["farm_hub"]==a["farm_hub_batch"]==a["farm_any"]==36.
    assert a["collector_trade"]==a["collector_trade_joint"]==a["collector_hub"]==0.


def test_long_path_or_single_large_producer_is_not_collection():
    assert read(build([[0,6,8,9,11]]*30))["farm_any"]==0.
    x = build(milk())
    x["qty"][x["route"][:,0]%3==0] = 100
    assert read(x)["collector_trade"]==0.
    x["flags"][::2] = UNKNOWN
    x["flags"][1::2] = RETURN
    a = read(x)
    assert not any(a.values())
    with pytest.raises(ValueError,match="onward"):
        farm_routes(build([[0,1,2]]),4,np.ones(4,bool),None,None)


def test_empty_marginal_does_not_count_and_two_observers_match():
    x = build(milk())
    x["flags"][x["route"][:,0]>=3] = UNKNOWN
    assert not read(x)["collector_trade"]
    no = np.zeros((40,40),bool)
    bridge = Channels(None)
    bridge.consume("fifo",x,{"own":np.zeros((2,1))},no,no,
                   [{"traced":18.,"two":0.,"three_plus":18.}])
    assert np.array_equal(bridge.volume[0].ravel(),[36.,36.,36.,36.])
    with pytest.raises(ValueError,match="Duplicate"):
        bridge.consume("fifo",x,{},no,no,[])
    with pytest.raises(AssertionError):
        bridge.consume("lifo",x,{},no,no,[{"traced":36.,"two":0.,"three_plus":18.}])


def test_costs_of_one_pooled_shipment_are_allocated_not_duplicated():
    from scripts.price_chain_events import DETAIL
    from scripts.price_collection import handling, delivery_costs

    assert DETAIL.itemsize==96 and PATH.itemsize==60
    x = np.zeros(3,dtype=DETAIL)
    x["first"] = [1,2,2]
    x["second"] = 3
    x["length"] = 5
    x["first_net"] = 8.
    x["second_gross"] = 16.
    x["second_yield"] = .75
    x["qty"] = [5.,2.5,2.5]
    x["retained"] = .5
    z = handling(x,np.ones(3,bool))["pooled"]
    assert z["load_sum"]==16 and z["load_net"]==12
    assert z["firsts"]==2 and z["opportunities"]==1 and z["larger"]==10
    assert z["origin"]==20 and z["cost_sum"]==2.5
    assert delivery_costs(x)["long"]==dict(net=10.,source=20.)
    x["second"][0] = 1
    with pytest.raises(ValueError,match="chronology"):
        handling(x,np.ones(3,bool))
    x["retained"][1] = 0.
    with pytest.raises(ValueError,match="origin"):
        delivery_costs(x)


def test_mechanism_comparison_rejects_mismatched_paths_and_missing_conventions():
    sample = dict(population=3000,policy="trial",sample=61,end=80,group="all",seed=3,order="fifo")
    with pytest.raises(ValueError,match="Missing"):
        summary([sample,sample])
    with pytest.raises(ValueError,match="Incompatible"):
        summary([sample,dict(sample,order="lifo",extra=1)])
    with pytest.raises(ValueError,match="Different channel"):
        compare(dict(fifo=[{"a":1}]),dict(fifo=[{"a":0}]),secondary=True)
    env = {"scripts":{"x":1},"decision":{"x":2}}
    compare(env,dict(env,scripts={"x":4}))
    with pytest.raises(ValueError,match="reference"):
        compare(env,dict(env,decision={"x":1}))


def test_html_report_rejects_missing_relationship_fields(tmp_path):
    from scripts.price_distribution_page import page

    source = tmp_path/"source.json"
    source.write_text(json.dumps({"detail":[{"group":"all"}]}))
    with pytest.raises(ValueError,match="not_linked"):
        page(source)


def test_same_goods_change_separately_from_volume_mix():
    from scripts.compare_price_chains import decompose

    z = decompose([1,3],[2,2],[.2,.7],[.3,.75])
    assert z["change"]==pytest.approx(z["within"]+z["mix"])
    assert z["change"]<0 and z["higher"]==2 and z["within"]>0
    r = decompose([2,2],[1,3],[.3,.75],[.2,.7])
    for k in ("within","mix","change"):
        assert z[k]==pytest.approx(-r[k])
    with pytest.raises(ValueError,match="Missing"):
        decompose([0,2],[1,3],[None,.8],[.2,.7])


def test_missing_load_does_not_count_as_zero_loss_or_one_valid_book():
    a = dict(population=3000,policy="trial",sample=61,end=80,group="all",seed=3,
             order="fifo",positions_pooled=0,tce_pooled=None)
    z, = summary([a,dict(a,order="lifo",positions_pooled=2,tce_pooled=.05)])
    assert z["positions_pooled"]==1. and z["tce_pooled"] is None


def test_page_contains_only_paired_windows_if_audited_data_is_available(tmp_path):
    from scripts.price_distribution_page import page

    ref = Path("experiment_results/price_distribution_validation.json")
    if not ref.is_file():
        pytest.skip("Optional archived evidence absent")
    raw = json.loads(ref.read_bytes())
    assert "{{DATA}}" not in page(ref)
    raw["detail"].pop()
    fragment = tmp_path/"incomplete.json"
    fragment.write_text(json.dumps(raw))
    with pytest.raises(ValueError,match="Incomplete paired"):
        page(fragment)


def test_same_production_different_net_trade_and_lagged_selection():
    from scripts.price_trade_income import interval, FIELDS

    a = {k:np.full(20,25.) for k in FIELDS}
    a["net_transfers"] = np.arange(20)-12.
    a["income"] = a["production"]+a["net_transfers"]-1.
    a["spending"] = a["income"]-.5
    a["living"] = a["spending"]/2
    prev = {k:v[::-1] for k,v in a.items()}
    z = interval(a,prev)
    diff = z["current"]["living"]["differences"]
    assert diff["production"]==diff["stored"]==diff["balance_residual"]==0.
    assert diff["income"]==diff["net_transfers"]==18.
    assert z["lagged"]["living"]["differences"]["income"]== -18.
    assert z["associations"]["living"]["production"] is None


def test_extended_record_projection_retains_route_totals_and_exact_layout():
    from scripts.price_chain_events import DETAIL, route_records

    a = np.zeros(601,dtype=DETAIL)
    a["qty"] = np.geomspace(.0001,1e9,len(a))
    a["second"] = np.arange(len(a))
    b = route_records(a)
    assert b.dtype==PATH and b.strides==(60,) and b["qty"].strides==(60,)
    for k in PATH.names:
        np.testing.assert_array_equal(a[k],b[k])
    assert not len(route_records(a[:0]))


def test_fleeting_purchases_do_not_raise_typical_consumption():
    from scripts.price_consumption_history import check_pair, time_statistics

    living = np.full((100,10),2.)
    a = dict(mean=living,fixed=np.ones_like(living),shortfall=np.zeros_like(living))
    left = time_statistics(a)
    living[:] = 1.
    living[0] = 201.
    a["shortfall"][4:10] = .25
    a["shortfall"][46:49] = .5
    right = time_statistics(a)
    z = check_pair(left,right)
    assert z["arithmetic"]["higher"]==z["median"]["lower"]==1.
    assert z["median"]["higher_arithmetic_but_lower_here"]==1.
    assert z["log_equivalent"]["lower"]==z["trimmed_1"]["lower"]==1.
    assert z["long_deep"]["right"]["mean"]==6.


@pytest.mark.skipif(not all(Path("tmp",name).exists() for name in ("price_chain.exe","price_bound.exe")),
                    reason="Standalone Rust observers must be built first")
def test_written_material_stream_agrees_with_both_rust_books_and_bounds(tmp_path):
    from scripts.price_chain_events import EVENT, DETAIL, Recorder
    from scripts.acceptance_history import digest

    ev = [(a,a,0,1,10.,10.) for a in range(3)] + [(a,3,0,4,10.,8.) for a in range(3)]
    ev.extend([(3,4,0,4,24.,18.), (4,5,0,4,18.,12.), (5,6,0,5,9.,7.5),(5,7,0,5,3.,2.5)])
    rows = np.array(ev,dtype=EVENT)
    zeros = np.zeros((8,1))
    no = np.zeros((8,8),bool)
    stats = dict(own=np.zeros(1),production=np.array([30.]),received=np.array([10.]),
                 spoiled=np.zeros(1))
    exe = Path("tmp/price_chain.exe")
    with tempfile.TemporaryFile(dir=tmp_path) as f:
        observer = Channels(f)
        observer.before(np.full((8,3),-1))
        record = Recorder(exe,tmp_path,zeros,1,1,1,archive=f)
        record.write(struct.pack("<II",1,len(rows)))
        record.write(rows.tobytes())
        record.write(zeros.tobytes())
        record.rows.append(stats)
        books,counts = record.close()
        for book,label,path in zip(books,("fifo","lifo"),record.paths,strict=True):
            assert book["lifo"]==(label=="lifo")
            lots = np.fromfile(path,dtype=DETAIL)
            observer.consume(label,lots,counts,no,no,[dict(traced=10.,two=0.,three_plus=10.)])
            assert observer.splits[label][0]["costs"]["long"]["source"]==pytest.approx(30.)
        source = dict(ledger=digest(exe),source="mock",dimensions=[8,1,3],first=1,sample=1,end=1,
                      settled=7,checkpoint="mock",binary="mock")
        out = observer.finish(Path("tmp/price_bound.exe"),source)
    assert out["bounds"]["shares"]==pytest.approx([1.,1.,1.,1.])
    assert out["fifo"][0]["costs"]["pooled"]["opportunities"]==1


def test_repeated_farm_link_is_not_repeated_stock():
    from scripts.price_chain_repeats import two_periods

    a = build(milk())
    fresh = a.copy()
    fresh["birth"] = 3
    fresh["tick"] = 4
    old = fresh.copy()
    old["birth"] = 1
    old["qty"] = 50
    result = two_periods(np.concatenate((a, fresh, old)), 40, 1, 2, 4)
    r = result["strict"]["collector_wholesale"]
    assert result["late"] == 36 and result["late_all"] == 36*51
    assert r["matched_triad"] == r["matched_link"] == r["matched_first"] == 36
    assert r["matched_link_pooled"] == 36
    assert r["repeated_shipments"] == r["shipments"] == 2
    assert r["regular_links"] == 2 and r["regular_senders"] == 2
    assert r["expected_link"] == 36
    fresh["route"][:,0] += 20
    r = two_periods(np.concatenate((a, fresh)),40,1,2,4)["strict"]["collector_wholesale"]
    assert r["matched_triad"] == 0 and r["matched_link"] == 36
    fresh["route"][:,2] = 38
    r = two_periods(np.concatenate((a, fresh)),40,1,2,4)["strict"]["collector_wholesale"]
    assert r["matched_link"] == r["matched_both"] == 0 and r["matched_first"] == 36


def test_recurrence_of_an_unspecialized_link_is_not_repeated_collection():
    from scripts.price_chain_repeats import two_periods, same_mix

    before = build(milk())
    before["route"][:,0] = 0
    after = build(milk())
    after["birth"] = after["tick"] = 3
    result = two_periods(np.concatenate((before, after)),40,1,2,4)
    r = result["strict"]["collector_wholesale"]
    assert r["established_link"] == r["late"] == 36
    assert r["matched_link"] == r["early"] == r["expected_link"] == 0.
    # Within each product, only the matching depth/payment cell enters the rate.
    assert same_mix(np.array([1., 3., 90.]), np.array([4, 4, 5]),
                    np.array([True, False, False]), np.array([True, False, True])) == .25


def test_repeated_assembly_by_wholesaler_can_skip_separate_collector():
    from scripts.price_chain_repeats import two_periods

    before = build([[origin, 4, store, 8] for origin in range(3) for store in (5, 6)])
    fresh = before.copy()
    fresh["birth"] = fresh["tick"] = 3
    one = two_periods(np.concatenate((before, fresh)),40,1,2,4)
    assert one["strict"]["farm_hub"]["matched_link"] == 6.
    assert one["strict"]["collector_wholesale"]["late"] == 0.
    with pytest.raises(ValueError):
        two_periods(before,40,1,3,4)
    absent = two_periods(build([[0,1]]),40,1,2,4)
    assert absent["strict"]["farm_hub"]["expected_link"] == 0.


def test_two_books_must_recognize_the_same_sale_not_only_the_same_dyad():
    from scripts.price_chain_events import DETAIL
    from scripts.price_chain_repeats import overlap, witnesses, witness_path
    from scripts.price_distribution_report import recurrence
    from scripts.price_chain_repeats import two_periods

    base = build(milk())
    fresh = base.copy()
    fresh["birth"] = fresh["tick"] = 3
    combined = np.concatenate((base, fresh))
    lots = np.zeros(len(combined), dtype=DETAIL)
    for k in PATH.names:
        lots[k] = combined[k]
    lots["second_gross"] = 40.
    lots["second_yield"] = .9
    lots["first"] = 1
    lots["second"][len(base):] += 500
    key = "collector_wholesale"
    x = witnesses(lots, 40, 1, 2)[key]
    info, selected = overlap(x, x)
    assert info["sales"] == info["pooled_repeat"] == 2
    ex = witness_path(lots, 40, 1, 2, selected, key)
    assert ex["origins"]["count"] == 3 and ex["supplies"]["effective"] == 3.
    assert ex["customers"]["effective"] == 1.
    assert ex["via_sources"]["effective"] == ex["via_receivers"]["effective"] == 2.
    assert ex["used"] == 18. and ex["net"] == 36.
    r = two_periods(lots, 40, 1, 2, 4)
    detail = recurrence([{"repeat": r}])
    assert detail["repeat_strict_collector_wholesale_matched_share"] == 1.
    assert detail["repeat_strict_farm_hub_matched_share"] == 0.
    assert detail["repeat_strict_farm_hub_matched_link"] is None
    y = {**x, "ids": x["ids"]+1}
    assert overlap(x, y)[0]["sales"] == 0
    with pytest.raises(ValueError, match="disagree"):
        overlap(x, {**x, "net": x["net"]+1.})
    with pytest.raises(ValueError, match="Incomplete"):
        recurrence([{"repeat": r}, {}])


@pytest.mark.parametrize("splits",[2,3,5])
def test_lower_bound_partitions_preserve_timing_and_uneven_product_groups(tmp_path, splits):
    from scripts.price_chain_repeats import bounded_accounts, partition
    from scripts.price_chain_events import EVENT

    n, m = 5, 5
    stock = np.zeros((n,m))
    with tempfile.TemporaryFile(dir=tmp_path) as f:
        f.write(struct.pack("<4s5I", b"DCH2", n, m, 1, 2, 3))
        for tick in range(1,4):
            events = []
            for g in (4,1,3,0):
                size = (g+1)*1.25
                if tick == 1:
                    events.extend([(0,0,g,1,size,size), (0,1,g,4,size,.8*size)])
                    stock[1,g] = .8*size
                elif tick == 2:
                    events.append((1,2,g,6,.8*size,.7*size))
                    stock[1,g] = 0.
                    stock[2,g] = .7*size
                else:
                    events.extend([(2,3,g,5,.3*size,.2*size),(2,2,g,2,.4*size,.4*size)])
                    stock[2,g] = 0.
            f.write(struct.pack("<II",tick,len(events)))
            f.write(np.asarray(events,dtype=EVENT).tobytes())
            f.write(stock.tobytes())
        exe = Path("tmp/price_bound.exe")
        original = bounded_accounts(exe,f,tmp_path,1)
        assert original["threshold"][1] == pytest.approx([.75,1.5,0.,3.,3.75])
        assert original == bounded_accounts(exe,f,tmp_path,splits)
        f.seek(0,2)
        f.write(b"x")
        with tempfile.TemporaryFile(dir=tmp_path) as stream:
            with pytest.raises(ValueError,match="Trailing"):
                partition(f,[stream])


def test_tiny_lots_do_not_make_a_hundred_distant_major_customers():
    from scripts.price_chain_repeats import indirect_reach
    n = 120
    buyers = range(5,115)
    data = build([[origin, 4, u] for u in buyers for origin in (0,1)])
    data["qty"][1::2] = .01
    contacts = np.zeros((n,n),bool)
    contacts[0,5] = contacts[6,0] = True
    meetings = np.zeros_like(contacts)
    meetings[7,0] = meetings[0,8] = True
    q = indirect_reach(data,n,contacts,meetings,onward(data,n,contacts,meetings)["reach"])
    assert q["remote"]["above100"] == 2
    assert q["distant_material"]["above100"] == q["distant_major"]["above100"] == 1
    assert q["major"]["top"] == 110 and q["distant_major"]["top"] == 106
    with pytest.raises(ValueError):
        indirect_reach(data,n,contacts,meetings,dict(id=1, share=110.))


def test_pooled_two_cycle_shipments_agree_even_if_the_farms_do_not(tmp_path):
    from scripts.price_chain_events import EVENT, DETAIL, Recorder
    from scripts.price_chain_repeats import Persistence
    from scripts.price_distribution_report import recurrence
    from scripts.acceptance_history import digest

    n = 20
    # Six farms, two collectors, one wholesaler, two shops. Each shop gets
    # the output of a different collector in the two admissible stock books.
    events = [(i,i,0,1,1.,1.) for i in range(6)]
    events.extend((i,6+i//3,0,4,1.,1.) for i in range(6))
    events.extend((i,8,0,4,3.,3.) for i in [6,7])
    events.extend((8,j,0,4,3.,3.) for j in [9,10])
    events.extend((9+i//3,11+i,0,5,1.,1.) for i in range(6))
    rows = np.array(events,dtype=EVENT)
    zeros = np.zeros((n,1))
    no = np.zeros((n,n),bool)
    stats = dict(own=np.zeros(1),production=np.array([6.]),received=np.array([6.]),
                 spoiled=np.zeros(1))
    exe = Path("tmp/price_chain.exe")
    with tempfile.TemporaryFile(dir=tmp_path) as f:
        observer = Persistence(f)
        observer.before(np.full((n,3),-1))
        observer.stratify(dict(living=np.ones((2,n))),
                          dict(partners=np.ones(n), effective=np.ones(n)), 1)
        record = Recorder(exe,tmp_path,zeros,1,1,2,archive=f)
        for t in (1,2):
            record.write(struct.pack("<II",t,len(rows)))
            record.write(rows.tobytes())
            record.write(zeros.tobytes())
            record.rows.append(stats)
        books,counts = record.close()
        for book,label,path in zip(books,("fifo","lifo"),record.paths,strict=True):
            lots = np.fromfile(path,dtype=DETAIL)
            observer.consume(label,lots,counts,no,no,[dict(traced=12.,two=0.,three_plus=12.)])
        source = dict(ledger=digest(exe),source="mock",dimensions=[n,1,3],first=1,sample=1,end=2,
                      settled=16,checkpoint="mock",binary="mock")
        out = observer.finish(Path("tmp/price_bound.exe"),source)
    json.dumps(out,allow_nan=False)
    assert out["bounds"]["shares"] == pytest.approx([1.,1.,1.,1.])
    agree = out["fifo"][0]["consensus"]["collector_wholesale"]
    assert agree["sales"] == agree["union"] == agree["pooled_repeat"] == 2
    assert agree["three_producers"] == agree["other_25_direct"] == 2
    assert "three_producers" in agree["required"]
    counts = out["fifo"][0]["assembly"]["late"]
    assert counts["storage"]["three_producers"] == {"events":2, "net":6.}
    assert counts["immediate"]["two_sellers"]["events"] == 0
    from scripts.price_distribution_report import assembly
    a = assembly(out["fifo"])
    assert a["assembly_all_events_total"] == 32
    assert a["assembly_all_events_three_producers"] == pytest.approx(2/16)
    assert a["assembly_all_net_three_producers"] == pytest.approx(6/24)
    assert a["assembly_payment_events_three_producers"] is None
    with pytest.raises(ValueError):
        assembly([out["fifo"][0], {}])
    assert agree["fifo_path"]["route"][1:3] == agree["lifo_path"]["route"][1:3]
    assert agree["fifo_path"]["route"] != agree["lifo_path"]["route"]
    assert recurrence(out["fifo"])["repeat_strict_collector_wholesale_matched_share"] == 1.


def test_two_shops_can_sell_units_from_one_single_origin(tmp_path):
    from scripts.price_chain_events import EVENT
    from scripts.price_chain_repeats import read_assembly

    # A stock receipt, a payment and a sale for immediate use. Different
    # last suppliers, but all g0 was produced by person zero in the first tick.
    events = [[(0,0,0,1,6.,6.), (0,1,0,4,3.,3.), (0,2,0,6,3.,3.)],
              [(1,3,0,4,3.,3.), (2,3,0,4,3.,3.), (3,4,0,5,6.,5.), (5,5,0,1,1.,1.),
               (5,1,0,4,1.,1.)]]
    levels = [[0.,3.,3.,0.,0.,0.], [0.,1.,0.,0.,0.,0.]]
    with tempfile.TemporaryFile(dir=tmp_path) as f:
        f.write(struct.pack("<4s5I", b"DCH2", 6, 1, 1, 1, 2))
        for tick,(ev,stock) in enumerate(zip(events,levels),1):
            f.write(struct.pack("<II",tick,len(ev)))
            f.write(np.asarray(ev,dtype=EVENT).tobytes())
            f.write(np.asarray(stock,dtype="<f8").tobytes())
        exe = Path("tmp/price_assembly.exe")
        masks, result = read_assembly(exe,f,1,3)
        assert masks.tolist()==[0,0,0,0,13,0]
        used = result[0]["late"]["immediate"]
        assert used["two_sellers"] == dict(events=1, net=5.)
        assert used["two_producers"] == dict(events=0, net=0.)
        with pytest.raises(ValueError,match="Missing"):
            read_assembly(exe,f,1,4)


def test_assembly_funnel_is_computed_before_reweighting_different_products():
    from scripts.price_chain_repeats import passage
    from scripts.price_distribution_report import passage as aggregate

    def profile(rows):
        return dict(breadth=passage(rows,40))
    sample = build(milk())
    fresh = profile(sample)
    item = aggregate([fresh])
    assert [item[f"passage_all_4_effective_{i}"] for i in range(5)] == [6.,2.,1.,2.,6.]
    assert item["passage_all_4_funnel_effective"] == 1.
    assert item["passage_all_3_narrow_people"] is None
    sample["flags"] = PAYMENT
    assert aggregate([profile(sample)])["passage_no_immediate_4_share"] == 0.
    # Neither good has two contracting and two expanding transitions. A
    # misleading cross-product average profile would still look like one.
    a = build([[0,6+i//3,8,9+i//3,11+i] for i in range(6)])
    b = build([[i,6+i//3,8,9+i//3,11] for i in range(6)])
    both = aggregate([profile(a),profile(b)])
    assert [both[f"passage_all_4_effective_{i}"] for i in range(5)] == [3.5,2.,1.,2.,3.5]
    assert both["passage_all_4_funnel_effective"] == 0.
    assert both["passage_all_4_ends_people"] == 0.
    assert both["passage_all_4_waist_effective"] == 1.

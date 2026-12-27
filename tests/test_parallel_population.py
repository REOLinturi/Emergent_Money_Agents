"""Adversarial owner-day checks, including one-way contacts. No GPU required."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.measure_price_cycles import scaled_config
from scripts.parallel_lab import day, day_trial, network, population
from scripts.parallel_lab.phenomena import receipts
from scripts.parallel_lab.transparency_codec import Residual


def test_private_permutation_is_reproducible_but_not_fixed_priority():
    np.testing.assert_array_equal(day.calendar(12, 2281, 255), [6, 1, 11, 4, 9, 5, 2, 3, 7, 8, 0, 10])
    dates = [day.calendar(500, 2179, cycle) for cycle in (0, 1, 250, 450, 2000)]
    for row in dates:
        np.testing.assert_array_equal(np.sort(row), np.arange(len(row)))
    assert len(set(int(row[0]) for row in dates)) == len(dates)


def test_device_model_must_not_silently_change_rules_or_limit_candidates():
    c = scaled_config(2161, "retail", 128, 100, 100)
    base = np.ones((128, 100), np.float32)
    control, policy, basket = day.parameters(c, base)
    assert len(control) == 317 and control[7] == np.float32(c.price_hike)
    assert len(policy) == 8 and basket[6] == c.trade_rounding_buffer
    for field, altered in (("active_acquaintances", 99), ("demand_candidates", 4),
                           ("experimental_session_replan_after_trade", False),
                           ("experimental_stock_f64", False), ("experimental_retail_price_window", 1)):
        with pytest.raises(ValueError):
            day.parameters(replace(c, **{field: altered}), base)
    base[-1, -1] = 2.
    with pytest.raises(ValueError):
        day.parameters(c, base)


def test_arbitrarily_many_callers_do_not_become_contacts():
    # One person can have 999 callers with only two (outgoing) addresses.
    links = np.full((1000, 2), -1, np.int32)
    links[1:, 0] = 0
    links[0] = [3, 4]
    reverse = population.reverse_slots(links)
    assert (reverse >= 0).sum() == 4
    np.testing.assert_array_equal(reverse[0], [0, 0])
    groups, stats = population.batches(links, reverse, "colour", 2077, 256)
    assert stats["unique_degrees_max"] == 999
    assert max(map(len, groups)) == 256
    assert all(0 not in g or len(g) == 1 for g in groups)


def test_no_interference_with_unknown_customers_other_contacts():
    original = np.array([[1, -1], [2, -1], [1, -1]], np.int32)
    chosen = np.array([[1, 2], [2, 0], [1, 0]], np.int32)
    openings = original, np.zeros((3, 2))
    raw = np.array([[0, 2, 1, 0, 0, 1, 0, 5., 8., 2., 1., 1., 1.]])
    ts = receipts(raw, 0.3)
    ask = np.ones((3, 2))
    bid = ask*3.
    empty = np.zeros((3, 2, 2), np.float32)
    state = SimpleNamespace(friend_id=chosen, friend_purchased=empty, friend_sold=empty.copy(),
                            transparency=np.full_like(empty, 0.7))
    e = SimpleNamespace(config=SimpleNamespace(activity_discount=.8, initial_transparency=.7),
                        state=state, _desk_mode="Own", _desk_scores=np.array([4.,0.,0.,0.,0.,0.]),
                        _desk_revisions=(1, 0, 3, 0, 0, 0, 0))
    stats = network.inspect(e, openings, ts, raw, (bid, ask), np.array([False]))
    assert stats["before_one_way_trades"] == 1
    assert stats["caller_added"] == 0
    state.friend_sold[1, 1, 0] = 1.
    with pytest.raises(ValueError, match="inherited"):
        network.inspect(e, (original, np.zeros((3, 2))), ts, raw, (bid, ask), np.array([False]))


def test_receipt_sequence_uses_time_of_commit_not_customer_id():
    d = np.zeros((4, 13))
    d[:, 0] = [0, 0, 2, 3]
    d[:, 2] = 1
    d[1, 6] = 7
    a = np.array([2, 3, 0, 1])
    order = np.array([2, 0, 1, 3])
    np.testing.assert_array_equal(day_trial.slips(d, a, order),
                                  [[2, 0, 0], [3, 0, 1], [0, 0, 0]])
    with pytest.raises(AssertionError):
        day_trial.slips(d, np.zeros(4), order)


def test_transparency_estimate_never_masks_a_missed_transaction():
    x = np.full((4, 5, 17), .7, np.float32)
    y = x.copy()
    y[0, 0, 0] = np.nextafter(x[0, 0, 0], np.float32(0))
    y[2, 3, 6] = 1.
    y[3, 4, 16] = np.nextafter(x[0, 0, 0], np.float32(1))
    pack = Residual()
    pack.add(x, y)
    r = pack.report(0)
    assert (r["changed"], r["large"]) == (3, 1)
    assert r["bytes_total"] == (x.size+7)//8 + 3 + 4 + 16*2

def test_save_private_benefits_restores_owner_rights_not_just_the_graph(tmp_path):
    from emergent_money.engine import SimulationEngine
    from scripts.parallel_lab import book_checkpoint as checkpoint

    e = SimulationEngine.create(scaled_config(2077, "retail", 128, 100, 100))
    e._desk_scores = np.arange(12800, dtype=np.float64)
    e._desk_day = 6
    e._desk_mode = "Both"
    e.cycle = 7
    path = checkpoint.save(e, tmp_path)
    replica = checkpoint.restore(path)
    assert checkpoint.verify(e, replica) == 71
    with pytest.raises(FileExistsError):
        checkpoint.save(e, tmp_path)
    e._day_full = False
    with pytest.raises(ValueError, match="partial"):
        checkpoint.save(e, tmp_path)
    e._day_full = True
    e.cycle += 1
    with pytest.raises(ValueError, match="stale"):
        checkpoint.save(e, tmp_path)
    np.save(path/"benefit.npy", np.zeros_like(e._desk_scores))
    with pytest.raises(ValueError, match="does not belong"):
        checkpoint.restore(path)


def test_expansion_counts_market_and_culture_only_once(tmp_path):
    from emergent_money.agent_wave_probe import array_fields
    from emergent_money.engine import SimulationEngine
    from scripts.parallel_lab.day_clock import lifted_bytes
    from scripts.parallel_lab.population_cpu import expand

    e = SimulationEngine.create(scaled_config(2077, "retail", 128, 100, 100))
    before = lifted_bytes(e.state, 1)
    target = lifted_bytes(e.state, 5)
    assert target < before * 5
    new = expand(e, 5, 27, history_dir=tmp_path)
    assert target == sum(x.nbytes for _, x in array_fields(new.state))
    for key in ("friend_purchased", "friend_sold", "transparency"):
        assert isinstance(getattr(new.state, key), np.memmap)


def test_native_schedule_requires_complete_one_way_conflict_coverage():
    from emergent_money.legacy_search_backend import _load_native_search_module

    if not hasattr(_load_native_search_module(), "lab_directed_groups"):
        pytest.skip("Optional experimental lab extension")
    rng = np.random.default_rng(128)
    graphs = [np.array([[2], [2], [-1], [2], [2]], dtype=np.int32),
              np.full((201, 100), -1, np.int32),
              ((np.arange(141)[:, None]+np.arange(1, 71)) % 141).astype(np.int32)]
    for n, k in ((110, 100), (1000, 100)):
        edges = np.stack([rng.choice(n-1, k, replace=False) for _ in range(n)]).astype(np.int32)
        edges += edges >= np.arange(n)[:, None]
        edges[rng.random(edges.shape) < 0.13] = -1
        graphs.append(edges)
    for graph in graphs:
        rev = population.reverse_slots(graph)
        for width in (1, 17, 512):
            first, a = population.batches(graph, rev, "colour", width*77, width)
            second, b = population.fast_batches(graph, width*77, width)
            assert all(np.array_equal(x, y) for x, y in zip(first, second, strict=True))
            for key in a.keys() - {"edges", "ordered_share"}:
                assert a[key] == b[key]


def test_visitor_memory_is_dated_local_and_does_not_follow_reused_slot():
    links = np.array([[1], [2], [0]], np.int32)
    tomorrow = links.copy()
    tomorrow[1, 0] = 0
    previous = np.array([4., 1., 0.], np.float32)
    updated = np.array([4.8, 0., 0.], np.float32)
    log = np.zeros((4, 13))
    log[:, 0] = [0, 1, 0, 2]
    log[:, 2] = [1, 2, 1, 0]
    log[:, 6] = [0, 0, 0, 7]
    starting = float(np.float32(0.7))
    t = np.array([4., 1., 4., 0.])
    log[:, 12] = (starting+((1.-starting)*.7)*(t/(t+100.))).astype(np.float32)
    proof = day_trial.contacts_evidence(links, tomorrow, previous, updated, log, .7, 100, .8)
    assert proof["observed"] == proof["repeated"] == 3
    assert proof["known_pairs"] == 1
    updated[1] = 1.6
    with pytest.raises(AssertionError):
        day_trial.contacts_evidence(links, tomorrow, previous, updated, log, .7, 100, .8)
    updated[1] = 0.
    log[2, 12] = .99
    with pytest.raises(AssertionError):
        day_trial.contacts_evidence(links, tomorrow, previous, updated, log, .7, 100, .8)


def test_directed_pressure_changes_concentration_not_owners_or_offers():
    from scripts.parallel_lab.hubs import assignment, counts

    n = 201
    base = (np.arange(n, dtype=np.int32)[:, None]+np.arange(1, 101, dtype=np.int32)) % n
    saved = base.copy()
    observations = []
    for concentration in (0., .5, 1.):
        links, back, hubs = assignment(base, 10, 617, concentration)
        np.testing.assert_array_equal(saved, base)
        np.testing.assert_array_equal(links % n, np.tile(base, (10,1)))
        np.testing.assert_array_equal(back, population.reverse_slots(links))
        assert np.all(back == -1)
        plan, _ = population.lift_groups(base,links,22,32)
        d = counts(base, links, back, hubs, plan)
        observations.append(d)
    assert observations[0]["overlap"] < observations[1]["overlap"] < observations[2]["overlap"]
    assert observations[2]["max_incoming"] == 10 * 100
    assert observations[2]["designated_share"] == 1.
    assert observations[2]["no_incoming"] == 9 * n
    assert abs(observations[0]["designated_share"]-.1) < .006
    assert abs(observations[1]["designated_share"]-.5) < .006
    with pytest.raises(ValueError):
        assignment(saved,10,617,.01)


def test_two_directions_draw_different_recipients_even_for_mutual_template():
    from scripts.parallel_lab.hubs import assignment
    n = 44
    base = (np.arange(n, dtype=np.int32)[:, None]+np.arange(1,n,dtype=np.int32)) % n
    links, back, _ = assignment(base, 7, 157, 0.)
    np.testing.assert_array_equal(back, population.reverse_slots(links))
    assert abs(np.mean(back>=0) - 1./7) < .023




def test_device_report_is_not_allowed_to_hide_changes_in_daily_counts():
    from scripts.parallel_lab import readout
    fields = {a + "_basket_capacity_" + b + "_bound": 0. for a in ("fixed","elastic")
              for b in ("upper","greedy")}
    sample = dict(cycle=1, accepted_trade_count=2000, aspiration_shortfall_share=.3,
                  living_standard_gini=.008)
    ref = {**fields, **sample}
    assert readout.check_payload(sample, ref) == {}
    assert readout.check_payload(dict(sample, living_standard_gini=.008+1.e-13), ref)
    for wrong in (dict(sample, accepted_trade_count=2001), dict(sample, aspiration_shortfall_share=.3+1.e-14),
                  dict(sample, unverified=True), dict(sample, living_standard_gini=.1)):
        with pytest.raises(AssertionError):
            readout.check_payload(wrong, ref)
    with pytest.raises(AssertionError):
        readout.check_payload(sample, dict(ref, price_index=1.))


def test_device_money_and_network_require_different_evidence():
    from scripts.parallel_lab import readout
    p = np.zeros((22, 100), np.float64)
    need = np.arange(1., 101.)
    p[1] = need
    assert not any(readout.money(p,p[6],12,need,need))
    p[9:13,2] = p[17:21,2] = (2.,2.,1.,1.)
    p[:7,67] = 1.
    p[1,67] = need[67]
    # Current value evidence absent: transaction-time fallback for old runs.
    assert readout.money(p,p[6]/12.,12,need,need)==(1.,1.,1.,1.,1.,0.)
    p[7,67] = 1.
    p[13:17,67] = (2.,2.,1.,1.)
    assert readout.money(p,p[6]/12.,12,need,need)==(1.,1.,1.,0.,1.,0.)
    assert readout.money(p,p[6]/12.,12,need,0.*need)==(1.,1.,1.,0.,0.,0.)


def test_cohort_difference_retains_seed_pairing():
    from scripts.parallel_lab.cohorts import contrast
    left = {4:dict(level=2.), 3:dict(level=15.)}
    right = {3:dict(level=12.), 4:dict(level=7.)}
    stats = contrast(left, right)["level"]
    assert stats == {"by_seed":[3.,-5.], "minimum":-5., "maximum":3., "mean":-1.}
    with pytest.raises(ValueError,match="Unpaired"):
        contrast(left, {3:right[3]})


def test_streaming_resident_host_omits_only_contact_cubes():
    from emergent_money.agent_wave_probe import array_fields
    from emergent_money.engine import SimulationEngine
    from scripts.parallel_lab import resident
    c = scaled_config(2161,"retail",128,100,100)
    e = resident.fresh(c)
    ordinary = dict(array_fields(SimulationEngine.create(c).state))
    actual = dict(array_fields(e.state))
    assert ordinary.keys()==actual.keys() and not e._day_full
    for name in actual:
        if name in resident.CONTACT:
            assert actual[name].size==0
        else:
            assert ordinary[name].dtype==actual[name].dtype
            np.testing.assert_array_equal(ordinary[name],actual[name])
    with pytest.raises(ValueError):
        resident.fresh(replace(c, active_acquaintances=99))


def test_address_masks_partial_word_and_bounds_are_not_population_products():
    from scripts.parallel_lab.resident import prefix, validate_links
    mask = np.zeros((4,7),np.uint32)
    mask[1:] = 0xffffffff
    mask[1:,6] = 0xff
    mask[3,6] = 0
    np.testing.assert_array_equal(prefix(mask),[0,0,200,400,592])
    mask[1,6] = 256
    with pytest.raises(ValueError):
        prefix(mask)
    # A one-way star is valid despite the centre's full book.
    ids = np.array([[1,2],[0,-1],[0,-1],[0,-1],[0,-1]],np.int32)
    validate_links(ids)
    for invalid in (3,0,-2,5):
        ids[3,1] = invalid
        with pytest.raises(ValueError):
            validate_links(ids)


def test_dated_receipts_restore_exceptions_and_detect_ambiguous_frames():
    import io
    from scripts.parallel_lab import resident
    for x in ([], [0,0,0], [1,0,224,255,256,223,0,0,4097,19999]):
        counts = np.asarray(x,dtype=np.uint32)
        f = io.BytesIO()
        out = resident.Stream(f)
        for a in resident.packed_deltas(counts):
            out.send(a)
        buf = f.getvalue()
        inp = resident.Stream(io.BytesIO(buf))
        np.testing.assert_array_equal(resident.read_deltas(inp,len(counts)),counts)
        assert out.sha.digest()==inp.sha.digest()
        if buf:
            with pytest.raises(ValueError,match="Truncated"):
                resident.read_deltas(resident.Stream(io.BytesIO(buf[:-1])),len(counts))
    with pytest.raises(ValueError,match="padding"):
        resident.read_deltas(resident.Stream(io.BytesIO(bytes([1]))),2)
    for count in (0,60001):
        frame = bytes([128])+np.uint32(count).tobytes()
        with pytest.raises(ValueError,match="receipts"):
            resident.read_deltas(resident.Stream(io.BytesIO(frame)),1)
    doc = dict(terms=[1,2,3])
    doc["manifest_sha256"] = resident.fingerprint(doc)
    assert resident.fingerprint(doc)==doc["manifest_sha256"]
    doc["terms"][0]=9
    assert resident.fingerprint(doc)!=doc["manifest_sha256"]


def test_repeated_f32_dictionary_does_not_apply_a_dust_threshold():
    from scripts.parallel_lab.frequency import encoding
    small = np.nextafter(np.float32(0.),np.float32(1.))
    values = np.array([0.,-0.,small,1.,1.,2.,2.,2.],np.float32)
    hot = encoding(values,1)
    literal = encoding(values,0)
    assert hot["distinct"]==4 and hot["nonzero"]==7
    assert hot["escapes"]==4 and literal["escapes"]==7
    assert hot["digest"]==literal["digest"]


def test_dated_contact_counter_checks_after_owner_and_missing_return():
    old = np.array([[1],[0],[0]],np.int32)
    data = np.zeros((3,13))
    data[:,:6] = [[0,1,1,0,0,1],[1,1,0,1,0,0],[2,1,0,1,0,0]]
    times = np.array([False,True,True])
    back = np.array([[0],[0],[-1]],np.int32)
    # 0 buys once as initiator (discounted), receives one at full
    # value as a known seller, no contact receipt from stranger 2.
    buys = np.zeros((3,1,2),np.float32)
    buys[0,0,0], buys[1,0,1], buys[2,0,1] = 1.8,1.6,.8
    sales = buys[:,:,::-1].copy()
    state = SimpleNamespace(friend_id=old,friend_purchased=buys,friend_sold=sales)
    e = SimpleNamespace(state=state,config=SimpleNamespace(goods=2,activity_discount=.8))

    def test():
        return day_trial.verify_history((old,None),e,data,times,back,
                                        dict(buy=np.zeros_like(buys),sell=np.zeros_like(sales)))

    report = test()
    assert report["sell"]["early"]==4 and report["buy"]["late"]==1
    state.friend_purchased[0,0,0]+=1.
    with pytest.raises(AssertionError):
        test()


def test_new_and_returning_visitors_are_not_equal_to_new_customers():
    from scripts.parallel_lab.resident_long import AddressStudy
    n = 351
    study = AddressStudy(n,1)
    ids = np.zeros((n,1),np.int32)
    ids[0,0]=1
    assert study.revise(ids)["first_time"]==n
    graph = study.snapshot(np.arange(n))
    assert graph["max_incoming"]==350 and graph["mutual_pairs"]==1
    assert graph["one_way"]==349
    alt = (np.arange(n,dtype=np.int32)[:,None]+2)%n
    alt[n-2,0]=1
    assert study.revise(alt)["first_time"]==n
    assert study.revise(ids)["return_visit"]==n
    assert study.snapshot(np.arange(n))["unique_outgoing"]["maximum"]==2
    with pytest.raises(ValueError):
        study.revise(ids)


def test_reference_neighbourhood_null_model_and_directed_upper_bound():
    from scripts.parallel_lab.budget import contact_limits
    z = contact_limits(1_000_000)
    assert z["full_addresses"]==100_000_000
    assert z["mean_incoming"]==100 and z["max_incoming"]==999999
    assert z["outgoing_used_at_most"]==2999
    assert .0099<z["uniform_shared"]<.0101
    assert .0029<z["random_only_share"]<z["selected_share_limit"]<.0031
    assert contact_limits(105,101)["random_only_expected_distinct"]==101
    assert contact_limits(150,1)["outgoing_used_at_most"]==0


def test_device_projection_includes_staging_and_keeps_history_capacity_explicit():
    from scripts.parallel_lab.budget import projected, daily
    assert abs(projected(100_000,6)["total"]-9_121_900_000)<128_000
    big = projected(1_000_000,6)
    packed = projected(1_000_000,6,half=True)
    assert big["pool"]==50_400_000_000
    assert big["pool"]-packed["pool"]==4_800_000_000
    assert big["total"]-packed["total"]==4_416_000_000
    with pytest.raises(ValueError,match="Incomplete"):
        daily(dict(clocks=[],rows=[]), 101,210)
    with pytest.raises(ValueError):
        projected(1_000_000,14)


def test_private_contact_retention_excludes_short_follow_up_and_counts_new_spells():
    from scripts.parallel_lab.resident_long import Retention
    book = Retention(3,2)
    # First day: everyone tries a random address. On the second day,
    # one owner actively selects a previous caller, two choose at random.
    book.observe(np.zeros(3, int),np.zeros(3, bool))
    book.observe(np.ones(3, int),np.array([True,False,False]))
    for i in range(3,13):
        # 0 keeps the caller selected on day 2. 1 keeps the day-1
        # address. 2 changes alternating slots, so a spell lasts two days.
        book.observe(np.array([0,1,(i-1)%2]),np.array([False,True,True]))
    x = {(v["period"],v["source"],v["lag"]):(v["selected"],v["retained"])
         for v in book.finish()}
    assert x["filling","random",1] == (5,4)
    assert x["filling","caller",10] == (1,1)
    assert x["filling","random",10] == (5,1)
    assert x["replacement","random",1] == (9,0)
    assert x["replacement","caller",1] == (18,9)
    assert ("replacement","random",10) not in x


def test_unilateral_cannot_be_recorded_as_a_customer_without_prior_contact():
    from scripts.parallel_lab.resident_long import AddressStudy
    study = AddressStudy(6,1)
    ids = ((np.arange(6,dtype=np.int32)+1)%6)[:,None]
    with pytest.raises(ValueError,match="could not contact"):
        study.revise(ids,np.ones(6,bool))


def test_cross_device_counts_are_bilateral_once_but_keep_initiator_and_direction():
    from scripts.parallel_lab.directed_cuts import assess, split_statistics
    devices = np.array([0,1,1,0])
    x,y = np.array([0,1,0,0,2]),np.array([1,0,2,1,1])
    one = np.array([False,False,True,False,True])
    o = assess(devices,[((x,y),one,(x[1:3],y[1:3]),{})])[0]
    assert o["remote"]==4 and o["observed"]==5
    assert o["one_way_crossings"]==1 and o["stale_crossings"]==2
    assert o["peak_per_owner"]==3 and o["active_with_remote"]==2
    stats = split_statistics(devices,(x,y,np.array([0,0,25,0,33]),np.array([25,25,0,25,34]),
                                      np.ones(5,bool)),np.bincount(x,minlength=4))
    assert stats["pairs"]==4 and stats["rare"]==4
    assert stats["largest"]["repeats"]==2
    assert stats["largest"]["different_reverse"]==1 and stats["largest"]["same_reverse"]==0


def test_one_checkpoint_and_a_series_use_the_same_budget_units():
    from scripts.parallel_lab.budget import checkpoint_cost, project
    costs = checkpoint_cost(dict(clocks=[dict(start=0,save=2.),dict(start=1,save=4.)],
            archives=[dict(day=1,bytes=1000,meta=50),dict(day=2,bytes=1200,meta=70)],
            checks=[dict(day=1,restore=1.)]))
    assert costs==dict(bytes=1160.,write=3.,count=2,restore=1.,day=1)
    stage=dict(day_without_disk=2.,device=1.)
    z=project(dict(population=10000,first=stage,filled=stage,checkpoint=costs),20000,100)
    assert z["seconds_per_day"]==4.06 and z["writes_tb"]==2*1160*30/1e12
    assert z["device_only_speedup_hours"]["2"]==(3*3000+180)/3600


def test_replacement_value_is_invariant_to_each_households_private_units():
    from scripts.parallel_lab.directed_cuts import choice_cost
    weak=np.array([0.,.0625,.125,0.])
    mean=np.array([0.,8.,.25,8.])
    won=np.array([False,False,True,True])
    scale=np.array([1.,10.,.125,7.])
    cost=choice_cost(weak,mean,won)
    assert cost==choice_cost(weak*scale,mean*scale,won)
    assert cost["explore"]["positive"]==1 and cost["explore"]["fractions_over_1pct"]==0
    assert cost["caller"]["fractions_over_10pct"]==1
    with pytest.raises(ValueError,match="weakest"):
        choice_cost(weak*4,mean,won)


def test_customer_benefit_does_not_create_address_without_own_evidence():
    from scripts.parallel_lab.directed_cuts import verify_changes
    from scripts.parallel_lab.phenomena import TRADE
    start=np.array([[1],[2],[3],[0]])
    # 0 offers y and gets x from 1. No prior benefit; 1 gets its
    # own local gain of 3 - 1. No reciprocal contact at trade time.
    opening=np.zeros((4,1))
    bid=np.full((4,2),3.,np.float32)
    ask=np.full((4,2),1.,np.float32)
    contacts=np.array([[3],[0],[1],[2]])
    back=np.full_like(start,-1)
    rows=np.zeros(1,TRADE)
    rows["actor"]=0
    rows["peer"]=1
    rows["x"]=0
    rows["y"]=1
    for field in ("x_net","x_gross","y_net","y_gross"):
        rows[field]=1.
    e=SimpleNamespace(config=SimpleNamespace(activity_discount=.8),
                      state=SimpleNamespace(friend_id=contacts,purchase_price=bid,sales_price=ask))
    flags=np.array([False,True,False,False])
    fake=SimpleNamespace(changes=SimpleNamespace(),score=SimpleNamespace(get=lambda:2*flags[:,None]))
    class Nominations:
        def __getitem__(self,key):
            return SimpleNamespace(get=lambda:flags)
    fake.changes=Nominations()

    def compare():
        return verify_changes(e,fake,start,opening,(bid,ask),rows,np.array([0]),back,np.array([False]))

    assert compare()["explore"]["total"]==3
    flags[0]=True
    with pytest.raises(ValueError,match="Nominee"):
        compare()


def test_streamed_private_selections_count_unique_callers_and_first_date(tmp_path):
    from scripts.parallel_lab.contact_journal import Journal, counts
    n=121
    rng=np.random.default_rng(2161)
    brute=np.zeros((n,n),bool)
    first=[]
    owners=np.arange(n)
    with Journal(tmp_path/"choices",n,40,17) as j:
        for i in range(40):
            ids=rng.integers(0,n-1,n,dtype=np.int32)
            ids+=ids>=owners
            if i%3==0:
                ids[1:]=0
            j.append(ids)
            first.append(int((~brute[owners,ids]).sum()))
            brute[owners,ids]=True
    outgoing,incoming,daily=counts(tmp_path/"choices")
    np.testing.assert_array_equal(outgoing,brute.sum(1))
    np.testing.assert_array_equal(incoming,brute.sum(0))
    np.testing.assert_array_equal(daily,first)
    assert incoming[0]==120 and not np.array_equal(incoming,outgoing)
    with (tmp_path/"choices"/"owners_0.i32").open("r+b") as f:
        f.write(bytes(4))
    with pytest.raises(ValueError,match="Corrupt"):
        counts(tmp_path/"choices")


def test_no_confirmation_for_incomplete_or_impossible_choice_spells(tmp_path):
    from scripts.parallel_lab.contact_journal import Journal
    with pytest.raises(ValueError,match="Incomplete"):
        with Journal(tmp_path/"part",6,2,4) as j:
            j.append(np.roll(np.arange(6,dtype=np.int32),1))
    assert not (tmp_path/"part"/"metadata.json").exists()
    with pytest.raises(ValueError,match="Invalid outgoing"):
        with Journal(tmp_path/"bad",6,1,3) as j:
            j.append(np.arange(6,dtype=np.int32))
    assert not (tmp_path/"bad"/"metadata.json").exists()


def test_reciprocal_pair_is_not_the_same_as_both_initiating_today():
    from scripts.parallel_lab.directed_cuts import activity
    links=np.array([[1,2],[0,2],[1,3],[2,1]],np.int32)
    back=population.reverse_slots(links)
    # Mutually listed: 0-1 (both), 1-2 (one), 2-3 (neither).
    # Unilateral 0->2 gets used. Repeated 0->1 counts as only one caller.
    actor=np.array([0,0,0,1,1])
    slot=np.array([0,0,1,0,1])
    counts=activity(links,back,actor,slot)
    assert counts["pairs_listed"]==3 and counts["both_initiated"]==1
    assert counts["one_initiated"]==1 and counts["neither_initiated"]==1
    assert counts["unilateral_listed"]==2 and counts["unilateral_initiated"]==1
    assert counts["trades_on_two_initiator_pairs"]==3
    assert counts["active_outgoing"]==1 and counts["peak_incoming"]==2


def test_reach_is_directed_and_parallel_routes_do_not_create_more_people():
    from scripts.parallel_lab.directed_reach import two, invitation_distances
    links=np.array([[1,2],[0,2],[1,3],[2,1],[0,3]],np.int32)
    out,inc=two(links)
    # 0 can reach all of 1,2,3 but nobody can reach 4.
    assert out.tolist()==[3,3,3,3,4] and inc.tolist()==[4,4,4,4,0]
    depth=invitation_distances(links,np.arange(5),4)
    np.testing.assert_array_equal(depth[:,1],out)
    np.testing.assert_array_equal(depth[-1],[2,4,4,4])
    np.testing.assert_array_equal(depth[0],[2,3,3,3])


def test_private_living_is_realised_not_aspired():
    from scripts.parallel_lab.directed_mobility import realised
    base=np.array([[1.,2.],[1.,2.],[1.,2.]])
    remaining=np.array([[0.,0.],[1.,0.],[0.,1.]])
    result=realised(base,np.array([2.,1.,0.]),np.array([2.,1.]),remaining)
    np.testing.assert_allclose(result,[2.,2/3,2/3])


def test_decile_ties_do_not_assign_preferences_by_id():
    from scripts.parallel_lab.directed_mobility import deciles
    lo,hi=deciles(np.array([1]*5+[9]*15))
    np.testing.assert_allclose(lo,[.4]*5+[0.]*15)
    np.testing.assert_allclose(hi,[0.]*5+[2/15]*15)
    lo,hi=deciles(np.ones(18))
    np.testing.assert_allclose(lo,.1)
    np.testing.assert_allclose(hi,.1)


def test_same_identity_and_held_out_signal_for_next_period():
    from scripts.parallel_lab.directed_mobility import link
    rng=np.random.default_rng(2161)
    n=400
    gifts=rng.integers(0,2,(n,7))
    in_degree=rng.integers(60,150,n)
    living=rng.uniform(1,10,n)
    outcome=1.+.18*in_degree
    test=np.arange(n)%5==0
    before=in_degree,living,gifts,dict(cycle=1)
    after=in_degree,outcome,gifts,dict(cycle=2)
    result=link(before,after,test,rng.permutation(n))
    direct=result["forecast_living"]
    assert direct["r2_with_both"]>0.999 and direct["extra_r2"]>.8
    assert abs(direct["shuffled_extra_r2"])<.1
    assert abs(result["forecast_incoming"]["extra_r2"])<1.e-10
    with pytest.raises(ValueError,match="identities"):
        link(before,(in_degree,outcome,1-gifts,dict(cycle=2)),test,rng.permutation(n))


def test_private_choice_journal_matches_dense_including_revisits(tmp_path):
    from scripts.parallel_lab.contact_journal import Journal
    from scripts.parallel_lab.resident_long import AddressStudy, complete_from_journal
    n,k,days=128,100,150
    links=np.full((n,k),-1,np.int32)
    living=np.arange(n,dtype=float)+1.
    dense=AddressStudy(n,k)
    panel={"clocks":[],"samples":[]}
    root=tmp_path/"choices"
    expected=[]
    with Journal(root,n,days,batch=11) as journal:
        sparse=AddressStudy(n,k,writer=journal)
        assert sparse.ever is None
        for i in range(days):
            links[:,i%k]=(np.arange(n)+1+i%(n-1))%n
            picked=np.zeros(n,dtype=bool)
            reference=dense.revise(links,picked)
            record=sparse.revise(links,picked)
            expected.append(reference)
            panel["clocks"].append({"contacts":record})
        panel["samples"].append(sparse.snapshot(living))
    complete_from_journal(root,panel,living)
    actual=panel["samples"][0]
    assert actual["unique_outgoing"]==dense.snapshot(living)["unique_outgoing"]
    assert actual["unique_incoming"]["mean"]==n-1
    assert panel["journal"]["distinct_pairs"]==n*(n-1)
    for check,event in zip(expected,panel["clocks"]):
        assert all(check[k]==v for k,v in event["contacts"].items())
    assert sparse.retention.finish()==dense.retention.finish()


def test_receipt_diversity_is_invariant_to_who_initiated():
    from scripts.parallel_lab.directed_receipts import receipt_groups, weighted
    from scripts.trace_inventory_circulation import TRADE

    r=np.zeros(4,dtype=TRADE)
    r["actor"]=[0,1,1,0]
    r["peer"]=[1,0,0,2]
    r["x"]=[3,70,3,3]
    r["y"]=[70,3,70,70]
    original=receipt_groups(r,3)
    assert original["distinct_bundles"]==3
    assert original["reverse_present"]==3
    assert original["pairs"][3]==2 and original["bundles"][3]==3
    assert original["legs"][3]==4
    other=r.copy()
    for x,y in (("actor","peer"),("x","y")):
        other[x],other[y]=r[y],r[x]
    assert receipt_groups(other,3)==original
    pool=weighted([original,original])
    assert pool["pairs"]["total"]==8 and pool["pairs"]["rare_fraction"]==.5
    assert pool["rare"]["with_exact_reverse"]==.75
    other["peer"][1]=other["actor"][1]
    with pytest.raises(ValueError):
        receipt_groups(other,3)


def test_lots_are_not_new_partners_or_implied_reversals():
    from scripts.parallel_lab.directed_receipts import chain, receipt_groups
    from scripts.trace_inventory_circulation import TRADE

    r=np.zeros(23,dtype=TRADE)
    r["inventory"]=True
    r["peer"][::2],r["peer"][1::2]=1,2
    r["x"][::2],r["x"][1::2]=0,77
    r["y"][::2],r["y"][1::2]=7,0
    r["x_net"]=2.
    r["y_gross"]=1.
    counts=receipt_groups(r,3)
    assert counts["frequent"]==23 and counts["distinct_bundles"]==2
    assert counts["reverse_present"]==0 and counts["pairs"][0]==2
    a=chain(r,3)
    assert a["count"]==12 and a["alternating"]==11 and a["reverses"]==0
    assert a["spends_received"]==11 and a["acquired"]==24. and a["passed_on"]==11.
    assert a["replenishes_given"]==0
    r["inventory"]=False
    assert chain(r,3) is None


def test_first_changed_actor_requires_a_shared_counter():
    from scripts.parallel_lab.directed_receipts import compare_first

    g=np.array([0,0,1,1])
    links=np.array([2,2,1,0])
    x=np.zeros((2,13))
    x[:,0]=[0,1]
    x[:,2]=2
    y=x[::-1].copy()
    a=g,links,x,dict(opening="same")
    assert compare_first(a,(g,links,y,a[-1]))=={"changed_owners":0}
    y[0,6]=7
    changed=compare_first(a,(g,links,y,a[-1]))
    assert changed["first_group"]==0 and changed["owners_in_group"]==2
    assert changed["first"]["first_actor"]==0 and changed["second"]["first_actor"]==1
    links[0]=3
    with pytest.raises(ValueError,match="outside shared"):
        compare_first(a,(g,links,y,a[-1]))


def test_private_reuse_separates_same_partner_new_recipient_and_return():
    from scripts.parallel_lab.directed_receipts import bridges, pool_bridges
    from scripts.trace_inventory_circulation import TRADE

    r=np.zeros(8,dtype=TRADE)
    r["actor"]=[0,0,1,1,2,2,3,3]
    r["peer"]=[1,1,0,0,0,1,1,2]
    r["inventory"]=True
    r["x"]=[0,7,0,3,0,7,0,3]
    r["y"]=[7,0,7,0,7,0,7,0]
    r["x_net"]=3.
    r["y_gross"]=4.
    data=bridges(r)
    q=pool_bridges([data])
    assert q["g0"]==q["rare"]
    assert q["g0"]["eligible"]==q["g0"]["reused"]==4
    for label in ("same_two","same_three","other_two","other_three"):
        assert q["g0"][label]==1
    assert q["other"]["eligible"]==0
    r["inventory"][3]=False
    with pytest.raises(ValueError,match="Consumption"):
        bridges(r)

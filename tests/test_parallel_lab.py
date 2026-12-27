"""Controls for the isolated parallel lab; no installed CUDA or special DLL required."""
import copy
import os
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.parallel_lab import inventory as gpu, work_roles, population as pops
from scripts.parallel_lab import dated_receipts as dated, field_trial, local_replay
from scripts.parallel_lab import outcomes as out
from scripts.parallel_lab import owner, phenomena as ph
from scripts.parallel_lab import positions, screen, shared_inventory as shared
from scripts.parallel_lab.service_order import contrast


def trade(actor=0, peer=1, good=0, pay=1, quantity=2., stage=2):
    return [actor,stage,peer,good,0,pay,0,1.,4.,quantity,1.,.5,.5]


def test_bilateral_signs_and_two_distinct_prices():
    rows = np.array([trade(), trade(good=2,peer=2), trade(good=2,peer=1,stage=1)])
    contracts = ph.receipts(rows, 1./3.)
    np.testing.assert_array_equal(contracts["x_gross"], 4.)
    np.testing.assert_array_equal(contracts["y_gross"], 4.)
    # One payment instrument with two different recipients and needs.
    ask = np.ones((3,3))
    old_bid = np.full((3,3), 2.)
    ask[0,2] = 2.
    state = SimpleNamespace(purchase_price=old_bid, sales_price=ask, stock=ask)
    r = ph.private_gain(contracts,(old_bid, ask),state)
    assert r["consumption_payments"] == r["multiple_receivers_goods"] == 2
    assert r["broad_positions"] == 1
    assert r["rare_multiple"] == 0
    assert r["losses"] == 0
    bid = old_bid.copy()
    bid[1,1] = 1.
    with pytest.raises(ValueError,match="breach"):
        ph.private_gain(contracts,(bid, ask),state)


def test_late_actor_compares_against_published_peer_price():
    rows = np.array([trade(actor=1, peer=0)])
    ask = np.ones((2,2))
    old = np.full((2,2), 2.)
    old[0,1] = .25
    state = SimpleNamespace(purchase_price=np.full((2,2), 2.), sales_price=ask, stock=ask)
    r = ph.private_gain(ph.receipts(rows, .3),(old,ask),state)
    assert r["losses"] == r["multiple_receivers_goods"] == 0


@pytest.mark.parametrize("column,value",[(9,0.),(7,-1.),(9,4.),(12,1.1),(5,0.),(3,np.nan)])
def test_bad_trade(column,value):
    raw = np.array([trade()])
    raw[0,column] = value
    with pytest.raises(ValueError):
        ph.receipts(raw, .3333)


def test_quantity_rounding_must_match_exact_buffer():
    maximum = 2**26-.4
    raw = np.array([trade(quantity=float(np.float32(maximum-1/3)))])
    raw[0,8] = maximum
    assert raw[0,9] > maximum
    assert len(ph.receipts(raw, 1/3)) == 1
    raw[0,9] += .1
    with pytest.raises(ValueError):
        ph.receipts(raw, 1/3)


def test_empty_trades():
    holdings = np.ones((4,4))
    r=ph.private_gain(ph.receipts(np.empty((0,13)), .3), (holdings,holdings),
                      SimpleNamespace(stock=holdings,purchase_price=holdings,sales_price=holdings))
    assert r["trades"] == r["broad_positions"] == r["losses"] == 0


def test_private_replay_inventory_and_contact_changes():
    raw = np.array([trade(stage=1), trade(stage=1,good=1,pay=0,quantity=1.)])
    logs = gpu.trace_parts(np.array([0,2]),raw)
    assert [len(x) for x in logs] == [2,0]
    stock = np.full((2,2,2),6.)
    original = stock.copy()
    result = gpu.settlements(stock,logs,2,1)
    np.testing.assert_array_equal(stock, original)
    np.testing.assert_array_equal(result, [[[6.,3.],[3.,6.]],[[6.,6.],[6.,6.]]])
    with pytest.raises(ValueError):
        gpu.settlements(np.zeros_like(stock),logs,2,1)


def test_cuda_fixture_rejects_bad_shapes_and_truncation():
    ids = np.array([0],dtype=np.int32)
    info = np.ones(9*2+1+8*2,dtype=np.float32)
    cfg = np.ones(7)
    balances = np.full(4,5.)
    gpu.schema(ids,cfg,info,balances,2,1)
    with pytest.raises(ValueError):
        gpu.schema(ids,cfg,info[:-1],balances,2,1)
    log = np.array([[trade(stage=1)]])
    with pytest.raises(ValueError,match="fallback"):
        gpu.check_trace(ids,log,[-1],log)
    with pytest.raises(AssertionError,match="counts"):
        gpu.check_trace(ids,log,[0],log)
    wrong = log.copy()
    wrong[0,0,7] = .123
    with pytest.raises(AssertionError,match="score"):
        gpu.check_trace(ids,log,[1],wrong)


def test_no_indirect_contact_signal():
    ids = np.array([[1,-1],[0,2],[1,-1]])
    trace = np.array([trade(peer=2)])
    with pytest.raises(AssertionError,match="counterparty"):
        owner.schedule(ids,np.full(3,-1),trace)
    # Even absent a successful purchase the intervening read makes closing visible.
    report,groups = owner.schedule(ids,np.full(3,-1),np.empty((0,13)))
    assert report["known"] == 4 and len(groups)==3
    assert report["unique_successes"] == 0


def test_service_order_never_compares_different_people():
    x = np.zeros((3,17))
    x[:,:3]=[[0,0,2],[1,1,2],[2,0,1]]
    x[:,3:5]=[[2,1],[3,4],[5,5]]
    r=contrast(x)
    assert r["single"]==1 and r["different"]==2
    assert r["ordered"]["deals"]["effect"] == 1.
    x[2,3]=2.
    with pytest.raises(ValueError,match="competition"):
        contrast(x)
    x[2,1]=1.
    with pytest.raises(ValueError,match="group"):
        contrast(x)


def test_record_and_local_recovery_are_distinct():
    path = np.repeat([100.,60.,70.,50.,58.,41.], 5)
    record = ph.episodes_of(path,5)
    assert record["count"]==1 and not record["recovered"]
    assert record["worst"] == pytest.approx(.59)
    local = out.swing(path,5,0)
    assert (local["count"],local["bounces"])==(3,2)
    assert local["worst"] == pytest.approx(.4)
    assert out.swing(path,20,0) is None
    with pytest.raises(ValueError):
        out.swing(path,0,0)


def test_scale_is_between_distinct_baselines_not_all_steps():
    r=out.paired([1.,2.,4.,8.],[2.,1.,5.,7.])
    assert r["reference_gap"]==3.5 and r["shift"]==1.
    assert r["paired_bias"]==0 and r["positive"]==r["negative"]==2
    assert out.paired([1.],[2.])["gap_ratio"] is None
    assert out.paired([1.,1.],[2.,2.])["gap_ratio"] is None
    assert out.paired([1.],[None]) is None


def example():
    row = {k:1. for k in ph.METRICS}
    cfg = dict(population=1000, seed=5, goods=100, supply_candidates=100,
               demand_candidates=100, acquaintances=100, active_acquaintances=100)
    check=dict(cycle=1,trades=1,delivered=dict(missing=0, mean=1., p10=.5, fixed=.7, median=.9),balance=0.,worst_fraction=0.,
               losses=0,rounded_up=0,multiple_receivers_goods=0,consumption_payments=1,
               rare_multiple=0,broad_positions=0,paying_positions=1)
    base=dict(arm="live", source="5", config=cfg, start=0, rows=[dict(row,step=None,cycle=1)],
              audits=[check])
    variant=copy.deepcopy(base)
    variant.update(arm="news")
    return dict(controls=["live","news"],panels=[base,variant],audit_interval=1,
                steps=1,burn=0,workers=8)


def test_reject_incomplete_or_confounded_populations():
    data = example()
    result = out.compare(data)
    assert result["pairs"]["news"]["sample.broad_rare_over_broad"] is None
    assert result["audits"]["news"]["trades"] == 1
    assert result["pairs"]["news"]["delivered.fixed"]["a"] == .7
    assert result["pairs"]["news"]["difference.fixed"]["b"] == pytest.approx(-.3)
    for changes in (dict(rare_multiple=3),dict(balance=1.1),dict(worst_fraction=-1)):
        d=copy.deepcopy(data)
        d["panels"][1]["audits"][0].update(changes)
        with pytest.raises(ValueError):
            out.compare(d)
    for changes in (dict(source="6"),dict(rows=[]),dict(audits=[])):
        d=copy.deepcopy(data)
        d["panels"][1].update(changes)
        with pytest.raises(ValueError):
            out.compare(d)
    for changes in (dict(seed=6), dict(active_acquaintances=10),dict(population=2000)):
        d=copy.deepcopy(data)
        d["panels"][1]["config"].update(changes)
        with pytest.raises(ValueError):
            out.compare(d)


def test_variant_isolation():
    before = dict(os.environ)
    try:
        for name,value in ph.ARMS.items():
            screen.set_variant(value)
            assert ("EM_LAB_EVENING" in os.environ)==name.startswith("dusk")
            assert ("EM_LAB_SHOPPING" in os.environ)==name.startswith("list")
            assert ("EM_LAB_DESK" in os.environ)==name.startswith("desk")
            if name.startswith("desk"):
                assert "EM_LAB_WIDTH" not in os.environ
        screen.set_variant("control")
        assert not any(key.startswith("EM_LAB_") for key in os.environ)
    finally:
        screen.set_variant("control")
        os.environ.update({k:v for k,v in before.items() if k.startswith("EM_LAB_")})


def test_independent_actors_can_compete_for_a_third_party():
    links=np.array([[3,4],[3,4],[0,4],[0,1],[1,2]])
    selected=shared.choose(links,np.arange(5),5)
    assert selected.tolist()==[0,1]
    with pytest.raises(ValueError):
        shared.choose(links,np.zeros(5,dtype=int),4)
    arrays,stock=shared.scarce(2)
    assert shared.verified_layout(arrays,stock,2,1)["most_shared"]==2
    altered=stock.copy()
    altered[2,0]+=1.
    with pytest.raises(AssertionError):
        shared.verified_layout(arrays,altered,2,1)
    ids,cfg,info,image=arrays
    duplicate=info.copy()
    duplicate[18]=1
    with pytest.raises(ValueError,match="owner"):
        shared.verified_layout((ids,cfg,duplicate,image),stock,2,1)


def test_stock_cannot_be_sold_twice():
    arrays,stock=shared.scarce(2)
    success=[0,1,2,0,0,1,0,181.5,30.,8.75,1.25,1.,1.]
    stale=[1,1,2,0,0,1,7,181.5,30.,1.25,10.9375,1.,1.]
    events=np.array([success,stale])
    wallets=np.array([[8.75,29.0625],[0.,40.]])
    remaining=stock.copy()
    remaining[2]=[1.25,10.9375]
    result=shared.book(arrays,stock,2,1,events,wallets,remaining,exhaustive=2)
    assert [r["decisions"] for r in result["oracle"]]==[1,1]
    assert result["sales"]==result["stale"]==1 and result["physical_cost"]==0.
    extra=np.array([success,success])
    extra[1,0]=1
    with pytest.raises(ValueError,match="unavailable"):
        shared.book(arrays,stock,2,1,extra,wallets,remaining)
    with pytest.raises(ValueError,match="Discarded"):
        shared.book(arrays,stock,2,1,events[::-1],wallets,remaining)
    for col in (2,4,7,9,10,11,12):
        bad=events.copy()
        bad[0,col]+=1
        with pytest.raises(ValueError):
            shared.book(arrays,stock,2,1,bad,wallets,remaining)


def test_ticket_validation_rejects_missing_or_backwards_messages():
    sizes=np.array([1,2])
    paid=np.array([1,2])
    tickets=np.array([[1,0],[0,2]])
    blocked=np.zeros_like(tickets)
    data=np.zeros((2,2,13))
    data[:,:,0]=[[2,9],[1,3]]
    events,_=shared.ordered(sizes,paid,data,tickets,3,blocked)
    assert events[:,0].tolist()==[1,2,3]
    for wrong in (np.array([[1,0],[2,0]]),np.array([[0,0],[0,2]]),np.array([[1,0],[0,3]])):
        with pytest.raises(ValueError,match="receipt"):
            shared.ordered(sizes,paid,data,wrong,3,blocked)
    with pytest.raises(ValueError,match="ticket count"):
        shared.ordered(sizes,paid,data,tickets,4,blocked)


def test_group_indices_need_not_be_contiguous():
    seats=np.array([[0,0,2,1,1,2,1,1,0,0],
                    [1,0,3,1,-1,2,1,0,0,0],
                    [0,1,2,0,0,2,1,1,0,1],
                    [1,1,3,2,0,2,1,1,0,1],
                    [1,2,3,0,1,2,1,1,0,2]])
    signs=positions.validate(seats)
    assert signs.tolist()==[-1,0,1,-1,1]
    for col in [0,1,2,3,4,6,7]:
        bad=seats.copy()
        bad[2,col]=-1
        with pytest.raises(ValueError):
            positions.validate(bad)
    duplicated=seats.copy()
    duplicated[2,3]=1
    with pytest.raises(ValueError):
        positions.validate(duplicated)


def test_lag_and_starting_conditions_are_not_interchanged():
    signs=np.array([[1,-1],[-1,1],[1,-1],[-1,1]])
    x=np.full((4,2,len(positions.COLS)),1.,float)
    x[:,:,0]+=signs
    x[:,:,-1]=np.nan
    summary=positions.summary(signs,x)
    assert summary["contrasts"]["0"]["deals"]["difference"]==2.
    for lag in ("1","-1"):
        assert summary["contrasts"][lag]["deals"]["difference"]==-2.
    assert "5" not in summary["contrasts"]
    assert summary["imbalance"]==0
    assert summary["split_half"] is None
    with pytest.raises(ValueError):
        positions.summary(np.ones_like(signs),x)


def test_known_choice_oracle_recomputes_winner_and_stop():
    arrays,_=shared.scarce(1)
    after=np.array([[1.25,10.9375]])
    event=np.array([[0,1,1,0,0,1,0,181.5,30.,8.75,1.25,1.,1.]])
    assert local_replay.verify(arrays,2,1,event,after,[0])[0]["terminal"]
    with pytest.raises(ValueError,match="stopped"):
        local_replay.verify(arrays,2,1,event[:0],after[:0],[0])
    for col in (3,4,5,7,8):
        bad=event.copy()
        bad[0,col]+=1
        with pytest.raises(ValueError,match="Different choice"):
            local_replay.verify(arrays,2,1,bad,after,[0])


def test_candidate_and_own_payment_can_reopen_in_freshness_check():
    a=np.full((3,1,3),3.,np.float32)
    a[0,0]=[0.,9.,8.]
    a[1,0]=[0.,0.,0.]
    a[2,0]=[0.,0.,0.]
    me=np.ones((9,3),np.float32)
    shop=np.ones((1,8,3),np.float32)
    shop[:,0]=[1.,4.,8.]
    held=np.array([[0.,6.,6.],[6.,1.,0.]])
    block=np.zeros((3,3),bool)
    def leader():
        return local_replay.best(a,np.array([1.,0.,0.]),held,me,shop,
                                 np.ones(1,dtype=bool),block)
    assert leader()[2]==1
    held[1,1]=4.
    assert leader()[2]==2
    held[1,1]=1.
    assert leader()[2]==1
    block[0,1:]=True
    assert leader() is None


def test_field_times_pair_only_same_calendar_and_saves():
    item=dict(step=1.,report=.5,save=.1,wall=1.6,cycle=3,saved=True,first="a",accepted_trade_count=8)
    trace=dict(step=None,cycle=4,saved=False,first="b")
    panel={"a":dict(rows=[item,trace]),"b":dict(rows=[dict(item,wall=1.,step=.4),trace.copy()])}
    result=field_trial.timing(panel,("a","b"))
    assert result["pooled"]["ratio"]==1.6
    assert result["means"]["b"]["saves"]==result["pooled"]["n"]==1
    assert result["when_first"]["b"] is None
    for field,v in [("cycle",5),("saved",True),("step",.1)]:
        other=copy.deepcopy(panel)
        other["b"]["rows"][1][field]=v
        with pytest.raises(ValueError,match="Different sample dates"):
            field_trial.timing(other,("a","b"))


def test_reorder_passive_receipts_in_a_shuffled_market():
    rows=ph.receipts(np.array([trade(0,1),trade(0,2),trade(1,2),trade(2,0)]),.25)
    # First 2 visits 0, then 0 goes to 1 and 2, finally 1 goes to 2.
    calendar=np.array([2,0,1])
    slips=np.array([[2,0,0],[0,0,0],[0,1,1],[1,0,1]])
    seq,closed=dated.order(rows,calendar,slips,3)
    assert seq.tolist()==[3,0,1,2] and closed.tolist()==[False,True,True,False]
    held=np.full((3,2),10.,float)
    opening,delta=dated.chronology(held,rows,seq,closed)
    np.testing.assert_array_equal(opening,[[6.,12.],[6.,12.],[10.,10.]])
    np.testing.assert_array_equal(delta.sum(axis=0),[-8.,-8.])
    for i,j,z in [(0,2,1),(3,0,0),(2,1,2),(1,0,4),(1,1,-1)]:
        invalid=slips.copy()
        invalid[i,j]=z
        with pytest.raises(ValueError):
            dated.order(rows,calendar,invalid,3)
    with pytest.raises(ValueError,match="inside or across"):
        dated.order(rows,calendar,slips[[1,0,2,3]],3)
    with pytest.raises(ValueError,match="permutation"):
        dated.order(rows,np.array([2,0,2]),slips,3)


def test_same_seller_faces_a_use_before_and_after_the_private_close():
    rows=ph.receipts(np.array([trade(0,1),trade(2,1)]),.25)
    calendar=np.arange(3)
    slips=np.array([[0,0,0],[2,0,1]])
    _,closed=dated.order(rows,calendar,slips,3)
    assert closed.tolist()==[False,True]
    with pytest.raises(ValueError,match="inside or across"):
        dated.order(rows,calendar,slips[::-1],3)
    with pytest.raises(ValueError,match="Impossible"):
        dated.chronology(np.zeros((3,2)),rows,np.arange(2),closed)

def test_productive_time_uses_skill_before_learning_not_physical_output():
    q=np.array([[5.,50.],[0.,0.],[0.,20.]])
    speed=np.array([[1.,10.],[1.,1.],[1.,2.]])
    work=work_roles.time_use(q,speed,10.)
    assert work["over_half"]==work["over_nine"]==1/3
    assert work["active_work"]==pytest.approx(2/3) and work["main_budget"]==.5
    assert work["main_work"]==.5 and work["over_budget"]==0
    with pytest.raises(ValueError):
        work_roles.time_use(q,speed,0.)


def test_same_day_returns_are_not_third_party_delivery():
    opening=np.full((3,3),100.)
    opening[1,1]=0.
    made=np.zeros_like(opening)
    one=ph.receipts(np.array([trade(0,1)]),.25)
    end=work_roles.relay(one,opening,made)
    assert end["payment"]["all"]["cross"]==0.
    # B pays C out of what it received from A before breakfast, no old stock.
    two=ph.receipts(np.array([trade(0,1),trade(1,2,good=2,quantity=1.)]),.25)
    relay=work_roles.relay(two,opening,made)
    assert 0.999<relay["payment"]["all"]["cross"]<1.
    assert relay["payment"]["other"]["people"]==1
    assert relay["payment"]["rare"]["people"]==0
    assert relay["transfer"]["all"]["cross"]==relay["payment"]["all"]["cross"]
    # The same two quantities but a bilateral return.
    two["peer"][1]=0
    back=work_roles.relay(two,opening,made)
    assert back["payment"]["all"]["cross"]==0.
    assert back["payment"]["all"]["relay"]>.999
    with pytest.raises(ValueError,match="on hand"):
        work_roles.relay(two,opening,made,closed=[True,True])
    opening[1,1]=2.
    assert work_roles.relay(two,opening,made)["payment"]["all"]["relay"]==0.


def test_inventory_and_direct_receipts_cannot_be_substituted():
    held=np.full((3,3),100.)
    held[0,0]=0.
    raw=np.array([trade(0,1,stage=1),trade(0,2,good=1,pay=0,stage=1,quantity=1.)])
    paid=work_roles.relay(ph.receipts(raw,.25),held,np.zeros_like(held))
    assert paid["transfer"]["all"]["cross"]>.999 and paid["payment"]["all"]["out"]==0.
    raw[0,1]=2
    with pytest.raises(ValueError,match="on hand"):
        work_roles.relay(ph.receipts(raw,.25),held,np.zeros_like(held))
    # A full 10000x100x10000 owner-good-peer address exceeds int32.
    ident=work_roles.links(*[np.array([k],np.int32) for k in (9999,9998,99)],10000,100)
    assert ident.tolist()==[9999999998]

def test_reference_audit_does_not_group_all_credits_before_debits():
    rows=ph.receipts(np.array([trade(0,1),trade(0,2),trade(2,1)]),.25)
    for count in (0,1,3):
        data=rows[:count]
        seq,closed=dated.order(data,*dated.serial(data,3),3)
        assert seq.tolist()==list(range(count))
        assert closed.tolist()==[False,False,True][:count]
    with pytest.raises(ValueError,match="Not a serial"):
        dated.serial(rows[::-1],3)

def test_graph_lift_does_not_invent_direct_links_or_independent_balances():
    links=np.array([[1,2,-1],[0,2,3],[-1,0,3],[2,1,-1]],np.int32)
    reverse=pops.reverse_slots(links)
    assert reverse.tolist()==[[0,1,-1],[0,-1,1],[-1,1,0],[2,2,-1]]
    for copies in (1,2,5,10):
        graph,back=pops.lift(links,copies,2281)
        np.testing.assert_array_equal(back,pops.reverse_slots(graph))
        np.testing.assert_array_equal(np.where(graph>=0,graph%4,graph),np.tile(links,(copies,1)))
        if copies>1:
            a,s=np.nonzero(graph>=0)
            assert np.any(a//4!=graph[a,s]//4)
        for policy in ("colour","precedence"):
            plan,report=pops.batches(graph,back,policy,2284,3)
            assert report["peak"]<=3
            if policy=="precedence":
                assert report["ordered_share"]==1.
            np.testing.assert_array_equal(np.sort(np.concatenate(plan)),np.arange(len(graph)))
            for group in plan:
                assert not np.isin(group,graph[group]).any()
    for col in (0,1):
        changed=links.copy()
        changed[0,col]=col
        with pytest.raises(ValueError):
            pops.reverse_slots(changed)


def test_group_scheduling_with_all_links_empty_has_no_imaginary_neighbours():
    graph,reverse=pops.lift(np.full((24,3),-1,np.int32),5,500)
    for way in ("precedence","colour"):
        groups,report=pops.batches(graph,reverse,way,2282,25)
        assert len(groups)==5 and report["edges"]==0 and report["ordered_share"] is None


def test_population_cloning_preserves_asymmetry_and_safe_routing():
    links=np.array([[1,2,-1],[0,2,3],[-1,0,3],[2,1,-1]],np.int32)
    for r in (1,5,100):
        graph,_=pops.lift(links,r,710)
        plan,summary=pops.lift_groups(links,graph,1001,8)
        assert summary["edges"]==5*r and summary["peak"]<=8
        np.testing.assert_array_equal(np.sort(np.concatenate(plan)),np.arange(4*r))
        for group in plan:
            assert not np.isin(group,graph[group]).any()
        graph[0,0]=0
        with pytest.raises(ValueError):
            pops.lift_groups(links,graph,1001,8)


def test_one_way_post_does_not_assign_a_reverse_tie_or_drop_a_payment():
    from scripts.parallel_lab.population_gpu import journal_verify
    links=np.array([[1,2],[0,-1],[-1,-1]],np.int32)
    reverse=pops.reverse_slots(links)
    log=np.array([trade(0,1),trade(0,2),trade(0,2)])
    log[1:,4]=1
    before=np.array([[3,4],[0,1],[0,5]],np.uint32)
    # ids 7,8 are mutual; 9,10 are both recorded only at 0 -> 2.
    events=np.array([3*256+1,0,4*256+1,9*256+1],np.uint64)
    after=np.array([[7,10],[8,1],[0,5]],np.uint32)
    assert journal_verify(before,after,events,6,reverse,log,2)==4
    for where in range(4):
        corrupt=events.copy()
        corrupt[where]^=np.uint64(1)
        with pytest.raises(ValueError):
            journal_verify(before,after,corrupt,6,reverse,log,2)
    after[2,1]=9
    with pytest.raises(ValueError):
        journal_verify(before,after,events,6,reverse,log,2)


def test_lossless_history_pages_and_incoming_degrees():
    import hashlib
    from scripts.parallel_lab.scale_memory import roundtrip,graph_stats
    a=np.zeros((33,128,100),np.float32)
    a[0,0,0]=-0.
    a[0,1,1]=np.float32(1.e-30)
    a[-1,-1,-1]=np.float32(.1)
    for pattern in (0,np.float32(.7).view(np.uint32)):
        t=roundtrip(a,pattern)
        assert t["verified_sha256"]==hashlib.sha256(a).hexdigest()
        assert t["values"]==(3 if not pattern else a.size)
    graph=graph_stats(np.array([[-1],[0],[0],[0],[0]],np.int32))
    assert graph["one_way"]==4 and graph["mutual_pairs"]==0 and graph["max_incoming"]==4
    assert graph["avg_overlap"]==pytest.approx(.6)

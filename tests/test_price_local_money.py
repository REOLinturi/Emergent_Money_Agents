import numpy as np
import pytest

from scripts import price_local_money as m


def small(n=30):
    columns = set(m.ITEMS)|{k for pair in m.PROP.values() for k in pair}
    columns |= {"active_net","pay_net","change_net","direct_net","leg_loss","pay_loss","paid","stock_total",
                "chosen_retail_net","relative_tce_loss","network_circulation_breadth"}
    x = {k:np.ones((n,100)) for k in sorted(columns)}
    x["exchange_media_score"] *= .1
    x["pay_value"] *= 4.
    return m.extra_fields(x)


@pytest.mark.parametrize("a,b,c,d,up",[(40,60,35,30,True),(40,60,30,60,False),
                                        (40,60,40,10,True),(40,60,70,100,True)])
def test_numerators_and_complements(a,b,c,d,up):
    r = m.changes(np.array([[a,b]],float),np.array([[c,d]],float))
    assert bool(r["share"][0]>0)==up
    assert np.sign(r["rare_component"][0])==np.sign(c-a)
    assert np.sign(r["common_component"][0])==np.sign(b-d)
    assert r["share"][0]==pytest.approx(c/(c+d)-a/(a+b))
    assert r["share"][0]==pytest.approx(r["rare_component"][0]+r["common_component"][0])


def test_swap_complement_and_reverse_time():
    a,b = np.array([[10.,7.],[5.,7.]]),np.array([[7.,13.],[12.,8.]])
    f,g = m.changes(a,b),m.changes(b,a)
    h = m.changes(a[:,::-1],b[:,::-1])
    for key in ("share","rare_component","common_component","rare","common"):
        np.testing.assert_allclose(f[key],-g[key],atol=1.e-13)
    np.testing.assert_allclose(f["common_component"],-h["rare_component"],atol=1.e-13)


def test_days_must_not_weight_equal_scores_as_money_quantities():
    p = np.array([[[1.,1.],[1.,99.]],[[40.,60.],[40.,60.]]])
    direct,_ = m.compare(p,[0],[1],False)
    score,_ = m.compare(p,[0],[1],True)
    assert direct["share"]["mean"]==pytest.approx(.4-2/102)
    assert score["share"]["mean"]==pytest.approx(.4-(.5+.01)/2)
    assert score["alternative_share"]["mean"]==pytest.approx(direct["share"]["mean"])


def test_denominator_trap_and_sparse_acquisitions():
    p = np.array([[[0.,0.],[8.,24.]],[[0.,0.],[6.,6.]]])
    direct,_ = m.compare(p,[0],[1],False)
    assert direct["share_up_rare_not_up"]==direct["both_down"]==1
    assert direct["share_up_rare_up"]==0
    assert "alternative_share" not in direct
    with pytest.raises(ValueError):
        m.compare(p,[0],[1],True)


def test_remove_only_the_loss_weight():
    x = small()
    x["relative_tce_loss"][:,0] = 3.
    y = m.extra_fields(x)
    assert y[m.NO_FRICTION][0,0]==.1
    assert y[m.NO_FRICTION][0,1]==pytest.approx(.2)
    assert y["base_paid"][0,2]==pytest.approx(1/9)
    assert y["base_inventory"][0,1]==pytest.approx(.75)
    x["relative_tce_loss"][0,0]=0.
    with pytest.raises(ValueError,match="positive TCE"):
        m.extra_fields(x)


def test_opposite_signs_across_catalogue_and_aggregates():
    x = small()
    x["pay"][:10,:25] *= 4
    x["pay"][:10,25:] *= 6
    x["pay"][10:20,:25] *= 3
    x["pay_both"][:,0] = 0.
    point = m.section(x,101,110)
    assert point["rare"]["shares"]["pay"]==pytest.approx(100/550)
    assert point["g0"]["rates"]["both"]==0.
    assert point["first4"]["totals"]["pay"]==16.
    cover,rows = m.coverage(x,101,110)
    assert len(rows)==100 and cover["top10"][0]==25
    assert sum(t["pay"] for t in rows)==550
    ev = [{k:dict(last=end,**{v:.25 for v in m.SCORES.values()})
           for k,end in [("peak",110),("bottom",120),("rebound",130)]}]
    points,pairs,details = m.contrast(x,ev)
    assert len(points)==len(details)==3
    assert pairs["peak_bottom"]["pay"]["share_up_rare_not_up"]==1
    assert details[0]["pay_rare"]==-25.
    assert details[0]["pay_share"]>0
    ev[0]["peak"]["rare_goods_exchange_media_share"]=.20
    with pytest.raises(ValueError,match="Wrong scoring day"):
        m.contrast(x,ev)


def test_invalid_alignment_and_negative_fields():
    with pytest.raises(ValueError):
        m.window(np.arange(20),5,5)
    assert m.window(np.arange(20),5,1).tolist()==[list(range(a,a+5)) for a in (1,6,11)]
    with pytest.raises(ValueError):
        m.changes(np.array([[-1.,5.]]),np.ones((1,2)))
    with pytest.raises(ValueError):
        m.section(small(),100,110)
    with pytest.raises(ValueError):
        m.contrast(small(),[dict(peak=dict(last=110),bottom=dict(last=120),rebound=dict(last=111))])
    with pytest.raises(ValueError):
        m.summarize(np.array([np.nan]))


def test_event_journal_checks(tmp_path):
    p = tmp_path/"output.csv"
    assert len(m.write_csv(p,[dict(x=0),dict(x=1)]))==64
    with pytest.raises(ValueError):
        m.write_csv(p,[dict(x=0),dict(y=1)])

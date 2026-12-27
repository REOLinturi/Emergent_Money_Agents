import numpy as np
import pytest

from scripts.price_collection_prediction import (
    evidence, panel, predict, product_cells, signed_contrast,
)

HEADER = (3000, "buffer-hold", "fifo")
PERIODS = ((61, 80), (171, 190))
FIELD = "repeat_strict_farm_hub_late_share"


def population(dry=False):
    for seed in (2129, 2131):
        for start,end in PERIODS:
            for i in range(30):
                # Alternation is not a linear function of the good id.
                rank = (7*i+(seed-2129))%30
                yield dict(population=3000, policy="buffer-hold", order="fifo", group=f"g{i}",
                           sample=start, end=end, seed=seed, effective=np.exp(rank/10),
                           **{FIELD:0. if end==80 or dry else .02*rank})


def test_holds_out_seed_and_keeps_tied_goods():
    inputs = product_cells(population())
    a,d,e,j = evidence(inputs,HEADER,PERIODS,(2129,2131),"farm_hub","late_share")
    assert len(a)==2 and len(d)==1 and len(e)==2 and len(j)==60
    assert all(arm["rho"]==pytest.approx(1.) and arm["rho_prior"] is None for arm in a)
    assert d[0]["same"]==30
    for r in e:
        assert r["train"]!=r["test"]
        assert r["producers"]["mae"]<1.e-10
        assert r["previous"]["mae"]>.1
        assert r["better"]+r["worse"]+r["same"]==30
    baseline = [r for r in j if r["test"]==2131]
    inputs[(*HEADER,*PERIODS[1],2131)][0][FIELD]=.86
    _,_,_,changed=evidence(inputs,HEADER,PERIODS,(2129,2131),"farm_hub","late_share")
    new = [r for r in changed if r["test"]==2131]
    assert baseline[0]["actual"]!=new[0]["actual"]
    assert all(x["pred_producers"]==y["pred_producers"] for x,y in zip(baseline,new,strict=True))


def test_absent_channel_and_symmetric_contrast():
    a,d,e,_=evidence(product_cells(population(True)),HEADER,PERIODS,
                     (2129,2131),"farm_hub","late_share")
    assert a[0]["rho"] is None
    assert d[0]["rho_delta"] is None and d[0]["tied"]==30
    assert e[0]["same"]==30 and e[0]["none"]["mse"]==0.
    z=np.zeros(4)
    left=(np.array([2.,3.,5.,2.]), z, np.array([.5,.4,.2,.1]))
    right=(np.array([5.,1.,1.,2.]), z, np.array([.3,.3,.2,.3]))
    l,r=signed_contrast(left,right),signed_contrast(right,left)
    assert l["same"]==1 and l["opposite"]==1 and l["tied"]==2
    assert l["rho_delta"]==pytest.approx(r["rho_delta"])


def test_incomplete_windows_rejected():
    rows=list(population())
    data=product_cells(rows[1:])
    k=(*HEADER,*PERIODS[0],2129)
    with pytest.raises(ValueError,match="30 goods"):
        panel(data,k,FIELD)
    with pytest.raises(ValueError,match="duplicate"):
        product_cells(rows+rows[:1])
    rows[0][FIELD]=None
    with pytest.raises(ValueError,match="Invalid producer"):
        panel(product_cells(rows),k,FIELD)


def test_small_single_seed_window_and_clipping():
    a,d,e,j = evidence(product_cells(population()),HEADER,PERIODS,
                       (2129,),"farm_hub","late_share")
    assert len(a)==1 and not (d or e or j)
    t=np.ones(5)
    p,_ = predict((t,np.arange(5)/10,np.arange(5)/5),(t,2*t))
    assert np.all(p["previous"]==1.)

import numpy as np
import pytest

from scripts.price_clock import SCENARIOS, offset, order, at_turn


def test_precommitted_schedule():
    assert set(SCENARIOS)=={"control","beginning","later","shifted","mature","pulse"}
    for t in range(1,501):
        assert offset("control",3000,t)==0
        assert offset("shifted",3000,t)==1500
        assert offset("beginning",3000,t)==(1500 if t<=40 else 0)
        assert offset("later",3000,t)==(1500 if t>40 else 0)
        assert offset("mature",3000,t)==(1500 if t>400 else 0)
        assert offset("pulse",3000,t)==(1500 if t==401 else 0)
    for n,t in ((0,1),(3,1),(4,501),(4,0)):
        with pytest.raises(ValueError):
            offset("shifted",n,t)


@pytest.mark.parametrize("ids", [[0,2],[3,2],[1,0],[2,1,-1],[np.inf],[2.5],[4]])
def test_wrong_or_incomplete_actor_ids_fail(ids):
    with pytest.raises(ValueError):
        order(np.array(ids),4,2)


def test_rotated_turns_separate_exposure_and_leave_events_unchanged():
    sample = np.array([(2,3),(2,0),(3,2),(0,3),(1,0)],
                      dtype=[("actor","i4"),("peer","i4")])
    before=sample.copy()
    rows,counts=at_turn(sample,4,2)
    np.testing.assert_array_equal(before,sample)
    np.testing.assert_array_equal(rows,sample[[3,4,0,1,2]])
    assert counts["active"].tolist()==[1,1,2,1]
    assert counts["pre"].tolist()==[1,0,0,1]
    assert counts["post"].tolist()==[1,0,1,1]
    empty=sample[:0]
    assert not len(at_turn(empty,4,2)[0])
    for sl in (sample[:3],sample[3:]):
        np.testing.assert_array_equal(at_turn(sl,4,2)[0],sl)
    with pytest.raises(ValueError):
        at_turn(rows,4,2)
    rows["peer"][1]=rows["actor"][1]
    with pytest.raises(ValueError):
        at_turn(rows,4,0)


def test_initial_and_sustained_exposure_not_conflated():
    from scripts.price_clock_summary import effects, observe
    x=dict(control=16.,beginning=6.,later=4.,shifted=-2.,mature=14.,pulse=15.)
    v=effects(x)
    assert v==dict(initial=4.,subsequent=5.,joint=1.,permanent=9.,mature=1.,
                   pulse=.5,net=.5,constant=6.)
    y=np.arange(100,dtype=float)
    a=observe(y, -y)
    assert a["gap"]==pytest.approx(-50.)
    assert a["mae_rank"]==pytest.approx(50.)
    assert observe(y,y)["mae_rank"]==0.


def test_shared_prefix_not_duplicated_or_reused_after_a_shift():
    from scripts.price_clock_summary import inspect_parts

    def segment(file, start, end):
        return dict(first=start,last=end,file=file,worst=.01,changed=0,trades=end-start+1)

    base,body,end=segment("a",1,40),segment("b",41,400),segment("c",401,500)
    head=segment("s",1,40)
    impulse=segment("i",401,401)
    p=dict(control=[base,body,end],later=[base,segment("d",41,500)],
           shifted=[head,segment("e",41,500)],beginning=[head,segment("f",41,500)],
           mature=[base,body,impulse,segment("g",402,500)],pulse=[base,body,impulse,segment("h",402,500)])
    # At t=401, mature and pulse still share a history.
    assert inspect_parts(p)==dict(steps=2119,trades=2119,control=500,max_fraction=.01)
    with pytest.raises(ValueError):
        inspect_parts(dict(p,pulse=p["mature"]))
    with pytest.raises(ValueError):
        inspect_parts(dict(p,beginning=[base,p["beginning"][1]]))
    with pytest.raises(ValueError):
        inspect_parts(dict(p,control=[base,body]))

import numpy as np
import pytest

from scripts import price_local_cycles as c


def sample(x):
    return dict(last=10*(np.arange(len(x))+1),
                **{k:np.array(x,dtype=float) for k in (*c.METRICS,*c.FOLLOW)})


def test_second_wave_is_not_suppressed_below_old_peak():
    values = [100,80,40,49,50,70,56,40,45,56]
    assert list(c.reversals(values,.2))==[(0,1,2,4),(5,6,7,9)]
    record = c.episodes(sample(values),c.METRICS[0],.2,True)
    assert record["confirmed"]==2
    assert record["events"][0]["recovered_before_next"] is None
    assert record["events"][0]["strongest"]["last"]==60
    assert record["events"][1]["loss"]==pytest.approx(3/7)


def test_unconfirmed_end_does_not_enter_rebound_or_contrast_counts():
    record=c.episodes(sample([10,8,7,8,11,8,6,7]),c.METRICS[0],.2,True)
    assert record["count"]==2 and record["confirmed"]==1
    assert record[c.MONEY[0]]["lower"]==1
    assert record["events"][1]["rebound"] is None
    assert record["events"][0]["recovered_before_next"]["last"]==50


def test_extreme_move_is_not_counted_repeatedly():
    assert list(c.reversals([30,31,20,19,18,16,14,13,9,10],.2))==[(1,2,8,None)]
    panel=c.episodes(sample([30,31,32,31,29]),c.METRICS[0],.2,True)
    assert not panel["events"] and panel[c.MONEY[0]]["median"] is None


@pytest.mark.parametrize("data,loss",[([1,0,2],.2),([2,np.nan],.2),([1,4],0),([2,4],1),([1],.2)])
def test_bad_input(data,loss):
    with pytest.raises(ValueError):
        list(c.reversals(data,loss))


def test_offset_excludes_partial_ends_and_uses_ratios_of_sums():
    data = {k:np.arange(1,9) for k in (*c.FIELDS_TO_REPORT,"cycle","production_time_value")}
    data["tce_cost_in_time_total"] = data["spoilage_cost_in_time_total"] = np.ones(8)
    out=c.periodize(data,2,1,2)
    np.testing.assert_array_equal(out["last"],[5,7])
    np.testing.assert_array_equal(out[c.METRICS[0]],[4.5,6.5])
    np.testing.assert_allclose(out["tce"],[2/9,2/13])
    data["production_time_value"]=np.zeros(8)
    with pytest.raises(ValueError):
        c.periodize(data,2,1,2)

"""Bounds only. No allocations at the projected population or GPU calls."""
from copy import deepcopy

import pytest

from scripts import gpu_exchange as g, gpu_proposal_scale as plan


def test_separate_proposal_and_freshness_limits():
    a, b = [plan.counters(n) for n in (100_000, 1_000_000)]
    assert a['fits_raw_uint32'] and a['raw_counter_bits']==32
    assert a['max_raw_checks']==4_000_000_000
    assert not b['fits_raw_uint32'] and b['raw_counter_bits']==36
    assert b['max_accepted']==20_000_000_000 and b['accepted_counter_bits']==35
    assert plan.counters(107374)['fits_raw_uint32']
    assert not plan.counters(107375)['fits_raw_uint32']
    assert b['raw_capacity']==86_114_304 and not b['raw_fits_26']
    assert b['paid_capacity']==45_154_304 and b['paid_fits_26']
    assert b['full_trace_bytes']==4096*20000*(13*8+4)
    for n,w in [(100,512), (1_000_001,512), (50000,4097), (50000,True)]:
        with pytest.raises(ValueError):
            plan.counters(n,w)


def test_ten_day_boundary_and_units():
    n = 10000
    events = [0]*plan.DAYS
    events[13:23] = [161*n]*10
    info = plan.traffic(events,n)
    assert info['aligned']['start']==11 and info['aligned']['through']==20
    assert info['aligned']['per_agent']==1127 and info['aligned']['within_study_ceiling']
    assert info['rolling']['start']==14 and info['rolling']['through']==23
    assert not info['rolling']['within_study_ceiling']
    assert info['rolling']['proportional_bytes_at_1m_24']==1610*24*1_000_000
    last = plan.traffic([0]*2990+[160*n]*10,n)
    assert last['rolling']['through']==last['aligned']['through']==3000
    assert last['rolling']['within_study_ceiling']
    for error in (events[1:], events+[0], [-1]+events[1:], [4.5]+events[1:]):
        with pytest.raises(ValueError):
            plan.traffic(error,n)


def test_no_trading_fraction_means_linear():
    ratios=[dict(fixed_512=9.5, wider=6.0), dict(fixed_512=9.8, wider=5.5)]
    linear=plan.scenario(3600,ratios,0)
    assert linear['fixed_512']==linear['wider']==[10,10]
    assert plan.scenario(3600,ratios,.5)['wider']==[7.75,8]
    assert plan.scenario(3600,ratios,1)['fixed_512']==[9.5,9.8]
    for f in (1.01, float('nan'), -.01):
        with pytest.raises(ValueError):
            plan.scenario(3600,ratios,f)


@pytest.mark.parametrize('name', plan.SHAPES)
def test_four_distinct_trading_experiments(name):
    doc=g.load(plan.BASE/('gpu_scale_turn_'+name+'.json'))
    v=plan.phase_ratios(name,doc)
    assert v['fixed_512']==pytest.approx(v['wider']*v['gain_1m'])
    assert v['fixed_4096']==pytest.approx(v['wider']*v['gain_100k'])
    with pytest.raises(ValueError):
        plan.phase_ratios(name,dict(doc,standard=g.PROPOSAL_KERNEL))
    bad=deepcopy(doc)
    bad['rows'][0]['seconds']+=.5
    with pytest.raises(ValueError):
        plan.phase_ratios(name,bad)

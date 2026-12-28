import numpy as np
import pytest

from scripts import gpu_payment_bounds as b


def raw():
    return {**{k: np.zeros((10, 100)) for k in b.DAILY},
            **{k: np.zeros(100) for k in b.BLOCK}, 'opening_cost': np.ones(100)}


def test_transfer_directions_stock_boundaries_and_loss():
    p = raw()
    p['opening_cost'][0] = 2.
    p['pay_net'][1, 0] = 8.
    p['pay_loss'][1, 0] = 2.
    p['pay_value'][1, 0] = 7.
    p['change_net'][3, 0] = 4.
    p['change_value'][3, 0] = 6.
    p['active_net'][3, 0] = 3.
    p['direct_net'][7, 0] = 10.
    p['leg_loss'][[1, 3, 7], 0] = [2., 1., 5.]
    p['turnover'][[1, 3, 7], 0] = [10., 8., 15.]
    p['issued'][0] = 33.
    p['stock'][:-1, 0] = np.arange(1, 10)
    p['stock'][-1, 0] = 900.
    out = b.exposure(p, np.full(100, 11.))
    assert out['stock_days'][0] == 2*(11+45)
    assert out['direct_pay'][0] == 20
    assert out['offers_net'][0] == 24
    assert out['offers_upper'][0] == 40
    assert out['issued'][0] == 66
    assert out['offers_daily_private'][0] == 13


def test_complement_only_in_ceiling_and_empty_groups():
    data = raw()
    data['opening_cost'][50] = 3.
    for key in ('pay_net', 'turnover', 'pay_value'):
        data[key][0, [0, 50]] = [3., 9.]
    data['issued'][[0, 50]] = [3., 9.]
    data['issued_private'][[0, 50]] = [8., 20.]
    for k in ('medium', 'medium_net', 'medium_private'):
        data[k][[0, 50]] = [1., 2.]
    rows = b.exposure(data, np.zeros(100))
    stats = b.describe([(b.groups(range(25)), rows)])
    rare = stats['rare']
    assert rare['offers_net_share'] == .1
    assert rare['route_share'] == 1/7
    assert rare['max_net_share'] == 3/9
    assert rare['max_share'] == 3/9
    assert rare['offers_daily_private_share'] == .25
    assert rare['max_private_share'] == 8/10
    assert stats['new']['max_share'] == 0.
    assert stats['new']['issue_days'] is None
    assert stats['g0'] == rare


def test_lagged_group_and_ratio_of_sums():
    data = raw()
    a, c = b.groups(range(1, 26)), b.groups(range(25))
    for k in ('pay_net', 'turnover', 'pay_value'):
        data[k][0, 25] = 9.
    for k in ('issued', 'medium', 'medium_net', 'medium_private', 'issued_private'):
        data[k][25] = 9.
    row = b.exposure(data, np.ones(100))
    other = {k: v*3 for k, v in row.items()}
    combined = b.describe([(a, row), (c, other)])
    assert combined['new']['max_share'] == .25
    assert combined['rest']['route_share'] == .75
    assert combined['new']['issue_days'] == 1/9
    assert combined['new']['consumption_days'] is None
    assert combined['rare']['max_share'] == 0.


def test_empty_does_not_imply_zero_payments():
    rows = b.exposure(raw(), np.zeros(100))
    stats = b.describe([(b.groups(range(25)), rows)])
    assert all(v is None for group in stats.values() for v in group.values())


def test_daily_repricing_cannot_revalue_a_window_bound():
    p = raw()
    p['issued_private'][[0, 25]] = [6., 4.]
    p['medium_private'][[0, 25]] = [5., 3.]
    for k in ('pay_net', 'turnover', 'pay_value'):
        p[k][5, [0, 25]] = [1., 1.]
    p['issued'][[0, 25]] = [1., 1.]
    for price in (.02, 25.):
        p['pay_value'][5, 0] = price
        out = b.describe([(b.groups(range(25)), b.exposure(p, np.zeros(100)))])
        assert out['rare']['max_private_share'] == 6/9
        assert out['rare']['offers_daily_private_share'] == price/(price+1)


@pytest.mark.parametrize('bad', ['medium', 'medium_net', 'medium_private', 'pay_loss'])
def test_impossible_evidence_fails(bad):
    p = raw()
    p[bad].flat[0] = 1.
    with pytest.raises(ValueError):
        b.exposure(p, np.zeros(100))


def test_accounting_error_and_nonfinite_observation_fail():
    p = raw()
    p['pay_net'][1, 5] = 1.
    with pytest.raises(AssertionError):
        b.exposure(p, np.zeros(100))
    p['pay_net'][1, 5] = np.nan
    with pytest.raises(ValueError):
        b.exposure(p, np.zeros(100))

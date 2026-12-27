"""Receipt-only separation of transaction counts, user days and route value."""

import pytest

from scripts import gpu_turn_breadth as b


def block(start=101, small=None):
    if small is None:
        small = range(75, 100)
    a = {k:[0.]*100 for k in (*b.COUNTS, 'active')}
    for k in ('change', 'active', 'same_three'):
        a[k][0] = 1000
        a[k][90] = 10
    for k in ('same_centres', 'change_edges'):
        a[k][0] = 1
        a[k][90] = 10
    a['medium'][90] = 30
    a['issued'][0] = a['issued'][90] = 100
    return dict(start=start, through=start+9, products=a, low=list(small))


def test_same_product_daily_user_not_a_thousand_distinct_users():
    data = b.stats([block()], 100)
    g = data['g0']
    assert g['same_per_centre'] == 1000
    assert g['same_repeat_fraction'] == .999
    assert g['same_per_person_day'] == .001
    assert g['shares']['same_three'] == 1000/1010
    assert g['shares']['same_centres'] == 1/11
    assert g['shares']['medium'] == 0
    assert g['other_per_centre'] is None
    assert g['shares']['pay'] is None
    assert data['new']['contribution'] == .15
    assert data['new']['coverage'] == .30


def test_repeated_users_are_new_person_days_and_new_group_is_time_local():
    data = b.stats([block(), block(111,range(25))], 100)
    assert data['rare']['counts']['same_centres'] == 2
    assert data['rest']['counts']['same_centres'] == 20
    assert data['new']['counts']['same_centres'] == 10
    assert data['new']['shares']['medium'] == .5
    assert data['all']['days'] == 20


def test_reversals_are_not_three_good_visits():
    item = block()
    p = item['products']
    p['same_two'][0] = 32
    p['other_three'][0] = 9
    p['other_centres'][0] = 6
    p['active'][0] = p['change'][0] = 1041
    stats = b.stats([item],100)['rare']
    assert stats['same_fraction'] == 1000/1009
    assert stats['other_per_centre'] == 1.5
    assert stats['same_per_change'] == 1000/1041


@pytest.mark.parametrize('bad', ['more', 'overlap', 'no_lag', 'empty'])
def test_impossible_counts_or_missing_history_rejected(bad):
    item = block()
    if bad == 'more':
        item['products']['same_centres'][0] = 1001
    elif bad == 'overlap':
        item['products']['same_two'][0] = 1
    elif bad == 'no_lag':
        item['low'] = None
    with pytest.raises(ValueError):
        b.stats([] if bad == 'empty' else [item], 100)

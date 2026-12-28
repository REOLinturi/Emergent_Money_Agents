from itertools import combinations, product
from pathlib import Path

import numpy as np
import pytest

from scripts import gpu_buyer_audit as audit, gpu_buyer_pressure as pressure


def test_null_matches_enumeration():
    links = np.array([[0, 1, 2], [2, 0, 3], [3, 0, 1], [1, 4, 3]])
    selected = np.array([[1, 0, 1], [0, 1, 0], [1, 1, 0], [0, 0, 0]], dtype=bool)
    stats, counts = pressure.pairs(links, selected, 5)
    assert counts.tolist() == [3, 0, 1, 1, 0]
    assert stats['pairs'] == 3 and stats['shared_edges'] == 3
    draws = [list(combinations(row, int(mask.sum()))) for row, mask in zip(links, selected)]
    matches = [sum(len(set(a) & set(b)) for a, b in combinations(choice, 2))
               for choice in product(*draws)]
    assert np.mean(matches) == pytest.approx(stats['null_pairs_x_k2']/9)


def toy():
    links = np.array([[2, 3], [2, 3], [1, 0], [0, 1]], dtype=np.int32)
    groups = [np.array([0, 1]), np.array([2, 3])]
    packed = np.zeros((4, 2, 2), dtype=np.uint64)
    status = np.zeros((2, 4, 3), dtype=np.int32)
    packed[0, 0, 0] = 5+(5 << 16)
    packed[1, 0, 0] = 3+(1 << 16)+(1 << 32)+(2 << 48)
    packed[0, 1, 1] = 10000+(10000 << 16)
    status[0, 0] = [5, 5, 0]
    status[0, 1] = [3, 1, 1]
    status[1, 0] = [10000, 10000, 0]
    return links, groups, packed, status


def test_only_different_actors_same_group_and_phase_count():
    stats = pressure.measure(*toy())
    assert stats['listed']['pairs'] == 4
    a, b = stats['consumption'], stats['inventory']
    assert a['settled']['edges'] == 2 and a['settled']['pairs'] == 1
    assert a['settled']['null_pairs_x_k2'] == 2
    assert a['settled_shared_sales'] == 6 and a['stale'] == 1 and a['waited'] == 2
    assert b['settled']['pairs'] == b['settled_shared_sales'] == 0
    assert b['settled']['edges'] == 1 and b['daily_sales']['peak'] == 10000
    assert b['listed_shared_sales'] == 10000
    links, groups, packed, status = toy()
    other = pressure.measure(links, [np.array([0]), np.array([1]), groups[1]],
                             packed & np.uint64(0xffffffff), np.minimum(status, [10000, 10000, 0]))
    assert other['consumption']['settled']['pairs'] == 0
    assert other['consumption']['settled']['day']['pairs'] == 1


def test_two_fresh_customers_can_have_only_one_settlement():
    links, groups, packed, status = toy()
    packed[1, 0, 0] = (1 << 32)+1
    status[0, 1] = [1, 0, 1]
    c = pressure.measure(links, groups, packed, status)['consumption']
    assert c['tried']['pairs'] == 1 and c['settled']['pairs'] == 0
    assert c['tried_shared_attempts'] == 6 and not c['settled_shared_sales']


@pytest.mark.parametrize('bad', ['stale', 'blocked', 'status', 'duplicate', 'missing', 'self', 'calendar'])
def test_invalid_observation_rejected(bad):
    links, groups, packed, status = toy()
    if bad == 'stale':
        packed[1, 0] = [0, (1 << 32)+1]
        status[0, 1] = [1, 0, 1]
    if bad == 'blocked':
        packed[0, 1, 1] = (1 << 48)+10000+(10000 << 16)
    if bad == 'status':
        status[0, 1, 1] = 0
    if bad == 'duplicate':
        links[0] = [2, 2]
    if bad == 'missing':
        links[2, 0] = -1
    if bad == 'self':
        links[2, 0] = 2
    if bad == 'calendar':
        groups[0] = np.array([0, 2])
    with pytest.raises(ValueError):
        pressure.measure(links, groups, packed, status)


def test_instrument_only_after_unlock(monkeypatch):
    s = pressure.program()
    assert s.index('atomicExch(bank.locks+p,0);') < s.index('bank.pressure[at]')
    assert s.count('bank.pressure[') == 1
    monkeypatch.setattr(pressure.turn, 'program', lambda: 'other version')
    with pytest.raises(ValueError, match='Unexpected G60'):
        pressure.program()


def test_audit_catches_a_wrong_partner_even_with_matching_buyer_totals():
    links, groups, packed, status = toy()
    owners = groups[0]
    log = np.zeros((8, 14))
    log[:, 1] = 2
    log[:, 2] = 2
    log[5:, 0] = log[5:, 13] = 1
    log[6, 6] = 7
    log[7, 6] = 1
    raw = packed[owners, 0].copy()
    assert audit.by_partner(log, owners, links, 0, raw) == [8, 6, 1]
    pressure.fields(raw[:, ::-1], status[0, owners])
    with pytest.raises(ValueError, match='per-partner'):
        audit.by_partner(log, owners, links, 0, raw[:, ::-1])
    log[2, 2] = 3
    with pytest.raises(ValueError, match='Mismatched contact'):
        audit.by_partner(log, owners, links, 0, raw)
    log[2, 4] = -1
    with pytest.raises(ValueError, match='Out-of-range'):
        audit.by_partner(log, owners, links, 0, raw)


def aggregate(key):
    return pressure.g.load(Path(__file__).resolve().parents[1]/'experiment_results'/f'gpu_{key}.json')


@pytest.mark.parametrize('trial', ['quiet2164', 'busy2165', 'middle1500', 'final3000'])
def test_public_observer_bounds_and_match_to_timed_calendar(trial):
    result = aggregate('buyer_pressure_'+trial)
    timing = aggregate('scale_turn_'+trial)
    for field in ('day', 'archive', 'seed', 'standard', 'oracle', 'simulation_seed',
                  'priority', 'gpu', 'independent'):
        assert result[field] == timing[field]
    assert result['observer_base'] == timing['kernel']
    assert result['kernel'] == pressure.g.sha(pressure.program().encode())
    assert result['competition']['checked'] == 10000
    assert result['competition']['packets'] == 1_822_000_000
    left = {(row['n'], row['width']): row for row in timing['rows']}
    small = []
    for row in result['rows']:
        n = row['n']
        if n == 10000:
            small.append(row)
        else:
            timed = left.pop((n, row['width']))
            for field in ('links', 'back', 'order', 'sizes', 'shared', 'common', 'groups'):
                assert row[field] == timed[field]
        listed = row['listed']
        assert listed['edges'] == n*100
        assert listed['pairs'] == round(row['common_per_owner']*n/2)
        assert listed['shared_edges'] == round(row['shared']*n*100)
        t = row['totals']
        for field in ('attempts', 'stale'):
            assert row['consumption'][field]+row['inventory'][field] == t[field]
        for stage in ('consumption', 'inventory'):
            s = row[stage]
            assert s['sales'] == s['daily_sales']['total'] == t[stage]
            assert s['settled']['edges'] <= s['tried']['edges'] <= listed['edges']
            assert s['settled']['pairs'] <= s['tried']['pairs'] <= listed['pairs']
            assert s['settled_shared_sales'] <= s['listed_shared_sales'] <= s['sales']
            assert max(s['waited'], s['stale']) <= s['tried_shared_attempts'] <= s['attempts']
            for side in ('tried', 'settled'):
                assert 0 < s[side]['null_pairs_x_k2'] <= listed['pairs']*10000
                assert s[side]['edges'] == s[side]['day']['total']
            for c in (listed['day'], s['tried']['day'], s['settled']['day'], s['daily_sales']):
                assert c['top_n'] == n//100 and c['unique'] <= n
                assert c['sum_sq'] == 2*c['pairs']+c['total']
                assert c['peak'] <= c['top_count'] <= c['total']
    assert not left and len(result['rows']) == 6
    if small:
        assert len(small) == 2
        for field in ('links', 'back', 'order', 'sizes', 'maximum'):
            assert small[0][field] == small[1][field]


def test_public_slot_audit_belongs_to_same_fixture_not_a_fifth_state():
    checked = aggregate('buyer_audit')
    pilot = aggregate('buyer_pressure_trial')
    for field in ('kernel', 'day', 'archive', 'simulation_seed', 'seed'):
        assert checked[field] == pilot[field]
    for field in ('order', 'sizes', 'groups'):
        assert checked[field] == pilot['rows'][0][field]
    assert checked['partner_cells'] == 2_000_000
    assert [row[1] for row in checked['checked']] == [
        checked['totals']['consumption'], checked['totals']['inventory']]
    assert np.sum(checked['checked'], axis=0).tolist() == [
        checked['totals'][s] for s in ('attempts', 'trades', 'stale')]

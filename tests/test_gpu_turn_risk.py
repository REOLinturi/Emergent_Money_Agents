"""An incident report is not a successful experiment or a new stop condition."""
import json

import pytest

from scripts import gpu_turn_risk as r


def event(*codes):
    return dict(status='interrupted', last_completed=246, plan=dict(population=20000),
                settlement_rejection=dict(day=247, count=len(codes),
                    first=[dict(stage=1, actor=98765, status=[code, 9987, 1]) for code in codes]))


def test_rejection_minimizes_private_data_and_does_not_infer_from_silence():
    info = event(-1, -10)
    info['error'] = 'sensitive local details'
    x = r.interruption(info)
    assert 'sensitive' not in json.dumps(x) and '98765' not in json.dumps(x)
    assert x['reason'] == 'attempt_limit'
    assert x['limits'] == [dict(stage=1, accepted=9987, stale=1, other=12)]
    assert r.interruption(dict(status='interrupted')) == dict(reason='undetermined')
    assert r.interruption(dict(status='complete')) is None
    with pytest.raises(ValueError):
        r.interruption(dict(status='running'))


def test_not_executed_and_lock_timeout_are_not_an_attempt_limit():
    assert r.interruption(event(-3, -10))['reason'] == 'lock_timeout'
    assert r.interruption(event(-10))['reason'] == 'undetermined'
    assert r.interruption(event(-2))['reason'] == 'unbookable'
    assert r.interruption(event(-2, -1))['reason'] == 'multiple'
    info = event(*([-10]*10))
    info['settlement_rejection']['count'] = 35
    assert r.interruption(info)['truncated']
    assert r.interruption(info)['reason'] == 'undetermined'
    with pytest.raises(ValueError):
        r.interruption(event(-4))
    with pytest.raises(ValueError):
        r.interruption(dict(event(-1), last_completed=247))
    info = event(-1)
    info['settlement_rejection']['first'][0]['status'] = [-1, 9999, 2]
    with pytest.raises(ValueError):
        r.interruption(info)


def test_one_warning_per_day_including_the_last_day_before_a_known_cut():
    rows = [(p, 5, 6) for p in (3456, 12, 3000, 3)]
    cut = r.scan(rows, 3000, 2, True)
    assert cut == dict(signals=2, censored=0, before_stop=1, without_stop=1, alerted=True)
    assert r.scan(rows, 3000, 1, True)['alerted'] is False
    assert r.scan(rows, 3000, 1, False)['alerted'] is None
    assert r.scan(rows, 3000, 2, False) == dict(
        signals=2, censored=1, before_stop=0, without_stop=1, alerted=None)
    assert r.scan(rows, 3000, 4, True)['before_stop'] == 2
    assert r.scan([], 3000, 2, True)['alerted'] is None
    assert r.summary([], None)['all_days'] is None
    assert r.summary(rows, r.interruption(event(-3)))['cutoffs']['3000']['windows']['2']['censored'] == 1


def test_alignment_counts_only_the_complete_prefix_with_a_full_address_book():
    a = [dict(cycle=t, start=t-1, layout=dict(mean_friends=t-1), population=10000,
              accepted=15, peak=3256) for t in range(1, 102)]
    b = [dict(cycle=t, trades=15, same_three=3, other_three=7) for t in range(1, 102)]
    assert r.prefix(a, b, 101, 10000) == [(3256, 3, 7)]
    with pytest.raises(ValueError):
        r.prefix(a, b, 100, 10000)
    with pytest.raises(ValueError):
        r.prefix(a, list(reversed(b)), 101, 10000)
    b[-1]['trades'] += 1
    with pytest.raises(ValueError):
        r.prefix(a, b, 101, 10000)

"""Only closed, full-contact G60 days enter the longest-turn time budget."""
from dataclasses import replace
import math
from pathlib import Path

import pytest

from scripts import gpu_turn_latency as lat


def record(**change):
    return dict(dict(cycle=101, population=10000, layout=dict(mean_friends=100),
                     proposed=10000, accepted=9000, stale=500, consumption=450, inventory=8550,
                     device=1., wall=2., peak=800), **change)


def day(cycle, **change):
    return lat.Day.from_record(record(cycle=cycle, **change), 10000)


def sample(seed, days):
    return (dict(population=10000, seed=seed, sm=89, through=100+len(days), status='interrupted'),
            days)


def test_counts_stale_in_peak_not_in_accepted():
    ok = record(peak=10000, proposed=9800, stale=200)
    assert lat.Day.from_record(ok, 10000).peak == 10000
    with pytest.raises(ValueError):
        lat.Day.from_record(dict(ok, stale=199), 10000)


@pytest.mark.parametrize('bad', [
    dict(cycle=100), dict(peak=10001), dict(peak=-1), dict(accepted=10001),
    dict(population=20000), dict(inventory=8600), dict(device=0), dict(device=math.inf),
    dict(wall=math.nan), dict(device=2.1), dict(stale=-1), dict(proposed=0),
    dict(accepted=0), dict(layout=dict(mean_friends=99)), dict(proposed=99_000_000),
])
def test_bad_row(bad):
    with pytest.raises(ValueError):
        lat.Day.from_record(record(**bad), 10000)


def test_match_controls_uses_day_not_latency_and_breaks_ties_in_date_order():
    days = [day(i, device=1.5 if i <= 105 else 1.) for i in range(101, 110)]
    days[4] = replace(days[4], peak=1500)
    assert [d.cycle for d in lat.controls(days, 4, 4, .03)] == [104, 106, 103, 107, 102]
    assert [d.cycle for d in lat.controls(days, 4, 1, .03)] == [104, 106]


def test_exclude_nearby_long_days_and_wrong_trade_mix():
    days = [day(101), day(102, peak=1500), day(103, peak=3000),
            day(104, stale=700), day(105, consumption=600, inventory=8400),
            day(106, proposed=10500), day(107, accepted=9500, inventory=9050)]
    assert [d.cycle for d in lat.controls(days, 2, 40, .03)] == [101]


def test_require_three_dates_inside_same_run():
    a = sample(2161, [day(101), day(102, peak=3000), day(103)])
    b = sample(2162, [day(i) for i in range(101, 110)])
    result = lat.compare([a, b], 40, .03)['bands']['3000']
    assert result == dict(n=1, matched=0, above=0, median_relative_change=None)
    with pytest.raises(ValueError):
        lat.report([a, a])
    with pytest.raises(ValueError):
        lat.report([a, (dict(b[0], sm=120), b[1])])


def test_elapsed_shares_not_matched_differences():
    row = sample(2161, [day(101), day(102), day(103), day(104, peak=3000, device=2.),
                        day(105, peak=5000, device=.5)])
    stats = lat.summarize([row])
    assert stats['cumulative']['3000']['count'] == 2
    assert stats['cumulative']['3000']['wall_share'] == pytest.approx(2/5)
    assert stats['cumulative']['5000']['device_share'] == pytest.approx(.5/5.5)
    paired = stats['matching'][1]
    assert paired['bands']['3000']['n'] == paired['bands']['5000']['matched'] == 1
    assert paired['bands']['5000']['median_relative_change'] == -.5
    assert paired['signed_seconds'] == .5
    assert paired['signed_share'] == pytest.approx(.5/5.5)


def test_reject_incomplete_or_changing_journal(tmp_path, monkeypatch):
    file = tmp_path/'days.jsonl'
    file.write_bytes(lat.g.encoded(record()))
    meta = dict(population=10000, seed=2161, sm=89, through=101, status='interrupted')
    monkeypatch.setattr(lat.risk, 'inspect', lambda _: meta)
    with pytest.raises(ValueError, match='Missing days'):
        lat.read_run(tmp_path)

    def inconsistent(_):
        file.write_bytes(b'')
        return meta
    monkeypatch.setattr(lat.risk, 'inspect', inconsistent)
    with pytest.raises(ValueError, match='changed'):
        lat.read_run(tmp_path)


def test_published_aggregate_has_closed_denominators():
    source = Path(__file__).resolve().parents[1]/'experiment_results/gpu_turn_latency.json'
    data = lat.g.load(source)
    assert data['diagnostic_only'] and data['first_day'] == 101 and data['turn_limit'] == 10000
    assert len({lat.g.token(m['journal_sha256']) for m in data['sources']}) == 8
    for n, result in data['populations'].items():
        sources = [m for m in data['sources'] if m['population'] == int(n)]
        for name, stats in result.items():
            days = sum(m['through']-100 for m in sources
                       if name == 'all_completed_days' or m['status'] == 'complete')
            assert stats['days'] == days
            for match in stats['matching']:
                assert match['signed_share'] == pytest.approx(match['signed_seconds']/stats['device'])
                for lower, cut in stats['cumulative'].items():
                    assert sum(row['n'] for key, row in match['bands'].items()
                               if int(key) >= int(lower)) == cut['count']
                    assert cut['day_share'] == pytest.approx(cut['count']/days)
                    band = match['bands'][lower]
                    assert 0 <= band['above'] <= band['matched'] <= band['n']

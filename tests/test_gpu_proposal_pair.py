"""Exercise the V2 pair without simulator imports or remote work."""
import json

import pytest

from scripts import gpu_exchange as g, gpu_proposal_pair as pair, gpu_relay as r
from test_gpu_relay import FIRST, box, deliver, fake_run, invite, tower


def counts(n=0):
    return dict(proposal_limit=10000, peak_proposals=10000 if n else 0,
                peak_checks=10001 if n else 0, capped_inventory=2*n,
                capped_consumption=0, natural_at_limit=n)


def observation(day, n):
    return dict(through=day, population=50000, endings=counts(n))


def trial(key):
    job = r.preset(key)
    n = job['population']
    doc = fake_run(job, money=True)
    doc.update(schema=2, kernel=g.PROPOSAL_KERNEL, runtime=g.PROPOSAL_CODE,
               native=g.PROPOSAL_NATIVE, endings=counts(2))
    data = doc['data']
    for day in (100, *range(500, 3001, 500)):
        data['networks'].append(dict(day=day, population=n, directed_arcs=n*100,
                                    mutual_pairs=n*50, one_way=0, no_incoming=0,
                                    max_incoming=100, contact_hhi=1/n, top_one_pct_share=.01))
    data['checkpoints'] = [[day, 'e'*64] for day in range(500, 3001, 500)]
    data['clocks']['seconds'] = [n/50000]*3000
    data['clocks']['saved_seconds'][499::500] = [.5]*6
    return doc


def test_interval_counts_are_deltas_not_totals():
    days = [observation(d, n) for d, n in [(0, 0), (600, 4), (200, 1), (200, 1)]]
    assert pair.ending_history(days) == [
        dict(start=1, through=200, capped_inventory=2, capped_consumption=0, natural_at_limit=1),
        dict(start=201, through=600, capped_inventory=6, capped_consumption=0, natural_at_limit=3)]


@pytest.mark.parametrize('day, n', [(201, 0), (200, 2), (201, 25002)])
def test_bad_intervals(day, n):
    with pytest.raises(ValueError):
        pair.ending_history([observation(200, 1), observation(day, n)])


def test_wrong_day_zero():
    doc = observation(0, 0)
    doc['endings']['peak_checks'] = 1
    with pytest.raises(ValueError):
        pair.ending_history([doc])


def test_rejects_bad_series():
    doc = trial(pair.SMALL)
    data = doc['data']
    graph = data['networks'].pop()
    with pytest.raises(ValueError, match='six checkpoint graphs'):
        pair.read_result(doc)
    data['networks'].append(graph)
    early = data['networks'].pop(0)
    with pytest.raises(ValueError, match='day 100'):
        pair.read_result(doc)
    data['networks'].insert(0, dict(early, max_incoming=0))
    with pytest.raises(ValueError, match='Invalid day 100 graph'):
        pair.read_result(doc)
    data['networks'][0] = early
    data['clocks']['choices'][900][-1] = 100
    with pytest.raises(ValueError, match='contact choices'):
        pair.read_result(doc)
    data['clocks']['choices'][900][-1] = 0
    data['clocks']['saved_seconds'][100] = 1
    with pytest.raises(ValueError, match='Nonpositive'):
        pair.read_result(doc)


def test_proposal_pair_only_after_verified_envelopes(box):
    assert not pair.read_pair(box)['reports']
    tower(box, 'seen')
    deliver(box, fake_run(r.preset(r.EXISTING)))
    tower(box, 'sent')
    for old in (FIRST, 'tower-050k-m2161'):
        invite(box, old)
        tower(box, 'reserved', key=old)
        draft = fake_run(r.preset(old), end=19)
        deliver(box, dict(draft, status='interrupted', target=3000, through=19, saved=None,
                          data=None, money=True, observer=g.OBSERVER))
        tower(box, 'skipped', 'interrupted', key=old)
    for key in pair.OLD:
        for state in ('requested', 'seen', 'reserved'):
            tower(box, state, key=key)
        doc = trial(key)
        deliver(box, dict(doc, status='running', through=200, data=None, saved=None, endings=counts(1)))
        pending = pair.read_pair(box)
        assert pending['jobs'][key]['interrupted_at'] == 19
        assert 'ls' not in pending['jobs'][key]['last']
        assert key not in pending['reports'] and pending['comparison'] is None
        assert pair.render(pending).count('201–3 000') == len(pending['reports'])
        deliver(box, doc)
        assert key not in pair.read_pair(box)['reports']
        tower(box, 'sent', key=key)
        if key == pair.SMALL:
            assert pair.read_pair(box)['comparison'] is None
            r.mark(box, key, 'laptop', 'received')
    data = pair.read_pair(box)
    small = data['reports'][pair.SMALL]
    assert small['time']['seconds'] == 3000 and small['time']['saved'] == 3
    assert small['time']['per_full_day_excluding_saves'] == pytest.approx(2897/2900)
    assert small['stats']['one_way'] is None and small['stats']['medium'] is None
    assert small['periods']['3000']['last_max_incoming'] == 100
    assert small['initial_network']['day'] == 100
    assert small['budget']['inventory_ppm'] == pytest.approx(4/150)
    assert data['comparison']['seconds_ratio'] == 2 and data['comparison']['throughput_ratio'] == 1
    assert data['comparison']['differences']['medium'] is None
    assert data['comparison']['differences']['living_standard_median'] == 0
    assert json.dumps(data, allow_nan=False)
    page = pair.render(data)
    assert '2,000-kertainen' in page and '201–3 000' in page and 'ei tietoa' in page
    assert '1,00 → 1,00' in page and 'ei tietoa → ei tietoa' in page
    small['native'] = 'f'*64
    with pytest.raises(ValueError, match='Incomparable'):
        pair.contrast(data['reports'])

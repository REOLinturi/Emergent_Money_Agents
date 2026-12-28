"""No GPU, remote access or long economy required."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import gpu_packet_probe as packet, gpu_overlap_projection as projection
from scripts import gpu_calendar_dag as dag
from scripts import gpu_memory_envelope as memory
from scripts import gpu_exchange
from scripts.parallel_lab import day

ROOT = Path(__file__).resolve().parents[1]


def test_variant_bounds():
    src = day.program(8, True, True)
    assert packet.variant(src, 'original') == src
    assert packet.variant(src, 'calendar') == src
    assert packet.variant(src, 'joint') == packet.variant(src, 'quotes')
    assert packet.COPY in packet.variant(src, 'quotes')
    assert packet.COPY not in packet.variant(src, 'inplace')
    assert packet.variant(src, 'quotes').replace(packet.COPY, '') == (
        packet.variant(src, 'refresh').replace('            // Packet image is the working copy.', ''))
    for arm in ('quotes', 'refresh', 'counts'):
        changed = packet.variant(src, arm)
        assert changed.count('if(inventory_stage && s>=0)') == 1
        assert changed.count('b[g]=bank[p*n+g];') == 2
        assert ('after_direct[(i*k+s)*n+g]' in changed) == (arm == 'counts')
    for bad in (src + packet.ENTRY, src.replace(packet.COPY, '')):
        with pytest.raises(ValueError):
            packet.variant(bad, 'refresh')
    with pytest.raises(ValueError):
        packet.variant(src, 'ignore_failed_offers')


def test_reverse_order():
    arms = ('original', 'quotes', 'inplace', 'refresh')
    schedule = list(packet.rotation(arms, 4))
    for block in (0, 2):
        assert [x for i, x in schedule if i == block] == [x for i, x in reversed(schedule) if i == block+1]
    for bad in (['original'], ['inplace', 'original'], ['original', 'quotes', 'quotes']):
        with pytest.raises(ValueError):
            list(packet.rotation(bad, 1))


def mock_packet(change):
    def reference(grid, threads, args):
        args[11].fill(0.)
        args[12].fill(0.)

    def working(grid, threads, args):
        reference(grid, threads, args)
        if change and args[10] == 1:
            args[change][0, 1] = -0.

    item = packet.Packet('quotes', {'quotes': SimpleNamespace(packet=working)}, True)
    item.standard = SimpleNamespace(packet=reference)
    item.info = np.empty((1, 81000), dtype=np.float32)
    item.image = np.empty((1, 10100), dtype=np.float64)
    item.dev = SimpleNamespace(cycle=1, info=item.info.copy(), image=item.image.copy())

    def stage(ids, s):
        item.packet((1, 101), (128,), (100, 100, ids, *([0]*7), s, item.dev.info, item.dev.image))

    return item, stage


def test_same_path_audit():
    item, stage = mock_packet(None)
    ids = [5]
    with pytest.raises(ValueError):
        stage(ids, 1)
    stage(ids, 0)
    with pytest.raises(AssertionError):
        item.verification(1)
    with pytest.raises(ValueError):
        stage([6], 1)
    stage(ids, 1)
    assert item.verification(1)['owners'] == [1, 1]
    for field in (11, 12):
        _, stage = mock_packet(field)
        stage(ids, 0)
        with pytest.raises(AssertionError):
            stage(ids, 1)


def test_hand_count():
    # 200 people each choose the next 100. At distance 100 the two
    # directions meet; all other selections are one-way.
    g = dict(population=200, directed_arcs=20000, one_way=19800, mutual_pairs=100,
             max_incoming=100, no_incoming=0, top_one_pct_share=.01, day=500, contact_hhi=.005)
    row = projection.overlap(g)
    average = sum(max(0, 100-min(d, 200-d)) for d in range(1, 200))/199
    assert row['shared'] == average
    assert projection.scenario(row, 200, 200, 1)['other_references_per_slot'] == 0.
    assert projection.scenario(row, 200, 200, 200)['other_references_per_slot'] == 99.
    with pytest.raises(ValueError):
        projection.scenario(row, 200, 199, 1)
    for bad in (dict(one_way=19999), dict(contact_hhi=.006), dict(contact_hhi=.00500001),
                dict(directed_arcs=19999), dict(max_incoming=250), dict(no_incoming=3)):
        with pytest.raises(ValueError):
            projection.overlap({**g, **bad})


def test_check_aggregate_overlap_against_actual_directed_lists():
    folder = ROOT/'experiment_results'
    calendar = json.loads((folder/'gpu_group_headroom_real.json').read_bytes())['rows']
    graphs = json.loads((folder/'gpu_overlap_verified.json').read_bytes())['results']
    expected = {(g['population'], g['seed'], x['day']): x for g in graphs
                if g['job'].startswith('laptop-') for x in g['networks']}
    assert len(calendar) == 10
    for item in calendar:
        row = expected[item['n'], item['seed'], item['cycle']]
        assert row['shared'] == item['random_pair_common']
        assert row['peak'] == item['peak_degree']


@pytest.mark.parametrize('size', [(0, 100), (1_000_001, 100), (100, 129), (509, 0)])
def test_calendar_budget(size):
    with pytest.raises(ValueError):
        dag.budget(*size)


def test_host_fallback_uses_complete_book():
    links = np.array([[-1], [0], [0]], dtype=np.int32)
    perm = np.array([2,0,1], dtype=np.int32)
    device = SimpleNamespace(solve=lambda a, b: (None, None, {'fallback': 'wide'}))
    host = SimpleNamespace(lab_directed_groups=lambda a, b: (a, b))
    a,b,status = dag.solve_or_host(device, links, perm, host)
    assert status['fallback'] == 'wide' and a is links and b is perm


def test_calendar_timing_keeps_all_assignments():
    folder = ROOT/'experiment_results'
    host = json.loads((folder/'gpu_calendar_scale.json').read_bytes())
    paired = json.loads((folder/'gpu_dag_scale.json').read_bytes())
    assert host['completed'] and paired['completed'] and host['native'] == paired['native']
    assert [p['population'] for p in paired['panels']] == [20000,100000,1000000]
    for old, new in zip(host['panels'],paired['panels'],strict=True):
        assert old['graph_sha256'] == new['graph_sha256']
        assert len(new['samples']) == 8
        for t, p in zip(old['times'], new['samples'], strict=True):
            assert p['fallback'] is None
            for key in ('seed', 'width', 'order_hash', 'widths_hash', 'colours', 'groups'):
                assert t[key] == p[key]


def test_changing_addresses_and_spill_guards():
    folder = ROOT/'experiment_results'
    data = json.loads((folder/'gpu_dag_changing.json').read_bytes())
    corners = data['corners']
    assert corners['changing'] == dict(graphs=113, owners=509, slots=100, replacements=6108, mismatches=0)
    assert corners['invalid_rejected'] == 6 and corners['popular']['incoming'] == 599
    assert corners['deep']['fallback'] == 'deep' and corners['141']['fallback'] == 'wide'
    assert data['kernel'] == dag.kernel_digest()


@pytest.mark.parametrize('name', ['first', 'cross20', 'serial20', 'focus100', 'joint20', 'joint100'])
def test_audited_calendar_and_packets(name):
    folder = ROOT/'experiment_results'
    data = json.loads((folder/f'gpu_packet_{name}.json').read_bytes())
    assert data['completed'] and data['priority'] == 64
    assert data['money'] == (name.endswith('20') or name == 'first')
    if data['money']:
        assert data['observer'] == gpu_exchange.OBSERVER
    if 'calendar' in data:
        assert data['calendar'] == dag.kernel_digest()
    source = day.program(8, True, True)
    for arm, digest in data['kernels'].items():
        assert hashlib.sha256(packet.variant(source,arm).encode()).hexdigest() == digest
    if name in ('first','serial20'):
        assert set(data['serial']) == set(data['kernels'])
        for info in data['serial'].values():
            assert info == dict(seed=2161, accepted=1408991, directed=59216, fields=71, days=105)
    for panel in data['panels']:
        assert panel['population'] == panel['copies'] * 20_000
        assert panel['seed'] == 2161
        assert panel['width'] in (512, 1024, 2048)
        first = panel['checks']['original']
        assert set(panel['checks']) == set(data['kernels'])
        for arm, row in panel['checks'].items():
            assert row['owners'] == [panel['population']]*2
            assert row['mismatches'] == 0 and row['typed_fields_per_packet'] == 91100
            assert row['schedule'] == first['schedule'] and row['groups'] == first['groups']
            assert row.get('calendar',False) == (arm in packet.CALENDAR)
        assert len(panel['runs']) == data['repeats'] * len(data['kernels'])
        for block in range(data['repeats']):
            trials = [r for r in panel['runs'] if r['block']==block]
            assert {r['arm'] for r in trials} == set(data['kernels'])
            for entry in trials:
                clocks = entry['clocks']
                assert len(clocks) == data['days']
                assert clocks[0]['schedule'] == first['schedule']
                assert first['groups'] == [clocks[0]['groups']]*2
                for i, t in enumerate(clocks,1):
                    assert t['cycle'] == panel['through']+i and t['wall'] >= t['device'] > 0
                    assert 0 < t['accepted'] == t['inventory']+t['consumption'] <= t['proposed']
                    assert ('events' in t) == data['profile']
                    if data['profile']:
                        assert sum(t['events'].values()) == pytest.approx(t['device'])


def test_memory_before_address_change():
    n = 509
    days = [dict(population=n, start=i, cycle=i+1, page_count=n*10*min(i,20),
                 layout=dict(mean_friends=min(i,100))) for i in range(3000)]
    x = memory.page_bounds(n, days)
    assert x['pages_at_peak'] == 2 and x['pages_upper'] == 2.13
    with pytest.raises(ValueError):
        memory.page_bounds(n, days[1:])
    days[111]['layout']['mean_friends'] = 99
    with pytest.raises(ValueError):
        memory.page_bounds(n, days)


def test_memory_envelope_and_identifier_guards():
    folder = ROOT/'experiment_results'
    data = json.loads((folder/'gpu_memory_verified.json').read_bytes())
    assert len({r['last_state'] for r in data['runs']}) == 6
    for r in data['runs']:
        assert 0 < r['max_intraday_bound'] - r['peak_closed'] <= 13*r['population']
        assert r['pages_at_peak'] <= r['pages_upper'] < 5
    assert memory.envelope(131072, 512, 8)['fits_id_encoding']
    assert not memory.envelope(131073, 512, 8)['fits_id_encoding']
    for x in data['scenarios']:
        assert x == memory.envelope(x['n'], x['width'], x['pages'])
        assert x['additional_calendar'] == dag.budget(x['n'],100)
        if x['n'] == 1_000_000:
            assert not x['inside_population_guard'] and not x['fits_ledger_int32']
            assert x['money_capacity'] == 2**34

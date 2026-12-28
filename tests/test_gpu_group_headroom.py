"""Independent checks for the CPU calendar study and GPU probe guardrails."""
import json
from itertools import combinations
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import gpu_group_headroom as head
from scripts import gpu_inventory_summary as inventory
from scripts import gpu_lift_fixture as lift
from scripts import gpu_width_probe as probe
from scripts.parallel_lab import population


def test_common_is_counted_by_pair_not_by_address():
    links = np.array([[3,4], [3,4], [3,5], [0,1], [1,2], [0,1]], np.int32)
    groups = [np.arange(3), np.arange(3,6)]
    result = head.overlap(links, groups)
    brute = sum(len(set(links[i]) & set(links[j])) for g in groups for i,j in combinations(g,2))
    assert brute == 8
    assert result['common_per_owner'] == 16/6
    assert result['common_per_pair'] == 8/6
    assert result['common_triples'] == brute
    assert result['shared_address_share'] == 10/12
    assert result['max_in_group'] == 3
    assert result['different_addresses'] == 6


def test_one_way_and_missing_service():
    links = np.array([[2],[2],[3],[0]], np.int32)
    with pytest.raises(ValueError, match='simultaneously'):
        head.overlap(links, [np.array([0,2]),np.array([1,3])])
    with pytest.raises(ValueError, match='Incomplete'):
        head.overlap(links, [np.array([0,1]),np.array([1,3])])
    tiny = head.overlap(links, [np.array([i]) for i in range(4)])
    assert tiny['common_per_pair'] is None
    assert tiny['shared_address_share'] == 0


def test_candidate_replay_matches_real_calendar():
    from emergent_money.legacy_search_backend import _load_native_search_module
    if not hasattr(_load_native_search_module(), 'lab_directed_groups'):
        pytest.skip('Needs the isolated lab extension')
    rng = np.random.default_rng(23)
    n = 75
    links = np.array([rng.choice(np.delete(np.arange(n), i), 4, replace=False)
                      for i in range(n)], dtype=np.int32)
    widths = [2,8,16,128]
    result = head.measure(links, 137, 16, 1, widths)
    brute = sum(len(set(links[i]) & set(links[j])) for i,j in combinations(range(n),2))
    assert result['random_pair_common'] == brute / (n*(n-1)//2)
    for w, row in zip(widths, result['schedules'], strict=True):
        groups, stats = population.fast_batches(links,137+1_000_003*16,w)
        assert row == dict(width=w, colours=stats['colours'], **head.overlap(links, groups))


def test_past_link_matches_lift_and_no_new_reverse():
    links = np.array([[1],[0],[0],[2]], np.int32)
    expanded, reverse = population.lift(links, 4, 7)
    assert np.array_equal(expanded % 4, np.tile(links,(4,1)))
    assert np.array_equal(reverse[:,0], np.tile([0,0,-1,-1],4))
    old = np.array([1,-1,1,2], np.int32)
    after = lift.address_past(links, old, expanded)
    assert np.all(after[::4] == expanded[::4,0])
    assert np.all(after[1::4] == -1)
    assert np.all(after[2::4] == [1,5,9,13])
    assert np.all(after[3::4] == expanded[3::4,0])


def test_only_scratch_is_resized():
    state = np.array([1.25, 3.75])
    dev = SimpleNamespace(cp=np, width=512, wallet=state, trace_limit=0, recognise=False,
                          both=True, fast_schedule=True)
    for k in ('idle','pay','image','local','evidence','info','trace','tickets'):
        setattr(dev,k,np.empty((512,3,7),np.float64))
    probe.resize(dev,1024)
    assert dev.width == 1024 and dev.wallet is state
    assert dev.info.shape == (1024,3,7) and dev.trace.dtype == np.float64
    with pytest.raises(ValueError):
        probe.resize(dev,4097)


def test_stream_stages_are_counted_once_and_restored():
    ticks = iter([0,5,21,30,34,76])
    class Marker:
        def record(self, stream):
            self.value = next(ticks)

    calls = []
    cuda = SimpleNamespace(Event=Marker, get_elapsed_time=lambda a,b: b.value-a.value)
    original = SimpleNamespace(packet=lambda *a: calls.append('quote'), inventory=lambda *a: calls.append('trade'))
    dev = SimpleNamespace(cp=SimpleNamespace(cuda=cuda), fun=original, stream=None, width=512)
    timer = probe.Timeline(dev)
    for stage in (0,1):
        args = [None]*26
        args[4], args[25] = np.arange(32), stage
        dev.fun.packet((32,101),(128,),())
        dev.fun.inventory((32,),(128,),args)
    result = timer.finish(dict(population=32,layout=dict(groups=1),device=.09))
    assert result == pytest.approx(dict(need_packet=.005,need_search=.016,stock_packet=.004,
                                        stock_search=.042,other_device=.023))
    assert calls == ['quote','trade']*2
    with pytest.raises(ValueError,match='Not all owners'):
        timer.finish(dict(population=32,layout=dict(groups=1),device=.09))
    timer.close()
    assert dev.fun is original


def test_controlled_order_and_headroom():
    assert [w for _,w in probe.order([512,1024], 4)] == [512,1024,1024,512,1024,512,512,1024]
    with pytest.raises(ValueError):
        list(probe.order([512,512],2))
    meta = dict(config=dict(population=20_000,active_acquaintances=100,acquaintances=100),
                pages=8, width=512, cycle=1500)
    assert probe.preflight(meta, 16*10**9, 4096, False, 5) > 10**10
    with pytest.raises(MemoryError):
        probe.preflight(meta, 16*10**9, 4096, True, 5)
    with pytest.raises(ValueError):
        probe.preflight(meta, 99*10**9, 4096, False, 6)
    meta['config']['active_acquaintances'] = 24
    with pytest.raises(ValueError):
        probe.preflight(meta, 99*10**9, 4096, False)


def test_extract_only_book_from_sealed_state(tmp_path):
    links = np.array([[1],[0],[0],[2]], np.int32)
    meta = dict(config=dict(seed=27, population=4, active_acquaintances=1, acquaintances=1),
                cycle=125, schema=[['padding',[3],'<f8'],['links',[4,1],'<i4']],
                base_bytes=40, bytes=42)
    (tmp_path/'body.bin').write_bytes(bytes(24)+links.tobytes()+bytes(2))
    (tmp_path/'manifest.json').write_text(json.dumps(meta))
    a, seed, cycle = head.network(tmp_path)
    assert np.array_equal(a, links) and (seed,cycle)==(27,125)
    (tmp_path/'body.bin').write_bytes(bytes(40))
    with pytest.raises(ValueError, match='Incomplete'):
        head.network(tmp_path)


def test_inventory_export_requires_all_timed_balances_and_no_owner_proofs():
    cfg = dict.fromkeys(('goods','acquaintances','active_acquaintances',
                         'demand_candidates','supply_candidates'), 100)
    cfg['population'] = 10_000
    data = dict(physical_gpus=1,variant='delta',priority=64,width=512,journal_budget=128,
                capacity=3072,seed=2281,folded=True,device='test',graph='a',kernel='b',
                multiprocessors=1,script='s',rows=[])
    for r in (100,10):
        trial = dict(seconds=r, sales=4, stale=1, total_attempts=6, posts=8, max_attempts=2,
                     max_residual=0., max_share=0.)
        data['rows'].append(dict(config=cfg,source='a',start=250,policy='colour',
                                 population=r*10_000,copies=r,timings=[trial]*3,median=r,
                                 allocated=180,graph=dict(groups=2),proofs=['unpublished']))
    result = inventory.summary(data)
    assert result['ratio'] == 10 and 'unpublished' not in json.dumps(result)
    data['rows'][0]['timings'][0]['max_share'] = 1.01
    with pytest.raises(ValueError,match='balance'):
        inventory.summary(data)

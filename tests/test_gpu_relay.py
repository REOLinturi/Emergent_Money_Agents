"""Exercise both sides of the relay on isolated folders without a GPU or a remote."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

from scripts import gpu_exchange as g, gpu_relay as r


FIRST, SECOND = list(r.PRESETS)[:2]


@pytest.fixture
def box(tmp_path, monkeypatch):
    monkeypatch.setattr(r, 'utc_now', lambda: '2026-12-27T18:00:00Z')
    g.publish_local(g.job_path(tmp_path, r.EXISTING), r.preset(r.EXISTING))
    r.mark(tmp_path, r.EXISTING, 'laptop', 'invite')
    return tmp_path


def tower(base, state, reason=None, key=r.EXISTING):
    return r.mark(base, key, 'tower', state, reason)


def invite(base, key):
    r.mark(base, key, 'laptop', 'invite')
    return tower(base, 'seen', key=key)


def fake_run(job, start=1, end=3000, seed=2161, money=False):
    """Small valid 3000-day aggregate without importing the simulator."""
    rows = [[d] + [0] * (len(g.METRICS)-1) for d in range(start, end+1)]
    for row in rows:
        row[g.METRICS.index('living_standard_median')] = 1.
    clocks = {k: [{'seconds': 1, 'saved_seconds': 0, 'unilateral_trades': 0,
                   'choices': [0, 0, job['population'], 0, 0, 0, 0]}[k]] * len(rows) for k in g.CLOCKS}
    data = dict(columns=list(g.METRICS), rows=rows, clocks=clocks, networks=[],
                checkpoints=[[end, 'e'*64]], products=[], windows=[])
    if money:
        data.update(products=list(g.PRODUCTS), windows=[
            [t, min(end, t+9), None if t == start else list(range(25)), [[0]*100]*len(g.PRODUCTS)]
            for t in range(start, end+1, 10)])
    return dict(schema=1, job=job['id'], request=r.digest(job), status='complete',
                population=job['population'], seed=seed, start=start, through=end, target=end,
                money=money, predecessor='e'*64 if start>1 else None, runtime='b'*64,
                native='a'*64, sm=120, model=g.MODEL, kernel=g.KERNEL,
                observer=g.OBSERVER if money else None, saved=end, recent=1, ls=0, data=data)


def deliver(base, doc):
    job = g.read_job(base, doc['job'])
    g.validate_response(job, doc)
    return g.publish_local(base/'responses'/job['id']/g.response_name(doc), doc)


def test_direct_proposal_measurements_are_separate_and_ordered(box):
    small, large = g.PROPOSAL_JOBS
    tower(box, 'seen')
    deliver(box, fake_run(r.preset(r.EXISTING)))
    tower(box, 'sent')
    with pytest.raises(ValueError):
        tower(box, 'requested', key=FIRST)
    for old in (FIRST, 'tower-050k-m2161'):
        invite(box,old)
        tower(box,'reserved',key=old)
        draft = fake_run(r.preset(old), end=19, money=False)
        deliver(box,dict(draft, status='interrupted', target=3000, through=19, saved=None,
                         data=None, money=True, observer=g.OBSERVER))
        tower(box,'skipped','interrupted',key=old)
    with pytest.raises(ValueError):
        tower(box,'requested',key=large)
    with pytest.raises(ValueError):
        r.mark(box,small,'laptop','invite')
    tower(box,'requested',key=small)
    tower(box,'seen',key=small)
    tower(box,'reserved',key=small)
    assert tower(box,'reserved',key=small) is None
    with pytest.raises(ValueError):
        tower(box,'requested',key=large)
    job = r.preset(small)
    doc = fake_run(job,money=True)
    with pytest.raises(ValueError):
        g.validate_response(job,doc)
    totals = dict(proposal_limit=10000, peak_proposals=10000, peak_checks=10001,
                  capped_inventory=2, capped_consumption=0, natural_at_limit=1)
    doc.update(schema=2,kernel=g.PROPOSAL_KERNEL, runtime=g.PROPOSAL_CODE,
               native=g.PROPOSAL_NATIVE,endings=totals)
    with pytest.raises(ValueError):
        g.validate_response(job,doc)  # missing intermediate checkpoints
    doc["data"]["checkpoints"]=[[day,'e'*64] for day in range(500,3001,500)]
    for bad in (dict(runtime='0'*64),dict(kernel=g.KERNEL),dict(schema=1),
                dict(endings=dict(totals,peak_proposals=9999)),
                dict(endings=dict(totals,peak_checks=20001)),dict(endings=dict(totals,extra=1))):
        with pytest.raises(ValueError):
            g.validate_response(job,dict(doc,**bad))
    deliver(box,doc)
    tower(box,'sent',key=small)
    tower(box,'requested',key=large)
    assert r.thread(box,large)[1][-1]['role']=='tower'
    r.mark(box,large,'laptop','hold')
    with pytest.raises(ValueError):
        tower(box,'seen',key=large)
    r.mark(box,small,'laptop','received')
    assert set(g.PROPOSAL_JOBS).isdisjoint(r.PRESETS)
    assert r.thread(box,'tower-050k-m2161')[1][-1]['event']=='skipped'


def test_proposal_request_cannot_be_substituted():
    job = g.proposal_job('tower-050k-p2161')
    assert g.validate_job(job)==job
    for bad in (dict(kernel=g.KERNEL),dict(revision=r.SIMULATOR),dict(population=100000),
                dict(seed=2162),dict(money=False),dict(machine='laptop'),dict(target=2500)):
        with pytest.raises(ValueError):
            g.validate_job(dict(job,**bad))
    with pytest.raises(ValueError):
        g.validate_job(dict(job,id='tower-050k-m2161'))


def test_dialogue_and_verified_continuation(box):
    key = r.EXISTING
    job = r.preset(key)
    assert list(r.inbox(box, 'tower'))[0]['next'] == 'acknowledge'
    assert r.mark(box, key, 'laptop', 'invite') is None
    with pytest.raises(ValueError):
        r.mark(box, key, 'laptop', 'seen')
    tower(box, 'seen')
    assert tower(box, 'seen') is None
    with pytest.raises(ValueError):
        tower(box, 'reserved')
    with pytest.raises(ValueError):
        tower(box, 'blocked', 'run this command')
    tower(box, 'blocked', 'busy')
    with pytest.raises(ValueError):
        r.mark(box, key, 'laptop', 'received')
    part = fake_run(job, end=225)
    deliver(box, part)
    tail = fake_run(job, start=226)
    update = dict(tail, status='running', through=229, saved=None, data=None)
    deliver(box, update)
    with pytest.raises(ValueError, match='3000'):
        tower(box, 'sent')
    deliver(box, tail)
    receipt = g.load(tower(box, 'sent'))
    assert receipt['result'] == r.result_digest([tail, update, part])
    assert list(r.inbox(box, 'laptop'))[0]['next'] == 'verify-result'
    ack = g.load(r.mark(box, key, 'laptop', 'received'))
    assert ack['result'] == receipt['result'] and ack['previous'] == r.digest(receipt)
    assert list(r.inbox(box, 'tower'))[0]['next'] == 'closed'
    # Even a new, individually valid reply must not silently revise a received result.
    deliver(box, dict(part, native='1'*64))
    with pytest.raises(ValueError, match='non-overlapping'):
        r.thread(box, key)


def test_same_day_interrupt_is_not_hidden_by_alphabetical_file_order(box):
    job = r.preset(r.EXISTING)
    tower(box, 'seen')
    part = fake_run(job, end=225)
    deliver(box, part)
    live = dict(part, status='running', through=225, start=226, target=3000,
                predecessor='e'*64, saved=None, data=None)
    stopped = dict(live, status='interrupted')
    deliver(box, live)
    deliver(box, stopped)
    for role in ('tower', 'laptop'):
        status = list(r.inbox(box, role))[0]['observed']
        assert status['start'] == 226 and status['status'] == 'interrupted'
    assert r.latest_observation([live, stopped, part]) == stopped
    with pytest.raises(ValueError, match='3000'):
        r.result_digest([part, live, stopped])
    later = dict(live, through=230)
    assert r.latest_observation([later, stopped]) == later
    failed = dict(later, status='summary_failed')
    assert r.latest_observation([later, failed]) == failed
    done = fake_run(job, start=226, end=230)
    assert r.latest_observation([failed, done, later]) == done


def test_receipts_disallow_unrelated_replies():
    job = r.preset(r.EXISTING)
    part = fake_run(job, end=225)
    tail = fake_run(job, start=226)
    for docs in ([tail], [part], [part, dict(tail, native='1'*64)], [part, dict(tail, seed=2162)],
                 [part, dict(tail, predecessor='2'*64)], [part, dict(tail, status='paused')],
                 [part, tail, dict(tail, data=None, target=2500, through=900, status='running')]):
        with pytest.raises(ValueError):
            r.result_digest(docs)


def test_legacy_split_is_a_macro_observation_not_a_payment_control(box):
    from scripts import gpu_pairs as pairs
    tower(box, 'seen')
    job = r.preset(r.EXISTING)
    deliver(box, fake_run(job, end=225))
    deliver(box, fake_run(job, start=226))
    tower(box, 'sent')
    outcome = pairs.read_campaign(box)
    assert outcome['finished'] == 0
    assert outcome['existing_tower']['money'] is False
    assert outcome['existing_tower']['mean']['start'] == 101
    assert outcome['existing_tower']['mean']['through'] == 3000
    contacts = outcome['existing_tower']['contacts']
    assert contacts['random_contact'] == 1 and contacts['from_visitors'] == 0
    assert contacts['one_way'] is None and contacts['last_directed'] is None
    assert outcome['jobs'][r.EXISTING]['exclude'] == 'macroeconomy only'
    assert outcome['contrasts']['tower100_20']['matched'] == 0


def test_reservations_consume_one_slot_even_on_failure(box):
    invite(box, FIRST)
    invite(box, SECOND)
    with pytest.raises(ValueError, match='existing'):
        tower(box, 'reserved', key=FIRST)
    tower(box, 'seen')
    tower(box, 'blocked', 'incompatible')
    with pytest.raises(ValueError, match='open'):
        tower(box, 'reserved', key=SECOND)
    tower(box, 'reserved', key=FIRST)
    assert tower(box, 'reserved', key=FIRST) is None
    tower(box, 'blocked', 'failed', FIRST)
    with pytest.raises(ValueError, match='unreserved'):
        tower(box, 'reserved', key=FIRST)
    with pytest.raises(ValueError):
        r.mark(box, FIRST, 'laptop', 'hold')
    with pytest.raises(ValueError, match='open'):
        tower(box, 'reserved', key=SECOND)
    tower(box, 'skipped', 'failed', FIRST)
    tower(box, 'reserved', key=SECOND)
    assert list(r.inbox(box, 'tower'))[2]['reserved']
    with pytest.raises(ValueError, match='skip'):
        tower(box, 'skipped', 'time', SECOND)


def test_no_repeat_when_current_was_instrumented(box):
    invite(box, FIRST)
    tower(box, 'seen')
    deliver(box, fake_run(r.preset(r.EXISTING), money=True))
    tower(box, 'sent')
    with pytest.raises(ValueError, match='already exists'):
        tower(box, 'reserved', key=FIRST)
    tower(box, 'skipped', 'duplicate', FIRST)
    assert list(r.inbox(box, 'laptop'))[1]['state'] == 'skipped'


def test_foreign_request_ignored_but_modified_local_job_fails(box):
    g.publish_local(g.job_path(box, 'other-job'), g.new_job('other-job', 10000))
    assert len(list(r.inbox(box, 'tower'))) == 1
    with pytest.raises(ValueError):
        r.mark(box, 'other-job', 'laptop', 'invite')
    for change in (dict(seed=1000), dict(revision='a'*40), dict(money=False), dict(target=20),
                   dict(population=3000), dict(schema=True)):
        path = g.job_path(box, FIRST)
        path.write_bytes(g.encoded(dict(r.preset(FIRST), **change)))
        with pytest.raises(ValueError):
            tower(box, 'seen', key=FIRST)


def test_wrong_filename_and_changed_or_reordered_signal(box):
    path = tower(box, 'seen')
    original = g.load(path)
    for change in (dict(previous='a'*64), dict(number=4), dict(event='received'),
                   dict(utc='broken'), dict(text='hello'), dict(request='1'*64),
                   dict(role='laptop'), dict(utc='2026-12-27T18:15:00Z')):
        path.write_bytes(g.encoded(dict(original, **change)))
        with pytest.raises(ValueError):
            list(r.inbox(box, 'laptop'))


def test_cutoff_stops_new_reservations_not_results(box, monkeypatch):
    tower(box, 'seen')
    tower(box, 'blocked', 'interrupted')
    invite(box, FIRST)
    monkeypatch.setattr(r, 'utc_now', lambda: r.CUTOFF)
    with pytest.raises(ValueError, match='window'):
        tower(box, 'reserved', key=FIRST)
    with pytest.raises(ValueError, match='window'):
        invite(box, SECOND)
    assert not g.job_path(box, SECOND).exists()
    assert list(r.inbox(box, 'tower'))[1]['next'] == 'window-closed'
    deliver(box, fake_run(r.preset(r.EXISTING)))
    tower(box, 'sent')
    r.mark(box, r.EXISTING, 'laptop', 'received')


def test_offline_delivery_of_a_reserved_run_survives_repeated_sync(box, monkeypatch):
    """The old run is unmeasured; power/network loss must not reopen a reservation."""
    tower(box, 'seen')
    deliver(box, fake_run(r.preset(r.EXISTING)))
    tower(box, 'sent')
    invite(box, FIRST)
    invite(box, SECOND)
    tower(box, 'reserved', key=FIRST)
    outcome = fake_run(r.preset(FIRST), money=True)
    progress = dict(outcome, status='running', through=37, saved=None, data=None)
    original = deliver(box, progress)
    assert deliver(box, progress) == original
    assert tower(box, 'reserved', key=FIRST) is None
    assert list(r.inbox(box, 'tower'))[1]['next'] == 'report-only'
    with pytest.raises(ValueError, match='open'):
        tower(box, 'reserved', key=SECOND)
    with pytest.raises(ValueError, match='3000'):
        tower(box, 'sent', key=FIRST)

    # The result survives locally while there is no remote. On reconnection
    # retransmit exactly the same files, not another job or reservation.
    receipt = deliver(box, outcome)
    assert deliver(box, outcome) == receipt
    posted = g.load(tower(box, 'sent', key=FIRST))
    assert tower(box, 'sent', key=FIRST) is None
    assert posted['result'] == r.result_digest([progress, outcome])
    tower(box, 'reserved', key=SECOND)  # may start before laptop checks its inbox
    monkeypatch.setattr(r, 'utc_now', lambda: r.CUTOFF)
    ack = g.load(r.mark(box, FIRST, 'laptop', 'received'))
    assert ack['result'] == posted['result']
    assert r.mark(box, FIRST, 'laptop', 'received') is None
    _, log, replies = r.thread(box, FIRST)
    assert [s['event'] for s in log] == ['invite', 'seen', 'reserved', 'sent', 'received']
    assert len(replies) == 2
    assert not (box/'runs').exists()


def test_cli_works_isolated_without_site_or_gpu(box):
    command = [sys.executable, '-I', '-S', str(Path(r.__file__).resolve()),
               '--role', 'tower', '--box', str(box)]
    out = subprocess.check_output(command + ['inbox'], cwd=box)
    assert json.loads(out)[0]['state'] == 'invite'
    assert subprocess.run(command+['plan'], cwd=box, capture_output=True).returncode
    assert not (box/'runs').exists()
    assert not list(box.rglob('*.py'))


def test_presets_are_full_fixed_experiments():
    seen = set()
    for key in r.PRESETS:
        job = r.preset(key)
        assert job['action'] == 'review-new-run' and job['money'] is True
        assert job['goods'] == job['contacts'] == 100
        assert job['target'] == 3000 and job['revision'] == r.SIMULATOR
        seen.add((job['seed'], job['population']))
    assert len(seen) == len(r.PRESETS) == 16

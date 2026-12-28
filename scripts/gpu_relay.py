"""One local mailbox check or one receipt. No runner, polling loop, Git or network.

The immutable v1 request and numerical receipts stay unchanged. Signals document
coordination, not authority to execute code. Use only a trusted copy of this tool.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

if __package__:
    from scripts import gpu_exchange as g
else:  # Python -I: use only the trusted reader next to this file.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import gpu_exchange as g


EXISTING = 'tower-100k-01'
SIMULATOR = '37d3d617c8d542916051b7f9b189f216d7bc0022'
# Ordered in trusted code, never by data filenames. One crossover on both GPUs.
PRESETS = {f'tower-{k:03}k-m{seed}': (k * 1000, seed)
           for seed in range(2161, 2166)
           for k in ((100, 20, 50, 10) if seed == 2161 else (100, 20, 50))}
CUTOFF = '2026-12-31T12:00:00Z'  # 14:00 Helsinki, leave a margin to finish
OWNER = {'invite': 'laptop', 'hold': 'laptop', 'received': 'laptop',
         'requested': 'tower',
         'seen': 'tower', 'blocked': 'tower', 'reserved': 'tower', 'sent': 'tower',
         'skipped': 'tower'}
REASONS = ('busy', 'not-found', 'ambiguous', 'incompatible', 'missing-prefix',
           'permission', 'capacity', 'duplicate', 'interrupted', 'failed', 'time')
SKIPS = ('capacity', 'duplicate', 'interrupted', 'failed', 'time')
FIELDS = {'schema', 'request', 'job', 'number', 'previous', 'role', 'event',
          'utc', 'reason', 'result'}
SAME = ('request', 'runtime', 'native', 'sm', 'money', 'observer')


def preset(key):
    if key in g.PROPOSAL_JOBS:
        return g.proposal_job(key)
    if key == EXISTING:
        return g.new_job(key, 100000)
    g.need(key in PRESETS, 'Not in the local tower plan')
    n, seed = PRESETS[key]
    return g.new_job(key, n, action='review-new-run', revision=SIMULATOR,
                     money=True, seed=seed, target=3000)


def digest(obj):
    return g.sha(g.encoded(obj))


def utc_now():
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def verify_utc(value):
    g.need(type(value) is str and len(value) == 20 and
           datetime.strptime(value, '%Y-%m-%dT%H:%M:%SZ').strftime('%Y-%m-%dT%H:%M:%SZ') == value,
           'Expected an exact UTC timestamp')
    return value


def signal_name(item):
    return f"{item['number']:04d}-{item['role']}-{item['event']}-{digest(item)[:12]}.json"


def result_digest(replies):
    """Receipt for the entire verified chain, not just its last filename."""
    parts = g.chain(replies)
    g.need(parts and parts[-1]['status'] == 'complete' and parts[-1]['through'] == 3000,
           'Need complete linked results for days 1..3000, not a pilot or progress')
    g.need(all(p[k] == parts[0][k] for p in parts for k in SAME),
           'Mixed machines, code or observers')
    g.need(all(r['seed'] == parts[0]['seed'] and all(r[k] == parts[0][k] for k in SAME)
               and any(r['start'] == p['start'] and r['predecessor'] == p['predecessor']
                       and r['target'] == p['target'] and r['through'] <= p['through']
                       for p in parts) for r in replies if not r['data']),
           'Unrelated or unfinished progress alongside this result')
    return digest({'parts': [digest(p) for p in parts]})


def validate_step(job, prior, item, result):
    g.need(set(item) == FIELDS and g.integer(item['schema'], 1, 1)
           and item['job'] == job['id'] and item['request'] == digest(job),
           'Signal does not match the request')
    before = prior[-1] if prior else None
    g.need(g.integer(item['number'], 1, 9999) == len(prior) + 1 and
           item['previous'] == (digest(before) if before else None), 'Broken signal chain')
    event = item['event']
    g.need(type(event) is str and event in OWNER and item['role'] == OWNER[event],
           'Invalid role or event')
    if event in ('blocked', 'skipped'):
        g.need(item['reason'] in (SKIPS if event == 'skipped' else REASONS),
               'Use a listed reason for blocked or skipped')
    else:
        g.need(item['reason'] is None, 'Unexpected reason')
    verify_utc(item['utc'])
    if event in ('sent', 'received'):
        g.need(g.token(item['result']) == result, 'Missing or changed full result')
    else:
        g.need(item['result'] is None, 'Unexpected result')
    # A reservation is consumed even if the worker crashes or reports an error.
    reserved = any(x['event'] == 'reserved' for x in prior)
    state = before['event'] if before else None
    fresh = job['action'] == 'review-new-run'
    if event in ('invite','requested'):
        g.need(not prior and (event=='requested')==(job['id'] in g.PROPOSAL_JOBS),
               'Wrong origin or repeated request')
    elif event == 'hold':
        g.need(state in ('invite', 'requested', 'seen', 'blocked') and not reserved, 'Cannot stop a job')
    elif event == 'received':
        g.need(state == 'sent' and before['result'] == result, 'Nothing delivered')
    elif event == 'seen':
        g.need(state in ('invite','requested'), 'Expected an invitation or direct request')
    else:
        g.need(state in ('seen', 'blocked', 'reserved'), 'Expected a tower acknowledgement')
        if event == 'reserved':
            g.need(fresh and not reserved, 'Not a fresh, unreserved job')
        if event == 'skipped':
            g.need(fresh and (not reserved or item['reason'] in ('failed', 'interrupted')),
                   'May not discard the current report or skip an active run')
        if event == 'sent':
            g.need(not fresh or reserved, 'No reservation for this new run')
    if event in ('invite','requested','reserved') and fresh:
        g.need(item['utc'] < CUTOFF, 'New-run window closed')
    if before:
        g.need((event, item['reason']) != (state, before['reason']), 'Repeated signal')


def folder(base, *parts):
    path = base.joinpath(*parts)
    g.need(path.resolve() == path.absolute(), 'Linked mailbox directories are not allowed')
    return path


def thread(base, key):
    """Verify every receipt, including historical status files, before reporting."""
    wanted = preset(key)
    folder(base, 'requests')
    job = g.read_job(base, key)
    g.need(g.encoded(job) == g.encoded(wanted), 'Wrong job for this local plan')
    notices = folder(base, 'signals', key)
    folder(base, 'responses', key)
    replies = g.receive(base, key)
    items = []
    result = None
    for path in sorted(notices.glob('*.json')):
        item = g.load(path, 2048)
        if item.get('event') in ('sent', 'received') and result is None:
            result = result_digest(replies)
        validate_step(job, items, item, result)
        g.need(path.name == signal_name(item), 'Invalid signal filename')
        items.append(item)
    return job, items, replies

def precheck(base, key):
    """Wait for a verified handoff, not for the laptop to come back online."""
    _, previous, reports = thread(base, EXISTING)
    g.need(previous and (previous[-1]['event'] in ('sent', 'received') or
                         (previous[-1]['event'] == 'blocked' and
                          previous[-1]['reason'] in ('interrupted', 'incompatible', 'missing-prefix'))),
           'Account for the existing 100k run first')
    request = preset(key)
    n, seed = request['population'], request['seed']
    if key in g.PROPOSAL_JOBS:
        old_key = key.replace('-p2161','-m2161')
        _, history, old_reports = thread(base, old_key)
        g.need(history and (history[-1]['event'],history[-1]['reason'])==('skipped','interrupted')
               and any(x['event']=='reserved' for x in history) and old_reports
               and latest_observation(old_reports)['status']=='interrupted'
               and not any(r['data'] for r in old_reports), 'Original interruption not verified')
        if n==100000:
            _, before, _ = thread(base,'tower-050k-p2161')
            g.need(before and before[-1]['event'] in ('sent','received'),
                   'Finish the revised 50k measurement first')
    g.need(not any(r['money'] and r['population'] == n and r['seed'] == seed and
                   r['target'] == 3000 and r['status'] in ('complete', 'running')
                   for r in reports), 'This measured run already exists')
    earlier = True
    for other in (*g.PROPOSAL_JOBS,*PRESETS):
        if other == key:
            earlier = False
        elif g.job_path(base, other).exists():
            _, log, _ = thread(base, other)
            if log and (earlier or any(x['event'] == 'reserved' for x in log)):
                g.need(log[-1]['event'] in ('sent', 'received', 'hold', 'skipped'),
                       'Another proposal is open')


def mark(base, key, role, event, reason=None):
    g.need(OWNER.get(event) == role, 'Wrong sender')
    stamp = utc_now()
    request = g.job_path(folder(base), key)
    create = event in ('invite','requested') and not request.exists()
    if create:
        job = preset(key)
        g.need(key in PRESETS or key in g.PROPOSAL_JOBS, 'Missing the original report request')
        if key in g.PROPOSAL_JOBS:
            precheck(base,key)
        g.need(not folder(base, 'responses', key).exists() and
               not folder(base, 'signals', key).exists(), 'Unexpected files before request')
        log, replies = [], []
    else:
        job, log, replies = thread(base, key)
    last = log[-1] if log else None
    if last and (last['event'], last['reason']) == (event, reason):
        return None  # Already recorded; never interpret a retry as a new reservation.
    result = result_digest(replies) if event in ('sent', 'received') else None
    item = dict(schema=1, job=key, request=digest(job), number=len(log)+1,
                previous=digest(last) if last else None, role=role, event=event,
                utc=stamp, reason=reason, result=result)
    validate_step(job, log, item, result)
    if (key in PRESETS or key in g.PROPOSAL_JOBS) and event == 'reserved':
        g.need(not replies, 'Results already exist')
        precheck(base, key)
    if create:
        folder(base, 'requests')
        g.publish_local(request, job)
    return g.publish_local(folder(base, 'signals', key)/signal_name(item), item)


def latest_observation(replies):
    """Prefer a terminal report over a live snapshot of the same completed day."""
    # A continuation can report its starting checkpoint before its first day.
    # Status v1 has no timestamp; filenames cannot establish arrival order.
    rank = {'running': 0, 'interrupted': 1, 'summary_failed': 2, 'paused': 3, 'complete': 4}
    return max(replies, key=lambda d: (d['through'], d['start'], rank[d['status']]))


def inbox(base, role):
    for key in (EXISTING, *g.PROPOSAL_JOBS, *PRESETS):
        if not g.job_path(base, key).exists():
            g.need(key != EXISTING, 'Wrong mailbox or missing tower request')
            continue
        job, log, replies = thread(base, key)
        last = log[-1] if log else None
        state = last['event'] if last else 'uninvited'
        entry = dict(job=key, population=job['population'], seed=job['seed'],
                     action=job['action'], state=state, replies=len(replies),
                     reserved=any(s['event'] == 'reserved' for s in log))
        if last:
            entry.update(last_utc=last['utc'], reason=last['reason'], result=last['result'])
        if replies:
            latest = latest_observation(replies)
            entry.update(observed={k: latest[k] for k in
                         ('start', 'through', 'target', 'seed', 'status', 'money', 'recent')})
        if state in ('hold', 'skipped', 'received'):
            hint = 'closed'
        elif state == 'sent':
            hint = 'verify-result' if role == 'laptop' else 'wait-for-receipt'
        elif state == 'blocked':
            hint = 'review-blocker'
        elif state == 'uninvited':
            hint = 'review-request' if role == 'laptop' else 'wait-for-invitation'
        elif role == 'laptop':
            hint = 'wait-for-tower'
        elif state in ('invite','requested'):
            hint = 'acknowledge'
        elif key == EXISTING or entry['reserved']:
            hint = 'report-only'
        elif utc_now() >= CUTOFF:
            hint = 'window-closed'
        else:
            hint = 'review-local-permission'
        if key in PRESETS or key in g.PROPOSAL_JOBS:
            entry.update(run_id=key.replace('-', '_'), cutoff_utc=CUTOFF)
        entry.update(next=hint)
        yield entry


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--box', type=Path, required=True)
    parser.add_argument('--role', choices=('laptop', 'tower'), required=True)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('inbox')
    sub.add_parser('plan')
    act = sub.add_parser('mark', allow_abbrev=False)
    act.add_argument('id', choices=(EXISTING, *g.PROPOSAL_JOBS, *PRESETS))
    act.add_argument('event', choices=tuple(OWNER))
    act.add_argument('--reason', choices=REASONS)
    args = parser.parse_args()
    base = args.box.resolve(strict=True)
    if args.command == 'plan':
        g.need(args.role == 'laptop', 'Only the coordinator invites')
        for key in (EXISTING, *PRESETS):
            if g.job_path(base, key).exists():
                _, log, _ = thread(base, key)
                if log:
                    continue
            print('LOCAL ONLY:', mark(base, key, args.role, 'invite').relative_to(base).as_posix())
    elif args.command == 'inbox':
        print(json.dumps(list(inbox(base, args.role)), indent=2, allow_nan=False))
    else:
        path = mark(base, args.id, args.role, args.event, args.reason)
        print('UNCHANGED. No new reservation.' if path is None else
              f'LOCAL ONLY: {path.relative_to(base).as_posix()}. Review before publishing.')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, KeyError, TypeError, IndexError, OSError, RecursionError, OverflowError) as err:
        raise SystemExit(f'NOT VERIFIED: {err}') from None

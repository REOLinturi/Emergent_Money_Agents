"""GPU exchange protocol v1: files only; no Git, subprocess, network or job execution.

This script can be run with stock Python 3.11 in a separate checkout while
the old GPU program is running. Nothing in a request is interpreted as code.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import statistics

SCHEMA = 1
ON_DISK = Path(__file__).resolve().parents[1] / 'gpu_exchange'
MODEL = 'c708d1b920a53d68d013925b1ad098fa3d57ca802202021d9bdd5ae8537f4cb1'
KERNEL = '5c2184051d280ff0c174f4248de810052ec1484e24909949926fbd31fd2dc29f'
READOUT = 'd1f3627ab43ccc1f9d0e5e608467efa03a0270ef2cd07b4e52b05e59db0ff29a'
RUNTIME = '9fb0686d1930de2e6ee1492d502a0a80d87a2999371c8e183ac47a0fa4457bf6'
ARCHIVE = 'a90dc358c59dea755ef4170c6d2ac5c00cd815adfe9c03baa8572121eb936d52'
OBSERVER = '294b11278f48bb99adb4cc42650367d33f824ca183c5221d5f97d3cb421b5330'
METRICS = (
    'cycle', 'living_standard_mean', 'living_standard_median', 'living_standard_p10',
    'living_standard_p90', 'living_standard_gini', 'living_standard_top_decile_share',
    'fixed_basket_living_standard_median', 'aspiration_shortfall_share', 'stock_value_gini',
    'production_total', 'production_time_value', 'average_efficiency', 'top_specialty',
    'mean_leader_share', 'retailer_share', 'rare_retailer_share', 'stock_total',
    'tce_cost_in_time_total', 'spoilage_cost_in_time_total', 'friction_share_of_output_value',
    'accepted_trade_count', 'accepted_trade_volume', 'inventory_trade_volume',
    'monetary_concentration', 'rare_goods_monetary_share',
    'value_weighted_rare_goods_monetary_share', 'rare_goods_exchange_media_share',
)
CLOCKS = ('seconds', 'saved_seconds', 'unilateral_trades', 'choices')
PRODUCTS = ('pay', 'direct', 'active', 'change', 'pay_value', 'prior_value', 'consumed',
            'pay_people', 'pay_both', 'pay_distinct_peer', 'issued', 'outside', 'different_goods',
            'medium', 'distribution', 'medium_net', 'distribution_net', 'issued_private',
            'medium_private', 'distribution_private','pay_edges','direct_edges','active_edges',
            'change_edges','pair_good','same_two','other_two','same_three','other_three',
            'same_centres','other_centres')
NETWORK = ('day', 'population', 'directed_arcs', 'mutual_pairs', 'one_way',
           'no_incoming', 'max_incoming', 'contact_hhi', 'top_one_pct_share')
BASE = dict(schema=SCHEMA, model=MODEL, kernel=KERNEL, goods=100, contacts=100)
LIMIT = 25_000_000

# These two separate user-commissioned measurements never satisfy a legacy request.
PROPOSAL_JOBS = {'tower-050k-p2161': 50000, 'tower-100k-p2161': 100000}
PROPOSAL_REVISION = '10984d04bef7d3613122e2499c0722c4e4d52758'
PROPOSAL_KERNEL = '6fd3ad357ca24749e2c2bb42b8f5e3c63bbd744cc90bb2940630fd6c72014893'
PROPOSAL_ARCHIVE = 'c38303ee6303bd18510a68ba0eb9de78ef52c4b05ce5bf4409b93d36a89d44ab'
PROPOSAL_READOUT = 'c94322a2518f464b6ecffbbfe5f0205de7dd8e9f222dfe45dbf9622ccda23e76'
PROPOSAL_RUNTIME = '0d8218ce310441910f307553058693b6b0912f133f14782b3488709243a50d09'
PROPOSAL_CODE = '384765243f585d27315beaa7ffbc0b9539387fea93ca1f95931b823bb14e453d'
PROPOSAL_NATIVE = '8bbf069831af75b438dda9e6fb5272b69b0042e94f09c0c85542d79b7599f273'
ENDINGS = ('proposal_limit','peak_checks','peak_proposals','capped_consumption',
           'capped_inventory','natural_at_limit')


def proposal_job(key):
    need(key in PROPOSAL_JOBS, 'Unknown proposal-budget measurement')
    return dict(BASE, schema=2, kernel=PROPOSAL_KERNEL, id=key, action='review-new-run',
                population=PROPOSAL_JOBS[key], seed=2161, money=True, machine='tower',
                target=3000, revision=PROPOSAL_REVISION)


def need(test, message):
    if not test:
        raise ValueError(message)


def number(v, minimum=0, maximum=1.e100):
    need(type(v) in (float, int) and math.isfinite(v) and minimum <= v <= maximum, 'Invalid number')
    return v


def integer(v, start=0, end=2**63-1):
    need(type(v) is int and start <= v <= end, 'Invalid count')
    return v


def token(v, digits=64):
    need(type(v) is str and re.fullmatch('[a-f0-9]{'+str(digits)+'}', v) is not None, 'Invalid SHA')
    return v


def safe_id(s):
    need(type(s) is str and re.fullmatch('[a-z][a-z0-9_-]{2,44}', s)
         and not Path(s).is_reserved(), 'Invalid job id')
    return s


def encoded(data):
    return json.dumps(data, sort_keys=True, allow_nan=False, separators=(',', ':')).encode('ascii')+b'\n'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def unique(items):
    obj = dict(items)
    need(len(obj) == len(items), 'Repeated field')
    return obj


def parse(data):
    obj = json.loads(data, object_pairs_hook=unique)
    need(isinstance(obj, dict), 'Expected a JSON object')
    encoded(obj)  # Reject NaN and infinity, even inside data that will not be exported.
    return obj


def load(path, limit=LIMIT):
    need(path.is_file() and not path.is_symlink() and path.stat().st_size <= limit, 'Not a small regular file: '+str(path))
    return parse(path.read_bytes())


def publish_local(path, data):
    raw = encoded(data)
    need(len(raw) <= LIMIT, 'Oversized exchange file')
    path.parent.mkdir(parents=True, exist_ok=True)
    need(path.resolve() == path.absolute(), 'Do not use linked output directories')
    if path.exists():
        need(path.read_bytes() == raw, 'Refusing to overwrite an existing report or job')
    else:
        with path.open('xb') as f:
            f.write(raw)
    return path


def validate_job(job):
    if job.get('id') in PROPOSAL_JOBS:
        need(encoded(job) == encoded(proposal_job(job['id'])), 'Wrong proposal-budget request')
        return job
    need(set(job) == set(BASE) | {'id','action','machine','population','seed','target','money','revision'}
         and all(job[k] == v for k,v in BASE.items()), 'Unexpected request type, fields or model')
    safe_id(job['id'])
    need(job['machine'] in ('tower', 'laptop'), 'Unknown worker')
    integer(job['population'], 103, 100000)
    if job['action'] == 'report-existing':
        need(all(job[k] is None for k in ('revision','seed','target','money')),
             'An existing run cannot be changed by a report request')
    else:
        need(job['action'] == 'review-new-run' and type(job['money']) is bool,
             'Only review of a fresh run or an existing report is supported')
        token(job['revision'], 40)
        integer(job['seed'],0,2**31-1)
        integer(job['target'],1,3000)
    return job


def job_path(base, key):
    return base/'requests'/(safe_id(key)+'.json')


def read_job(base, key):
    job = validate_job(load(job_path(base,key), 4096))
    need(job['id']==key, 'Incorrect request id')
    return job


def local_job(info):
    """Keep provenance even when auditing before any result is published."""
    for key in PROPOSAL_JOBS:
        if info.get('run') == key.replace('-', '_'):
            return proposal_job(key)
    return new_job('local-only',info['plan']['population'])


def discover(base, key, runs):
    """Local only. Never include a path in a response or auto-select among matches."""
    job = read_job(base, key)
    for path in sorted(runs.glob('*/progress.json')):
        try:
            if path.parent.is_symlink():
                continue
            doc = make_base(job,load(path))
        except (ValueError, KeyError, TypeError, OSError):
            continue
        yield dict(local=path.parent.name, status=doc['status'], start=doc['start'],
                   through=doc['through'], target=doc['target'], money=doc['money'])


def new_job(key, population, machine='tower', *, action='report-existing', seed=None, target=None,
            revision=None, money=None):
    if action=='review-new-run' and money is None:
        money=False
    return validate_job(dict(BASE,id=key,population=population,machine=machine,action=action,
                             seed=seed,target=target,revision=revision,money=money))


def brief(job):
    if job['action']=='report-existing':
        return 'READ ONLY. Export current progress or the finished result. No new run or stop.'
    # Text for a person to review, not a local or remote command.
    return ('REVIEW ONLY. Fresh G60 / {population}/100/100, seed {seed}, target {target}, '
            'money {money}. Verify revision {revision} on the idle machine before approval.').format(**job)


def check_model(job, plan, seed, config, meta, info):
    n = job['population']
    need((plan['population'],plan['active'],plan['goods'],plan['pages'],plan['width'])==
         (n,100,100,8,512), 'Unexpected G60 scale, page count or width')
    cfg = dict(config)
    need(cfg.pop('population')==n and cfg.pop('seed')==seed and
         sha(encoded(cfg).rstrip(b'\n'))==MODEL, 'Different economic rules, seed or population')
    pins = (KERNEL,READOUT,ARCHIVE,RUNTIME)
    if job['id'] in PROPOSAL_JOBS:
        validate_job(job)
        pins = (PROPOSAL_KERNEL, PROPOSAL_READOUT, PROPOSAL_ARCHIVE, PROPOSAL_RUNTIME)
        need(plan['save_every']==500 and meta['code']==PROPOSAL_CODE and
             meta['native']==PROPOSAL_NATIVE and meta['compute_capability']=='120',
             'Unexpected proposal-budget run or device')
    need((info['kernel'],info['readout'],info['archive'],meta['runtime_source'])==pins,
         'Different device code or reporting method')
    need(meta['flags'][:-1]==['--std=c++14','--fmad=false','--ftz=false','--prec-div=true']
         and meta['flags'][-1]=='--gpu-architecture=sm_'+meta['compute_capability'],
         'Different arithmetic or architecture')
    need(type(plan.get('money',False)) is bool, 'Invalid observation flag')
    integer(seed,0,2**31-1)
    target=integer(plan['target'],1,3000)
    integer(plan['from_day'],0,target-1)
    if job['action']=='review-new-run':
        need((plan['from_day'],seed,target,plan.get('money',False))==
             (0,job['seed'],job['target'],job['money']), 'The approved job does not match this run')


def make_base(job, info):
    plan = info['plan']
    meta = info['environment']
    seed = info['seed']
    check_model(job,plan,seed,info['config'],meta,info)
    state = info['status']
    if plan.get('money'):
        need(info.get('observer')==OBSERVER, 'Unknown payment observer')
    need(state in ('running','paused','complete','interrupted','summary_failed'), 'Unknown status')
    start = plan['from_day']+1
    end = integer(info['last_completed'],start-1,plan['target'])
    need(state!='complete' or end==plan['target'], 'Completion before target')
    predecessor = token(info['from_body']) if start>1 else None
    need(info['from_body']==predecessor, 'Unexpected continuation digest')
    # Deliberately omit user names, folder names, GPU serials, system paths, any messages,
    # snapshots, raw records, source strings and the original run id.
    extra = {}
    if job['id'] in PROPOSAL_JOBS:
        need(info['run']==job['id'].replace('-', '_'), 'Wrong proposal-budget run id')
        extra['endings'] = {key: info[key] for key in ENDINGS}
    return dict(schema=job['schema'], job=job['id'], request=sha(encoded(job)), status=state,
                population=plan['population'], seed=seed, start=start, through=end,
                target=plan['target'], money=plan.get('money',False),
                predecessor=predecessor, runtime=token(meta['code']), native=token(meta['native']),
                sm=integer(int(meta['compute_capability']),50,200),
                model=MODEL, kernel=job['kernel'], observer=OBSERVER if plan.get('money',False) else None,
                saved=info['latest_saved'], recent=number(info.get('recent_seconds',0)),
                ls=number(info.get('living_standard_mean',0)), **extra)


def money_payload(root, packet):
    detail = packet['money']
    need((detail['schema'],detail['observer'],detail['start'],detail['through'],detail['span'])==
         (1,OBSERVER,packet['start'],packet['through'],10), 'Incompatible money record')
    path = root/'money_windows.jsonl'
    need(path.is_file() and not path.is_symlink() and path.stat().st_size<20_000_000, 'Missing money data')
    raw = path.read_bytes()
    need(sha(raw)==detail['files'][path.name], 'Money data changed after completion')
    take = []
    for line in raw.splitlines():
        p = parse(line)
        vectors = [p['products'][k] for k in PRODUCTS]
        take.append([p['start'],p['through'],p['low_before'],vectors])
    need(len(take)==detail['windows'], 'Incomplete payment series')
    return take


def export(job, root):
    """Read only progress while running; never copy a partially written result."""
    validate_job(job)
    info = load(root/'progress.json')
    doc = make_base(job, info)
    doc.update(data=None)
    if doc['status'] in ('complete','paused'):
        packet = load(root/'result.json')
        check_model(job,packet['plan'],packet['seed'],packet['config'],packet['provenance'],packet)
        need(packet['schema']==1 and packet['plan']==info['plan'] and packet['provenance']==info['environment']
             and packet['checkpoints']==info['archives'] and packet['run']==info['run'] and
             packet['from_body']==doc['predecessor'] and packet['start']==doc['start'] and
             all(packet[k]==doc[k] for k in ('through','status','seed')), 'Mixed or incomplete run')
        need(('money' in packet)==doc['money'], 'Cannot silently discard payments')
        doc['data'] = dict(columns=list(METRICS), rows=[[r[k] for k in METRICS] for r in packet['rows']],
                           clocks={k:packet[k] for k in CLOCKS},
                           checkpoints=[[x['day'],x['sha256']] for x in packet['checkpoints']],
                           networks=[{k:x[k] for k in NETWORK} for x in packet['networks']],
                           products=list(PRODUCTS) if doc['money'] else [],
                           windows=money_payload(root,packet) if doc['money'] else [])
    return validate_response(job,doc)


def check_windows(doc):
    data = doc['data']
    if not doc['money']:
        need(data['products']==[] and data['windows']==[], 'Invented money measurements')
        return
    need(data['products']==list(PRODUCTS), 'Incomplete product schema')
    next_day = doc['start']
    for start, end, low, vectors in data['windows']:
        need(integer(start)==next_day and integer(end)==min(start+9,doc['through']), 'Gap in payment windows')
        if start==doc['start']:
            need(low is None, 'Unknown opening consumption')
        else:
            need(len(low)==25 and sorted(set(integer(k,0,99) for k in low))==low, 'Invalid lagged basket')
        need(len(vectors)==len(PRODUCTS), 'Missing payment series')
        values = dict(zip(PRODUCTS, vectors))
        for v in vectors:
            need(len(v)==100 and all(number(x)>=0 for x in v), 'Expected 100 product totals')
        pay, direct, active, change = [sum(values[k]) for k in PRODUCTS[:4]]
        accepted = sum(row[METRICS.index('accepted_trade_count')]
                       for row in data['rows'][start-doc['start']:end+1-doc['start']])
        need(pay==direct and active==change and pay+active==accepted, 'Missing trade leg')
        for k in range(100):
            for name in ('pay','direct','active','change','pay_people','pay_both','pay_distinct_peer',
                         *PRODUCTS[20:]):
                need(int(values[name][k])==values[name][k], 'Nonintegral counts')
            need(values['pay_both'][k]<=values['pay_people'][k]<=values['pay_edges'][k]
                 and values['pay_distinct_peer'][k]<=values['pay_edges'][k], 'Impossible breadth')
            need(all(values[z+'_edges'][k]<=values[z][k] for z in PRODUCTS[:4])
                 and values['pair_good'][k]<=sum(values[z+'_edges'][k] for z in PRODUCTS[:4])
                 and values['same_centres'][k]<=values['same_three'][k]
                 and values['other_centres'][k]<=values['other_three'][k], 'Impossible repeat counts')
            for numerator, denominator in (('medium_net','medium'),('distribution_net','distribution'),
                                            ('outside','issued'),('different_goods','outside'),
                                            ('prior_value','pay_value')):
                need(values[numerator][k]<=values[denominator][k]*(1+1.e-9)+1.e-6, 'Impossible bound')
            need(values['medium'][k]+values['distribution'][k]<=values['different_goods'][k]*(1+1.e-9)+1.e-6,
                 'Overlapping strict routes')
        next_day=end+1
    need(next_day==doc['through']+1, 'Partial money data')


def validate_response(job, doc):
    validate_job(job)
    revised = job['id'] in PROPOSAL_JOBS
    extra = {'endings'} if revised else set()
    need(set(doc)=={'schema','job','request','status','population','seed','start','through','target',
                    'money','predecessor','runtime','native','sm','model','kernel','observer','saved',
                    'recent','ls','data'} | extra, 'Unapproved public fields')
    need(doc['schema']==job['schema'] and doc['job']==job['id'] and doc['request']==sha(encoded(job))
         and doc['population']==job['population'] and doc['model']==MODEL and doc['kernel']==job['kernel'],
         'Incorrect result or request')
    need(type(doc['money']) is bool and doc['observer']==(OBSERVER if doc['money'] else None),
         'Invalid observer')
    token(doc['runtime'])
    token(doc['native'])
    integer(doc['sm'],50,200)
    integer(doc['seed'],0,2**31-1)
    target=integer(doc['target'],1,3000)
    start=integer(doc['start'],1,target)
    end=integer(doc['through'],start-1,target)
    if revised:
        need(doc['runtime']==PROPOSAL_CODE and doc['native']==PROPOSAL_NATIVE and doc['sm']==120,
             'Proposal-budget provenance mismatch')
        counts=doc['endings']
        need(type(counts) is dict and set(counts)==set(ENDINGS), 'Invalid proposal totals')
        bound=integer(counts['proposal_limit'],10000,10000)
        peak=integer(counts['peak_proposals'],0,bound)
        integer(counts['peak_checks'],peak,peak+bound)
        sessions=doc['population']*end
        caps=sum(integer(counts[key],0,sessions) for key in ('capped_inventory','capped_consumption'))
        total=caps+integer(counts['natural_at_limit'],0,2*sessions-caps)
        need((peak==bound)==(total>0), 'Inconsistent proposal endings')
    if start==1:
        need(doc['predecessor'] is None, 'Unexpected parent')
    else:
        token(doc['predecessor'])
    if job['action']=='review-new-run':
        need(start==1 and all(job[k]==doc[k] for k in ('money','seed','target')), 'Not the proposed run')
    if doc['saved'] is not None:
        integer(doc['saved'],start,end)
    number(doc['ls'])
    number(doc['recent'])
    data=doc['data']
    if doc['status'] in ('running','interrupted','summary_failed'):
        need(data is None, 'Not a published measurement')
        return doc
    need(doc['status'] in ('complete','paused') and end>=start and end==doc['saved']
         and (end==target)==(doc['status']=='complete'), 'Inconsistent completion state')
    need(set(data)=={'columns','rows','clocks','checkpoints','networks','products','windows'}
         and data['columns']==list(METRICS) and set(data['clocks'])==set(CLOCKS), 'Unknown result schema')
    need(len(data['rows'])==end-start+1
         and all(len(v)==len(data['rows']) for v in data['clocks'].values()), 'Missing measurements')
    for i, row in enumerate(data['rows']):
        need(len(row)==len(METRICS) and integer(row[0])==start+i, 'Wrong day or metrics')
        for k, v in zip(METRICS, row):
            number(v)
            if k.endswith(('_share','_gini')):
                need(v<=1.00000001, 'Invalid fraction')
        c=data['clocks']
        need(number(c['seconds'][i])>number(c['saved_seconds'][i]), 'Nonpositive measured cycle')
        choices=c['choices'][i]
        need(isinstance(choices,list) and len(choices)==7, 'Missing network choice totals')
        for value in choices:
            integer(value)
        integer(c['unilateral_trades'][i],0,int(row[METRICS.index('accepted_trade_count')]))
    need(doc['ls']==data['rows'][-1][METRICS.index('living_standard_mean')], 'Wrong final headline')
    prev=start-1
    for date, digest in data['checkpoints']:
        prev=integer(date,prev+1,end)
        token(digest)
    need(prev==end, 'Missing final checkpoint')
    if revised and doc['status']=='complete':
        need([d for d,_ in data['checkpoints']]==list(range(500,3001,500)) and
             len(data['windows'])==300, 'Incomplete proposal-budget result')
    for graph in data['networks']:
        need(set(graph)==set(NETWORK) and graph['population']==job['population']
             and start<=graph['day']<=end and
             2*graph['mutual_pairs']+graph['one_way']==graph['directed_arcs'], 'Bad directed graph')
        for value in graph.values():
            number(value)
    check_windows(doc)
    return doc


def response_name(doc):
    return f"{doc['start']:04d}-{doc['through']:04d}-{doc['status']}-{sha(encoded(doc))[:12]}.json"


def publish(base, key, source):
    job = read_job(base, key)
    doc = export(job, source)
    return publish_local(base/'responses'/key/response_name(doc), doc)


def receive(base, key):
    """Verify every file, not just the lexicographically last result."""
    job = read_job(base, key)
    replies = []
    for path in sorted((base/'responses'/key).glob('*.json')):
        doc=validate_response(job, load(path))
        need(path.name==response_name(doc), 'Result filename or content changed')
        replies.append(doc)
    return replies


def overview(doc):
    summary={k:doc[k] for k in ('job','population','seed','start','through','target','status','sm',
                                'money','saved','recent','ls')}
    if 'endings' in doc:
        summary.update(endings=doc['endings'])
    if doc['data']:
        data=doc['data']
        skip=max(0,101-doc['start'])
        if skip>=len(data['rows']):
            skip=0
        series=data['clocks']
        times=[x-y for x,y in zip(series['seconds'],series['saved_seconds'])][skip:]
        summary.update(mean_from=skip+doc['start'],seconds=statistics.fmean(times),
                       trades=int(sum(r[METRICS.index('accepted_trade_count')] for r in data['rows'])),
                       payment_windows=len(data['windows']))
    return summary


def chain(replies):
    """Only join complete segments whose parent is a verified checkpoint digest."""
    finished=sorted((r for r in replies if r['data']), key=lambda r:r['start'])
    if not finished:
        return []
    parts=[]
    last=0
    for r in finished:
        need(r['seed']==finished[0]['seed'] and r['population']==finished[0]['population']
             and r['start']==last+1, 'Choose one non-overlapping run with the full prefix')
        if parts:
            need(parts[-1]['data']['checkpoints'][-1][1]==r['predecessor'],
                 'Different continuation body')
        parts.append(r)
        last=r['through']
    return parts


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--box',type=Path,default=ON_DISK)
    sub=parser.add_subparsers(dest='command',required=True)
    order=sub.add_parser('request')
    order.add_argument('id')
    order.add_argument('--machine',choices=['tower','laptop'],default='tower')
    order.add_argument('--population',type=int,required=True)
    order.add_argument('--action',choices=['report-existing','review-new-run'],default='report-existing')
    order.add_argument('--seed',type=int)
    order.add_argument('--target',type=int)
    order.add_argument('--revision')
    order.add_argument('--money',action='store_true',default=None)
    sub.add_parser('list')
    candidates=sub.add_parser('find')
    candidates.add_argument('id')
    candidates.add_argument('runs',type=Path)
    send=sub.add_parser('return')
    send.add_argument('id')
    send.add_argument('run',nargs='+',type=Path)
    check=sub.add_parser('check')
    check.add_argument('id')
    check.add_argument('--chain',action='store_true')
    args=parser.parse_args()
    base=args.box.absolute()
    if args.command=='request':
        doc=new_job(args.id,args.population,args.machine,action=args.action,seed=args.seed,
                    target=args.target,revision=args.revision,money=args.money)
        print(publish_local(job_path(base,args.id),doc))
    elif args.command=='list':
        for path in sorted((base/'requests').glob('*.json')):
            job=read_job(base,path.stem)
            total=len(receive(base,path.stem))
            print(f"{job['id']}  {job['machine']}  {job['population']}  {total} replies. "+brief(job))
    elif args.command=='find':
        for item in discover(base,args.id,args.runs):
            print(json.dumps(item))
    elif args.command=='return':
        for run in args.run:
            path=publish(base,args.id,run)
            print(path, overview(load(path)))
        print('Local, validated return files only. Review before publishing to a public branch.')
    else:
        docs=receive(base,args.id)
        if args.chain:
            docs=chain(docs)
            need(docs, 'No finished intervals yet')
        for doc in docs:
            print(json.dumps(overview(doc),sort_keys=True,allow_nan=False))
        if not docs:
            print('No responses yet.')


if __name__=='__main__':
    main()

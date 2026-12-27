"""Self-contained contract tests; no GPU, network or actual run required."""
from copy import deepcopy
import json
from pathlib import Path
import pytest
from scripts import gpu_exchange as g


def setup_run(tmp_path, *, money=False):
    base = tmp_path / 'exchange'
    local = tmp_path / 'runs' / 'PRIVATE'
    local.mkdir(parents=True)
    job = g.new_job('tower-100k',100000)
    g.publish_local(g.job_path(base,job['id']),job)
    ref = Path(__file__).resolve().parents[1]/'experiment_results/parallel_g60main.json'
    cfg = json.loads(ref.read_bytes())['panels'][0]['config']
    cfg['population']=job['population']
    env = dict(code='a'*64, native='1'*64, compute_capability='120',
               flags=['--std=c++14','--fmad=false','--ftz=false','--prec-div=true',
                      '--gpu-architecture=sm_120'],runtime_source=g.RUNTIME,user='PRIVATE')
    plan=dict(population=100000,active=100,goods=100,pages=8,width=512,from_day=0,target=2)
    if money:
        plan['money']=True
    handles = dict(run='PRIVATE',status='complete',seed=cfg['seed'],plan=plan,
                   config=cfg,from_body=None,kernel=g.KERNEL,archive=g.ARCHIVE,readout=g.READOUT)
    archives=[dict(day=2,sha256='2'*64)]
    p = dict(**handles,environment=env,last_completed=2,latest_saved=2,archives=archives,
             living_standard_mean=1.,recent_seconds=5.,extra='PRIVATE')
    rows = [dict(dict.fromkeys(g.METRICS,1.),cycle=d) for d in (1,2)]
    result=dict(**handles,schema=1,provenance=env,checkpoints=archives,start=1,
                through=2,rows=rows,seconds=[6.,6.],saved_seconds=[0.,2.],
                unilateral_trades=[1,1],choices=[[0]*7]*2,networks=[])
    if money:
        p['observer']=g.OBSERVER
        values = {k:[0]*100 for k in g.PRODUCTS}
        for k in ('pay','direct','pay_edges','direct_edges','pay_people','pay_distinct_peer'):
            values[k][9]=2
        w=dict(products=values,low_before=None,start=1,through=2)
        raw=g.encoded(w)
        (local/'money_windows.jsonl').write_bytes(raw)
        result['money']=dict(schema=1,observer=g.OBSERVER,start=1,through=2,windows=1,span=10,
                             files={'money_windows.jsonl': g.sha(raw)})
    (local/'progress.json').write_bytes(g.encoded(p))
    (local/'result.json').write_bytes(g.encoded(result))
    return base,job,local


def test_reject_instructions_urls_unknown_keys_literals_and_bad_jobs():
    job=g.new_job('existing',100000)
    for extra in ({'shell':'x'},{'action':'start'},{'url':'link'}, {'target':100},
                  {'population': True},{'id':'../name'},{'machine':'any'}):
        with pytest.raises(ValueError):
            g.validate_job({**job,**extra})
    for raw in ('{"id":"a","id":"b"}','{"p":NaN}','{"p":1e400}'):
        with pytest.raises(ValueError):
            g.parse(raw)
    with pytest.raises(ValueError):
        g.new_job('bad',1000,action='review-new-run')
    new=g.new_job('job1',10000,action='review-new-run',seed=2161,target=3000,
                  revision='1'*40,money=True)
    assert 'REVIEW ONLY' in g.brief(new)


@pytest.mark.parametrize('money',[True,False])
def test_export_whitelist_and_dedup(tmp_path,money):
    base,job,local=setup_run(tmp_path,money=money)
    assert [r['local'] for r in g.discover(base,job['id'],local.parent)]==['PRIVATE']
    path=g.publish(base,job['id'],local)
    assert path==g.publish(base,job['id'],local)
    assert b'PRIVATE' not in path.read_bytes()
    reports=g.receive(base,job['id'])
    assert len(reports)==1
    out=g.overview(reports[0])
    assert out['seconds']==5. and out['trades']==2 and out['payment_windows']==int(money)
    altered=g.load(path)
    altered['ls']=42.
    path.write_bytes(g.encoded(altered))
    with pytest.raises(ValueError):
        g.receive(base,job['id'])


def test_running_is_not_result_and_does_not_read_incomplete_data(tmp_path):
    base,job,local=setup_run(tmp_path)
    p=g.load(local/'progress.json')
    p.update(status='running',latest_saved=None,last_completed=1)
    (local/'progress.json').write_bytes(g.encoded(p))
    (local/'result.json').write_bytes(b'partial')
    doc=g.export(job,local)
    assert doc['data'] is None and not g.chain([doc])
    assert 'seconds' not in g.overview(doc)
    p['config']['experimental_retail_price_window']=1
    (local/'progress.json').write_bytes(g.encoded(p))
    with pytest.raises(ValueError,match='Different economic rules'):
        g.export(job,local)


def test_validate_money_hash_leg_counts_and_chain(tmp_path):
    base,job,local=setup_run(tmp_path,money=True)
    doc=g.export(job,local)
    for mutation in ('duplicate','missing','bounds','leg','window','movement'):
        copy=deepcopy(doc)
        data=copy['data']
        if mutation=='duplicate':
            data['rows'][1][0]=1
        if mutation=='missing':
            data['clocks']['seconds'].pop()
        if mutation=='bounds':
            data['windows'][0][-1][g.PRODUCTS.index('medium')][42]=43
        if mutation=='leg':
            data['windows'][0][-1][1][42]=1
        if mutation=='window':
            data['windows'][0][0]=2
        if mutation=='movement':
            data['windows'][0][-1][g.PRODUCTS.index('pay_edges')][42]=2
        with pytest.raises(ValueError):
            g.validate_response(job,copy)
    with pytest.raises(ValueError):
        g.chain([doc,doc])
    part={**doc,'start':3,'through':4,'predecessor':'2'*64}
    assert g.chain([part,doc])==[doc,part]
    with pytest.raises(ValueError,match='body'):
        g.chain([doc,{**part,'predecessor':'a'*64}])
    (local/'money_windows.jsonl').write_bytes(b'changed')
    with pytest.raises(ValueError,match='changed'):
        g.export(job,local)

"""Report tests; synthetic receipts only, no GPU or network."""
import numpy as np
import pytest
from scripts import gpu_exchange as g
from scripts import gpu_money_report as r
from scripts import gpu_money_audit as audit


def row(day):
    return dict(dict.fromkeys(g.METRICS,1.),cycle=day,production_total=100.)


def receipt(job,start,through,parent):
    p=dict(schema=g.SCHEMA,job=job['id'],request=g.sha(g.encoded(job)),status='complete',
           population=10000,seed=2161,start=start,through=through,target=through,
           money=False,predecessor=parent,runtime='b'*64,native='a'*64,sm=120,
           model=g.MODEL,kernel=g.KERNEL,observer=None,saved=through,recent=2.,ls=1.)
    n=through-start+1
    p['data']=dict(columns=list(g.METRICS),
                   rows=[[row(i)[k] for k in g.METRICS] for i in range(start,through+1)],
                   clocks=dict(seconds=[2.]*n,saved_seconds=[.125]*n,
                               unilateral_trades=[1]*n,choices=[[0]*7]*n),
                   checkpoints=[[through,str(through%10)*64]],networks=[],products=[],windows=[])
    return g.validate_response(job,p)


def test_reference_alignment_and_drawdowns():
    assert list(r.reversals([9.,10.,8.,7.,8.,9.,8.,7.]))==[(1,2,3,5),(5,7,7,None)]
    with pytest.raises(ValueError):
        list(r.reversals([10.,float('nan')]))
    ref=r.baseline(r.HERE/'experiment_results'/'parallel_g60main.json',227,250)
    assert [(a['start'],a['through']) for a in ref['blocks']]==[(227,236),(237,246),(247,250)]
    assert len(ref['mature']['blocks'])==2 and ref['money'] is None


def test_verified_continuation(tmp_path):
    job=g.new_job('portable',10000)
    g.publish_local(g.job_path(tmp_path,'portable'),job)

    def put(doc):
        p=tmp_path/'responses'/'portable'/g.response_name(doc)
        g.publish_local(p,doc)
        return p

    a=receipt(job,1,16,None)
    b=receipt(job,17,121,'6'*64)
    pa,pb=put(a),put(b)
    doc=r.read_files([pb,pa])
    report,windows=r.read_reply(doc)
    assert doc['start']==1 and doc['through']==121
    assert report['money'] is None and not windows and report['count']==121
    assert report['time']['mature_without_saves']==1.875
    assert report['one_way']==1.
    assert report['blocks'][-1]['start']==121
    for changes in (dict(runtime='c'*64),dict(predecessor='f'*64),dict(seed=42)):
        with pytest.raises(ValueError):
            r.read_files([pa,put(dict(b,**changes))])
    with pytest.raises(ValueError):
        r.read_files([pa,pa])
    with pytest.raises(ValueError):
        r.read_files([])


def test_value_count_and_lagged_low_are_not_interchangeable():
    def block(start,low,a,b):
        values={k:[0.]*100 for k in g.PRODUCTS}
        values['pay'][5],values['pay'][85]=a,b
        values['pay_value'][5],values['pay_value'][85]=b,a
        return r.block([start,start+9,low,[values[k] for k in g.PRODUCTS]])
    blocks=[block(1,None,10,30),block(11,[85],40,10),block(21,[5],30,30)]
    result=r.collapse(blocks)
    assert result['known']==2
    assert result['shares']['rare']['pay']==80/150
    assert result['shares']['rare']['pay_value']==70/150
    assert result['shares']['small']['pay']==40/110
    assert result['shares']['retained']['pay']==30/110
    assert result['shares']['new']['pay']==10/110
    assert result['medium'] is None
    assert result['winners']['pay']['changes']==1
    assert result['shares']['g0']['medium'] is None


def test_additional_control_only_supplies_matched_macroeconomy():
    job=g.new_job('portable',10000)
    control=receipt(job,1,25,None)
    other=receipt(job,4,22,'1'*64)
    control.update(money=True,observer=g.OBSERVER)
    c=r.matching_control(other,control)
    assert 'money' not in c
    assert [w['through'] for w in c['blocks']]==[13,22]
    assert c['mean']['start']==4
    for changed in (dict(through=18),dict(money=False),dict(seed=7),dict(kernel='d'*64)):
        with pytest.raises(ValueError):
            r.matching_control(other,dict(control,**changed))


def test_ranking_only_uses_previous_block():
    scores=np.zeros((3,100))
    scores[0,:5]=1
    scores[1,95:]=1
    data=[r.block([i,i+9,None,[[0]*100 for k in g.PRODUCTS]]) for i in (91,101,111)]
    data[1]['products']['medium'][:5]=[2.]*5
    data[2]['products']['medium'][95:]=[1.]*5
    f=audit.forecast(data,scores)
    assert f['exchange_score']['medium']['share']==1.
    assert f['exchange_score']['medium']['n']==2
    assert f['medium']['medium']['overlap']==0.
    assert f['medium']['medium']['n']==1
    assert 'pay' not in f


def test_physical_rank_check_does_not_invent_opening_stock():
    v=np.tile(np.arange(1.,101.),(3,1))
    stock=np.zeros_like(v)
    stock[0,50]=1.e6
    stock[1,50]=stock[0,50]+40.
    stock[2]=stock[1]
    loss=np.zeros_like(v)
    loss[:,11]=1.
    a=audit.flow_balance(np.arange(1,4),stock,v+2*loss,v,loss,loss)
    assert a['changed_small_days']==[2]
    assert a['first']==2 and a['last']==3
    assert a['total']['signed_relative']==pytest.approx(-40/10100)
    assert a['mature'] is None


def test_snapshot_distinguishes_previous_basket_and_nominal_level(tmp_path):
    base=audit.UNITS
    live=np.zeros((2,32,100),np.float32)
    live[:,30]=base
    period=np.zeros((2,7),np.float32)
    period[:,0]=[1.04,2.]
    p=np.zeros_like(live[:,0])
    a={'period':period,'live':live,'pending':p,'wallet':p.astype(float),
       'market.previous_elastic_need':base.astype(np.float32),
       'market.elastic_need':base[::-1].astype(np.float32)}
    with (tmp_path/'body.bin').open('xb') as f:
        for array in a.values():
            array.tofile(f)
    info=dict(base_bytes=(tmp_path/'body.bin').stat().st_size,
              config={'small_needs_increase':1.05},
              schema=[(k,list(v.shape),v.dtype.str) for k,v in a.items()])
    record=dict(living_standard_mean=1.52,fixed_basket_living_standard_median=1.000052)
    out=audit.spot_check(13,tmp_path,info,2,record,base*3,np.zeros_like(base))
    assert out['booked']==1.5 and out['booked_fixed']==1.5
    assert out['share_with_subthreshold_extra']==.5
    assert out['ls']==pytest.approx(1.52)


def test_legacy_html_and_finite_export(tmp_path):
    body=dict(population=10000,seed=2161,start=1,end=2,series='test',status='complete',
              reference=dict(blocks=[]),experiment=dict(blocks=[]))
    path=tmp_path/'web.html'
    r.render(body,[],path)
    data=path.read_text(encoding='utf-8')
    assert '/*DATA*/' not in data and '"windows":[]' in data
    assert 'https://' not in data and '<script src=' not in data
    with pytest.raises(FileExistsError):
        r.render(body,[],path)
    with pytest.raises(ValueError):
        r.save({'num':float('nan')},tmp_path/'m.json')

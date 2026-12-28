"""CPU-only checks of the provisional short book and published GPU comparisons."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from scripts import gpu_exchange as g, gpu_history_size as codec
from scripts import gpu_history_short as hs, gpu_history_frame as frame, gpu_history_joint as joint
from scripts import gpu_route_live as live, gpu_route_tiles as rt, gpu_calendar_dag as dag
from scripts import gpu_history_feed as feed, gpu_receipt_envelope as envelope
from scripts import gpu_history_slip as slip, gpu_history_start as opening
from scripts.parallel_lab import resident, money_flow


def read(key):
    path = Path(__file__).resolve().parents[1]/'experiment_results'/('gpu_history_'+key+'.json')
    return json.loads(path.read_bytes())


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def test_palette_exact_bits_and_collisions():
    values, keys, labels = hs.dictionary()
    doc = read('size_archive36')
    assert doc['palette_sha256'] == g.sha(values.tobytes())
    assert len(values) == doc['codes'] == 47686
    assert np.all(np.diff(values.astype(np.int64)) > 0) and values[0] == 0
    assert np.count_nonzero(keys != 0xffffffff) == len(values)
    at = (values*np.uint32(2654435761)) >> 14
    assert len(np.unique(at)) < len(at)
    for _ in range(len(values)):
        missing = keys[at] != values
        if not missing.any():
            break
        assert np.all(keys[at[missing]] != 0xffffffff)
        at[missing] = (at[missing]+1) % hs.KEYS
    np.testing.assert_array_equal(labels[at], np.arange(len(values)))
    np.testing.assert_array_equal(keys[at], values)


@pytest.mark.parametrize('n', [0,1,7,8,9,199,200,201,1024,20000])
def test_accidental_literals_and_sign(n):
    v = codec.palette()
    # Raw literals can start with the low two bytes of a valid code.
    x = np.resize(np.array([0,2,1,0x80000000,0x7f7fffff,0x3f800000,
                            0x7fff0000,0x8000ffff,0xffffffff],np.uint32),n)
    data, flags = codec.encode(v,x)
    raw, wide = codec.decode(v,data,flags,len(x))
    np.testing.assert_array_equal(raw,x)
    np.testing.assert_array_equal(wide,~np.isin(x,v))
    assert len(data) == n + wide.sum() <= 40000


@pytest.mark.parametrize(('words','flag','n'), [
    ([0],[],1), ([0],[2],1), ([0],[1],1), ([0,0],[0],1), ([65535],[0],1),
])
def test_bad_stream(words,flag,n):
    with pytest.raises(ValueError):
        codec.decode(codec.palette(),np.array(words,np.uint16),np.array(flag,np.uint8),n)


def test_archive_scan():
    doc = read('size_archive36')
    assert doc['kernel'] == g.KERNEL
    frames = doc['rows']
    assert len(set(r['state'] for r in frames)) == len(frames) == 36
    units = [(10000,s) for s in range(2161,2166)] + [(20000,2161)]
    assert {(r['n'],r['seed'],r['day']) for r in frames} == {
        (n,s,d) for n,s in units for d in range(500,3001,500)}
    assert sum(r['cells']['total'] for r in frames) == 2834223534
    for row in frames:
        assert row['words']['total'] == row['cells']['total']+row['literal']
        assert row['cells']['maximum'] <= 20000 and row['words']['maximum'] <= 40000
        assert row['words']['mean'] < 12*1024 and row['coded_file'] < row['old_file']
        assert row['changed']['maximum'] <= 20000 and row['peak_delta'] <= 60000


def test_partial_state_has_only_required_buffers():
    c = resident.scaled_config(2161,'retail',151,100,100)
    s = frame.partial(c).state
    original = resident.fresh(c).state
    assert frame.resident_bytes(s) == 4058*c.population+6000
    assert frame.resident_bytes(original) == 23258*c.population+5600
    assert not s.base_need.flags.writeable
    for key in (*frame.READ_FIELDS,'base_need'):
        a,b = getattr(s,key),getattr(original,key)
        assert a.dtype == b.dtype and a.shape == b.shape
    for key in frame.TRADE:
        a,b = getattr(s.trade,key),getattr(original.trade,key)
        assert a.dtype == b.dtype and a.shape == b.shape
    assert all(not getattr(s,k).size for k in frame.RESET)
    assert all(not getattr(s.trade,k).size for k in frame.TRADE_RESET)
    for bad in (replace(c,active_acquaintances=30),replace(c,activity_discount=.75),
                replace(c,population=100001)):
        with pytest.raises(ValueError):
            frame.partial(bad)


def test_shapes_keep_guardrails():
    for a,b,c in [(0,1,2),(1000001,256,12),(20000,4097,12),(10,256,41)]:
        with pytest.raises(ValueError):
            hs.bound(a,b,c)
    for n in (128,129,20000,1000000):
        assert hs.spares(n) == (n+127)//128
        x = hs.bound(n,2048,12)
        assert x['excess'] == n*8+(4+80000)*hs.spares(n)
        assert x['data'] == (2*1024+4)*12*n
    with pytest.raises(ValueError):
        joint.layout(1000001,4096)
    narrow = joint.layout(1000000,2048)
    wide = joint.layout(1000000,4096)
    assert not narrow['preflight_ok_for_offsets'] and wide['preflight_ok_for_offsets']
    assert narrow['receipt_ceiling'] == 1_600_000_000 < 2**31
    assert wide['with_observer'] < wide['with_observer_free'] < wide['original']
    assert wide['host_arrays'] < wide['host_mirror_old'] < wide['host_ledger_max']
    # The simulation runner must not inherit the wider *analytic* bound.
    with pytest.raises(ValueError):
        joint.preflight(None,{'config':{'population':1_000_000}},4096,2**20,False)


@pytest.mark.parametrize('name', ['short_guard20','short_spill2500'])
def test_whole_book_checks(name):
    x = read(name)
    assert x['schema']==3 and x['limits_checked'] and x['fused'] and x['priority']==64
    assert x['standard']==g.KERNEL
    assert x['codes']=={k:digest(hs.program(k)) for k in ('compact','audit','import')}
    used_spares = False
    for panel in x['panels']:
        seq = panel['trials']
        assert [s['mode'] for s in seq] == ['audit']+['original','compact','compact','original']*x['pairs']
        for t in seq:
            assert len(t['days'])==x['days'] and t['start']==panel['day']
            assert t['days'][0]['schedule']==seq[0]['days'][0]['schedule']
            for j,d in enumerate(t['days']):
                assert d['cycle']==panel['day']+j+1 and d['accepted']>0 and d['wall']>0
                if t['mode']=='original':
                    continue
                assert t['opening']==seq[0]['opening']
                assert 0<d['blocks']<=x['pages']*panel['n']
                assert 0<=d['overflow']['used']<=d['overflow']['peak']<=hs.spares(panel['n'])
                if t['mode']=='audit':
                    assert d['audit']['blocks']==d['blocks'] and d['audit']['max_blocks']<=40
                    used_spares |= d['overflow']['calls']>0
    assert used_spares


def test_direct_frames():
    frames = {r['state']:r for r in read('size_archive36')['rows']}
    data = read('frame_sample12')
    assert data['standard']==g.KERNEL and data['priority']==64
    assert data['code']==digest(hs.program('compact')+'\n'+frame.SRC.read_text(encoding='utf-8'))
    assert len({r['state'] for r in data['rows']})==12
    for r in data['rows']:
        src = frames[r['state']]
        assert r['n']==src['n'] and r['day']==src['day']
        assert r['checked_bytes']>src['old_file'] and len(r['days'])==2
        assert r['budget']==frame.forecast(r['n'],2048,12)
        assert r['host_arrays']==r['exit_arrays']==4058*r['n']+6000
        assert abs(r['device_arrays']-r['budget']['device'])<1_000_000
        assert r['device_arrays']<r['budget']['original']


@pytest.mark.parametrize('name', ['joint_j10a','joint_j20a','joint_load100','joint_shared10','joint_shared100',
                                  'joint_transit100'])
def test_end_to_end_short_windows(name):
    x = read(name)
    assert x['standard']==g.KERNEL and x['priority']==64
    assert x['stream']==read('frame_sample12')['code'] and x['observer']==live.OBSERVER
    assert x['calendar']==dag.kernel_digest()
    assert x['ledger']==digest(money_flow.SOURCE.read_text(encoding='utf-8')+'\n'+rt.SRC.read_text(encoding='utf-8'))
    assert [x[k] for k in ('quote','emitter','reader')] == [digest(s) for s in joint.sources()]
    audit = x['windows'][0]
    if 'transit' in x:
        assert x['transit']==digest(slip.source())
        assert [p['size'] for p in x['slip_tests']]==[1600,3200,12800,25600]
        for row in x['slip_tests']:
            assert row['fallback']==22 and row['verified']<row['visits']<2*row['verified']
    assert audit['calendars']==10 and audit['packets']==[10*x['n']]*2
    checks = audit['errors']
    assert len(checks['daily'])==48 and set(checks['routes'])==set(rt.ROUTES)
    for absolute,relative in [*checks['daily'].values(),*checks['routes'].values(),checks['positions']]:
        assert 0<=relative<=1 and 0<=absolute<np.inf
    schedules = {}
    for j,w in enumerate(x['windows']):
        shared=w.get('shared',False)
        i=w.get('sequence',0)
        assert w['audit']==(j==0 or i==1)
        if w['audit'] and shared:
            assert w['calendars']==10*(i+1) and w['packets']==[10*(i+1)*x['n']]*2
            assert len(bytes.fromhex(w['unchanged']))==32
            assert all(t[1]<=1 for t in w['errors']['daily'].values())
            assert all(t[1]<=1 for t in w['errors']['routes'].values())
            assert w['errors']['positions'][1]<=1
        n=x['n']*(1 if w['audit'] else x.get('copies',1))
        s=w['budget']
        narrow=w.get('transit',False)
        assert s==joint.layout(n,w['width'],chunk=s['chunk'],shared=shared,transit=narrow)
        assert w['days'][0]['day']==x['day']+10*i+1
        assert w['host_before']==w['host_after']==s['host_arrays']
        assert len(w['days'])==10 and w['settled']==sum(d['trades'] for d in w['days'])
        assert w['sides']==[w['settled']]*2
        assert w['saved_receipts']==(24 if narrow else 32)*w['settled']
        assert w.get('short',0)==(w['settled'] if narrow else 0)
        assert w['saved_index']==w['transfers']*4*(s['bins']+1)<=s['offset_ceiling']
        assert 0<w['high_water']<=s['chunk'] and 0<w['through_days']<w['elapsed']
        assert all(d['history']['peak']<=hs.spares(n) for d in w['days'])
        a=w['days'][0]['schedule']
        assert a==schedules.setdefault((n,w['width'],i),a)
        if n!=x['n']:
            assert w['fixture']['copies']==x['copies']==5
            source=next(r for r in read('size_archive36')['rows'] if r['state']==x['state'])
            assert w['fixture']['history_cells']==source['cells']['total']*x['copies']


@pytest.mark.parametrize('n', [103,151,1024])
def test_scratch_does_not_overlap_during_day(n):
    scratch=np.empty(1400*n,np.float32)
    fields=live.allocate_daily(np,n,scratch)
    separate=live.allocate_daily(np,n)
    assert set(fields)=={'cash','ask','start','flags','first','pair_goods'}
    assert sum(a.nbytes for a in fields.values())==scratch.nbytes
    for k,a in fields.items():
        assert a.shape==separate[k].shape and a.dtype==separate[k].dtype and a.flags.aligned
        assert np.shares_memory(a,scratch)
        assert all(not np.shares_memory(a,b) for name,b in fields.items() if k!=name)
    for bad in (scratch[:-1],scratch.view(np.uint32),scratch[::-1],scratch.reshape(n,-1)):
        with pytest.raises(ValueError):
            live.allocate_daily(np,n,bad)


def test_shared_scenarios():
    base=joint.layout(1_000_000,4096,chunk=2**22)
    wide=joint.layout(1_000_000,4096,chunk=2**22,shared=True)
    assert wide['with_observer']==base['with_observer']
    assert wide['tile']==25600 and wide['tiles']==40 and wide['bins']==820
    assert wide['ledger']<=5_600_000_000+4096*81000*4
    assert wide['nominal_offset_bytes']<base['nominal_offset_bytes']
    assert joint.layout(100000,4096,chunk=2**22,shared=True)['tile']==6400


@pytest.mark.parametrize('tiles', [1,3,40,313,625,1024])
def test_tile_deduplication(tiles):
    rng=np.random.default_rng(2161)
    offsets=np.r_[0,np.cumsum(rng.integers(0,3,size=tiles*(tiles+1)//2))].astype(np.uint32)
    src=np.arange(4*int(offsets[-1]),dtype=np.uint64).reshape(-1,4)
    for t in {0,tiles//2,tiles-1}:
        spans=feed.descriptors(tiles,t)
        buf=np.empty_like(src)
        take=feed.gather(src,offsets[spans],buf)
        ref=[src[offsets[i]:offsets[j]] for i,j in rt.pairs(t,tiles)]
        np.testing.assert_array_equal(buf[:take],np.concatenate(ref))
    for t in (-1,tiles):
        with pytest.raises(ValueError):
            feed.descriptors(tiles,t)


def test_published_synthetic_feeds():
    data=read('feed_scan')
    assert data['priority']==64 and len(data['rows'])==4
    for row in data['rows']:
        assert row['n']==1000000 and row['count']<=row['visits']<=row['count']*2
        assert row['index']==4*row['transfers']*(row['bins']+1)
        assert row['verified']==['original','scan']
        assert [x['method'] for x in row['trials']]==['original','scan','scan','original']*2
        assert all(x['seconds']>0 and x['calls']>=row['tiles'] for x in row['trials'])


def test_aligned_and_rolling_are_not_interchangeable():
    a=envelope.summarize([0]*9+[7,13]+[0]*9,10)
    assert a['peak_day']==1.3 and a['aligned']['accepted']==13 and a['aligned']['start']==11
    assert a['rolling']['accepted']==20 and a['rolling']['bytes_if_1m']==64_000_000
    assert a['rolling']['start']==2 and a['rolling']['end']==11
    for bad in ([],[1]*9,[1]*11,[-1]*10,[True]*10):
        with pytest.raises(ValueError):
            envelope.summarize(bad,10)


def test_peak_is_during_formation_not_plateau():
    d=json.loads((Path(__file__).resolve().parents[1]/'experiment_results'/
                  'gpu_receipt_envelope_window8.json').read_bytes())
    assert len({x['job'] for x in d['rows']})==8
    for r in d['rows']:
        assert (r['days'],r['count'])==(3000,300)
        assert r['aligned']['start']==11 and r['rolling']['start']==14
        assert r['aligned']['per_person']<1600<r['rolling']['per_person']
        assert r['money']==(r['runtime']!=envelope.EARLIER)
        assert 793<r['average']<803
        assert r['aligned']['bytes_if_1m']==r['aligned']['accepted']*32*1_000_000/r['n']


@pytest.mark.parametrize('n,seed', [(103,2161),(151,2162),(1537,2161),(3712,2164)])
def test_exact_initial_draw(n,seed):
    c=resident.scaled_config(seed,'retail',n,100,100)
    e,one,talent=opening.inputs(c)
    opening.compare_inputs(e,one,talent,resident.fresh(c))
    assert frame.resident_bytes(e.state)==4058*n+6000
    assert not np.any(e.state.friend_id!=-1) and not np.any(e.state.friend_activity)


def test_position_encoding():
    assert not slip.fits(1000001,25600) and not slip.fits(1_000_000,65536)
    data=slip.edge_rows(1_000_000)
    tags=data[:,0]
    a,b=tags%(1<<20),(tags>>20)%(1<<20)
    assert a.max()==b.max()==999999 and np.all(a!=b)
    for n,size in ((1_000_000,25600),(1_000_000,1600),(1_000_000,12800),(1_000_000,3200)):
        assert slip.fits(n,size)
        groups=(n+size-1)//size
        l,r=a//size,b//size
        code=(((l+r)%groups)*size+a%size)*size+b%size
        assert np.all(code<1<<35)
        for tile in (l,r):
            other=(code//(size*size)+groups-tile)%groups
            left=np.where(l>r,np.maximum(other,tile),np.minimum(other,tile))
            right=tile+other-left
            np.testing.assert_array_equal(left*size+(code//size)%size,a)
            np.testing.assert_array_equal(right*size+code%size,b)


def test_full_group_guard():
    chunk=1<<22
    width=4096
    cap=joint.ticket.guard_capacity(width,chunk)
    assert cap==45_154_304<1<<26
    assert chunk-1+width*money_flow.TAPE<cap
    # Boundary addresses include the former 25-bit sentinel and slot 99.
    for pos in (0,(1<<25)-1,1<<25,cap-1):
        for slot in (0,63,64,99):
            entry=int(np.uint64(pos|(slot<<26)))
            assert entry>>26==slot and (entry&((1<<26)-1))==pos
    with pytest.raises(ValueError):
        joint.ticket.guard_capacity(8192,chunk)
    a,b,c=joint.sources(guarded=True)
    assert a==joint.sources()[0]
    assert 'static_cast<unsigned long long>(s)<<26' in b
    assert 'const unsigned long long* ordered_cash' in c
    assert 'unsigned long long entry=seq' in c and 'entry>>26' in c and 'packed>>26' in c
    opts=dict(n=1000000,width=width,chunk=chunk,shared=True,transit=True)
    layout=joint.layout(**opts,guarded=True)
    assert layout['with_observer']-joint.layout(**opts)['with_observer']==(cap-chunk)*36


def check_clocks(row):
    for d in row['days']:
        times=d['clocks']
        assert times['dispatches']==2*d['groups']
        assert 0<times['longest']<=times['emission']<=times['stream_seconds']
        assert 0<=times['process_seconds'] and 0<times['stream_seconds']<=1.05*d['wall']


def test_process_commit_is_not_resident_ram():
    a=read('commit_laptop')
    assert a['priority']==64 and len(a['rows'])==3
    for row in a['rows']:
        assert [x['requested'] for x in row['steps']]==[
            k*(256<<20) for k in (*range(1,9),*range(7,-1,-1))]
        for key,value in row['ratios'].items():
            assert value==row['steps'][7][key]/(2<<30)
    for key,value in a['median'].items():
        assert value==np.median([r['ratios'][key] for r in a['rows']])
    assert a['median']['device_free']==1
    assert a['median']['resident']<a['median']['process_private']


@pytest.mark.parametrize('name', ['joint_early20','joint_early100','joint_timed100'])
def test_formation_is_not_a_full_network(name):
    a=read(name)
    assert a['seed']==2161 and a['state'] is None and a['day']==0
    assert a['standard']==g.KERNEL and a['transit']==digest(slip.source())
    guarded=a['windows'][0].get('guarded',False)
    assert [a[k] for k in ('quote','emitter','reader')]==[digest(s) for s in joint.sources(guarded=guarded)]
    if name=='joint_early100':
        assert guarded
    assert [r['n'] for r in a['inputs']]==[1537,10000]
    assert all(len(r['fields'])==12 and r['equal_bytes']==25228*r['n']+400 for r in a['inputs'])
    assert len(a['windows'])==4 and a['priority']==64
    for i,w in enumerate(a['windows']):
        n=10000 if i<2 else a['cold']
        if name=='joint_timed100':
            check_clocks(w)
        assert w['sequence']==i%2 and w['budget']['n']==n
        assert w['shared'] and w['transit'] and w['short']==w['settled']
        assert w['saved_receipts']==24*w['settled']
        assert w['sides']==[w['settled']]*2
        assert w['settled']<=w['budget']['receipt_ceiling']
        assert [x['contacts'] for x in w['days']]==list(range(i%2*10,(i%2+1)*10))
        size=w['budget']['chunk']
        limit=joint.ticket.guard_capacity(w['width'],size) if guarded else size
        assert guarded==w.get('guarded',False) and w.get('buffer_limit',size)==limit
        assert 0<w['high_water']<=limit
        assert w['budget']==joint.layout(n,w['width'],chunk=size,shared=True,transit=True,guarded=guarded)
        assert w['host_peak']['rss_peak']>=w['host_peak']['rss']>w['saved_receipts']
        assert w['host_peak']['commit_peak']>=w['host_peak']['private']
        if i%2:
            assert w['settled']>3*a['windows'][i-1]['settled']
        if i<2:
            assert w['audit'] and w['calendars']==10*(i+1) and len(w['unchanged'])==64
            assert w['packets']==[10*n*(i+1)]*2
            assert len(w['errors']['daily'])==48 and len(w['errors']['routes'])==14
            assert w['errors']['positions'][1]<=1
        else:
            assert not w['audit'] and 'unchanged' not in w


def test_directed_scale_groups():
    from scripts import gpu_scale_pass as scale

    links=np.arange(200,dtype=np.int32).reshape(2,100)
    bank=np.repeat(links[::-1],100,axis=0)
    # One row nominates every peer in the opposite half; redirect just
    # one address within a different group, without a return nomination.
    plan=list(np.arange(200,dtype=np.int32).reshape(4,50))
    bank[0,0]=99
    a=scale.audit_plan(bank,plan)
    assert a['groups']==4 and a['maximum']==50 and 0<a['shared']<1
    with pytest.raises(ValueError):
        scale.audit_plan(bank,plan[:3])
    with pytest.raises(ValueError):
        scale.audit_plan(bank,[*plan[:3],plan[0]])
    bank[0,0]=1
    with pytest.raises(ValueError,match='simultaneously'):
        scale.audit_plan(bank,plan)
    bank[0,0]=-1
    with pytest.raises(ValueError):
        scale.audit_plan(bank,plan)


@pytest.mark.parametrize(('n','size'), [(20000,3200),(100000,6400)])
def test_common_storage_comparison(n,size):
    a=read('joint_cross'+str(n//1000))
    assert a['state']==read('joint_transit100')['state']
    assert a['priority']==64 and a['standard']==g.KERNEL
    assert [a[k] for k in ('quote','emitter','reader')]==[digest(s) for s in joint.sources(guarded=True)]
    ref,*runs=a['windows']
    assert ref['audit'] and ref['errors']['positions'][1]<=1 and ref['budget']['n']==20000
    assert [x['group_limit'] for x in runs]==[512,1024,2048,4096,4096,2048,1024,512]
    same={}
    for w in runs:
        assert w['width']==4096 and w['guarded'] and w['transit'] and not w['audit']
        assert w.get('fixture')==runs[0].get('fixture') and w['budget']==runs[0]['budget']
        assert w['budget']['n']==n and w['budget']['tile']==size
        assert w['sides']==[w['settled']]*2
        assert w['short']==w['settled']==sum(d['trades'] for d in w['days'])
        assert w['saved_receipts']==24*w['settled']
        assert 0<w['high_water']<w['buffer_limit']==45_154_304
        assert all(d['contacts']==100 and d['groups']*w['group_limit']>=n for d in w['days'])
        assert all(d['gpu_used']==runs[0]['days'][0]['gpu_used'] for d in w['days'])
        key=w['group_limit']
        assert w['days'][0]['schedule']==same.setdefault(key,w['days'][0]['schedule'])
        check_clocks(w)


def test_short_boundary_exact_extent():
    from io import BytesIO
    from scripts import gpu_history_restart as restart

    data=BytesIO()
    payload=b'account'
    data.write(restart.MAGIC+payload)
    test=dict(bytes=len(payload),lag=restart.consumption(np.arange(100,dtype=np.float64)))
    restart.pack_end(data,test)
    file,meta=restart.unpack_end(data)
    assert meta==test
    with pytest.raises(ValueError):
        file.readinto(bytearray(len(payload)+1))
    assert file.read(99)==payload and file.read(1)==b''
    raw=data.getvalue()
    start=len(restart.MAGIC)+len(payload)
    for bad in (b'',raw[:start],raw[:-1],raw+b'a',raw[1:],raw[:start]+b'?'+raw[start+1:]):
        with pytest.raises(ValueError):
            restart.unpack_end(BytesIO(bad))
    for bad in (np.arange(100),np.zeros(99),np.full(100,np.nan),np.full(100,-1.)):
        with pytest.raises(ValueError):
            restart.consumption(bad)


@pytest.mark.parametrize(('file','cycle','populations','widths'),[
    ('smoke3000',3000,[10_000,100_000],[512]),
    ('middle1500',1500,[100_000,1_000_000],[4096,2048,512]),
    ('final3000',3000,[100_000,1_000_000],[512,2048,4096]),
])
def test_scale_pass_panel(file,cycle,populations,widths):
    from scripts.parallel_lab import population_gpu as pg

    path=Path(__file__).resolve().parents[1]/'experiment_results'/('gpu_scale_pass_'+file+'.json')
    a=json.loads(path.read_bytes())
    source=next(r for r in read('size_archive36')['rows'] if r['state']==a['archive'])
    assert a['schema']==1 and a['priority']==64 and a['simulation_seed']==source['seed']==2161
    assert a['day']==source['day']==cycle
    # Git may have converted the measured Windows checkout to LF.
    code=Path(pg.__file__).read_text(encoding='utf-8')
    assert a['executor'] in (digest(code),digest(code.replace('\n','\r\n')))
    assert a['kernel']=='3aadb9826982c1194da19d649420c4995e59704b7ddf996a881dc7eb0cf92146'
    assert len(a['rows'])==len(populations)*len(widths)
    assert {(x['n'],x['width']) for x in a['rows']}=={(n,w) for n in populations for w in widths}
    states={}
    unreturned=set()
    for r in a['rows']:
        n=r['n']
        assert n==r['copies']*10000 and 0<r['unreturned']<100*n
        assert r['unreturned']%r['copies']==0
        unreturned.add(r['unreturned']//r['copies'])
        opening=(r['links'],r['back'])
        assert opening==states.setdefault(n,opening)
        assert r['groups']*r['maximum']>=n and r['maximum']<=r['width']
        assert 0<r['shared']<1 and r['common_per_owner']>0 and r['common']>0
        assert r['verified_groups'] in (3,4) and r['verified_buyers']>=r['maximum']
        assert 0<r['verified_sales']<=r['checked_sales']
        assert len(r['repeats'])==(1 if file=='smoke3000' else 3)
        assert r['seconds']==np.median([t['seconds'] for t in r['repeats']])
        for t in r['repeats']:
            assert 0<t['seconds']<np.inf and 0<=t['max_share']<=1
            assert 0<t['sales']<=t['posts']<=min(n*a['journal'],2*t['sales'])
            assert t['sales']+t['stale']<=t['total_attempts']
            assert t['max_attempts']<=a['capacity']
    assert len(unreturned)==1


@pytest.mark.parametrize(('name','n','origins'), [
    ('restart_trial10',10000,[3000]),('restart_pair20',20000,[2500,3000])
])
def test_restart_observer_state(name,n,origins):
    a=read(name)
    assert a['schema']==1 and a['priority']==64 and a['standard']==g.KERNEL
    assert a['stream']==read('frame_sample12')['code'] and a['transit']==digest(slip.source())
    assert [a[k] for k in ('quote','emitter','reader')]==[digest(s) for s in joint.sources(guarded=True)]
    assert [r['day'] for r in a['rows']]==origins
    for r in a['rows']:
        day=r['day']
        assert r['n']==n and r['body']>r['footer']>0 and r['write']>0 and r['read']>0
        assert 0<=r['released']<100_000_000
        old=next(x for x in read('size_archive36')['rows'] if x['state']==r['source'])
        assert (n,day)==(old['n'],old['day'])
        before,after=r['windows']
        assert r['signature']==before['unchanged']!=r['source']
        assert after['days'][0]['schedule']==r['next_calendar']['order']
        assert after['lag_hash']==r['lag'] and len(bytes.fromhex(r['lag']))==32
        assert [d['day'] for w in r['windows'] for d in w['days']]==list(range(day+1,day+21))
        for w in (before,after):
            assert w['audit'] and w['guarded'] and w['transit']
            assert w['sides']==[w['settled']]*2 and w['settled']==sum(d['trades'] for d in w['days'])
            assert w['calendars']==10 and w['packets']==[10*n]*2
            assert len(w['errors']['daily'])==48 and len(w['errors']['routes'])==14
            assert max(p[1] for p in [*w['errors']['daily'].values(),*w['errors']['routes'].values(),
                                      w['errors']['positions']])<=1
            check_clocks(w)

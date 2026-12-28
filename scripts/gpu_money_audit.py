"""Independent checks for resident money results and calendar-matched G60 replays."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from scripts import gpu_exchange as g, gpu_money_report as report

E=report.HERE/'experiment_results'
COST=('issued','outside','different_goods','medium','distribution','medium_net','distribution_net')
UNITS=np.arange(1,101,dtype=float) ** 2


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def lines(path):
    return [g.parse(line) for line in path.read_bytes().splitlines()]


def matches(left,right,name):
    np.testing.assert_allclose(left,right,atol=1.e-6,rtol=3.e-10,err_msg=name)


def flow_balance(days,stock,produced,booked,leg_loss,spoilage):
    """First day has no prior closing inventory here. Never invent one."""
    days=days[1:]
    net=(produced-leg_loss-spoilage)[1:]-np.diff(stock,axis=0)
    if not np.isfinite(net).all():
        raise ValueError('Nonfinite daily flow')
    taken=booked[1:]
    def small(v):
        order=np.argsort(v,axis=1,kind='stable')
        return np.sort(order[:,:25],axis=1)
    changed=days[np.any(small(net)!=small(taken),axis=1)]
    def stats(x,y):
        delta=x-y
        volume=float(y.sum())
        r=np.divide(np.abs(delta),y,where=y>0,out=np.zeros_like(delta))
        return dict(abs_relative=report.divide(float(abs(delta).sum()),volume),
                    signed_relative=report.divide(float(delta.sum()),volume),
                    worst_product_day=float(np.max(r)),negative_cells=int((x<0).sum()),
                    empty_booked=int((y==0).sum()),g0_relative=report.divide(
                        float(delta[:,0].sum()),float(y[:,0].sum())))
    mature=days>100
    return dict(first=int(days[0]),last=int(days[-1]),changed_small_days=changed.tolist(),
                total=stats(net,taken),mature=stats(net[mature],taken[mature]) if mature.any() else None)


def spot_check(day,folder,meta,pop,metric,consumed,stock):
    """Check all agents in each sealed G60 snapshot, returning only totals."""
    arrays={}
    wanted={'live':([pop,32,100],'<f4'),'period':([pop,7],'<f4'),'pending':([pop,100],'<f4'),
            'wallet':([pop,100],'<f8'),'market.previous_elastic_need':([100],'<f4'),
            'market.elastic_need':([100],'<f4')}
    offset=0
    for name,shape,dtype in meta['schema']:
        if dtype not in ('<f4','<f8','<i4','|b1') or any(type(s)!=int or s<=0 for s in shape):
            raise ValueError('Bad checkpoint dimensions')
        if name in wanted:
            if (shape,dtype)!=wanted[name] or name in arrays:
                raise ValueError('Unexpected economic state')
            arrays[name]=np.memmap(folder/'body.bin',mode='r',dtype=dtype,offset=offset,shape=tuple(shape))
        offset+=int(np.prod(shape))*np.dtype(dtype).itemsize
    if offset!=meta['base_bytes'] or set(arrays)!=set(wanted):
        raise ValueError('Incomplete household state')
    # owner.cu: BASE_NEED=30. day.cu: LEVEL=0. Only fields of the sealed ABI.
    base=arrays['live'][:,30]
    if not (base==UNITS).all():
        raise ValueError('Unexpected baseline')
    level=arrays['period'][:,0,None]
    pending=arrays['pending']
    extra=np.maximum(level-np.float32(1.),np.float32(0.))
    target=base+extra*arrays['market.previous_elastic_need']
    achieved=np.maximum(np.where(level<np.float32(meta['config']['small_needs_increase']),base,target)
                        .astype(float)-pending,0.)
    reported=np.maximum(base+extra.astype(float)*arrays['market.elastic_need']-pending,0.)
    ls=reported.sum(1)/UNITS.sum()
    fixed=np.min(reported/UNITS,axis=1)
    matches(float(ls.mean()),metric['living_standard_mean'],'snapshot LS')
    matches(float(np.median(fixed)),metric['fixed_basket_living_standard_median'],'snapshot fixed')
    matches(achieved.sum(0),consumed,'booked quantities')
    matches(arrays['wallet'].sum(0),stock,'stocks')
    actual=achieved.sum(1)/UNITS.sum()
    floor=np.min(achieved/UNITS,axis=1)
    return dict(day=day,ls=float(ls.mean()),median=float(np.median(ls)),fixed=float(np.median(fixed)),
                booked=float(actual.mean()),booked_median=float(np.median(actual)),
                booked_fixed=float(np.median(floor)),mean_abs_individual_gap=float(abs(ls-actual).mean()),
                below_baseline=float((floor<.99).mean()),share_with_subthreshold_extra=float(
                    ((level>1)&(level<np.float32(meta['config']['small_needs_increase']))).mean()))


def validate_local(root,doc):
    data=doc['data']
    if not data or not doc['money']:
        raise ValueError('Need a complete interval with receipts')
    start, end = doc['start'], doc['through']
    raw=g.load(root/'result.json')
    for key in ('money.jsonl','money_windows.jsonl'):
        if digest(root/key)!=raw['money']['files'][key]:
            raise ValueError('Incomplete journal')
    metrics=lines(root/'metrics.jsonl')[start-1:end]
    stats=lines(root/'days.jsonl')
    revised=doc['job'] in g.PROPOSAL_JOBS
    expected=(g.PROPOSAL_KERNEL,g.PROPOSAL_ARCHIVE) if revised else (g.KERNEL,g.ARCHIVE)
    if revised:
        if doc['kernel']!=g.PROPOSAL_KERNEL or doc['runtime']!=g.PROPOSAL_CODE:
            raise ValueError('Wrong proposal measurement')
        totals=dict(proposal_limit=10000,peak_checks=0,peak_proposals=0,
                    capped_consumption=0,capped_inventory=0,natural_at_limit=0)
        for day in stats:
            peak=g.integer(day['peak_proposals'],0,10000)
            checks=g.integer(day['peak'],peak,peak+10000)
            n=doc['population']
            hits=sum(g.integer(day[k],0,n) for k in ('capped_inventory','capped_consumption'))
            hits+=g.integer(day['natural_at_limit'],0,2*n-hits)
            g.need((peak==10000)==(hits>0) and hits*10000<=day['proposed']
                   and checks-peak<=day['stale'] and day['accepted']<=day['proposed'],
                   'Inconsistent day at proposal boundary')
            totals['peak_proposals']=max(peak,totals['peak_proposals'])
            totals['peak_checks']=max(checks,totals['peak_checks'])
            for name in ('capped_consumption','capped_inventory','natural_at_limit'):
                totals[name]+=day[name]
        g.need(totals==doc['endings'],'Proposal totals differ from the journal')
    days=lines(root/'money.jsonl')
    windows=lines(root/'money_windows.jsonl')
    if len(days)!=len(stats) or len(metrics)!=len(stats) or len(days)!=end-start+1:
        raise ValueError('Incomplete local input')
    base=UNITS.sum()*doc['population']
    wobble=wallet=physical=mature=booked=0.
    offsets=[]
    implied=[]
    mature_welfare=[]
    for i,(r,m,t,v) in enumerate(zip(metrics,days,stats,data['rows'],strict=True)):
        if (m['cycle']!=i+start or t['cycle']!=i+start or r['cycle']!=i+start or
            m['trades']!=t['accepted'] or m['payments']!=t['consumption'] or
            t['inventory']+m['payments']!=m['trades'] or
            t['layout']['mean_friends']!=min(100,i+start-1)):
            raise ValueError('Calendar, transactions or contact mismatch')
        for k,x in zip(g.METRICS,v,strict=True):
            if k in r and r[k]!=x:
                raise ValueError('Public metric disagrees: '+k)
        gap=(r['production_total']-r['periodic_tce_cost_total']-r['periodic_spoilage_total']
             -r['stored_delta_total'])/base-r['living_standard_mean']
        implied.append(gap+r['living_standard_mean'])
        if i:
            delta=r['stock_total']-metrics[i-1]['stock_total']-r['stored_delta_total']
            wallet=max(wallet,abs(delta/base))
    current=None
    issued=[]
    seen=[]
    extra=[]
    balances={k:[] for k in ('cycle','stock','production','consumed','leg_loss','spoilage')}
    for w,returned in zip(windows,data['windows'],strict=True):
        first,last=w['start'],w['through']
        src=root/'money'/f'{last:07d}.npz'
        if digest(src)!=w['sha256']:
            raise ValueError('Unverified product source')
        with np.load(src,allow_pickle=False) as handle:
            a={k:handle[k] for k in handle}
        if not all(np.isfinite(v).all() and (v>=0).all() for v in a.values()):
            raise ValueError('Invalid instrument value')
        np.testing.assert_array_equal(a['cycle'],np.arange(first,last+1))
        for key in balances:
            balances[key].append(a[key])
        if current is None:
            if returned[2] is not None or 'lagged_consumption' in a:
                raise ValueError('Unknown prior period')
        else:
            np.testing.assert_array_equal(a['lagged_consumption'],current)
            np.testing.assert_array_equal(np.sort(np.argsort(current,kind='stable')[:25]), returned[2])
        current=a['consumed'][-1]
        for j,c in enumerate(a['consumed'].sum(1)/base,first-start):
            r=metrics[j]
            gap=r['living_standard_mean']-float(c)
            physical=max(physical,abs(implied[j]-float(c)))
            booked=max(booked,abs(r['fulfilled_need_total']/base-float(c)))
            wobble=max(wobble,abs(gap))
            if r['cycle']>100:
                mature_welfare.append(c)
                mature=max(mature,abs(gap))
            if abs(gap)>1.e-4:
                offsets.append([r['cycle'],float(c),r['living_standard_mean'],implied[j]])
        for k,vector in zip(g.PRODUCTS,returned[-1],strict=True):
            truth=a[k]*a['opening_cost'] if k in COST else a[k] if k.endswith('_private') else a[k].sum(0)
            matches(truth,vector,k)
            matches(sum(vector),w['totals'][k],k)
        for k in ('pay','active'):
            col='consumption' if k=='pay' else 'inventory'
            np.testing.assert_array_equal(a[k].sum(1),[q[col] for q in stats[first-start:last-start+1]])
        for key,name in [('turnover','issued'),('pay','pay'),('active','active')]:
            matches(a[key].sum(axis=0),a[name] if name=='issued' else np.array(w['products'][name]),name)
        matches(a['leg_loss'].sum(1),[r['periodic_tce_cost_total'] for r in metrics[first-start:last-start+1]],'TCE')
        matches(a['turnover'],sum(a[k] for k in ('direct_net','pay_net','active_net','change_net','leg_loss')),'units')
        matches(a['pay'].sum(1),[r['payments'] for r in days[first-start:last-start+1]],'payment count')
        matches(a['pay_value'].sum(1),[r['paid_value'] for r in days[first-start:last-start+1]],'valuation')
        issued.append(np.array([a[k] for k in COST]))
        seen.append(a['exchange_score'][-1])
        extra.append({k:a[k].sum(0) for k in ('pay_retail','chosen_retail','consumed','production','pay_loss','pay_net')})
    flow=flow_balance(*(np.concatenate(v) for v in balances.values()))
    flow['changed_block_openers']=sorted(set(flow['changed_small_days'])&{w['start']-1 for w in windows[1:]})
    if flow['total']['negative_cells'] or flow['total']['abs_relative']>1.e-3:
        raise ValueError(f'Physical balance by product fails: {flow}')
    if max(wallet,physical,booked)>1.e-3:
        raise ValueError(f'Stock, physical or booked residual {wallet}, {physical}, {booked}')
    spots=[]
    for when,sha in data['checkpoints']:
        folder=root/f'gpu_{when:07d}'
        item=g.load(folder/'manifest.json',100_000_000)
        stamp=item.pop('manifest_sha256')
        if (g.sha(json.dumps(item,sort_keys=True,allow_nan=False).encode())!=stamp or
                item['cycle']!=when or item['sha256']!=sha or digest(folder/'body.bin')!=sha or
                (item['kernel'],item['archive'])!=expected or
                item['config']!=raw['config'] or item['width']!=512 or item['mode']!='Both'):
            raise ValueError('Checkpoint mismatch')
        window,j=divmod(when-start,10)
        spots.append(spot_check(when,folder,item,doc['population'],metrics[when-start],
                                balances['consumed'][window][j],balances['stock'][window][j]))
    return dict(days=len(days),material=flow,households=spots,peak_attempts=max(t['peak'] for t in stats),
                peak_day=max(stats,key=lambda r:r['peak'])['cycle'],reported_ls_gap=wobble,reported_ls_mature_gap=mature,ls_outliers=offsets,
                mature_booked_mean=float(np.mean(mature_welfare)) if mature_welfare else None,
                max_physical_gap=physical,max_fulfilled_gap=booked,
                max_stock_residual=wallet,checkpoints=len(data['checkpoints']),windows=len(windows),
                free_device_min=min(t['free'] for t in stats),peak_hash_load=max(x['occupancy'] for x in windows),
                tce_units=sum(x['periodic_tce_cost_total'] for x in metrics)),np.array(issued),np.array(seen),extra


def old_replays():
    """Only the dates in the previous 20k replays. Payments and routes were separate branches."""
    files={k:E/v for k,v in dict(control='parallel_g60main.json',states='population_states_20k.json',
         payments='parallel_g67payments.json',routes='parallel_g71alllegs.json').items()}
    stamp={k:digest(path) for k,path in files.items()}
    archive={x['day']:x['sha256'] for x in g.load(files['control'])['panels'][0]['archives']}
    states=g.load(files['states'],100_000_000)
    if states['deps']['parallel_g60main.json']!=stamp['control']:
        raise ValueError('Wrong state reference')
    before={s['day']:s for s in states['g20']['dates']}
    for day, frame in before.items():
        if frame['digest']!=archive[day]:
            raise ValueError('Different opening state')
    sample=g.load(files['payments'],100_000_000)
    legs=g.load(files['routes'],100_000_000)
    if not sample['complete'] or not legs['complete'] or sample['source']!=stamp['control']:
        raise ValueError('Incomplete 20k sample')

    def group(day):
        return set(map(int,np.argsort(before[day]['goods']['consumption'], kind='stable')[:25]))

    payments=[]
    for segment in sample['branches']:
        day=segment['start']
        items=segment['samples']
        if (segment['checkpoint']!=archive[day] or
            [s['row']['cycle'] for s in items]!=list(range(day+1,day+11))):
            raise ValueError('Not the expected G67 window')
        out={}
        for k in ('pay','direct','active','change','pay_value','pay_people','pay_both','pay_distinct_peer',
                  'pay_edges','prior_value','same_two','same_three','other_two','other_three','same_centres','other_centres'):
            label='pay_distinct_edge' if k=='pay_edges' else k.replace('_centres','_three_centres')
            field='bridge' if label.startswith(('same_','other_')) else 'goods'
            out[k]=np.sum([r[field][label] for r in items],axis=0,dtype=float)
        payments.append(dict(start=day+1,through=day+10,low=group(day),products=out))
    routes=[]
    for entry in legs['experiments']:
        if entry['n']!=20000:
            continue
        day=entry['start']
        if (entry['body']!=archive[day] or entry['source']!=stamp['control'] or
            [x['day'] for x in entry['samples']]!=list(range(day+1,day+11))):
            raise ValueError('Not the expected G71 window')
        np.testing.assert_array_equal(entry['quote'],before[day]['goods']['price'])
        out={k:np.asarray(entry['proof'][k]['amount'])*entry['quote'] for k in COST}
        out.update({k+'_private':entry['proof'][k]['private'] for k in ('issued','medium','distribution')})
        out.update({k+'_units':entry['proof'][k]['amount'] for k in ('issued','medium','distribution')})
        routes.append(dict(start=day+1,through=day+10,low=group(day),products=out))
    if [q['start'] for q in payments]!=[501,1001,1501,2001,2501] or [q['start'] for q in routes]!=[501,1001,2001]:
        raise ValueError('Wrong G67/G71 calendar')
    return stamp,payments,routes


def summarize(windows, keep_blocks=True):
    result={}
    low=np.array([np.isin(np.arange(100),list(w['low'])) for w in windows])
    for key in windows[0]['products']:
        v=np.asarray([w['products'][key] for w in windows],float)
        if not v.sum():
            continue
        dims=np.arange(100)
        top=np.argsort(-v.sum(0),kind='stable')[:5]
        masks=dict(rare=dims<25,small=low,new=low & (dims>=25),retained=low & (dims<25),
                   g0=dims==0,last10=dims>=90)
        result[key]=dict(total=float(v.sum()),
            leaders=[[int(i),float(v[:,i].sum()/v.sum())] for i in top],
            shares={name:float((v*mask).sum()/v.sum()) for name,mask in masks.items()},
            per_window={name:[report.divide(float(r),float(d)) for r,d in zip((v*mask).sum(1),v.sum(1))]
                        for name,mask in masks.items()} if keep_blocks else {})
    return result


def same_calendar(windows, replays):
    match={w['start']:w for w in windows}
    chosen=[match[s['start']] for s in replays]
    starts=[r['start'] for r in chosen]
    if not all(r['through']==r['start']+9 for r in chosen):
        raise ValueError('Unmatched window')
    return dict(starts=starts,observed=summarize(chosen),replays=summarize(replays))


def forecast(blocks, scores):
    """Previous period end (including old salience) vs next 10 days, 5 of 100 goods.

    A descriptive ranking test, not agent information. Zeros at the top
    cannot be resolved, so skip entire ranking dates with no signal.
    """
    starts=[i for i,w in enumerate(blocks) if i and w['start']>=101 and
            w['through']-w['start']==9 and blocks[i-1]['through']+1==w['start']]
    out={}
    for signal in ('exchange_score','pay','pay_both','pay_edges','pay_value','medium',
                   'distribution','consumed'):
        for target in ('pay','pay_value','medium','distribution'):
            capture=[]
            overlap=[]
            for i in starts:
                x=scores[i-1] if signal=='exchange_score' else blocks[i-1]['products'][signal]
                y=np.asarray(blocks[i]['products'][target],float)
                if np.count_nonzero(x)<5 or np.count_nonzero(y)<5:
                    continue
                chosen=np.argsort(-np.asarray(x,float),kind='stable')[:5]
                best=np.argsort(-y,kind='stable')[:5]
                capture.append((float(y[chosen].sum()),float(y.sum()),float(y[best].sum())))
                overlap.append(len(set(chosen)&set(best)))
            if capture:
                got,total,highest=map(float,np.sum(capture,axis=0))
                out.setdefault(signal,{})[target]=dict(n=len(capture),share=got/total,
                     max_share=highest/total,of_best=got/highest,overlap=float(np.mean(overlap)))
    return out


def audit(root, matched=False):
    info=g.load(root/'progress.json')
    doc=g.export(g.local_job(info),root)
    if doc['status']!='complete' or not doc['money']:
        raise ValueError('Need a complete run with the payment ledger')
    proof,issued,scores,extra=validate_local(root,doc)
    overview,blocks=report.read_reply(doc)
    for w,unit,aux in zip(blocks,issued,extra,strict=True):
        w['products'].update(aux)
        for k in ('issued','medium','distribution'):
            w['products'][k+'_units']=unit[COST.index(k)]
    active=[w for w in blocks if w['start']>=101 and w['low'] is not None
            and w['through']==w['start']+9]
    if not active:
        raise ValueError('No mature blocks with a previous day')
    summary=summarize(active,False)
    result=dict(series=g.sha(g.encoded(doc['data'])),population=doc['population'],seed=doc['seed'],
                start=doc['start'],end=doc['through'],checks=proof,summary=summary,
                active_starts=[w['start'] for w in active],forecast=forecast(blocks,scores))
    if len(active)==overview['money']['known']==overview['money']['windows']:
        for k,numbers in overview['money']['totals'].items():
            if numbers:
                matches(summary[k]['total'],numbers,k)
                for name,val in summary[k]['shares'].items():
                    matches(val,overview['money']['shares'][name][k],k)
    if 'endings' in doc:
        result.update(endings=doc['endings'],kernel=doc['kernel'])
        g.need(not matched, 'Do not mix proposal-budget data into the original cohort')
    if matched:
        if doc['seed']!=2161:
            raise ValueError('Replays use seed 2161')
        stamp, payments, routes=old_replays()
        result.update(reference_inputs=stamp,payments=same_calendar(active,payments),
                      routes=same_calendar(active,routes))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--matched',action='store_true',help='Also check local G67/G71 replays against G60')
    args=parser.parse_args()
    result=audit(args.run,args.matched)
    report.save(result,args.out)
    print(json.dumps({k:v for k,v in result['checks'].items() if k not in ('ls_outliers','households')}))


if __name__=='__main__':
    main()

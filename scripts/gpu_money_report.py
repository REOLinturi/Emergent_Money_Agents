"""Aggregate payment and welfare analysis, usable on either PC without a GPU.

Consumes a verified reply, not any private simulator tables. Optional G60
comparison uses only the common economic metrics and the same calendar.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import math
import statistics
from collections import Counter

from scripts import gpu_exchange as exchange

HERE = Path(__file__).resolve().parents[1]
MED = 'living_standard_median'
MEAN = 'living_standard_mean'
GINI = 'living_standard_gini'
FIXED = 'fixed_basket_living_standard_median'
OLD = 'rare_goods_exchange_media_share'
LABELS = {'ls': MEAN, 'median': MED, 'gini': GINI, 'fixed': FIXED, 'index': OLD,
          'output': 'production_total', 'trades': 'accepted_trade_count',
          'friction': 'friction_share_of_output_value', 'missing':'aspiration_shortfall_share',
          'focus':'top_specialty'}
SCALED = {'output','trades'}
ORIGINAL = set(range(25))
LAST10 = set(range(90,100))


def divide(a, b):
    return float(a/b) if b else None


def reversals(values, loss=.2):
    if not 0 < loss < 1:
        raise ValueError('Impossible threshold')
    peak = 0
    low = None
    for i, x in enumerate(values):
        if not math.isfinite(x) or x <= 0:
            raise ValueError('Invalid median')
        if low is None:
            if x > values[peak]:
                peak = i
            elif x <= (1-loss)*values[peak]:
                low = first = i
        elif x < values[low]:
            low = i
        elif x*(1-loss) >= values[low]:
            yield peak, first, low, i
            peak, low = i, None
    if low is not None:
        yield peak, first, low, None


def economy(rows, n):
    total = sum(r['production_time_value'] for r in rows)
    first, last = rows[0]['cycle'], rows[-1]['cycle']
    stats = {k:statistics.fmean(r[k] for r in rows) for k in exchange.METRICS if k!='cycle'}
    stats.update(start=first, through=last,
                 tce=divide(sum(r['tce_cost_in_time_total'] for r in rows),total),
                 spoil=divide(sum(r['spoilage_cost_in_time_total'] for r in rows),total),
                 per_capita_trades=stats['accepted_trade_count']/n,
                 per_capita_output=stats['production_total']/n)
    return stats


def calendar(rows, n, width=10, *, partial=False):
    series=[]
    for j in range(0,len(rows) if partial else len(rows)-width+1,width):
        item=rows[j:j+width]
        point={key:statistics.fmean(r[name] for r in item)/(n if key in SCALED else 1)
               for key,name in LABELS.items()}
        point.update(start=item[0]['cycle'],through=item[-1]['cycle'])
        series.append(point)
    return series


def cycles(rows):
    if len(rows)<20:
        return None
    series=calendar(rows,1)
    events=[]
    for high, entry, low, bounce in reversals([r['median'] for r in series]):
        peak, bottom=series[high],series[low]
        events.append(dict(peak=peak['through'],cross=series[entry]['through'],bottom=bottom['through'],
                           rebound=series[bounce]['through'] if bounce is not None else None,
                           fall=1.-bottom['median']/peak['median'],
                           change_gini=bottom['gini']-peak['gini'],change_index=bottom['index']-peak['index'],
                           change_fixed=bottom['fixed']-peak['fixed']))
    confirmed=[e for e in events if e['rebound'] is not None]
    sensitivity={}
    med=[r[MED] for r in rows]
    for width in (5,10,20):
        counts=[]
        for offset in range(width):
            grouped=[statistics.fmean(med[j:j+width]) for j in range(offset,len(med)-width+1,width)]
            counts.append(sum(t[3] is not None for t in reversals(grouped)))
        sensitivity[str(width)]=[min(counts),statistics.median(counts),max(counts)]
    return dict(confirmed=len(confirmed),entered=len(events),gini_up=sum(e['change_gini']>0 for e in confirmed),
                median_fall=statistics.median(e['fall'] for e in confirmed) if confirmed else None,
                fixed_down=sum(e['change_fixed']<0 for e in confirmed),events=events,grids=sensitivity)


def phase(rows, n):
    return dict(mean=economy(rows,n), cycles=cycles(rows), blocks=calendar(rows,n))


def block(data):
    start,end,prev,matrix=data
    p=dict(zip(exchange.PRODUCTS, matrix, strict=True))
    for label, cols in [('both',('pay','direct','active','change')),
                        ('receipt',('direct','active')),('offered',('pay','change'))]:
        p[label]=list(map(sum,zip(*(p[k] for k in cols),strict=True)))
    return dict(start=start,through=end,low=prev,products=p)


def collapse(windows):
    if not windows:
        return None
    keys=windows[0]['products'].keys()
    def mask(w):
        groups={'rare':ORIGINAL,'g0':{0},'last10':LAST10}
        if w['low'] is not None:
            small=set(w['low'])
            groups.update(small=small,new=small-ORIGINAL,retained=small&ORIGINAL,
                          rest=set(range(100))-ORIGINAL-small)
        return groups
    known=[w for w in windows if w['low'] is not None]
    total={k:[0.]*100 for k in keys}
    shares={}
    for w in windows:
        for k,vector in w['products'].items():
            for i,v in enumerate(vector):
                total[k][i]+=v
        for group,idx in mask(w).items():
            values=shares.setdefault(group,{k:0. for k in keys})
            for k,vector in w['products'].items():
                values[k]+=sum(vector[i] for i in idx)
    amounts={k:sum(v) for k,v in total.items()}
    active={k:sum(sum(w['products'][k]) for w in known) for k in keys}
    relative={}
    for name,sub in shares.items():
        den=amounts if name in ('rare','g0','last10') else active
        relative[name]={k:divide(v,den[k]) for k,v in sub.items()}
        relative[name].update(coverage=divide(sub['medium'],sub['issued']),
                              broad=divide(sub['pay_both'],sub['pay_people']))
        # Preserve the same group and exposure through each exclusion.
        # Daily prior payments have a different valuation and denominator.
        if {'outside','different_goods','distribution','medium_net',
                'prior_value','pay_value'} <= keys:
            relative[name].update(
                outside_rate=divide(sub['outside'],sub['issued']),
                different_rate=divide(sub['different_goods'],sub['issued']),
                distribution_rate=divide(sub['distribution'],sub['issued']),
                net_rate=divide(sub['medium_net'],sub['issued']),
                payment_floor=divide(sub['prior_value'],sub['pay_value']))
        if all(side+'_'+key in keys for side in ('same','other') for key in ('three','centres')):
            # One owner can appear on both sides on the same day. Count
            # owner/product/day/type, never represent the sum as people.
            for key in ('three', 'centres'):
                a, b = 'same_'+key, 'other_'+key
                relative[name]['combined_'+key] = divide(sub[a]+sub[b], den[a]+den[b])
            for side in ('same','other'):
                relative[name][side+'_intensity'] = divide(sub[side+'_three'], sub[side+'_centres'])
    rank={}
    for k,series in total.items():
        if amounts[k]:
            leaders=sorted(range(100),key=series.__getitem__,reverse=True)[:5]
            rank[k]=dict(top=[[i,divide(series[i],amounts[k])] for i in leaders],
                         hhi=sum((v/amounts[k])**2 for v in series))
    winners={}
    for key in ('pay','pay_value','pay_edges','medium','distribution','pair_good'):
        if key not in keys:
            continue
        lead=[]
        for w in windows:
            values=w['products'][key]
            if max(values)>0:
                lead.append(values.index(max(values)))
        winners[key]=dict(days_of_ten=len(lead),history=lead,frequency=Counter(lead),
                          changes=sum(a!=b for a,b in zip(lead,lead[1:])))
    def part(num,den):
        return divide(amounts[num],amounts[den]) if num in amounts and den in amounts else None
    return dict(start=windows[0]['start'],through=windows[-1]['through'],
                windows=len(windows),known=len(known),totals=amounts,
                shares=relative,leaders=rank,winners=winners,
                medium=part('medium','issued'),net=part('medium_net','issued'),
                distribution=part('distribution','issued'),broad=part('pay_both','pay_people'),
                prior=part('prior_value','pay_value'),private=part('medium_private','issued_private'),
                distinct=part('pay_edges','pay'),direct=part('pay','offered'))


def compare(rows, n, windows):
    dates=[r['cycle'] for r in rows]
    if not dates or dates!=list(range(dates[0],dates[-1]+1)):
        raise ValueError('Incomplete days')
    mature=[r for r in rows if r['cycle']>=101]
    result=dict(n=n, total=economy(rows,n), count=sum(int(r['accepted_trade_count']) for r in rows),
                mature=phase(mature,n) if mature else None,
                blocks=calendar(rows,n,partial=True), full=collapse(windows))
    active=[w for w in windows if w['start']>=101]
    result['money']=collapse(active)
    half={}
    for end in range(500,3001,500):
        piece=[r for r in rows if max(100,end-500)<r['cycle']<=end]
        if not piece:
            continue
        half[str(end)]=dict(mean=economy(piece,n),money=collapse(
            [w for w in active if w['start']>end-500 and w['through']<=end]))
    result['halves']=half
    if active and mature:
        lookup={w['through']:w for w in active}
        def share(w,key,indices):
            series=w['products'][key]
            return divide(sum(series[i] for i in indices),sum(series))
        differences=[]
        if result['mature']['cycles']:
            for event in result['mature']['cycles']['events']:
                if event['rebound'] is None:
                    continue
                ends=[lookup.get(event[k]) for k in ('peak','bottom','rebound')]
                if any(w is None or w['low'] is None for w in ends):
                    continue
                values={key:[share(w,key,ORIGINAL) for w in ends]
                        for key in ('pay','pay_value','medium','pair_good')}
                values['new']=[share(w,'medium',set(w['low'])-ORIGINAL) for w in ends]
                values['coverage']=[divide(sum(w['products']['medium']),sum(w['products']['issued'])) for w in ends]
                differences.append(dict(peak=event['peak'],bottom=event['bottom'],rebound=event['rebound'],**values))
        result['events']=differences
    return result


def read_reply(doc):
    data=doc['data']
    if not data:
        raise ValueError('Only a progress receipt, not a series')
    rows=[dict(zip(data['columns'],r,strict=True)) for r in data['rows']]
    windows=[block(w) for w in data['windows']]
    report=compare(rows,doc['population'],windows)
    times=data['clocks']['seconds']
    saves=data['clocks']['saved_seconds']
    active=[t-s for t,s,r in zip(times,saves,rows,strict=True) if r['cycle']>=101]
    report['time']=dict(sum_seconds=sum(times),save=sum(saves),
                        all=statistics.fmean(times),mature_without_saves=statistics.fmean(active) if active else None)
    if active:
        count=report['mature']['mean']['accepted_trade_count']*len(active)
        report['one_way']=divide(sum(data['clocks']['unilateral_trades'][-len(active):]),count)
    return report,windows


def baseline(path,start=1,end=3000):
    ref=exchange.load(path,50_000_000)
    if not (ref['complete'] and ref['days']==3000 and ref['pages']==8 and not ref['half']
            and ref['device']==exchange.KERNEL and ref['runtime']==exchange.RUNTIME):
        raise ValueError('Expected the G60 population reference')
    p,=ref['panels']
    cfg=p['config'].copy()
    if not (cfg.pop('population')==20000 and cfg.pop('seed')==2161
            and exchange.sha(exchange.encoded(cfg).rstrip(b'\n'))==exchange.MODEL
            and p['mode']=='Both' and p['width']==512 and p['readout']==exchange.READOUT
            and len(p['rows'])==3000 and p['rows'][0]['cycle']==1):
        raise ValueError('Wrong economic reference')
    if not 1<=start<=end<=3000:
        raise ValueError('Reference does not cover the requested dates')
    result=compare(p['rows'][start-1:end],20000,[])
    clocks=p['clocks'][max(100,start-1):end]
    result['one_way']=divide(sum(t['directed_trades'] for t in clocks),
                            sum(t['accepted'] for t in clocks))
    return result


def read_files(paths):
    """Validate each return before joining. The merged view is never a new receipt."""
    docs=[]
    for path in paths:
        path=path.absolute()
        job=exchange.read_job(path.parents[2],path.parent.name)
        doc=exchange.validate_response(job,exchange.load(path))
        if (path.parent.parent.name!='responses' or doc['job']!=path.parent.name
                or path.name!=exchange.response_name(doc) or not doc['data']):
            raise ValueError('Need a complete interval in responses/<job>/')
        docs.append(doc)
    if len(docs)==1:
        return docs[0]
    parts=exchange.chain(docs)
    if not parts:
        raise ValueError('No verified results')
    keys=('request','model','kernel','runtime','native','sm','observer','money')
    if any(d[k]!=parts[0][k] for d in parts for k in keys):
        raise ValueError('Use separate reports for distinct jobs, devices, software or observation methods')
    data=dict(parts[0]['data'])
    for key in ('rows','windows','networks','checkpoints'):
        data[key]=[v for d in parts for v in d['data'][key]]
    data['clocks']={k:[v for d in parts for v in d['data']['clocks'][k]] for k in exchange.CLOCKS}
    return dict(parts[-1],data=data,start=1,predecessor=None)


def matching_control(doc,control):
    """Use exactly the same dates; never rebuild missing receipts from neighbours."""
    begin,end=doc['start'],doc['through']
    if not (control['population']==10000 and control['seed']==2161
            and control['start']<=begin<=end<=control['through'] and control['money']
            and control['observer']==exchange.OBSERVER and control['kernel']==doc['kernel']
            and control['model']==doc['model']):
        raise ValueError('Expected the verified 10k observation with matching dates and rules')
    d=control['data']
    sub=d['rows'][begin-control['start']:end-control['start']+1]
    rows=[dict(zip(d['columns'],v,strict=True)) for v in sub]
    if [r['cycle'] for r in rows]!=list(range(begin,end+1)):
        raise ValueError('Missing control days')
    return dict(series=exchange.sha(exchange.encoded(d)),seed=control['seed'],
                mean=economy(rows,10000),blocks=calendar(rows,10000,partial=True))


def save(doc, destination):
    destination.parent.mkdir(exist_ok=True,parents=True)
    raw = json.dumps(doc,ensure_ascii=False,allow_nan=False,separators=(',',':'),sort_keys=True)
    if destination.exists() and destination.read_text(encoding='utf-8')!=raw:
        raise FileExistsError(destination)
    if not destination.exists():
        with destination.open('x',encoding='utf-8') as file:
            file.write(raw)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    source=parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--run',type=Path,help='Finished local G60 run')
    source.add_argument('--reply',type=Path,nargs='+',help='One receipt, or all parts of one verified chain')
    parser.add_argument('--control',type=Path,nargs='+',help='Verified 10k receipt for a third macro series')
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--html',type=Path)
    parser.add_argument('--reference',type=Path,default=HERE/'experiment_results'/'parallel_g60main.json')
    args=parser.parse_args()
    if args.reply:
        doc=read_files(args.reply)
    else:
        info=exchange.load(args.run/'progress.json')
        job=exchange.local_job(info)
        doc=exchange.export(job,args.run)
    report, windows=read_reply(doc)
    ref=baseline(args.reference,doc['start'],doc['through'])
    body=dict(experiment=report,reference=ref,scope='G60: complete new days only. Reference has no continuous payment data.',
              series=exchange.sha(exchange.encoded(doc['data'])),reference_hash=exchange.sha(args.reference.read_bytes()),
              code=doc['runtime'],native=doc['native'],sm=doc['sm'],kernel=doc['kernel'],
              model=doc['model'],seed=doc['seed'],status=doc['status'],observer=doc['observer'],
              comparison_seed=2161,
              population=doc['population'],start=doc['start'],end=doc['through'])
    if 'endings' in doc:
        body.update(endings=doc['endings'],
                    scope='G60 proposal budget. Separate experiment. Historical reference only.')
    if args.control:
        body['control']=matching_control(doc,read_files(args.control))
        if body['control']['series']==body['series']:
            raise ValueError('Cannot compare a run with itself')
    save(body,args.out)
    if args.html:
        render(body,windows,args.html)
    print(json.dumps(exchange.overview(doc)),flush=True)


def render(result,windows,output):
    content=dict(n=result['population'],seed=result['seed'],start=result['start'],end=result['end'],
                 code=result['series'][:12],status=result['status'],
                 blocks=result['experiment']['blocks'],reference=result['reference']['blocks'],
                 control=result.get('control',{}).get('blocks',[]),
                 windows=windows)
    template=Path(__file__).with_name('gpu_money_report.html').read_text(encoding='utf-8')
    data=json.dumps(content,allow_nan=False,separators=(',',':')).replace('<',r'\u003c')
    if template.count('/*DATA*/')!=1:
        raise ValueError('Missing data slot')
    output.parent.mkdir(exist_ok=True,parents=True)
    with output.open('x',encoding='utf-8',newline='\n') as f:
        f.write(template.replace('/*DATA*/', data))


if __name__=='__main__':
    main()

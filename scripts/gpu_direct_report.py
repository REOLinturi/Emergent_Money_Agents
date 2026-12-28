"""Reproduce the local direct-order / stock-interleaving decomposition from aggregate JSON."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from math import fsum, isclose

from scripts import gpu_exchange as g


def fraction(a,b):
    return float(a/b) if b else None


def mix_effects(rows):
    """Same composition of seller role, familiarity direction and time of turn.

    Weight is the opening value of the direct good acquired, not a count
    of attempts to pay, still less the value of every possible offer.
    """
    strata=[]
    for j in range(8):
        def total(k):
            return fsum(r[f'{k}_{j}'] for r in rows)
        a,b=total('s_all'),total('r_all')
        x,y=total('s_room'),total('r_room')
        g.need(0<=y<=b<=a and 0<=x-y<=a-b,'Invalid conditional risks')
        strata.append((b,a-b,y,x-y))
    g.need(isclose(fsum(t[0] for t in strata),fsum(r['v_rare'] for r in rows),abs_tol=1e-6) and
           isclose(fsum(t[2] for t in strata),fsum(r['v_room_rare'] for r in rows),abs_tol=1e-6),
           'Payment groups do not match')
    total_rare,total_rest=(fsum(t[k] for t in strata) for k in (0,1))
    # Do not silently impute a rate from a missing group.
    if min(min(t[:2]) for t in strata)<=0:
        return None
    distribution=[]
    for i,(a,b,x,y) in enumerate(strata):
        distribution.append(dict(index=i,p=a/total_rare,q=b/total_rest,
                                 low=x/a,other=y/b))
    p,q=[fsum(v[k] for v in distribution if v['index']%2==1) for k in ('p','q')]
    residual=fsum((v['p']+v['q'])*(v['low']-v['other'])/2 for v in distribution)
    composition=fsum((v['p']-v['q'])*(v['low']+v['other'])/2 for v in distribution)
    # Average the two group distributions inside each stratum.
    low=fsum((v['p']+v['q'])*v['low']/2 for v in distribution)
    other=fsum((v['p']+v['q'])*v['other']/2 for v in distribution)
    return dict(storage_rare=p,storage_other=q,conditional=residual,composition=composition,
                low=low,other=other,cells=distribution)


def splits(rows,key='gates'):
    entries=[r[key] for r in rows]

    def total(k):
        return fsum(v[k] for v in entries)

    for v in entries:
        g.need(0<=v['both']<=v['observed'] and
               0<=v['lost_both']<=min(v['lost_room'],v['lost_supply']) and
               v['lost_supply']+v['lost_room']-v['lost_both']<=v['both'] and
               0<=v['v_blocked']<=v['v_value'] and
               isclose(v['v_room']+v['v_supply']-v['v_both_limits'],v['v_blocked'],
                       rel_tol=1e-10,abs_tol=1e-6),'Overlapping constraints')
    result={'tested':int(total('observed')),'clear':int(total('both'))}
    for k in ('supply','room','both_limits','blocked'):
        result[k]=fraction(total('v_'+k),total('v_value'))
    result['same_lot_supply']=fraction(total('v_smaller_x'),total('v_exact'))
    result['same_lot_room']=fraction(total('v_smaller_y'),total('v_exact'))
    for k in ('storage','rare'):
        result[k+'_part']=fraction(total('v_'+k),total('v_value'))
        result[k+'_room']=fraction(total('v_room_'+k),total('v_'+k))
        result['other_'+k+'_room']=fraction(total('v_room')-total('v_room_'+k),
                                             total('v_value')-total('v_'+k))
    if any('s_all_0' in v for v in entries):
        def by(k,indices):
            return fsum(total(f's_{k}_{j}') for j in indices)
        for k in ('all','room','supply'):
            target=total('v_value' if k=='all' else 'v_'+k)
            g.need(isclose(by(k,range(8)),target,rel_tol=1e-10,abs_tol=1e-6),'Wrong strata')
        # Bit 0 retailer, 1 unilateral, 2 seller already served.
        result['strata']=[dict(index=j,part=fraction(by('all',[j]),total('v_value')),
                               room=fraction(by('room',[j]),by('all',[j])),
                               supply=fraction(by('supply',[j]),by('all',[j]))) for j in range(8)]
    if any('r_all_0' in v for v in entries):
        subset=mix_effects(entries)
        if subset is not None:
            g.need(isclose(subset['composition']+subset['conditional'],
                           result['rare_room']-result['other_rare_room'],
                           abs_tol=1e-10),'Incorrect standardization')
        result['composition']=subset
    return result


def compare(case):
    """Three local branches. Never treat fixed or sampled visits as a whole counterfactual day."""
    seq=case['rows']
    count=case['groups']
    repeats=case['repeats']
    g.need(count==case['opportunities'] and case.get('live') and len(seq)==count*repeats
           and len(case['complete'])==repeats,'Only fully paired days')
    for t,day in enumerate(case['complete']):
        sample=[r for r in seq if r['trial']==t]
        g.need(len({r['group'] for r in sample})==len(sample)==count and
               sum(r['people'] for r in sample)==case['members']<=case['population'],
               'Missing or repeated cohort')
        g.need(all(r['before']+r['people']<=case['population'] for r in sample)
               and all(r['before']+r['people']<=s['before'] for r,s in zip(sample,sample[1:])),
               'Customer overlap')
        fixed=day['other']
        g.need((fixed is None)==(case['members']==case['population']) and
               sum(r['full']['direct'] for r in sample)+(fixed['direct'] if fixed else 0)==day['consumption']
               and day['consumption']+day['inventory']==day['trades'],'Missing daily purchases')
    result=dict(n=case['population'],members=case['members'],trials=repeats)
    for k in ('direct','buyers','units','value'):
        fixed=fsum((d['other'] or {}).get(k,0) for d in case['complete'])
        a,b,c=[fixed+fsum(r[j][k] for r in seq) for j in ('full','no_prior_stock','wide')]
        g.need(a>0,'Missing denominator')
        result[k]=dict(base=a,no_prior_stock=b,wide=c,stock_interval=(b-a)/a,
                       concurrent=(c-b)/a,together=(c-a)/a)
    for key in ('gates','reversed_gates'):
        result[key]=splits(seq,key)
    return result


def analyze(doc):
    g.need(doc['standard']==g.KERNEL and doc['schema']==1 and doc['priority']==64,
           'Unexpected baseline')
    return dict(day=doc['day'],prices=doc['price'],results=[compare(c) for c in doc['cases']])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths',nargs='+',type=Path)
    opt=parser.parse_args()
    for path in opt.paths:
        print(json.dumps(analyze(json.loads(path.read_text(encoding='utf-8'))),allow_nan=False))


if __name__=='__main__':
    main()

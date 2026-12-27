"""Descriptive within-good comparisons on public payment returns, never on a running model."""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np

from scripts import gpu_money_report as report
from scripts import gpu_exchange as g


def within(x,y):
    """OLS slope after removing both product means and common calendar means."""
    if x.shape!=y.shape or x.ndim!=2:
        raise ValueError('Non-rectangular panel')
    def residual(a):
        return a-a.mean(0)-a.mean(1)[:,None]+a.mean()
    m=residual(x)
    return report.divide((m*residual(y)).sum(),(m*m).sum())


def split(eligible, mask, amounts, exposure):
    result=[]
    for i in np.flatnonzero(eligible):
        cols=[]
        for active in (True,False):
            filt=(mask[:,i]==active)
            cols.append(report.divide(amounts[filt,i].sum(),exposure[filt,i].sum()))
        if None not in cols:
            result.append(dict(good=int(i),in_group=cols[0],outside=cols[1]))
    return dict(n=len(result),higher=sum(p['in_group']>p['outside'] for p in result),
                inside=float(np.mean([p['in_group'] for p in result])) if result else None,
                outside=float(np.mean([p['outside'] for p in result])) if result else None,
                products=result)


def transitions(mask, fields, entering, consecutive=2, side=5):
    """t=0 uses consumption of day 10t, i.e. the last day of the preceding block."""
    if not 1<=consecutive<=side or side<4:
        raise ValueError('Require at least four leads and enough space to check persistence')
    signal=(mask==entering)
    indices=np.arange(-side,side+1)
    events=[]
    for t in range(side,len(mask)-side):
        changed=signal[t:t+consecutive].all(0) & ~signal[t-consecutive:t].any(0)
        events.extend((t,i) for i in np.flatnonzero(changed))
    table=dict(count=len(events),goods=len({i for t,i in events}),offset=indices.tolist())
    if not events:
        return table
    for name,panel in fields.items():
        values=np.stack([panel[t+indices,i] for t,i in events])
        # -2 ends ten days before the boundary day. -1 includes that day.
        early=values[:,side-2]-values[:,side-4]
        at_boundary=values[:,side-1]-values[:,side-4]
        table[name]=dict(mean=values.mean(0).tolist(),median=np.median(values,axis=0).tolist(),
                         up_before=int((early>0).sum()),down_before=int((early<0).sum()),
                         up_at_boundary=int((at_boundary>0).sum()),
                         down_at_boundary=int((at_boundary<0).sum()))
    return table


def analyze(doc):
    if not doc['money'] or not doc['data']:
        raise ValueError('A closed measurement with a payment ledger is required')
    rows=[report.block(w) for w in doc['data']['windows'] if w[0]>100]
    if rows and rows[0]['low'] is None:
        rows.pop(0)
    if rows and rows[-1]['through']!=rows[-1]['start']+9:
        rows.pop()
    if (len(rows)<40 or any(w['low'] is None or
            w['start']!=rows[0]['start']+10*j or w['through']!=w['start']+9 for j,w in enumerate(rows))):
        raise ValueError('Require at least 40 consecutive full blocks. Do not join reset measurements.')
    membership=np.array([np.isin(np.arange(100),w['low']) for w in rows])
    low=membership & (np.arange(100)>=25)
    count=low.sum(0)
    def mass(k):
        return np.asarray([w['products'][k] for w in rows],float)
    def exposed(minimum):
        return (count>=minimum)&(count<=len(rows)-minimum)
    # Sensitivity to the minimum number of windows spent in BOTH states.
    limits=sorted({1,15,round(len(rows)*.1),round(len(rows)*.2)})
    keep=exposed(15)
    out=dict(series=g.sha(g.encoded(doc['data'])),days=[rows[0]['start'],rows[-1]['through']],
             n=len(rows),small_counts=count.tolist(),goods=np.flatnonzero(keep).tolist(),
             comparison={},calendar={},limits=limits)
    amount=mass('medium')
    winners=amount.argmax(1)
    has_winner=(amount.max(1)>0)&((amount==amount.max(1,keepdims=True)).sum(1)==1)
    out.update(unique_winner=int(has_winner.sum()),
               low_leader=int(low[np.arange(len(low)),winners][has_winner].sum()),
               mean_count=float(low.sum(1).mean()))
    fields={}
    for key,base in [('medium','issued'),('medium_private','issued_private'),('medium_net','issued'),
                     ('distribution','issued'),('pay_both','pay_people')]:
        v,d=mass(key),mass(base)
        out['comparison'][key]={str(limit):split(exposed(limit),low,v,d) for limit in limits}
        # Never fill a zero denominator with a zero rate.
        valid=keep & (d>0).all(0)
        if valid.sum()<2:
            continue
        rate=v[:,valid]/d[:,valid]
        m=low[:,valid].astype(float)
        j=np.arange(5,len(m)-5)
        out['calendar'][key]=dict(goods=np.flatnonzero(valid).tolist(),slope=within(m,rate),
                        lag={str(i):within(m[j+i],rate[j]) for i in range(-5,6)})
        if np.array_equal(valid,keep):
            fields[key]=rate
    units=mass('consumed')[:,keep]
    if keep.any() and (units.mean(0)>0).all():
        fields['consumption_relative']=units/units.mean(0)
    for enter in (True,False):
        out['entry' if enter else 'exit']={str(k):transitions(low[:,keep],fields,enter,k)
                                         for k in (1,2,3)}
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reply',nargs='+',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    result=analyze(report.read_files(args.reply))
    report.save(result,args.out)
    print(result['days'],result['goods'],result['low_leader'])

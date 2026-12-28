"""Aggregate completed G60 settlement windows for a host-memory scenario.

Read only the checked public records. The older tower result is a source
of accepted event counts, never inferred daily money measurements.
"""
from __future__ import annotations

import argparse
from itertools import accumulate
from pathlib import Path
import statistics

from scripts import gpu_exchange as g, gpu_pairs as paired, gpu_relay as relay

EARLIER = 'a09ab741a8fcd4ce53e57d61979eaf58cd34e803730145841e5af7f2e57945b2'


def summarize(accepted,n):
    if (type(n) is not int or n<=0 or len(accepted)<10 or len(accepted)%10 or
            not all(type(x) is int and x>=0 for x in accepted)):
        raise ValueError('Need whole aligned ten-day periods')
    p=list(accumulate(accepted,initial=0))
    sums=[p[j+10]-p[j] for j in range(len(p)-10)]
    windows=sums[::10]
    def peak(a,step):
        v=max(a)
        i=a.index(v)*step
        return dict(start=i+1,end=i+10,accepted=v,per_person=v/n,bytes_if_1m=32*v*1_000_000/n)
    return dict(count=len(windows),days=len(accepted),accepted=p[-1],
                average=p[-1]/(len(windows)*n),median=statistics.median(windows)/n,
                p99=sorted(windows)[(len(windows)*99-1)//100]/n,
                aligned=peak(windows,10),rolling=peak(sums,1),
                peak_day=max(accepted)/n)


def collect(box,keys):
    if not keys or len(set(keys))!=len(keys):
        raise ValueError('Provide unique source jobs')
    out=[]
    for key in keys:
        if key in paired.LAPTOP:
            msg=g.read_job(box,key)
            g.need(g.encoded(msg)==g.encoded(paired.laptop_job(key)),'Changed control')
            replies=g.receive(box,key)
        elif key in relay.PRESETS or key==relay.EXISTING:
            _,log,replies=relay.thread(box,key)
            g.need(log and log[-1]['event'] in ('sent','received'),'Not a completed transfer')
        else:
            raise ValueError('Not a campaign job')
        r=paired.join(replies)
        earlier=key==relay.EXISTING and not r['money']
        g.need(r['runtime']==(EARLIER if earlier else paired.SOURCE)
               and (earlier or r['money']) and r['kernel']==g.KERNEL and r['status']=='complete'
               and r['start']==1 and r['through']==r['target']==3000,'Not a full G60 sample')
        n=r['population']
        data=r['data']
        k=data['columns'].index('accepted_trade_count')
        values=[int(z[k]) for z in data['rows']]
        g.need(len(values)==3000 and all(z[k]==v for z,v in zip(data['rows'],values,strict=True)),
               'Wrong event counts')
        out.append(dict(job=key,series=relay.digest(data),n=n,money=r['money'],runtime=r['runtime'],
                        **summarize(values,n)))
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--box',type=Path,required=True)
    p.add_argument('--jobs',nargs='+',required=True)
    p.add_argument('--out',type=Path,required=True)
    op=p.parse_args()
    rows=collect(op.box,op.jobs)
    print(g.publish_local(op.out,dict(scope=__doc__,schema=1,rows=rows)))

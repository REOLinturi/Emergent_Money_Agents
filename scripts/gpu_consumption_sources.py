"""Consumption sources in complete G60/512 money runs. Local, passive and aggregate-only."""
from __future__ import annotations

import argparse
import ctypes
import os
from pathlib import Path
from statistics import median

import numpy as np

from scripts import gpu_basket_mix as mix, gpu_exchange as g, gpu_money_report as report
from scripts.gpu_money_audit import digest, lines, matches

FIELDS = ('direct_net','active_net','change_net','pay_net','leg_loss','turnover','direct',
          'direct_edges','production','consumed','stock','spoilage')


def split(data, rows, vectors, previous_stock):
    """Use only the start-of-window price to compare goods within a window."""
    n = len(rows)
    g.need(n == 10 and all(a.shape == (10,100) and (a>=0).all() and np.isfinite(a).all()
                           for a in (data[k] for k in FIELDS)), 'Broken day or good')
    price = mix.price_vector(data['opening_cost'])
    g.need(previous_stock.shape == (100,) and np.isfinite(previous_stock).all()
           and (previous_stock>=0).all(), 'Bad starting stock')
    direct, consumed = data['direct_net'], data['consumed']
    for k in ('direct', 'direct_edges', 'consumed'):
        matches(data[k].sum(0), vectors[g.PRODUCTS.index(k)], k)
    matches(data['turnover'], sum(data[k] for k in
            ('direct_net','active_net','change_net','pay_net','leg_loss')), 'leg balance')
    matches(data['turnover'].sum(0)*price, vectors[g.PRODUCTS.index('issued')], 'window issue')
    matches((direct+data['active_net']).sum(1),[r['accepted_trade_volume'] for r in rows], 'purchases')
    # Sources in the G60 journal are in units. Product-level weights exist
    # for direct purchases, not for the stock/self split.
    stock = np.array([r['stock_consumption_total'] for r in rows], dtype=float)
    made = np.array([r['production_total']-r['surplus_output_total'] for r in rows], dtype=float)
    g.need(np.isfinite(stock).all() and np.isfinite(made).all() and
           stock.min()>=0 and made.min()>=0, 'Invalid consumption sources')
    physical = (data['production']-data['leg_loss']-data['spoilage']
                -np.diff(data['stock'], axis=0, prepend=previous_stock[None,:]))
    gap = consumed.sum(1)-stock-made-direct.sum(1)
    g.need((consumed.sum(1)>0).all() and (physical.sum(1)>0).all() and
           price@consumed.sum(0)>0, 'Empty basket')
    return dict(first=rows[0]['cycle'], end=rows[-1]['cycle'],
                direct_count=int(data['direct'].sum()), direct_edges=int(data['direct_edges'].sum()),
                bought=float(direct.sum()), stock=float(stock.sum()), made=float(made.sum()),
                consumed=float(consumed.sum()), direct_value=float(price@direct.sum(0)),
                consumed_value=float(price@consumed.sum(0)),
                physical_value=float(price@physical.sum(0)), gap=float(abs(gap).sum()),
                mass_gap=float(abs(physical-consumed).sum()),
                relative_peak=float(np.max(abs(gap)/consumed.sum(1))),
                share=float((price@direct.sum(0))/(price@consumed.sum(0))))


def summarize(blocks):
    g.need(len(blocks)>0, 'Missing windows')
    def total(k):
        return sum(b[k] for b in blocks)
    qty=total('consumed')
    amounts={k: total(k)/qty for k in ('bought','made','stock','gap','mass_gap')}
    shares=[b['share'] for b in blocks]
    return dict(first=blocks[0]['first'], end=blocks[-1]['end'], count=len(blocks), units=amounts,
                relative_peak=max(b['relative_peak'] for b in blocks),
                share=total('direct_value')/total('consumed_value'),
                physical_share=total('direct_value')/total('physical_value'),
                repeat=report.divide(total('direct_count'),total('direct_edges')),
                median=median(shares), high=max(shares), low=min(shares),
                high_day=blocks[shares.index(max(shares))]['end'])


def paired(blocks, rows):
    g.need([b['end'] for b in blocks]==list(range(110,3001,10)), 'Misaligned dates')
    series=report.calendar(rows,1)
    g.need([b['through'] for b in series]==[b['end'] for b in blocks], 'Wrong calendar')
    events=[(h,t) for h,entry,t,rebound in report.reversals([s['median'] for s in series])
            if rebound is not None]
    pairs=[]
    for h,t in events:
        a,b=blocks[h],blocks[t]
        pairs.append(dict(peak=a['end'], trough=b['end'], peak_share=a['share'], trough_share=b['share'],
                          change=b['share']-a['share'], count_delta=b['direct_count']-a['direct_count'],
                          change_units=b['bought']/b['consumed']-a['bought']/a['consumed']))
    return pairs


def analyze(root):
    metadata = g.load(root/'progress.json')
    doc = g.export(g.new_job('local-only', metadata['plan']['population']), root)
    g.need(doc['money'] and doc['status']=='complete' and doc['start']==1 and doc['through']==3000,
           'Requires one complete instrumented run, no partial sequences')
    rows=lines(root/'metrics.jsonl')
    windows=lines(root/'money_windows.jsonl')
    g.need(len(rows)==3000 and len(windows)==300, 'Incomplete accounting')
    sealed = [dict(zip(g.METRICS, values, strict=True)) for values in doc['data']['rows']]
    for day, (row,public) in enumerate(zip(rows,sealed,strict=True),start=1):
        g.need(row['cycle']==day and all(row[k]==v for k,v in public.items() if k in row),
               'Metrics and sealed record differ')
    blocks=[]
    for rec,(first,last,_,vectors) in zip(windows[9:], doc['data']['windows'][9:], strict=True):
        src=root/'money'/f'{last:07d}.npz'
        g.need(digest(src)==rec['sha256'], 'Unverified source')
        with np.load(src,allow_pickle=False) as handle:
            np.testing.assert_array_equal(handle['cycle'],np.arange(first,last+1))
            if last==100:
                previous=handle['stock'][-1]
                continue
            d={key:handle[key] for key in (*FIELDS,'opening_cost')}
        blocks.append(split(d,rows[first-1:last],vectors,previous))
        previous=d['stock'][-1]
    result=summarize(blocks)
    # Reject large unexplained deficits rather than balancing them into a leg.
    g.need(result['relative_peak']<1e-4 and result['units']['mass_gap']<1e-5,
           'Reconcile quantities before interpreting direct shares')
    return dict(schema=1, seed=doc['seed'], population=doc['population'],
                series=g.sha(g.encoded(doc['data'])), metrics=digest(root/'metrics.jsonl'),
                ledger=digest(root/'money_windows.jsonl'), summary=result,
                phases=[summarize([b for b in blocks if end-500<b['end']<=end])
                        for end in range(500,3001,500)],
                swings=paired(blocks, sealed[100:]), blocks=blocks)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths',nargs='+',type=Path)
    parser.add_argument('--out',required=True,type=Path)
    opt=parser.parse_args()
    if opt.out.exists() or not 1<=len(opt.paths)<=10:
        parser.error('Supply a new output and one to ten sealed series')
    if os.name=='nt' and not ctypes.WinDLL('kernel32').SetPriorityClass(ctypes.c_void_p(-1),64):
        raise RuntimeError('Cannot lower priority')
    from scripts.parallel_lab import tower
    records=[]
    with tower.AwakeGuard():
        for path in opt.paths:
            item=analyze(path)
            g.need(all((r['population'],r['seed'])!=(item['population'],item['seed']) for r in records),
                   'Repeated population and seed')
            print(item['population'],item['seed'],item['summary'],flush=True)
            records.append(item)
    print(g.publish_local(opt.out,dict(scope=__doc__,schema=1,series=records)))


if __name__=='__main__':
    main()

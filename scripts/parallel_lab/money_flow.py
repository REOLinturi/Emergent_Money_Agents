"""Passive daily barter accounts for the G60 resident laboratory (Both/100/100).

No changes to the trading kernel, its search limit, the agent calendar, or the
checkpoint format. Instrumentation can still change concurrent service timing.
The optional scanner consumes the EXISTING audit tape on the current GPU stream.
"""
from __future__ import annotations

from copy import copy
from hashlib import sha256
from pathlib import Path
import numpy as np

from emergent_money.consumption_metrics import actual_basket
from scripts.parallel_lab import day, readout
from scripts.parallel_lab.private_nvrtc import precise

G, SHARDS, WINDOW = 100, 128, 10
DAILY = ("pay", "direct", "active", "change", "pay_net", "direct_net", "active_net", "change_net",
         "pay_loss", "leg_loss", "pay_value", "change_value", "pay_retail", "chosen_retail",
         "pay_people", "pay_distinct_peer", "pay_diverse", "pay_multiple_peers", "pay_both",
         "all_payees", "offering", "acquire", "supply", "turnover", "turnover_value",
         "prior", "prior_value", "unilateral", "pay_edges", "direct_edges", "active_edges",
         "change_edges", "pair_good", "same_two", "other_two", "same_three", "other_three",
         "same_centres", "other_centres")
ROUTE = ("issued", "outside", "different_goods", "medium", "distribution",
         "medium_net", "distribution_net")
TAPE = G*G
I = np.int32
SOURCE = Path(__file__).with_suffix('.cu')
VERSION = 1
LOW = np.arange(G)<25
EPS = readout.EPS


def capacity(n):
    if not 102 < n <= 100000:
        raise ValueError("Unsupported payment population")
    return 1 << (10000*n-1).bit_length()


def extra_bytes(n, width=512):
    # 2 float64 counters + 1 uint64 key, per cell and per block scratch,
    # full diagnostic layout of the existing G60 kernel, plus safe headroom.
    return capacity(n)*24 + width*TAPE*108 + n*G*184 + 64_000_000


def check_fields(fields):
    for name, vec in fields.items():
        if vec.shape!=(G,) or not np.isfinite(vec).all() or (vec<0).any():
            raise ValueError(f"Bad measurement {name}")


def scores(products, tce):
    """Same score up to a common population**1.5 factor removed by the caller."""
    p=products
    n=p[1].clip(EPS)
    volume=readout._log_salience((p[2]+p[3])*.5/n)
    return (readout._log_salience(tce/n)*np.sqrt(volume)
            *readout._log_salience(p[0]/n)*readout.balance(p[2],p[3])
            *np.sqrt(p[6])*np.maximum(np.sqrt(p[4]*p[5]),.25*p[6]))


def smallest(consumption):
    mask=np.zeros(G,bool)
    mask[np.argsort(consumption, kind='stable')[:G//4]]=True
    return mask


def ratio(a,b):
    return float(a/b) if b>0 else None


def leader(values):
    return int(np.argmax(values)) if np.max(values)>0 else None


def shares(x):
    den=float(x.sum())
    if not den:
        return None,None
    return float(x.max()/den),float(np.square(x/den).sum())


def headline(cycle, fields, previous=None):
    """The predictor is yesterday's realized basket, NEVER tomorrow's target."""
    check_fields(fields)
    f=fields
    paid, value=f['pay'],f['pay_value']
    offered=paid+f['change']
    requested=f['direct']+f['active']
    count=int(paid.sum())
    events=int(offered.sum())
    if (events!=requested.sum() or count!=f['direct'].sum() or
            np.any(f['pay_both']>np.minimum(f['pay_multiple_peers'],f['pay_diverse'])) or
            np.any(f['pay_people']>paid) or np.any(f['pay_distinct_peer']>paid)
            or np.any(f['prior_value']>value*(1.+1.e-10)+1.e-7)):
        raise ValueError('Unbalanced money counts')
    top,hhi=shares(paid)
    result=dict(cycle=cycle,trades=events,payments=count,paid_value=float(value.sum()),
                pay_leader=leader(paid),pay_value_leader=leader(value),
                direct_leader=leader(f['direct']),both_leader=leader(offered+requested),
                circulation_leader=leader(f['exchange_score']),top_share=top,hhi=hhi,
                leader_users=int(f['pay_people'][leader(paid)]) if count else None,
                leader_recipients=int(f['pay_distinct_peer'][leader(paid)]) if count else None,
                leader_goods=int(f['pay_distinct_x'][leader(paid)]) if count else None,
                both_count=2*events,contacts=int(f['pair_good'].sum()),
                contact_leader=leader(f['pair_good']),payment_edges=int(f['pay_edges'].sum()),
                payment_edge_leader=leader(f['pay_edges']),same_three=int(f['same_three'].sum()),
                other_three=int(f['other_three'].sum()))
    groups={'rare':LOW,'upper':np.arange(G)>=75}
    if previous is not None:
        small=smallest(previous)
        groups.update(small=small,new=small & ~LOW,retained=small & LOW)
    for k,mask in groups.items():
        result[k]=dict(n=int(mask.sum()),count=int(paid[mask].sum()),value=float(value[mask].sum()),
            pay=ratio(paid[mask].sum(),count),pay_value=ratio(value[mask].sum(),value.sum()),
            direct=ratio(f['direct'][mask].sum(),count),
            both=ratio((offered+requested)[mask].sum(),events*2),
            contacts=ratio(f['pair_good'][mask].sum(),result['contacts']),
            payment_edges=ratio(f['pay_edges'][mask].sum(),result['payment_edges']),
            same_three=ratio(f['same_three'][mask].sum(),result['same_three']),
            other_three=ratio(f['other_three'][mask].sum(),result['other_three']),
            change=ratio(f['change'][mask].sum(),events-count),
            consumed=ratio(f['consumed'][mask].sum(),f['consumed'].sum()))
    return result


def check_economy(f, record, stat, market):
    check_fields(f)
    if (f['pay'].sum()!=stat['consumption'] or f['active'].sum()!=stat['inventory']
            or f['unilateral'].sum()!=stat['directed_trades']
            or f['pay'].sum()+f['active'].sum()!=record['accepted_trade_count']):
        raise ValueError('Lost exchanges')
    total=np.zeros(G)
    for key in ('pay','direct','active','change'):
        if np.any(f[key+'_edges']>f[key]):
            raise ValueError('Impossible counterparty count')
        total+=f[key+'_edges']
    if (np.any(f['pair_good']>total) or np.any(f['pay_people']>f['pay_edges'])
            or np.any(f['pay_distinct_peer']>f['pay_edges'])
            or np.any(f['same_centres']>f['same_three']) or np.any(f['other_centres']>f['other_three'])
            or np.any(f['same_three']+f['other_three']+f['same_two']+f['other_two']>
                      np.minimum(f['change'],f['active']))):
        raise ValueError('Impossible adjacent trade or bilateral breadth')
    def equal(left, right, name):
        if not np.allclose(left,right,rtol=3.e-10,atol=2.e-6):
            raise ValueError(f'Unbalanced {name}: max discrepancy {np.max(np.abs(left-right))}')
    equal(f['leg_loss'], market.periodic_tce_cost.astype(float), 'TCE')
    equal(f['direct_net'].sum()+f['active_net'].sum(),record['accepted_trade_volume'],'requested goods')
    equal(f['pay_net'].sum()+f['active_net'].sum()+f['change_net'].sum(),
          record['inventory_trade_volume'],'warehoused goods')
    equal(f['turnover'], f['pay_net']+f['direct_net']+f['active_net']+f['change_net']+f['leg_loss'],
          'two-way goods')
    _,rare=readout.shares(f['exchange_score'],LOW)
    equal(rare,record['rare_goods_exchange_media_share'],'historical index')


class MoneyBook:
    """One observer per device, bound to the exact trace signature; no day.py edits."""

    def __init__(self, dev, *, audit=False):
        cp=self.cp=dev.cp
        self.n=n=int(dev.p)
        if (dev.trace_limit or dev.recognise or not dev.both or not dev.readout
            or not dev.fun.dated or dev.fun.half or int(dev.g)!=G or int(dev.k)!=G):
            raise ValueError('Money observer expects an untraced dated Both/100/100 day')
        self.size=capacity(n)
        self.audit=audit
        source=SOURCE.read_text(encoding='utf-8')
        module=precise(cp,source)
        self.sha=sha256(source.encode()).hexdigest()
        self.count_legs=module.get_function('count_legs')
        self.finish_daily=module.get_function('finish_daily')
        self.returns=module.get_function('returns')
        self.finish_routes=module.get_function('finish_routes')
        self.keys=cp.empty(self.size,cp.uint64)
        self.sent=cp.empty(self.size,cp.float64)
        self.got=cp.empty_like(self.sent)
        self.ledger=cp.empty((8,n,G),cp.float64)
        self.made=cp.empty((n,G),cp.float64)
        self.cash=cp.empty((2,n,G),cp.float64)
        self.ask=cp.empty((n,G),cp.float32)
        self.initial_price=cp.empty_like(self.ask)
        self.start=cp.empty_like(self.made)
        self.initial_stock=cp.empty_like(self.made)
        self.flags=cp.empty((n,G),cp.int32)
        self.first=cp.empty((2,n,G),cp.int32)
        self.totals=cp.empty((SHARDS,len(DAILY),G),cp.float64)
        self.endpoints=cp.empty((SHARDS,2,len(ROUTE),G),cp.float64)
        self.seen=cp.empty((G,G),cp.int32)
        self.pair_goods=cp.empty((n,G,4),cp.uint32)
        self.fault=cp.zeros(1,cp.int32)
        self.trace=cp.empty((dev.width,TAPE,13),cp.float64)
        self.tickets=cp.empty((dev.width,TAPE),cp.int32)
        self.next=dev.cycle+1
        self.previous=None
        self.days=[]
        self.bound=None
        self.attach(dev)

    def attach(self, dev):
        # Only this instance gets the observer, including after a verified restart.
        if (int(dev.p)!=self.n or dev.width!=len(self.trace) or dev.cycle+1!=self.next or
                dev.trace_limit or dev.cp is not self.cp or self.bound is not None):
            raise ValueError('Mismatched or already instrumented device')
        self.bound=dev
        self.kernel=dev.fun.inventory
        dev.fun=copy(dev.fun)
        dev.fun.inventory=self.capture

    def detach(self):
        self.bound.fun.inventory=self.kernel
        self.bound=None

    def capture(self,grid,block,args):
        dev=self.bound
        if not (int(args[0])==int(args[1])==G and args[2]==TAPE and args[3]==0 and
                args[10] is dev.idle and args[11] is args[13] is dev.trace and
                args[16] is dev.serial and args[17] is dev.tickets and
                args[25] in (0,1) and grid[0]==len(args[4])):
            raise ValueError('G60 diagnostic ABI changed')
        measured=list(args)
        measured[3]=I(1)
        measured[11]=measured[13]=self.trace
        measured[17]=self.tickets
        self.kernel(grid,block,tuple(measured))
        self.count_legs(grid,(128,), (dev.p,I(TAPE),args[25],args[4],dev.idle,self.trace,
            self.ask,dev.pages.finished,dev.links,dev.back,self.cash,self.flags,self.first,self.totals,
            self.seen,self.ledger,self.keys,self.sent,self.got,np.uint64(self.size-1),self.fault,
            self.pair_goods))
        if self.audit:
            # Debug only: independently verify the SAME settlements, not a second run.
            lengths=dev.idle[:grid[0]].get()
            if lengths.min()<0:
                raise ValueError('Unsafe settlement')
            hi=int(lengths.max())
            if hi:
                mask=np.arange(hi)[None,:]<lengths[:,None]
                dev.journal.append(self.trace[:grid[0],:hi].get()[mask])
                dev.ticket.append(self.tickets[:grid[0],:hi].get()[mask])

    def begin(self,e):
        dev=self.bound
        cp=self.cp
        if self.next!=e.cycle+1 or self.next!=dev.cycle+1 or len(self.days)>=WINDOW:
            raise ValueError('Money observation out of sequence')
        cp.copyto(self.ask,dev.live[:,day.FIELDS.index('sales_price')])
        cp.copyto(self.start,dev.wallet)
        self.first.fill(-1)
        self.flags[:]=(dev.live[:,day.FIELDS.index('role')]==11).astype(cp.int32)*256
        for array in (self.cash,self.totals,self.seen,self.pair_goods):
            array.fill(0)
        if not self.days:
            for array in (self.keys,self.sent,self.got,self.made,self.ledger):
                array.fill(0)
            cp.copyto(self.initial_price,self.ask)
            cp.copyto(self.initial_stock,self.start)
            self.quote=e.state.market.average_price.astype(float)
            self.lag=None if self.previous is None else self.previous.copy()

    def check(self):
        fault=int(self.fault.get()[0])
        if fault:
            raise RuntimeError(f'Reject monetary observation: {fault} (1=exhausted return ledger)')

    def end(self,e,record,stat):
        dev=self.bound
        if e.cycle!=self.next or dev.at_boundary is not e:
            raise ValueError('Missing completed-day boundary')
        self.finish_daily((SHARDS,),(128,),(I(self.n),self.flags,self.cash,self.ask,self.start,self.totals))
        self.made+=dev.live[:,day.FIELDS.index('produced_this_period')]
        daily=self.totals.get().sum(axis=0)
        self.check()
        f=dict(zip(DAILY,daily,strict=True))
        f['pay_distinct_x']=self.seen.get().sum(axis=1)
        p=dev.readout.last[1]
        s=e.state
        target,booked=actual_basket(s,e.backend,e.config)
        f.update(consumed=booked.sum(axis=0),target=target.sum(axis=0,dtype=float),
                 production=p[8],stock=p[0],retail=p[21],spoilage=s.market.periodic_spoilage.astype(float),
                 price=s.market.average_price.astype(float),
                 exchange_score=scores(p,s.market.periodic_tce_cost.astype(float))/(self.n**1.5))
        check_economy(f,record,stat,s.market)
        row=headline(e.cycle,f,self.previous)
        self.previous=f['consumed'].copy()
        self.next+=1
        self.days.append(f)
        return row

    def close_window(self):
        if not self.days:
            raise ValueError('No money days to close')
        self.used = int(self.cp.count_nonzero(self.keys).get())
        self.returns(((self.size+255)//256,),(256,),(I(self.size),I(self.n*G),self.keys,
                     self.sent,self.got,self.ledger))
        self.finish_routes((SHARDS,),(128,),(I(self.n),I(len(self.days)),self.ledger,self.initial_stock,
            self.made,self.initial_price,self.endpoints,self.fault))
        facts=self.endpoints.get().sum(axis=0)
        self.check()
        route={key+suffix:x for suffix,vals in zip(('','_private'),facts,strict=True)
               for key,x in zip(ROUTE,vals,strict=True)}
        route['opening_cost']=self.quote
        check_fields(route)
        panel={k:np.stack([day[k] for day in self.days]) for k in self.days[0]}
        if not np.allclose(route['issued'],panel['turnover'].sum(0),rtol=3.e-10,atol=1.e-7):
            raise ValueError('Unbalanced route issues')
        dates=np.arange(self.next-len(self.days),self.next)
        if self.lag is not None:
            route['lagged_consumption']=self.lag
        self.days=[]
        return dict(cycle=dates,**panel,**route)

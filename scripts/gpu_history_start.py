"""Cold-start fixture for short G60 receipt stress tests. No production cap changes."""
from __future__ import annotations

from dataclasses import fields, replace
import ctypes
import os
import numpy as np

from emergent_money.initialization import _gifted_mask
from scripts import gpu_history_frame as frame, gpu_exchange as g
from scripts.parallel_lab import day, resident as r


def peak_memory():
    """Whole process highs, cumulative since launch. Not per-window deltas."""
    if os.name!='nt':
        return None
    class ProcessMemory(ctypes.Structure):
        _fields_=[('size',ctypes.c_uint32),('faults',ctypes.c_uint32)]+[
            (k,ctypes.c_size_t) for k in ('rss_peak','rss','quota_paged_peak','quota_paged',
                                          'quota_other_peak','quota_other','commit','commit_peak','private')]
    x=ProcessMemory()
    x.size=ctypes.sizeof(x)
    if not ctypes.WinDLL('psapi').GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(x),x.size):
        raise OSError('Process memory measurement unavailable')
    return dict(rss=x.rss,rss_peak=x.rss_peak,private=x.private,commit_peak=x.commit_peak)


def inputs(c):
    """Match the original full draws. Only the two heterogeneous fields
    in the live slab require per-person inputs. No address book on host.
    """
    e=frame.partial(c)
    s=e.state
    one=r.fresh(replace(c,population=128)).state
    for name in frame.READ_FIELDS:
        getattr(s,name)[:]=getattr(one,name)[0]
    for name in frame.TRADE:
        getattr(s.trade,name)[:]=getattr(one.trade,name)[0]
    talent=_gifted_mask(c,np.random.default_rng(c.seed))
    s.innate_efficiency[:]=c.initial_efficiency
    s.innate_efficiency+=talent*c.gifted_efficiency_bonus
    s.efficiency[:]=np.maximum(s.innate_efficiency,np.float32(c.initial_efficiency))
    s.market.total_stock_previous=float(s.stock.sum())
    s.market.recent_production[:]=(c.base_need_vector()*c.history*c.population).astype(np.float32)
    return e,one,talent


def initial_blocks(e,one,talent):
    for lo in range(0,e.config.population,1024):
        part=slice(lo,min(lo+1024,e.config.population))
        packed=np.empty((part.stop-lo,day.WIDE,100),np.float32)
        for j,key in enumerate(day.FIELDS[:day.WIDE]):
            if key in ('stock','effective_need'):
                packed[:,j]=0
            elif key=='efficiency':
                packed[:,j]=e.state.efficiency[part]
            elif key=='talent_mask':
                packed[:,j]=talent[part]
            else:
                x=getattr(one,key)
                g.need(np.all(x==x[:1]),'Nonuniform initial field: '+key)
                packed[:,j]=x[0]
        yield part,packed


def bytes_of(a):
    return np.ascontiguousarray(a).view(np.uint8)


def compare_inputs(e,one,talent,reference):
    b=reference.state
    for part,packed in initial_blocks(e,one,talent):
        for j,key in enumerate(day.FIELDS[:day.WIDE]):
            target=np.zeros_like(packed[:,j]) if key in ('stock','effective_need') else getattr(b,key)[part]
            np.testing.assert_array_equal(bytes_of(packed[:,j]),bytes_of(target.astype(np.float32)))
    for key in (*frame.READ_FIELDS,'base_need'):
        np.testing.assert_array_equal(bytes_of(getattr(e.state,key)),bytes_of(getattr(b,key)))
    for key in frame.TRADE:
        np.testing.assert_array_equal(bytes_of(getattr(e.state.trade,key)),bytes_of(getattr(b.trade,key)))
    for attr in fields(b.market):
        x,y=getattr(e.state.market,attr.name),getattr(b.market,attr.name)
        if isinstance(x,np.ndarray):
            np.testing.assert_array_equal(bytes_of(x),bytes_of(y))
        else:
            g.need(x==y,'Initial market field '+attr.name)
    g.need(not np.any(b.price_observations),'Nonzero initial prices in history')


def cold(cp,kernel,code,n,seed,width,shared):
    c=r.scaled_config(seed,'retail',n,100,100)
    e,one,talent=inputs(c)
    dev=frame.FrameDay(cp,kernel,e,width,12,code,shared=shared)
    s=e.state
    for part,x in initial_blocks(e,one,talent):
        dev.live[part].set(x)
    dev.memory.fill(0)
    dev.period.set(np.column_stack([getattr(s,key) for key in day.CALENDAR]).astype(np.float32))
    dev.wallet.set(s.stock)
    dev.elastic.set(s.market.elastic_need)
    dev.links.set(s.friend_id)
    dev.v.set(s.friend_activity)
    dev.score.fill(0)
    dev.stamp.fill(-1)
    dev.prior_activity.fill(0)
    dev.pending.fill(0)
    dev.pages.seeded.fill(0)
    dev.fun.publish((n,),(128,),(dev.g,dev.live,dev.c,dev.signal))
    cp.copyto(dev.older,dev.signal)
    cp.copyto(dev.old,dev.signal)
    dev.stream.synchronize()
    return e,dev


def audit_initial(cp,kernel,code,n,seed,width=1536):
    g.need(103<=n<=10000,'Only small initialization checks')
    c=r.scaled_config(seed,'retail',n,100,100)
    ref=r.fresh(c)
    compare_inputs(*inputs(c),ref)
    old=day.Day(cp,kernel,ref,width=width,both=True,fast_schedule=True,device_report=True)
    _,new=cold(cp,kernel,code,n,seed,width,True)
    fields=('live','memory','period','wallet','links','v','score','signal','old','older','stamp','elastic')
    size=0
    for key in fields:
        x,y=getattr(old,key),getattr(new,key)
        g.need(x.shape==y.shape and x.dtype==y.dtype and bool(cp.all(x.view(cp.uint8)==y.view(cp.uint8))),
               'Different starting buffer: '+key)
        size+=x.nbytes
    g.need(new.pages.bank.check()==0 and int(cp.count_nonzero(new.pages.bank.args[0]))==0,
           'Nonempty initial contacts')
    return dict(n=n,seed=seed,fields=list(fields),equal_bytes=size)

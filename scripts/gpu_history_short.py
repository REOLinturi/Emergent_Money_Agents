"""Short book micro-trials on disposable mature G60 states, with live settlement.

Paired runs time whole days without the money observer. 'audit' compares
both books at every read on one path and checks all cells daily. Not a
replacement checkpoint implementation, tower job, or production run.
"""
from __future__ import annotations

import argparse
from copy import copy
import ctypes
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import gpu_exchange as g, gpu_history_size as storage, gpu_width_probe as probe
from scripts.gpu_packet_probe import once
from scripts.parallel_lab import day, resident, tower


SRC = Path(__file__).with_suffix('.cu')
I = np.int32
U = np.uint32
S = np.uint16
KEYS = 1 << 18
KERNELS = ('packet', 'inventory', 'contacts', 'circulation', 'finish', 'assemble_tx')


DISCOUNTS = """            const double count=double(history.get(edge,n,g)+history.get(edge,n,n+g));
            const float b=history.discount(edge,n,g,discount);
            const float t=history.discount(edge,n,n+g,discount);"""
FUSED = """            const unsigned* close=current+(blockIdx.x*100+s)*200;
            const float b=__uint_as_float(close[g])*discount;
            const float t=__uint_as_float(close[n+g])*discount;
#if AUDIT
            history.audit(history.old.discount(edge,n,g,discount),b,18);
            history.audit(history.old.discount(edge,n,n+g,discount),t,19);
#endif"""


def program(mode, source=None, fused=True):
    g.need(mode in ('audit','compact','import'),'Invalid layout')
    if source is None:
        source = day.program(8, True, True)
        g.need(g.sha(source.encode())==g.KERNEL,'Unexpected G60 code')
    a = source.index('extern "C" __global__ void init_pages(')
    b = source.index('// Restore exactly the transparency',a)
    src = source[:a]+SRC.read_text(encoding='utf-8')+'\n'+source[b:]
    src = once(src, 'using Books=SparseBooks;', '')
    if mode=='compact':
        src = once(src, 'extras[a*SparseBooks::STRIDE]=0;', '')
    flags = f'#define AUDIT {int(mode!="compact")}\n#define IMPORT {int(mode=="import")}\n'
    if fused and mode!='import':
        name = ',float* prior_activity,int* tx_stamp,const int* priority'
        src = once(src,name,name+',const unsigned* current')
        src = once(src,DISCOUNTS,FUSED)
        flags += '#define FUSED 1\n'
    return flags+src


def dictionary():
    values = storage.palette()
    keys = np.full(KEYS,0xffffffff, U)
    labels = np.zeros(KEYS,S)
    for i,raw in enumerate(map(int,values)):
        slot = (raw*2654435761 % (1<<32)) >> 14
        while int(keys[slot])!=0xffffffff:
            slot = (slot+1) % KEYS
        keys[slot], labels[slot] = raw, i
    return values,keys,labels


def spares(n):
    return max(1,(n+127)//128)


def bound(n,width,pages):
    """Fixed bytes, one block of 1,024 u16 per page, no extrapolated slack."""
    g.need(1<=n<=1_000_000 and 1<=width<=4096 and 1<=pages<=40,'Budget')
    return dict(masks=n*100*2*7*4, offsets=n*100*2, rings=n*(40+1)*4,
                data=n*pages*(1024*2+4), daily=n*1024*4,
                excess=n*8+spares(n)*(4+20000*4),
                table=KEYS*6+4*len(storage.palette()),
                scratch=width*(20000*4+4)+6*4)


class Tape:
    def __init__(self,cp,n,width,pages):
        self.cp,self.n,self.width=cp,n,width
        self.limit=pages*n
        self.state=cp.zeros(6,I)
        self.sizes=cp.zeros(n,I)
        self.updates=cp.zeros((n,1024),U)
        self.spill=cp.zeros((spares(n),20000),U)
        self.spares=cp.arange(spares(n),dtype=I)
        self.tail=cp.full(n,-1,I)
        self.changes=cp.zeros(n,I)
        self.tmp=cp.empty((width,100,200),U)
        self.lengths=cp.empty(width,I)
        self.args = (cp.zeros((n*100,7),U), cp.zeros((n*100,7),U), cp.zeros(n*100,S),
                     cp.empty((self.limit,1024),S), cp.empty((n,40),I), self.sizes,
                     cp.arange(self.limit,dtype=I), self.state, I(self.limit), self.updates,
                     self.tail,self.spares,self.spill,I(spares(n)),self.changes,
                     *(cp.asarray(x) for x in dictionary()))
        self.bytes = sum(x.nbytes for x in (*self.args,self.tmp,self.lengths) if isinstance(x,cp.ndarray))
        g.need(self.bytes==sum(bound(n,width,pages).values()),'Unexpected buffer size')

    def check(self):
        used,error,num,peak,calls,largest = map(int,self.state.get())
        self.stats=dict(used=num,peak=peak,calls=calls,largest=largest)
        if error or not 0<=used<=self.limit or not 0<=num<=peak<=len(self.spares):
            raise RuntimeError('Reject short history', error, used, self.limit, self.stats)
        return used

    def write(self, fn, ids, old=(), *, pending=False):
        count=len(ids)
        if count>self.width:
            raise ValueError('Group too wide')
        if not pending:
            fn['recode']((count,100),(224,),(ids,self.tmp,*self.args,*old))
        fn['recede']((count,),(128,),(ids,self.lengths,*self.args))
        fn['reserve_words']((count,),(128,),(ids,self.lengths,*self.args,*old))
        fn['store_words']((count,100),(224,),(ids,self.tmp,*self.args))

    def verify(self,fn,old):
        self.check()
        fn['full_audit']((self.n*100,),(224,),(*old,*self.args))
        self.check()
        cp=self.cp
        sizes=self.sizes.get()
        used=self.check()
        if sizes.min()<0 or sizes.max()>40 or sizes.sum()!=used:
            raise ValueError('Bad block count')
        blocks=self.args[4][cp.arange(40)[None,:] < self.sizes[:,None]].get()
        free=self.args[6][used:].get()
        if not np.array_equal(np.sort(np.concatenate([blocks,free])),np.arange(self.limit)):
            raise ValueError('Duplicate or leaked memory block')
        tail=self.tail.get()
        reserve=np.concatenate([tail[tail>=0],self.spares.get()[self.stats['used']:]])
        if not np.array_equal(np.sort(reserve),np.arange(len(self.spares))):
            raise ValueError('Leaked overflow buffer')
        counts=cp.count_nonzero(self.updates & U(65535),axis=1).get()
        counts[tail>=0]+=cp.count_nonzero(self.spill,axis=1).get()[tail[tail>=0]]
        if not np.array_equal(counts,self.changes.get()):
            raise AssertionError('Wrong number of distinct updates')
        return dict(blocks=used,max_blocks=int(sizes.max()),most_changes=int(counts.max()))


def compile_all(cp, fused=True):
    result = {}
    for mode in ('audit','import','compact'):
        source = program(mode, fused=fused)
        module = day.precise(cp,source)
        names = ('recode','recede','reserve_words','store_words','full_audit','check_limits')
        result[mode] = dict(sha=g.sha(source.encode()),fused=fused,
                            **{k: module.get_function(k) for k in (*names,*KERNELS)})
    return result


def edge_cases(cp,fn):
    data = Tape(cp,2,2,2)
    for code in (1,2,3,4):
        data.updates.fill(0)
        data.state.fill(0)
        data.spill.fill(0)
        data.tail.fill(-1)
        data.changes.fill(0)
        args=list(data.args)
        if code==1:
            args[13]=I(0)
        fn['check_limits']((1,),(1,),(I(code),*args))
        if data.state.get()[1]!=(0 if code>=3 else code):
            raise AssertionError('Receipt overflow, new contact or collisions')
    data.lengths.fill(3)
    ids = cp.arange(2,dtype=I)
    fn['reserve_words']((2,),(128,),(ids,data.lengths,*data.args))
    g.need(int(data.state.get()[1])==10,'Pool overflow was not rejected')


class Current:
    """Narrow interface used in day.step(full=False), not for state export."""
    def __init__(self,dev,code,pages,audit):
        self.original = dev.pages if audit else None
        self.n,self.k = int(dev.p),int(dev.k)
        self.finished,self.seeded = dev.pages.finished,dev.pages.seeded
        self.bank = Tape(dev.cp,self.n,int(dev.width),pages)
        self.fn = code['audit' if audit else 'compact']
        self.current = dev.info if self.fn['fused'] else None
        if self.current is not None and (not self.current.flags.c_contiguous or
                self.current.dtype!=np.float32 or self.current.size<self.bank.tmp.size):
            raise ValueError('Need complete unused post-settlement scratch')
        ids = dev.cp.arange(self.n,dtype=I)
        if int(self.seeded.get()[0])!=1 or int(dev.g)!=100 or self.k!=100 or dev.config.activity_discount!=.8:
            raise ValueError('Requires mature full G60 dated day')
        for lo in range(0,self.n,self.bank.width):
            self.bank.write(code['import'], ids[lo:lo+self.bank.width],dev.extra)
            self.bank.check()
        self.opening = self.bank.verify(self.fn, dev.extra)
        self.args = (*(dev.extra if audit else (self.finished,)),*self.bank.args)
        dev.extra=self.args
        dev.fun=copy(dev.fun)
        for key in KERNELS:
            setattr(dev.fun,key,self.fn[key])
        dev.fun.finish=self.finish
        dev.pages=self
        self.folds=0

    def finish(self,grid,block,args):
        if self.current is not None:
            self.fn['recode']((len(args[2]),100),(224,),
                              (args[2],self.bank.tmp,*self.bank.args,self.current))
            args = (*args,self.current)
        self.fn['finish'](grid,block,args)
        self.bank.write(self.fn,args[2],pending=self.current is not None)
        self.folds+=len(args[2])

    def check(self):
        self.bank.check()
        if self.original is not None:
            return self.original.check()
        # This diagnostic consumes no production page counts.
        return None


def day_stats(dev,e):
    cp = dev.cp
    t = perf_counter()
    snap,info = dev.step(e,full=False)
    snap = dev.readout.record(e,snap)
    cp.cuda.get_current_stream().synchronize()
    elapsed=perf_counter()-t
    if (info['layout']['mean_friends'] != 100 or not np.isfinite(e.state.stock).all()
            or e.state.stock.min()<0 or info['accepted']!=info['consumption']+info['inventory']):
        raise ValueError('Invalid day')
    return dict(wall=elapsed, cycle=e.cycle, groups=info['layout']['groups'],
                schedule=g.sha(dev.ordered), living_standard_mean=snap['living_standard_mean'],
                **{k:info[k] for k in ('accepted','stale','proposed','peak','device','setup','export')})


def run(cp,kernels,codec,code,path,width,pages,mode,days):
    probe.clear(cp)
    e,dev = codec.restore(path,kernels)
    probe.resize(dev,width)
    book=None
    if mode!='original':
        book=Current(dev,code,pages,mode=='audit')
    cp.get_default_memory_pool().free_all_blocks()
    cp.cuda.get_current_stream().synchronize()
    result = dict(mode=mode, start=e.cycle, used=cp.get_default_memory_pool().used_bytes(),
                  days=[], short_bytes=book.bank.bytes if book else 0,
                  opening=book.opening if book else None)
    for i in range(days):
        row=day_stats(dev,e)
        if book:
            g.need(book.folds==(i+1)*book.n,'Missing owner')
            row['blocks']=book.bank.check()
            row['overflow']=book.bank.stats
            if mode=='audit':
                row['audit']=book.bank.verify(book.fn,book.original.args)
        result['days'].append(row)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths',nargs='+',type=Path)
    parser.add_argument('--width',type=int,default=512)
    parser.add_argument('--pages',type=int,default=12)
    parser.add_argument('--days',type=int,default=1)
    parser.add_argument('--pairs',type=int,default=0)
    parser.add_argument('--separate',action='store_true')
    parser.add_argument('--out',type=Path,required=True)
    opt=parser.parse_args()
    if (opt.out.exists() or not 1<=opt.days<=10 or not 128<=opt.width<=4096 or
            not 10<=opt.pages<=18 or not 0<=opt.pairs<=4 or
            len(opt.paths)*opt.days*(1+4*opt.pairs)>240):
        parser.error('Choose unused output, short test, width 128..4096, pages 10..18')
    if os.name=='nt' and not ctypes.WinDLL('kernel32').SetPriorityClass(ctypes.c_void_p(-1),64):
        raise RuntimeError('Cannot lower priority')
    tower._worker_setup(8)
    with tower.worker_lock(tower.ROOT/'tmp'/'tower.lock'),tower.AwakeGuard():
        import cupy as cp

        standard=day.Kernels(cp,8,True,True)
        codec=resident.Archive(cp)
        code=compile_all(cp,not opt.separate)
        edge_cases(cp,code['compact'])
        props=cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
        result=dict(scope=__doc__,schema=3,gpu=props['name'].decode(),priority=tower.priority(),
                    fused=not opt.separate,
                    standard=standard.sha256,script=tower.digest(Path(__file__)),
                    codes={k:x['sha'] for k,x in code.items()},pages=opt.pages,width=opt.width,
                    days=opt.days,pairs=opt.pairs,limits_checked=True,panels=[])
        for path in opt.paths:
            probe.clear(cp)
            meta=tower.read(path/'manifest.json')
            n=meta['config']['population']
            free=int(cp.cuda.runtime.memGetInfo()[0])
            short=sum(bound(n,opt.width,opt.pages).values())
            probe.preflight(meta,free-int(short*1.1),opt.width,False)
            panel=dict(n=n,day=meta['cycle'],state=meta['sha256'],trials=[])
            plan=['audit']+['original','compact','compact','original']*opt.pairs
            for mode in plan:
                trial=run(cp,standard,codec,code,path,opt.width,opt.pages,mode,opt.days)
                if panel['trials']:
                    first=panel['trials'][0]
                    g.need(trial['days'][0]['schedule']==first['days'][0]['schedule'],
                           'Initial calendar mismatch')
                    if mode=='compact':
                        g.need(trial['opening']==first['opening'],'Opening mismatch')
                panel['trials'].append(trial)
                print(n,panel['day'],mode,round(np.mean([d['wall'] for d in trial['days']]),4),
                      trial['days'][-1].get('blocks'),trial['used'],flush=True)
            result['panels'].append(panel)
        print(g.publish_local(opt.out,result))


if __name__ == '__main__':
    main()

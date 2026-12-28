"""Synthetic pair-directory and host replay microbenchmarks, not a simulator.

Use the real CUDA split and upload operations. Each receipt in a stream
gets a distinct sequence number, so duplicates, lost endpoints and changes
in visit order can be checked separately. No production cap is changed.
"""
from __future__ import annotations

import argparse
import ctypes
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import gpu_exchange as g, gpu_route_tiles as rt
from scripts.parallel_lab import tower


def descriptors(tiles,idx):
    if not 0<=idx<tiles<=1024:
        raise ValueError('Tile outside triangle')
    return np.asarray(list(rt.pairs(idx,tiles)),np.int32).T.copy()


def gather(source,ranges,dest):
    """Make array of spans into an ordered gather with one prefix scan."""
    left,right=ranges
    nonempty=left<right
    if not np.any(nonempty):
        return 0
    lo=left[nonempty].astype(np.int32)
    hi=right[nonempty].astype(np.int32)
    ends=np.cumsum(hi-lo,dtype=np.int32)
    count=int(ends[-1])
    if len(lo)==1:
        dest[:count]=source[lo[0]:hi[0]]
        return count
    ids=np.ones(count,np.int32)
    ids[0]=lo[0]
    ids[ends[:-1]]=1+lo[1:]-hi[:-1]
    np.cumsum(ids,dtype=np.int32,out=ids)
    np.take(source,ids,axis=0,out=dest[:count],mode='raise')
    return count


class Packed(rt.HostReceipts):
    def feed(self,idx):
        coords=descriptors(self.tiles,idx)
        if not self.bounds:
            return
        pos=0
        # The maximum size of one input is one chunk, and any remainder
        # is strictly smaller than a chunk. No unbounded allocations.
        buf=np.empty((2*self.chunk,4),np.uint64)
        for start,offsets,src in self.bounds:
            k=gather(src[start:],offsets[coords],buf[pos:])
            pos+=k
            if pos>=self.chunk:
                self.scratch.set(buf[:self.chunk])
                self.sent+=self.chunk
                yield self.scratch
                pos-=self.chunk
                if pos:
                    buf[:pos]=buf[self.chunk:self.chunk+pos]
        if pos:
            self.scratch[:pos].set(buf[:pos])
            self.sent+=pos
            yield self.scratch[:pos]


def synthetic(rng,n,first,count,grouped):
    # Randomly permuted active owners with repeated sales. Partners are
    # drawn directly; no inference on the economic contact distribution.
    reps=82 if grouped else 1
    a=rng.integers(0,n,(count+reps-1)//reps,dtype=np.uint64).repeat(reps)[:count]
    b=rng.integers(0,n-1,count,dtype=np.uint64)
    b+=b>=a
    rows=np.empty((count,4),np.uint64)
    rows[:,0]=a|(b<<20)|(np.uint64(5)<<40)|(np.uint64(97)<<47)
    rows[:,1]=np.arange(first,first+count,dtype=np.uint64)
    rows[:,2]=rows[:,0]^rows[:,1]
    rows[:,3]=~rows[:,1]
    return rows,a,b


def trial(cp,module,n,size,chunk,count,seed,grouped,repeats,*,methods=None):
    if count>64_000_000 or not 1<=chunk<=4_194_304 or not 2<=n<=1_000_000:
        raise ValueError('Unsafe synthetic allocation')
    if methods is None:
        methods={'original':rt.HostReceipts.feed,'scan':Packed.feed}
    rng=np.random.default_rng(seed)
    obj=rt.HostReceipts(cp,module,n,size,count,chunk,on_demand=True)
    total=0
    seconds=0.
    visits=np.zeros(obj.tiles,np.int64)
    # Nominal mean 82 per owner across two phases, one flush each
    # chunk/128 phase visits: ~32 percent occupied on average.
    for offset in range(0,count,max(chunk*82//256,1)):
        k=min(count-offset,max(chunk*82//256,1))
        rows,a,b=synthetic(rng,n,offset,k,grouped)
        a//=size
        b//=size
        visits+=np.bincount(a.astype(np.int32),minlength=obj.tiles)
        visits+=np.bincount(b[a!=b].astype(np.int32),minlength=obj.tiles)
        total+=k
        data=cp.asarray(rows)
        cp.cuda.get_current_stream().synchronize()
        t=perf_counter()
        obj.save(data)
        cp.cuda.get_current_stream().synchronize()
        seconds+=perf_counter()-t
    if obj.pos!=total:
        raise ValueError('Lost split records')
    # Validate that the split itself is a permutation of all input ids.
    seen=np.zeros(count,bool)
    for _,_,x in obj.bounds:
        if np.any(x[:,1]>=count):
            raise AssertionError('Invalid receipt index')
        seen[x[:,1]]=True
    if not seen.all():
        raise AssertionError('Missing id')
    elapsed=[]
    result=dict(n=n,size=size,chunk=chunk,count=count,grouped=grouped,tiles=obj.tiles,
                visits=int(visits.sum()),save=seconds,bins=obj.bins,transfers=len(obj.bounds),
                index=sum(x.nbytes for _,x,_ in obj.bounds),trials=elapsed)
    for name in methods:
        obj.sent=0
        for idx in range(obj.tiles):
            expected=[]
            for pos,off,x in obj.bounds:
                for lo,hi in rt.pairs(idx,obj.tiles):
                    if off[lo]<off[hi]:
                        expected.append(x[pos+int(off[lo]):pos+int(off[hi])])
            want=np.concatenate(expected) if expected else np.empty((0,4),np.uint64)
            if len(want)!=visits[idx]:
                raise AssertionError('Endpoint not present exactly once')
            tag=want[:,0]
            if not (((tag%rt.ITEM)//size==idx)|(((tag>>20)%rt.ITEM)//size==idx)).all():
                raise AssertionError('Wrong tile')
            k=0
            for batch in methods[name](obj,idx):
                if not np.array_equal(batch.get(),want[k:k+len(batch)]):
                    raise AssertionError('Replay differs')
                k+=len(batch)
            if k!=len(want):
                raise AssertionError('Replay truncated')
        if obj.sent!=visits.sum():
            raise AssertionError('Replay count')
    result['verified']=list(methods)
    for name in (list(methods)+list(reversed(methods)))*repeats:
        obj.sent=0
        cp.cuda.get_current_stream().synchronize()
        t=perf_counter()
        calls=0
        for idx in range(obj.tiles):
            for batch in methods[name](obj,idx):
                calls+=1
        cp.cuda.get_current_stream().synchronize()
        dt=perf_counter()-t
        if obj.sent!=visits.sum():
            raise AssertionError('Timing replay lost endpoints')
        elapsed.append(dict(method=name,seconds=dt,calls=calls))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--size',type=int,nargs='+',default=[3200])
    parser.add_argument('--chunks',type=int,nargs='+',default=[20,22])
    parser.add_argument('--count',type=int,default=10_496_000)
    parser.add_argument('--n',type=int,default=1_000_000)
    parser.add_argument('--repeats',type=int,default=1)
    parser.add_argument('--independent',action='store_true')
    parser.add_argument('--out',type=Path,required=True)
    opt=parser.parse_args()
    if (opt.out.exists() or not 10000<=opt.count<=64_000_000 or
        not 1<=opt.repeats<=3 or not 10_000<=opt.n<=1_000_000 or
        not all(18<=k<=22 for k in opt.chunks) or not all(1536<=s<=32768 for s in opt.size)
        or len(opt.size)*len(opt.chunks)>10):
        parser.error('Choose unused output and bounded measurement')
    if os.name=='nt' and not ctypes.WinDLL('kernel32').SetPriorityClass(ctypes.c_void_p(-1),64):
        raise RuntimeError('Cannot lower priority')
    tower._worker_setup(8)
    with tower.worker_lock(tower.ROOT/'tmp'/'tower.lock'),tower.AwakeGuard():
        import cupy as cp

        host=tower.memory_windows()
        if host and min(host.values())<2_000_000_000+opt.count*96:
            raise MemoryError('Host guard')
        if int(cp.cuda.runtime.memGetInfo()[0])<2_000_000_000:
            raise MemoryError('Device guard')
        module,sha=rt.compile_ledger(cp)
        props=cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
        data=dict(scope=__doc__,schema=1,priority=tower.priority(),seed=2161,
                  gpu=props['name'].decode(),ledger=sha,script=tower.digest(Path(__file__)),rows=[])
        for size in opt.size:
            for k in opt.chunks:
                row=trial(cp,module,opt.n,size,1<<k,opt.count,2161,not opt.independent,opt.repeats)
                print(size,k,round(row['save'],4),row['transfers'],
                      [round(x['seconds'],4) for x in row['trials']],flush=True)
                data['rows'].append(row)
        print(g.publish_local(opt.out,data))


if __name__=='__main__':
    main()

"""Private, temporary host transit only. Not a checkpoint interchange format."""
from __future__ import annotations

from itertools import groupby
from pathlib import Path
import numpy as np

from scripts import gpu_exchange as g, gpu_route_tiles as rt
from scripts.parallel_lab import day, money_flow as money

SRC=Path(__file__).with_suffix('.cu')
I=np.int32


def source():
    return '\n'.join(path.read_text(encoding='utf-8') for path in (money.SOURCE,rt.SRC,SRC))


def compile_transit(cp):
    text=source()
    mod=day.precise(cp,text)
    return (mod.get_function('store_slip'),mod.get_function('read_slip'),g.sha(text.encode()))


def fits(n,width):
    return (1<=n<=1000000 and 1536<=width<=25600 and
            ((n+width-1)//width)*width*width<=1<<35)


class Transit(rt.HostReceipts):
    """Keep contiguous runs of 24- or 32-byte receipts in the same visit order."""
    def __init__(self,cp,module,n,size,length,chunk,transit):
        if not fits(n,size):
            raise ValueError('Transit layout')
        super().__init__(cp,module,n,size,length,chunk,on_demand=True)
        self.store,self.read,self.hash=transit
        self.narrow=cp.empty((self.chunk,3),cp.uint64)
        self.status=cp.empty(1,I)

    def download(self,count):
        self.status.fill(0)
        self.store(((count+255)//256,),(256,),(I(self.n),I(self.size),I(self.tiles),
                   I(count),self.scratch,self.narrow,self.status))
        flag=int(self.status.get()[0])
        if flag==1:
            return super().download(count)
        if flag:
            raise ValueError('Bad or unrecoverable compact ticket',flag)
        dest=np.empty((count,3),np.uint64)
        self.narrow[:count].get(out=dest)
        return 0,dest

    def send(self,idx,data):
        n=len(data)
        if data.shape[1]==4:
            self.scratch[:n].set(data)
        else:
            self.narrow[:n].set(data)
            self.read(((n+255)//256,),(256,),(I(self.n),I(self.size),I(self.tiles),
                      I(n),self.narrow,self.scratch,I(idx),self.fault))
            rt.verify_fault(self.fault)
        self.sent+=n
        return self.scratch[:n]

    def feed(self,idx):
        if not 0<=idx<self.tiles:
            raise ValueError('Bad transit tile')
        spans=list(rt.pairs(idx,self.tiles))
        for cols,runs in groupby(self.bounds,lambda x: x[2].shape[1]):
            if cols not in (3,4):
                raise ValueError('Bad receipt width')
            take=0
            buf=np.empty((self.chunk,cols),np.uint64)
            for base,offsets,block in runs:
                for i,j in spans:
                    start,end=base+int(offsets[i]),base+int(offsets[j])
                    while start<end:
                        k=min(end-start,self.chunk-take)
                        buf[take:take+k]=block[start:start+k]
                        take+=k
                        start+=k
                        if take==self.chunk:
                            yield self.send(idx,buf)
                            take=0
            if take:
                yield self.send(idx,buf[:take])


def host_rows(a,b,x,y,q,z,tx,ty,stock):
    rows=np.empty((len(a),4),np.uint64)
    rows[:,0]=a|(b<<20)|(x<<40)|(y<<47)|(stock<<54)
    rows[:,1]=q.astype(np.float64).view(np.uint64)
    rows[:,2]=z.astype(np.float64).view(np.uint64)
    rows[:,3].view(np.uint64)[:]=tx.view(np.uint32).astype(np.uint64) | (ty.view(np.uint32).astype(np.uint64)<<32)
    return rows


def edge_rows(n,seed=2161,count=32768):
    rng=np.random.default_rng(seed)
    def draw(maximum):
        return rng.integers(0,maximum,count,dtype=np.uint64)
    a=draw(n)
    b=draw(n-1)
    b+=b>=a
    x=draw(100)
    y=draw(99)
    y+=y>=x
    a[:8]=[0,n-1,131072,131071,23999,513,131071,n-2]
    b[:8]=[n-1,0,131071,131072,24000,24001,0,n-1]
    q=rng.uniform(.00001,1.e8,count).astype(np.float32)
    z=rng.uniform(.00001,1.e8,count)
    q[:4]=[np.nextafter(np.float32(0.),np.float32(1.)),np.finfo(np.float32).max,7.,.1]
    z[:4]=[np.finfo(float).max,np.nextafter(0.,1.),1.00000000001,.1]
    tx=rng.integers(0x3f000100,0x3f800001,count,dtype=np.uint32).view(np.float32)
    ty=tx[::-1].copy()
    tx.view(np.uint32)[:2]=[0x3f000100,0x3f800000]
    ty.view(np.uint32)[:2]=[0x3f800000,0x3f000100]
    return host_rows(a,b,x,y,q,z,tx,ty,draw(2))


def edges(cp,module,code):
    n=1_000_000
    rows=edge_rows(n)
    mixed=rows[:11].copy()
    mixed[0,1]=np.float64(1.00000000001).view(np.uint64)
    other=mixed.copy()
    other[0,1]=rows[0,1]
    other[0,3]=np.float32(.5).view(np.uint32).item() | (np.float32(.75).view(np.uint32).item()<<32)
    results=[]
    for size in (1600,3200,12800,25600):
        tape=np.concatenate((rows,mixed,other,rows[:32]))
        bank=Transit(cp,module,n,size,len(tape),1024,code)
        for part in (rows,mixed,other,rows[:32]):
            bank.save(cp.asarray(part))
        if [a.shape[1] for _,_,a in bank.bounds]!=[3]*32+[4,4,3]:
            raise AssertionError('Compact receipt not preserved or no fallback')
        # Independent selection on the original endpoints, not the directory.
        tag=tape[:,0]
        a=(tag%rt.ITEM)//size
        b=((tag>>20)%rt.ITEM)//size
        for i in range(bank.tiles):
            want=tape[(a==i)|(b==i)]
            found=[p.get() for p in bank.feed(i)]
            got=np.concatenate(found) if found else np.empty((0,4),np.uint64)
            if sorted(map(bytes,want))!=sorted(map(bytes,got)):
                raise AssertionError('Wrong tile or payload')
        g.need(bank.sent==len(tape)+int(np.count_nonzero(a!=b)),'Endpoint visits')
        results.append(dict(size=size,verified=len(tape),visits=bank.sent,fallback=22))
    bad=Transit(cp,module,n,3200,100,10,code)
    copied=rows[:1].copy()
    copied[0,2]=0
    try:
        bad.save(cp.asarray(copied))
    except ValueError:
        pass
    else:
        raise AssertionError('Malformed ticket not rejected')
    return results

"""Short offline restart audit. Never publishes or accepts an experimental checkpoint.

Use an automatically discarded private file and a format that cannot be
confused with G60. Compare both the numeric frame and non-array state. Run
the second window only after discarding all first-window device arrays.
"""
from __future__ import annotations

import argparse
import ctypes
from dataclasses import asdict,fields
import json
import os
from pathlib import Path
import shutil
import struct
import tempfile
from time import perf_counter

import numpy as np

from scripts import gpu_exchange as g, gpu_history_frame as frame, gpu_history_joint as joint
from scripts.parallel_lab import day, money_flow as money, resident as r, tower

MAGIC=b'EM-short-restart-1\0'
TAIL=struct.Struct('<Q32s')
MAX_META=64<<20


def pack_end(file,meta):
    data=json.dumps(meta,sort_keys=True,allow_nan=False,separators=(',',':')).encode()
    g.need(0<len(data)<=MAX_META and file.tell()==len(MAGIC)+meta['bytes'],'Wrong payload size')
    tail=TAIL.pack(len(data),bytes.fromhex(g.sha(data)))+MAGIC
    if file.write(data)!=len(data) or file.write(tail)!=len(tail):
        raise OSError('Truncated restart metadata')
    return len(data)+len(tail)


class Body:
    """Expose exactly the canonical G60 bytes to the streaming decoder."""
    def __init__(self,file,end):
        self.file,self.end=file,end

    def tell(self):
        return self.file.tell()-len(MAGIC)

    def readinto(self,view):
        if self.tell()+len(view)>self.end:
            raise ValueError('Read outside restart body')
        return self.file.readinto(view)

    def read(self,n):
        return self.file.read(min(n,self.end-self.tell()))


def unpack_end(file):
    length=file.seek(0,os.SEEK_END)
    tail=length-len(MAGIC)-TAIL.size
    g.need(tail>len(MAGIC),'Incomplete file')
    file.seek(tail)
    size,checksum=TAIL.unpack(file.read(TAIL.size))
    g.need(file.read()==MAGIC and 0<size<=MAX_META and tail-size>len(MAGIC),'Missing restart footer')
    offset=tail-size
    file.seek(offset)
    data=file.read(size)
    g.need(g.sha(data)==checksum.hex(),'Damaged restart metadata')
    meta=json.loads(data)
    file.seek(0)
    g.need(file.read(len(MAGIC))==MAGIC and meta['bytes']==offset-len(MAGIC),'Inconsistent frame size')
    return Body(file,meta['bytes']),meta


def personal(e):
    m=e.state.market
    return dict(history=[asdict(x) for x in e.history],revisions=e._desk_revisions,
                scalar={x.name:getattr(m,x.name) for x in fields(m)
                        if not isinstance(getattr(m,x.name),np.ndarray)},
                metrics={key:getattr(e,key) for key in r.METRICS})


def consumption(previous):
    x=np.ascontiguousarray(previous)
    g.need(x.shape==(100,) and x.dtype in (np.float32,np.float64)
           and np.isfinite(x).all() and x.min()>=0,'Invalid previous consumption')
    return dict(dtype=x.dtype.str,bits=x.tobytes().hex(),hash=g.sha(x))


def save(file,dev,e,previous):
    g.need(dev.at_boundary is e and dev.cycle==e.cycle==e.history[-1].cycle
           and e.cycle%money.WINDOW==0 and dev.pages.folds==money.WINDOW*int(dev.p)
           and dev.pages.seeded.get()[0] and np.all(dev.pages.finished.get()==1)
           and not dev.locks.get().any() and not file.tell(),'Open or misplaced boundary')
    r.validate_links(e.state.friend_id)
    dev.pages.bank.check()
    if file.write(MAGIC)!=len(MAGIC):
        raise OSError('Short write')
    sink=r.Stream(file)
    frame.send_base(e,dev,sink.send)
    base=file.tell()-len(MAGIC)
    counts,units=frame.export_history(dev,sink.send)
    meta=dict(format=1,cycle=e.cycle,width=dev.width,kernel=dev.fun.sha256,config=asdict(e.config),
              lag=consumption(previous),schema=r.layout(e,dev),counts=counts,recorded=units,
              base_bytes=base,bytes=file.tell()-len(MAGIC),sha256=sink.sha.hexdigest(),**personal(e))
    size=pack_end(file,meta)
    file.flush()
    os.fsync(file.fileno())
    return meta['sha256'],meta['bytes'],size


def restore(file,cp,base,code,config,width,signature):
    data,meta=unpack_end(file)
    g.need(meta['format']==1 and meta['width']==width and meta['kernel']==code['sha'] and
           meta['config']==json.loads(json.dumps(asdict(config))) and meta['sha256']==signature
           and meta['cycle']%money.WINDOW==0,'Incompatible frame')
    lag=meta['lag']
    g.need(lag['dtype'] in ('<f4','<f8'),'Bad lag format')
    previous=np.frombuffer(bytes.fromhex(lag['bits']),np.dtype(lag['dtype'])).copy()
    g.need(consumption(previous)==lag,'Damaged lag')
    e,dev=frame.read_body(cp,base,code,width,12,True,meta,config,r.Stream(data))
    for k,v in personal(e).items():
        g.need(json.loads(json.dumps(v,allow_nan=False))==meta[k],'Not restored: '+k)
    return e,dev,previous


def order(e,dev):
    ids,groups,_=dev.schedule(e)
    return dict(order=g.sha(ids),widths=g.sha(groups),count=len(groups))


def audit(cp,path,base,codec,code,module,quote,emit,transit,*,width):
    joint.probe.clear(cp)
    source=tower.read(path/'manifest.json')
    g.need(source['config']['population'] in (10000,20000) and source['cycle']%money.WINDOW==0,
           'Use a completed original 10k or 20k window')
    budget=joint.preflight(cp,source,width,2**21,True,shared=True,transit=True,guarded=True)
    results=dict(source=source['sha256'],day=source['cycle'],n=budget['n'],width=width)
    e,dev=frame.load(cp,base,codec,code,path,width,12,shared=True)
    args=(module,quote,emit,budget,True,True,1,transit,True)
    prior,previous=joint.run_windows(e,dev,*args)
    config=e.config
    schedule=order(e,dev)
    lag=g.sha(previous)
    # TemporaryFile owns the only body. There is no manifest in runs/.
    with tempfile.TemporaryFile(dir=tower.ROOT/'tmp') as file:
        start=perf_counter()
        signature,length,metadata=save(file,dev,e,previous)
        write=perf_counter()-start
        g.need(signature==prior[0]['unchanged']==frame.duplicate(e,dev),'Unexpected frame after close')
        del e,dev,previous
        joint.probe.clear(cp)
        released=cp.get_default_memory_pool().used_bytes()
        g.need(released<100_000_000,'Device copy retained across restart')
        start=perf_counter()
        e,dev,previous=restore(file,cp,base,code,config,width,signature)
        read=perf_counter()-start
        g.need(order(e,dev)==schedule and g.sha(previous)==lag,'Restart changed next opening')
    after,_=joint.run_windows(e,dev,*args,previous=previous)
    g.need(after[0]['days'][0]['schedule']==schedule['order'] and
           after[0]['days'][0]['groups']==schedule['count'] and after[0]['lag_hash']==lag and
           e.cycle==source['cycle']+2*money.WINDOW,'Restart shifted the calendar')
    results.update(signature=signature,body=length,footer=metadata,write=write,read=read,lag=lag,
                   next_calendar=schedule,released=released,windows=prior+after)
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths',type=Path,nargs='+')
    parser.add_argument('--width',type=int,choices=(1536,2048),default=1536)
    parser.add_argument('--out',required=True,type=Path)
    opt=parser.parse_args()
    if opt.out.exists() or len(opt.paths)>4 or shutil.disk_usage(tower.ROOT/'tmp').free<5_000_000_000:
        parser.error('Choose an unused output, up to 4 inputs and 5 GB of free storage')
    if os.name=='nt' and not ctypes.WinDLL('kernel32').SetPriorityClass(ctypes.c_void_p(-1),64):
        raise RuntimeError('Cannot lower priority')
    tower._worker_setup(8)
    with tower.worker_lock(tower.ROOT/'tmp'/'tower.lock'),tower.AwakeGuard():
        import cupy as cp

        base=day.Kernels(cp,8,True,True)
        codec=r.Archive(cp)
        code=frame.compile_stream(cp)
        module,ledger=joint.rt.compile_ledger(cp)
        quote,emit=joint.combine(cp,guarded=True)
        transit=joint.slip.compile_transit(cp)
        props=cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
        result=dict(schema=1,scope=__doc__,gpu=props['name'].decode(),priority=tower.priority(),
                    standard=base.sha256,script=tower.digest(Path(__file__)),stream=code['sha'],
                    transit=transit[2],ledger=ledger,quote=quote[1],emitter=emit[2],reader=emit[3],rows=[])
        for path in opt.paths:
            row=audit(cp,path,base,codec,code,module,quote,emit,transit,width=opt.width)
            result['rows'].append(row)
            print(row['n'],row['day'],row['body'],row['write'],row['read'],row['released'],flush=True)
        print(g.publish_local(opt.out,result))


if __name__=='__main__':
    main()

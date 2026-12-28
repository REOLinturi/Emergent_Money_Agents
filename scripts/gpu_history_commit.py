"""One-off, bounded Windows GPU/host commitment probe. No simulation or settings changes.

Only changes relative to the starting measurement are published.
"""
from __future__ import annotations

import argparse
import ctypes
import os
from pathlib import Path
import statistics

from scripts import gpu_exchange as g, gpu_history_start as opening
from scripts.parallel_lab import tower

BLOCK=256*1024**2


def observe(cp):
    cp.cuda.get_current_stream().synchronize()
    x=opening.peak_memory()
    y=tower.memory_windows()
    return dict(process_private=x['private'],resident=x['rss'],system_ram=y['available_ram'],
                system_commit=y['available_commit'],device_free=int(cp.cuda.runtime.memGetInfo()[0]))


def probe(cp,count):
    if not 1<=count<=8:
        raise ValueError('Refuse more than 2 GiB')
    sample=observe(cp)
    if min(sample[k] for k in ('system_ram','system_commit','device_free'))<count*BLOCK+3_000_000_000:
        raise MemoryError('Need more room for measurement')
    def snap(level):
        here=observe(cp)
        data={k:(here[k]-x)*(1 if k in ('process_private','resident') else -1)
              for k,x in sample.items()}
        return dict(requested=level*BLOCK,**data)
    result=[]
    blocks=[]
    try:
        # Use the runtime directly so retained entries in a Python memory
        # pool cannot be mistaken for a release failure.
        for i in range(count):
            if min(tower.memory_windows().values())<3_000_000_000+BLOCK:
                raise MemoryError('Unexpected pressure')
            p=cp.cuda.runtime.malloc(BLOCK)
            blocks.append(p)
            cp.cuda.runtime.memset(p,90,BLOCK)
            result.append(snap(i+1))
        while blocks:
            cp.cuda.runtime.free(blocks.pop())
            result.append(snap(len(blocks)))
        top=result[count-1]
        return dict(steps=result,ratios={k:top[k]/top['requested'] for k in sample})
    finally:
        while blocks:
            cp.cuda.runtime.free(blocks.pop())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--blocks',type=int,choices=range(1,9),default=8)
    parser.add_argument('--out',required=True,type=Path)
    opt=parser.parse_args()
    if os.name!='nt' or opt.out.exists():
        parser.error('Choose an unused output name on Windows')
    if not ctypes.WinDLL('kernel32').SetPriorityClass(ctypes.c_void_p(-1),64):
        raise RuntimeError('Cannot lower priority')
    with tower.worker_lock(tower.ROOT/'tmp'/'tower.lock'),tower.AwakeGuard():
        import cupy as cp

        props=cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
        probe(cp,1)
        rows=[probe(cp,opt.blocks) for _ in range(3)]
        mid={k:statistics.median(r['ratios'][k] for r in rows) for k in rows[0]['ratios']}
        data=dict(schema=1,scope=__doc__,gpu=props['name'].decode(),priority=tower.priority(),
                  script=tower.digest(Path(__file__)),rows=rows,median=mid)
        print(mid)
        print(g.publish_local(opt.out,data))


if __name__=='__main__':
    main()

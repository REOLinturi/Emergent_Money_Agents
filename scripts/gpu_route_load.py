"""Short load fixture, streamed 10-day money book, unmodified Both engine.

Replicated source people with rewired contacts; not a new independent
economy. A complete window includes the final accounting but no restore or
checkpoint costs. Does not authorize a new permanent population limit.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path

from scripts import gpu_route_live as live, gpu_route_tiles as rt, gpu_width_probe as probe
from scripts.parallel_lab import day, money_flow as money, resident, tower


def checked(meta, path, digest, source, emit=None):
    """Large loads require shadow validation of the very same input."""
    data = tower.read(path)
    entry = data['windows'][0]
    n = meta['config']['population']
    checks = entry['errors']
    if (entry.get('emitter'),entry.get('reader')) != (emit[2:] if emit else (None,None)):
        raise ValueError('Different emitter or reader')
    rows = [checks['positions'],*checks['routes'].values(),*checks['daily'].values()]
    if not (data['schema']==1 and data['source']==source and data['recorder']==digest
            and data['observer']==live.OBSERVER and data['kernel']==live.BASE
            and data['checkpoint']==meta['sha256'] and data['n']==n and data['through']==meta['cycle']
            and data['width']==512 and len(entry['days'])==money.WINDOW
            and entry['arm']=='check' and entry['sides']==[entry['settled']]*2
            and entry['settled']==sum(d['trades'] for d in entry['days'])>0
            and set(checks['routes'])==set(rt.ROUTES) and len(checks['daily'])==48
            and all(0<=a<1.e12 and 0<=b<=1 for a,b in rows)):
        raise ValueError('Run the same-tape check before increasing load')


def reservation(meta, free, copies, width, size, chunk, *, tickets=False, joint=False):
    n = meta['config']['population']*copies
    if not (2<=copies<=10 and n<=100000 and meta['pages']==8 and 512<=width<=4096
            and 512<=size<=4096 and 262144<=chunk<=2097152):
        raise ValueError('Unsafe fixture request')
    shape = rt.shape(n,size,n*1600)
    # Preserve the original slack outside the replaced hash and eight
    # local-ledger fields; count both receipt buffers and the full audit.
    extra = n*100*120+64_000_000+width*(40_000 if tickets else 1_080_000)+shape['ledger']+chunk*64
    if joint:
        from scripts import gpu_calendar_dag as dag
        if not tickets or shape['ledger']>width*81000*4:
            raise ValueError('Need enough quote scratch for one tile')
        extra += dag.budget(n,100)-shape['ledger']
    cost = probe.preflight(meta,free,width,False,copies)+extra
    if cost*1.1 + 1_000_000_000 > free:
        raise MemoryError(f'Need {cost*1.1 + 1_000_000_000:.0f} bytes, only {free} free')
    return cost


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint',type=Path)
    parser.add_argument('verified',type=Path)
    parser.add_argument('--copies',type=int,required=True)
    parser.add_argument('--tickets',action='store_true',help='Use the validated compact recording probe')
    parser.add_argument('--joint',action='store_true',help='Compare with the GPU calendar and quote reuse')
    parser.add_argument('--widths',type=int,nargs='+',default=[512])
    parser.add_argument('--tile',type=int,default=1000)
    parser.add_argument('--chunk',type=int,default=524288)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    if args.out.exists() or not 1<=len(args.widths)<=8 or (args.joint and
            (not args.tickets or len(args.widths)>4 or len(set(args.widths))!=1)):
        parser.error('Choose an unused path and 1-8 runs')
    if os.name=='nt' and not ctypes.WinDLL('kernel32').SetPriorityClass(ctypes.c_void_p(-1),64):
        raise RuntimeError('Cannot lower priority')
    tower._worker_setup(8)
    with tower.worker_lock(tower.ROOT/'tmp'/'tower.lock'),tower.AwakeGuard():
        import cupy as cp

        meta = tower.read(args.checkpoint/'manifest.json')
        n = meta['config']['population']*args.copies
        host = tower.memory_windows()
        needed = 4_000_000_000+n*(47_500+1600*rt.RECEIPT)
        if host and min(host.values()) < needed:
            raise MemoryError('Low available RAM')
        kernels = day.Kernels(cp,8,True,True)
        if kernels.sha256 != live.BASE:
            raise ValueError('Unknown simulator')
        codec = resident.Archive(cp)
        module, digest = rt.compile_ledger(cp)
        src = live.daily_only(money.SOURCE.read_text(encoding='utf-8'))
        source = hashlib.sha256(src.encode()).hexdigest()
        slim = day.precise(cp,src)
        emit = None
        if args.tickets:
            from scripts import gpu_cash_tickets
            emit = gpu_cash_tickets.compile_all(cp)
        checked(meta,args.verified,digest,source,emit)
        check = rt.edges(cp,module)
        props = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
        result = dict(scope=__doc__,schema=1, gpu=props['name'].decode(), priority=tower.priority(),
                      script=tower.digest(Path(__file__)), helper=tower.digest(Path(rt.__file__)),
                      driver=tower.digest(Path(live.__file__)), validation=tower.digest(args.verified),
                      source=source, recorder=digest, observer=live.OBSERVER, need_host=needed,
                      kernel=kernels.sha256, n=n, checkpoint=meta['sha256'], through=meta['cycle'],
                      seed=meta['config']['seed'], copies=args.copies,tile=args.tile,chunk=args.chunk,
                      checks=check,windows=[])
        plan = [(w,None) for w in args.widths]
        if args.joint:
            from scripts import gpu_calendar_dag as dag, gpu_packet_probe as packet

            comp = packet.build(cp,kernels,['original','joint'])
            probe.clear(cp)
            free = int(cp.cuda.runtime.memGetInfo()[0])
            nodes = meta['config']['population']
            audit_width = 1536
            need = rt.shape(nodes,args.tile,1)['ledger']
            if need > audit_width*81000*4:
                raise ValueError('Verification tile does not fit')
            required = (probe.preflight(meta,free,audit_width,True)+64_000_000+nodes*100*120+
                        args.tile*6400+args.chunk*64+audit_width*(40_000+81000*4+10100*8)+dag.budget(nodes,100))
            if required*1.1 + 1_000_000_000 > free:
                raise MemoryError('Insufficient memory for combined audit')
            audited = packet.Packet('joint',comp,True)
            result.update(audit=live.one(cp,codec,kernels,(module,slim),args,'check',
                          width=audit_width,emit=emit,trial=audited,reuse=True),
                          audit_width=audit_width,calendar=dag.kernel_digest(),audit_reserved=required)
            print('audited',result['audit']['checked'],flush=True)
            # Release the two oracle scratch arrays *before* timing.
            probe.clear(cp)
            held = int(cp.cuda.runtime.memGetInfo()[0])
            del audited
            probe.clear(cp)
            result['freed'] = int(cp.cuda.runtime.memGetInfo()[0])-held
            print('released',result['freed'],flush=True)
            plan = [(args.widths[0],packet.Packet(arm,comp,False)) for i,arm
                    in packet.rotation(('original','joint'),len(args.widths))]
        for width,trial in plan:
            probe.clear(cp)
            free = int(cp.cuda.runtime.memGetInfo()[0])
            cost = reservation(meta,free,args.copies,width,args.tile,args.chunk,tickets=args.tickets,joint=args.joint)
            row = live.one(cp,codec,kernels,(module,slim),args,'host',copies=args.copies,width=width,emit=emit,
                           trial=trial,reuse=args.joint)
            if result['windows'] and row['fixture']!=result['windows'][0]['fixture']:
                raise ValueError('Changed fixture')
            if args.joint and result['windows'] and (
                    row['days'][0]['schedule']!=result['windows'][0]['days'][0]['schedule']):
                raise ValueError('Different initial order')
            row.update(free=free,reserved=cost)
            result['windows'].append(row)
            print(n,width,row['device_observer'],row['settled'],round(row['elapsed'],4),flush=True)
        json.dumps(result,allow_nan=False)
        tower.save(args.out,result)


if __name__ == '__main__':
    main()

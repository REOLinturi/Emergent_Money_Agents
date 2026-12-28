"""A G42 inventory-only stress test using an archived G60 economy as input.

Re-colour the entire directed lift, not repeated base colours. Each owner
has individual mutable accounts. No G60 day, trend, or production timing.
Only summarized timings and same-pass accounting checks leave this process.
"""
from __future__ import annotations

import argparse
import ctypes
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from scripts import gpu_exchange as g, gpu_width_probe as probe, gpu_group_headroom as network
from scripts.parallel_lab import day, population, population_gpu as pg, resident, tower


def audit_plan(links, plan):
    n,k=links.shape
    widths=np.array(list(map(len,plan)),np.int32)
    g.need(k==100 and n>100 and len(widths)>0 and 0<=links.min() and links.max()<n,
           'Expected a full directed graph of 100 contacts per owner')
    # Check every edge, including those without a return nomination.
    overlap=network.overlap(links,plan)
    return dict(order=g.sha(np.concatenate(plan)),sizes=g.sha(widths),groups=len(widths),
                mean=overlap['mean'],maximum=overlap['peak'],shared=overlap['shared_address_share'],
                common=overlap['common_per_pair'],common_per_owner=overlap['common_per_owner'])


def archived(cp,path):
    meta=tower.read(path/'manifest.json')
    g.need(meta['config']['population']==10000 and meta['cycle']>=500 and meta['width']==512
           and meta['kernel']==g.KERNEL,'Requires a mature, original G60 10k archive')
    fun=day.Kernels(cp,8,True,True)
    e,dev=resident.Archive(cp).restore(path,fun)
    resident.full_for_test(e,dev)
    g.need(e.cycle==meta['cycle'] and e.state.friend_id.min()>=0,'Incomplete network')
    del dev
    return e,meta['sha256']


def compile_pair(cp):
    source=('#define LIFT_JOURNAL 1\n#define SHARED_COUNTER 1\n#define INVENTORY_PASS 1\n'
            +pg.VARIANTS['delta']+pg.KERNEL.read_text(encoding='utf-8')
            +'\n'+pg.ASSEMBLE.read_text(encoding='utf-8'))
    code=pg.precise(cp,source)
    return [code.get_function(k) for k in ('assemble','inventory')],g.sha(source.encode())


def summarized(result,repeats):
    proof=result['proofs']
    g.need(proof and all(row['oracle'] for row in proof),'No per-agent replay')
    keys=('seconds','sales','stale','total_attempts','max_attempts','posts','max_residual',
          'max_share','nonshoppers','sum_group_slowest')
    trials=[{k:x[k] for k in keys} for x in result['timings']]
    g.need(len(trials)==repeats and result['median']==median(t['seconds'] for t in trials)
           and all(0<=t['max_share']<=1 and 0<t['seconds']<np.inf and
                   0<t['sales']<=t['posts']<=2*t['sales'] and
                   t['sales']+t['stale']<=t['total_attempts'] for t in trials),'Invalid timing')
    return dict(repeats=trials,seconds=result['median'],allocated=result['allocated'],
                verified_groups=len(proof),verified_buyers=sum(r['buyers'] for r in proof),
                verified_sales=sum(r['sales'] for r in proof),
                checked_sales=result['checked']['sales'])


def benchmark(cp,e,work,copies,width,kernels,opt):
    # Rebuild and verify the graph independently of the timed calls.
    tick=perf_counter()
    links,back=population.lift(e.state.friend_id,copies,opt.seed)
    build=perf_counter()-tick
    start=perf_counter()
    plan,graph=population.fast_batches(links,opt.seed+1,width)
    calendar=perf_counter()-start
    stats=audit_plan(links,plan)
    g.need(graph['mean_friends']==100 and stats['maximum']<=width,'Wrong contact budget')
    print(len(links),width,stats['groups'],'groups',flush=True)
    probe.clear(cp)
    trial=pg.repeated(cp,e,work,copies,links,back,plan,opt.capacity,kernels,opt.repeats,
                      exhaustive=1,journal=opt.journal)
    return dict(n=len(links),copies=copies,width=width,links=g.sha(links),back=g.sha(back),
                unreturned=int(np.count_nonzero(back<0)),build=build,calendar=calendar,
                **stats,**summarized(trial,opt.repeats))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint',type=Path)
    parser.add_argument('--widths',type=int,nargs='+',default=[512,4096])
    parser.add_argument('--copies',type=int,nargs='+',default=[10,100])
    parser.add_argument('--seed',type=int,default=2281)
    parser.add_argument('--capacity',type=int,default=3072)
    parser.add_argument('--journal',type=int,default=128)
    parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--out',type=Path,required=True)
    opt=parser.parse_args()
    if (opt.out.exists() or not 1<=opt.repeats<=5 or not 128<=opt.journal<=256
            or not 2048<=opt.capacity<=8192 or not 1<=len(opt.widths)<=6 or
            not 1<=len(opt.copies)<=5 or not all(1<=x<=100 for x in opt.copies)
            or not all(256<=w<=4096 for w in opt.widths)):
        parser.error('Choose bounded trials and an unused output name')
    if os.name=='nt' and not ctypes.WinDLL('kernel32').SetPriorityClass(ctypes.c_void_p(-1),64):
        raise RuntimeError('Cannot lower priority')
    tower._worker_setup(8)
    with tower.worker_lock(tower.ROOT/'tmp'/'tower.lock'),tower.AwakeGuard():
        import cupy as cp

        host=tower.memory_windows()
        if host and min(host.values())<8_000_000_000+max(opt.copies)*100_000_000:
            raise MemoryError('Insufficient RAM or commitment headroom')
        e,state=archived(cp,opt.checkpoint)
        kernels,digest=compile_pair(cp)
        work=pg.inputs(e)
        source=g.sha(work)
        result=dict(schema=1,scope=__doc__,gpu=cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)['name'].decode(),
                    priority=tower.priority(),seed=opt.seed,simulation_seed=e.config.seed,
                    archive=state,kernel=digest,terms=source,stock=g.sha(e.state.stock),day=e.cycle,
                    script=tower.digest(Path(__file__)),executor=tower.digest(Path(pg.__file__)),
                    journal=opt.journal,capacity=opt.capacity,rows=[])
        for i,width in enumerate(opt.widths):
            for copies in opt.copies[::1 if i%2==0 else -1]:
                row=benchmark(cp,e,work,copies,width,kernels,opt)
                g.need(g.sha(work)==source and g.sha(e.state.stock)==result['stock'],'Input mutation')
                for other in result['rows']:
                    if row['n']==other['n']:
                        g.need(all(row[k]==other[k] for k in ('links','back','unreturned')),
                               'Not the same directed topology')
                        if row['width']==other['width']:
                            g.need(row['order']==other['order'] and row['sizes']==other['sizes'],
                                   'Different group schedule')
                result['rows'].append(row)
                print(row['n'],width,round(row['seconds'],4),row['allocated'],flush=True)
        print(g.publish_local(opt.out,result))


if __name__=='__main__':
    main()

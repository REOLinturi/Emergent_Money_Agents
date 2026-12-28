"""Laboratory G60 packet A/B. No change to the running engine or saved days.

Reassemble every owner twice. Passive partners cannot be visiting owners in the
same group. Their wallet and the owner's count of sales to them can change;
frozen private quotes, prices, limits, needs, roles and links cannot. Rebuild
the whole packet with the original kernel as an oracle *on this same path* in
audit mode. Time only after that check and without oracle work.
"""
from __future__ import annotations

import argparse
from copy import copy
import ctypes
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from scripts import gpu_width_probe as probe
from scripts import gpu_calendar_dag as dag
from scripts.parallel_lab import day, money_flow, resident, resident_trial, tower

ARMS = ('original', 'inplace', 'refresh', 'counts', 'quotes', 'calendar', 'joint')
CALENDAR = ('calendar', 'joint')
COPY = '            m.other(s,g)=opening[off+(s+1)*n+g];'
ENTRY = '    const float* z=cells+Address(p)*MEMORY0*n+g;'
COUNTS = '        float initial,int inventory_stage,float* out,double* image,'


def once(source, before, after):
    if source.count(before) != 1:
        raise ValueError('Unrecognised G60 source: ' + before)
    return source.replace(before, after)


def variant(source, arm):
    if arm not in ARMS:
        raise ValueError('Unknown experiment')
    arm = {'calendar': 'original', 'joint': 'quotes'}.get(arm, arm)
    if arm == 'original':
        return source
    # In this build, the two non-restrict pointers reference the same
    # private opening. Each owner has an independent image of shared peers.
    code = source if arm == 'quotes' else once(source, COPY, '            // Packet image is the working copy.')
    if arm in ('refresh', 'counts', 'quotes'):
        incremented = 'BOOK_STATE.get(a*k+s,n,n+g)'
        if arm == 'counts':
            code = once(code, COUNTS, COUNTS + ' const float* after_direct,')
            incremented = 'after_direct[(i*k+s)*n+g]'
        code = once(code, ENTRY, '''    if(inventory_stage && s>=0) {
        b[g]=bank[p*n+g];
        d[7*n+g]=''' + incremented + ''';
        return;
    }
''' + ENTRY)
    return code


def build(cp, kernels, arms):
    src = day.program(8, True, True)
    if kernels.sha256 != hashlib.sha256(src.encode()).hexdigest():
        raise ValueError('Use G60 with dated counts and full precision')
    result = {}
    for arm in arms:
        code = variant(src, arm)
        if arm in ('original', 'calendar'):
            result[arm] = kernels
            continue
        temp = copy(kernels)
        temp.module = day.precise(cp, code)
        temp.sha256 = hashlib.sha256(code.encode()).hexdigest()
        temp.packet = temp.module.get_function('packet')
        temp.inventory = temp.module.get_function('inventory')
        result[arm] = temp
    return result


class Packet:
    def __init__(self, arm, compiled, audit):
        self.arm, self.kernels, self.audit = arm, compiled[arm], audit
        self.pending = None
        self.checked = [0, 0]
        self.checked_groups = [0, 0]
        self.saved = 0
        self.schedule = None

    def bind(self, dev):
        if (dev.recognise or dev.trace_limit or not dev.both or not dev.fast_schedule
                or int(dev.k) != 100 or int(dev.g) != 100 or not dev.fun.dated or dev.fun.half
                or dev.local.shape != dev.image.shape or dev.local.dtype != np.float64):
            raise ValueError('Wrong packet layout or calendar')
        self.dev = dev
        self.standard = dev.fun
        if self.arm not in ('original', 'quotes', *CALENDAR):
            self.saved = int(dev.local.nbytes)
            dev.local = dev.image
        dev.fun = copy(self.kernels)
        if self.audit:
            self.info = dev.cp.empty_like(dev.info)
            self.image = dev.cp.empty_like(dev.image)
        if self.audit or self.arm == 'counts':
            dev.fun.packet = self.packet
        dev.cp.get_default_memory_pool().free_all_blocks()
        if self.arm in CALENDAR:
            self.schedule = dag.Schedule(dev, self.audit)

    def packet(self, grid, threads, args):
        n = grid[0]
        ids, stage, info, image = args[2], int(args[10]), args[11], args[12]
        if (grid != (len(ids), 101) or threads != (128,) or info is not self.dev.info
                or image is not self.dev.image or stage not in (0, 1)
                or (stage == 0 and self.pending is not None)
                or (stage == 1 and self.pending is not ids)):
            raise ValueError('Missing fresh first packet or changed group')
        self.pending = ids if not stage else None
        values = args
        if self.arm == 'counts':
            values = (*args[:13], self.dev.evidence, *args[13:])
        self.kernels.packet(grid, threads, values)
        if self.audit:
            self.standard.packet(grid, threads, (*args[:11], self.info, self.image, *args[13:]))
            for actual, expected, bits in ((info, self.info, np.uint32), (image, self.image, np.uint64)):
                different = actual[:n].view(bits) != expected[:n].view(bits)
                if different.any().item():
                    index = tuple(int(z[0]) for z in different.nonzero())
                    raise AssertionError((self.arm, self.dev.cycle, stage, index, bits.__name__,
                                          float(actual[index]), float(expected[index])))
            self.checked[stage] += n
            self.checked_groups[stage] += 1

    def close(self):
        if self.pending is not None:
            raise ValueError('Unpaired stages')
        if self.schedule:
            self.schedule.close()
            if self.schedule.fallback:
                raise ValueError('Do not time a mixed fallback as GPU calendar')
        self.dev.fun = self.standard
        self.dev = None

    def verification(self, count):
        if not self.audit or self.checked != [count, count] or self.checked_groups[0] != self.checked_groups[1]:
            raise AssertionError('Incomplete packet audit')
        if self.schedule and self.schedule.checks != 1:
            raise AssertionError('Missing calendar audit')
        return dict(owners=self.checked, groups=self.checked_groups, calendar=bool(self.schedule),
                    typed_fields_per_packet=91100, mismatches=0)


def serial(cp, kernels, compiled, days, seed):
    config = day.scaled_config(seed, 'retail', 128, 100, 100)
    output = {}
    for arm in compiled:
        e = resident.fresh(config)
        dev = day.Day(cp, kernels, e, width=1, both=True, fast_schedule=True, device_report=True)
        trial = Packet(arm, compiled, audit=False)
        trial.bind(dev)
        accepted = directed = 0
        for _ in range(days):
            _, info = dev.step(e, full=False)
            accepted += info['accepted']
            directed += info['directed_trades']
        resident.full_for_test(e, dev)
        trial.close()
        if arm == 'original':
            control = e
        fields = resident_trial.audit(control, e)
        output[arm] = dict(fields=fields, accepted=accepted, directed=directed, days=days, seed=seed)
        del dev
    return output


def rotation(arms, repeats):
    if (repeats < 1 or len(arms) < 2 or len(set(arms)) != len(arms)
            or arms[0] != 'original' or not set(arms) <= set(ARMS)):
        raise ValueError('Start with original, use distinct named variants and positive repeats')
    for block, idx in probe.order(list(range(2, 2+len(arms))), repeats):
        yield block, arms[idx-2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoints', nargs='+', type=Path)
    parser.add_argument('--width', type=int, default=512)
    parser.add_argument('--arms', choices=ARMS, nargs='+', default=ARMS[:4])
    parser.add_argument('--days', type=int, default=2)
    parser.add_argument('--repeats', type=int, default=2)
    parser.add_argument('--money', action='store_true')
    parser.add_argument('--profile', action='store_true')
    parser.add_argument('--copies', type=int, default=1)
    parser.add_argument('--serial', action='store_true', help='Also verify 105 full serial days per variant')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.serial and set(args.arms).intersection(CALENDAR):
        parser.error('A one-owner serial day has no grouped calendar')
    plan = list(rotation(args.arms, args.repeats))
    if (args.out.exists() or not 1 <= args.days <= 10 or not 2 <= args.width <= 4096 or
            len(plan) * len(args.checkpoints) * args.days > 200):
        parser.error('Choose an unused path and a short comparison of <= 200 measured days')
    if os.name == 'nt' and not ctypes.WinDLL('kernel32').SetPriorityClass(ctypes.c_void_p(-1), 64):
        raise RuntimeError('Cannot lower priority')
    tower._worker_setup(8)
    priority = tower.priority()
    with tower.worker_lock(tower.ROOT / 'tmp' / 'tower.lock'), tower.AwakeGuard():
        import cupy as cp

        props = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
        kernels = day.Kernels(cp, 8, True, True)
        compiled = build(cp, kernels, args.arms)
        codec = resident.Archive(cp)
        data = dict(scope=__doc__, script=tower.digest(Path(__file__)), schema=1,
                    harness=tower.digest(Path(probe.__file__)), priority=priority, money=args.money,
                    kernels={a: x.sha256 for a, x in compiled.items()},
                    gpu=props['name'].decode(), sm=int(props['multiProcessorCount']),
                    days=args.days, repeats=args.repeats, panels=[], completed=False, profile=args.profile)
        if args.money:
            data['observer'] = tower.digest(money_flow.SOURCE)
        if set(args.arms).intersection(CALENDAR):
            data.update(calendar=dag.kernel_digest(), scheduler=tower.digest(Path(dag.__file__)))
        if args.serial:
            data['serial'] = serial(cp, kernels, compiled, 105, 2161)
            print('Serial', data['serial'], flush=True)
            tower.save(args.out, data)
        for folder in args.checkpoints:
            probe.clear(cp)
            meta = tower.read(folder / 'manifest.json')
            free = cp.cuda.runtime.memGetInfo()[0]
            reserved = probe.preflight(meta, free, args.width, args.money, args.copies)
            # Oracle scratch plus comparison work. The original image is
            # allocated before binding the replacement in this harness.
            reserved += args.width * 600_000
            if 'calendar' in data:
                reserved += dag.budget(meta['config']['population'] * args.copies, 100)
            if free < reserved * 1.1 + 1_000_000_000:
                raise MemoryError('Insufficient memory including verification')
            pop = meta['config']['population'] * args.copies
            panel = dict(through=meta['cycle'], population=pop, width=args.width, copies=args.copies,
                         seed=meta['config']['seed'], checkpoint=meta['sha256'],
                         budget=reserved, free=int(free), runs=[], checks={})
            data['panels'].append(panel)
            # One audited day for each variant at each opening, never timed.
            schedule = None
            for arm in args.arms:
                trial = Packet(arm, compiled, audit=True)
                rows = probe.sample(cp, kernels, codec, folder, args.width, 1, args.money,
                                    args.copies, panel, args.profile, trial=trial)
                if schedule is None:
                    schedule = rows[0]['schedule']
                if schedule != rows[0]['schedule']:
                    raise AssertionError('The same first-day schedule is required')
                panel['checks'][arm] = dict(**trial.verification(pop), saved_scratch=trial.saved,
                                            accepted=rows[0]['accepted'], schedule=schedule)
                print(meta['cycle'], arm, 'bit checks OK', trial.checked, flush=True)
            for block, arm in plan:
                trial = Packet(arm, compiled, audit=False)
                rows = probe.sample(cp, kernels, codec, folder, args.width, args.days, args.money,
                                    args.copies, panel, args.profile, trial=trial)
                if rows[0]['schedule'] != schedule:
                    raise AssertionError('The same first-day schedule is required')
                panel['runs'].append(dict(block=block, arm=arm, clocks=rows))
                tower.save(args.out, data)
                print(meta['cycle'], block, arm, round(np.mean([x['wall'] for x in rows]), 4), flush=True)
        data['completed'] = True
        tower.save(args.out, data)


if __name__ == '__main__':
    main()

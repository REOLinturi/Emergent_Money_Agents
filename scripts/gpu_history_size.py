"""Bit-exact directed history sizing from completed G60 states, not a simulator.

A 16-bit word for a frequent f32 pattern, two words for a literal, a
second mask to distinguish them. Receipt counts stay separate. No rounding,
shared experience or change in actual address-book capacity is implied.
"""
from __future__ import annotations

import argparse
import ctypes
import os
from pathlib import Path

import numpy as np

from scripts import gpu_exchange as g
from scripts.parallel_lab import resident, tower


def palette():
    """Fixed recurrence signatures. No estimates from agents or saved states."""
    with np.errstate(under='ignore'):
        v = np.arange(1,17, dtype=np.float32)
        d = np.float32(.8)
        singles = np.empty((512, len(v)), np.float32)
        for row in singles:
            row[:] = v
            v *= d
        # First and second receipts may each be a short burst. Use exactly
        # the original repeated f32 additions, not one addition of the total.
        buffer = [np.zeros(1, np.float32), singles.ravel()]
        for i,j,dt,ages in [(1,1,80,480),(2,1,24,320),(1,2,24,320),(2,2,16,128)]:
            v = singles[:dt,i-1].copy()
            for _ in range(j):
                v += np.float32(1)
            use = np.empty((ages,dt), np.float32)
            for row in use:
                row[:] = v
                v *= d
            buffer.append(use.ravel())
    bits = np.unique(np.concatenate(buffer).view(np.uint32))
    g.need(len(bits) <= 65536, 'Code length overflow')
    return bits


def encode(table, bits):
    """Literal flag has a separate bit: even 0xffff remains unambiguous."""
    idx = np.searchsorted(table, bits)
    literal = table[np.minimum(idx, len(table)-1)] != bits
    start = np.arange(len(bits), dtype=np.int32)
    if len(bits):
        start[1:] += np.cumsum(literal[:-1],dtype=np.int32)
    out = np.empty(len(bits)+int(literal.sum()),np.uint16)
    out[start] = np.where(literal, bits, idx).astype(np.uint16)
    out[start[literal]+1] = (bits[literal] >> 16).astype(np.uint16)
    return out, np.packbits(literal, bitorder='little')


def decode(table, words, flags, n):
    g.need(0 <= n < 2**30 and len(flags)==(n+7)//8, 'Wrong flag count')
    bits = np.unpackbits(flags,bitorder='little')
    g.need(not bits[n:].any() and len(words)==n+int(bits.sum()), 'Bad literal data')
    literal = bits[:n].astype(bool)
    start = np.cumsum(1+bits[:n],dtype=np.int32) - (1+bits[:n])
    row = words[start].astype(np.uint32)
    row[literal] |= words[start[literal]+1].astype(np.uint32) << 16
    g.need(not np.any(row[~literal] >= len(table)), 'Index outside table')
    row[~literal] = table[row[~literal]]
    return row, literal


def blocks(path, doc):
    """Verify the complete archived frame, including the non-history state."""
    cfg = doc['config']
    n = g.integer(cfg['population'],103,100_000)
    settings = ('acquaintances','active_acquaintances','goods','activity_discount')
    body = path/'body.bin'
    g.need(doc['manifest_sha256']==resident.fingerprint(doc) and doc['version']==1 and
           doc['kernel']==g.KERNEL and doc['mode']=='Both' and doc['block']==resident.BLOCK and
           [cfg[k] for k in settings]==[100,100,100,.8] and 0<doc['base_bytes']<doc['bytes']
           and body.stat().st_size==doc['bytes'], 'Not a supported G60 state')
    used = total = changed = exceptional = 0
    with body.open('rb') as f:
        reader = resident.Stream(f)
        step = 1 << 22
        for i in range(0,doc['base_bytes'],step):
            reader.get(min(step,doc['base_bytes']-i),np.uint8)
        for group in resident.blocks(n):
            size = group.stop-group.start
            mask = reader.get((size*100,7),np.uint32)
            ptr = resident.prefix(mask)
            length = int(ptr[-1])
            values = reader.get(length,np.float32)
            g.need(np.isfinite(values).all() and not np.any(values<0), 'Invalid trade history')
            delta = resident.read_deltas(reader,length)
            total += length
            used += int(((np.diff(ptr)+15)//16).sum())
            changed += int(np.count_nonzero(delta))
            exceptional += int(np.count_nonzero(delta>=224))
            yield mask,ptr,values.view(np.uint32),delta
        g.need(f.tell()==doc['bytes'] and reader.sha.hexdigest()==doc['sha256']
               and used==doc['recorded'] and doc['counts']==dict(
                   cells=total, changed=changed, exceptional=exceptional), 'Bad frame or totals')


def segmented(ptr, mask):
    """Count even consecutive empty address books."""
    pref = np.empty(len(mask)+1,np.int32)
    pref[0] = 0
    np.cumsum(mask, out=pref[1:], dtype=np.int32)
    return np.diff(pref[ptr])


def stats(a):
    t = np.quantile(a,[.5,.9,.99,.999,1.],method='higher')
    return dict(mean=float(np.mean(a)), total=int(a.sum()), p50=int(t[0]), p90=int(t[1]),
                p99=int(t[2]), p999=int(t[3]), maximum=int(t[4]))


def measure(path, table):
    doc = tower.read(path/'manifest.json')
    cfg = doc['config']
    n = cfg['population']
    entries = []
    packed_bytes = padded = old = fixed = lt = max_delta = 0
    for mask,ptr,bits,delta in blocks(path,doc):
        words,flags = encode(table, bits)
        restored,literal = decode(table,words,flags,len(bits))
        g.need(np.array_equal(restored,bits), 'History lost a bit')
        values = bits.view(np.float32)
        with np.errstate(under='ignore'):
            fixed += int(np.count_nonzero(values*np.float32(.8)==values))
            lt += int(np.count_nonzero(values<np.float32(1.e-6)))
        width = np.diff(ptr) + segmented(ptr,literal)
        old += mask.nbytes+bits.nbytes
        packed_bytes += mask.nbytes+words.nbytes+flags.nbytes
        # A hypothetical GPU block has two random access masks, a u16
        # word offset per address, one u64 base per owner, no page slack.
        padded += mask.nbytes*2+words.nbytes+2*len(width)+8*(len(width)//100)
        counts = segmented(ptr[::100],delta!=0)
        high = segmented(ptr[::100],delta>=3)
        many = segmented(ptr[::100],delta>=15)
        max_delta = max(max_delta,int(np.max(delta,initial=0)))
        entries.append(np.stack([np.diff(ptr[::100]),width.reshape(-1,100).sum(1),
                                 counts,high,many],axis=1))
    cells,units,deltas,high,many = np.concatenate(entries).T
    g.need(len(cells)==n and np.all(units<=40000), 'Invalid per-person offsets')
    changed = int(deltas.sum())
    record = (doc['bytes']-doc['base_bytes'])-old
    g.need(changed==doc['counts']['changed'] and record>=0, 'Invalid delta bytes')
    return dict(n=n, seed=cfg['seed'], day=doc['cycle'], state=doc['sha256'],
                stored=doc['recorded'], cells=stats(cells), words=stats(units),
                fixed=fixed, below=lt, literal=int(units.sum()-cells.sum()),
                changed=stats(deltas), at_least_3=stats(high), at_least_15=stats(many),
                peak_delta=max_delta, old_file=old+record, coded_file=packed_bytes+record,
                indexed_read_only=padded)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths',nargs='+',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    opt = parser.parse_args()
    if os.name=='nt' and not ctypes.WinDLL('kernel32').SetPriorityClass(ctypes.c_void_p(-1),64):
        raise RuntimeError('Cannot lower priority')
    with tower.worker_lock(tower.ROOT/'tmp'/'tower.lock'),tower.AwakeGuard():
        table = palette()
        rows = []
        for path in opt.paths:
            row = measure(path,table)
            rows.append(row)
            print(row['n'],row['seed'],row['day'],round(row['literal']/row['cells']['total'],4),
                  row['words']['maximum'],row['changed']['maximum'],flush=True)
        g.need(len({r['state'] for r in rows})==len(rows),'Duplicate checkpoint')
        print(g.publish_local(opt.out,dict(scope=__doc__,schema=1,kernel=g.KERNEL,
                                         codes=len(table),palette_sha256=g.sha(table.tobytes()),rows=rows)))


if __name__ == '__main__':
    main()

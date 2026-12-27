"""Audit 100x100 graph structure and lossless size of physical checkpoint state.

Pack one bit per contact-good cell plus all non-default values, and an
int64 prefix per 32 contacts for bounded random access. Use a single default
bit pattern per table. This is a size test; mutation and device storage
would also need scratch space and a sparse delta/compaction scheme.
"""
import argparse
import hashlib
from pathlib import Path
import zipfile

import numpy as np

from emergent_money.long_run import _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.benchmark_price_search import priority
from scripts.parallel_lab.population import reverse_slots

SIZES = (10_000,20_000,50_000,100_000,1_000_000)
PAGES = 32
HISTORIES = ("friend_purchased","friend_sold","transparency")


def graph_stats(links):
    back = reverse_slots(links)
    n, k = links.shape
    if n < 2:
        raise ValueError("Need at least two individuals")
    present = links >= 0
    received = np.bincount(links[present],minlength=n)
    ties = int(received.sum())
    pairs = int(np.sum(received*(received-1)))
    # E[common out-neighbours] over uniformly chosen distinct active owners.
    collision = pairs/(n*(n-1))
    independent = ties/n * (ties/n) * (n-2) / ((n-1)*(n-1))
    stats = dict(population=n,out_slots=k,directed_arcs=ties,
                 one_way=int(np.sum(present & (back<0))),
                 mutual_pairs=int(np.sum(back>=0)//2),
                 no_incoming=int(np.sum(received==0)),
                 max_incoming=int(received.max()),
                 p50_p95_p99_incoming=np.percentile(received,[50,95,99]).tolist(),
                 avg_overlap=collision,uniform_overlap=independent,
                 contact_hhi=float(np.sum(received.astype(float)**2)/max(1,ties**2)),
                 overlap_vs_uniform=collision/independent if independent else None,
                 top_one_pct_share=float(np.sort(received)[-max(n//100,1):].sum()/max(1,ties)))
    if stats['one_way']+2*stats['mutual_pairs']!=ties:
        raise ValueError("Unaccounted directed arcs")
    return stats


def roundtrip(raw, default):
    if raw.ndim!=3 or raw.dtype!=np.float32 or not raw.size or not raw.flags.c_contiguous:
        raise ValueError("Expect contiguous 3D float32")
    data = raw.view(np.uint32).reshape(-1,raw.shape[-1])
    width = data.shape[-1]
    changed = nonzero = blocks = size = 0
    maxima = []
    check = hashlib.sha256()
    for lo in range(0,len(data),128*PAGES):
        chunk = data[lo:lo+128*PAGES]
        mask = chunk != default
        packed = np.packbits(mask.ravel())
        values = chunk[mask]
        counts = np.add.reduceat(mask.sum(1,dtype=np.int64),np.arange(0,len(chunk),PAGES))
        offsets = np.r_[np.int64(0),counts.cumsum()]
        restored = np.unpackbits(packed,count=chunk.size).astype(bool)
        restored_values = np.full(chunk.size,default,dtype=np.uint32)
        restored_values[restored] = values
        # Independently decode the last page, checking the byte offset.
        begin = (len(counts)-1)*PAGES*width
        last = np.unpackbits(packed[begin//8:],count=chunk.size-begin).astype(bool)
        original = chunk.ravel()[begin:]
        if (not np.array_equal(original[last],values[offsets[-2]:offsets[-1]]) or
                not np.array_equal(chunk.ravel(),restored_values)):
            raise ValueError("Mask changed the stored bits")
        check.update(restored_values)
        changed += len(values)
        nonzero += int(np.count_nonzero(chunk))
        size += packed.nbytes + values.nbytes + counts.nbytes
        blocks += len(counts)
        maxima.append(int(counts.max()))
    return dict(default_bits=int(default),raw=raw.nbytes,nonzero_bits=nonzero/raw.size,
                changed_fraction=changed/raw.size,values=changed,stored=int(size+8+4),
                pages=blocks,peak_edits_per_page=max(maxima),verified_sha256=check.hexdigest())


def header_sizes(file):
    sizes = {}
    with zipfile.ZipFile(file) as z:
        for name in z.namelist():
            if not name.startswith("state__") or not name.endswith(".npy"):
                raise ValueError("Unexpected checkpoint entry")
            with z.open(name) as f:
                if np.lib.format.read_magic(f)!=(1,0):
                    raise ValueError("Expected NPY v1")
                shape,order,dt = np.lib.format.read_array_header_1_0(f)
                if dt.hasobject or order:
                    raise ValueError("Unexpected array")
                sizes[name[7:-4]] = int(np.prod(shape))*dt.itemsize
    return sizes


def audit(path):
    file = path/"checkpoint_latest.npz"
    sizes = header_sizes(file)
    tests = {}
    with np.load(file,allow_pickle=False) as z:
        graph = graph_stats(z["state__friend_id"])
        n = graph["population"]
        if graph["out_slots"]!=100 or z["state__stock"].shape!=(n,100):
            raise ValueError("Only 100 goods and 100 contacts")
        for key in HISTORIES:
            table = z["state__"+key]
            if table.shape!=(n,100,100):
                raise ValueError("Unexpected table")
            # Pick the most frequent *exact* 32-bit pattern on a fixed sample.
            sample = table.view(np.uint32).ravel()[::97]
            patterns,freq = np.unique(sample,return_counts=True)
            selected = patterns[np.argmax(freq)]
            test = roundtrip(table,selected)
            test["default_value"] = float(selected.view(np.float32))
            test["used"] = min(test["raw"],test["stored"])
            tests[key] = test
            del table
    market = sum(v for k,v in sizes.items() if k.startswith("market__"))
    raw = sum(sizes.values())-market
    regular = raw-sum(t["raw"] for t in tests.values())
    if raw%n or regular%n:
        raise ValueError("Unexpected allocation per owner")
    rows = []
    for scale in SIZES:
        dense = scale*(raw//n)+market
        sizes_at_scale = {}
        for key,test in tests.items():
            vals = round(scale*(test["values"]/n))
            enc = 12+scale*100*100//8+8*((scale*100+PAGES-1)//PAGES)+vals*4
            sizes_at_scale[key] = min(scale*100*100*4,enc)
        rows.append(dict(population=scale,dense=dense,by_table=sizes_at_scale,
                         compressed=scale*(regular//n)+market+sum(sizes_at_scale.values()),
                         dense_written_600=dense*600,other=scale*(regular//n)+market))
    return dict(path=str(path),source=digest(file),checkpoint_bytes=file.stat().st_size,
                tables=len(sizes),per_owner=raw//n,market=market,other_per_owner=regular//n,
                graph=graph,checks=tests,scales=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints",nargs="+",type=Path,required=True)
    parser.add_argument("--out",required=True,type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a new report")
    report = dict(scope=__doc__,priority=priority(),script=digest(Path(__file__)),rows=[])
    with AwakeGuard():
        for path in args.checkpoints:
            row = audit(path)
            report["rows"].append(row)
            print(path,row["scales"][-1]["compressed"],row["graph"]["one_way"],flush=True)
            _atomic_write_json(args.out,report)


if __name__=="__main__":
    main()

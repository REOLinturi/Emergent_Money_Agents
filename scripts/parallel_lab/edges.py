"""Optional CUDA checks for the non-production quote compressors; no timings."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from emergent_money.long_run import _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.benchmark_price_search import priority
from scripts.parallel_lab.device import workspace, start_book, publish
from scripts.parallel_lab.replay import SOURCE, OPTIONS


def bits(x):
    return np.asarray(x, dtype=np.float32).view(np.uint32)


def oracle(mine, peer, clarity, outgoing, y):
    # The expression and rounding points are those of a single live price.
    y_bid = peer[y, 1]
    eps = np.float32(1e-6)
    bid = np.minimum(mine[:, 1], mine[:, 2])
    gain = (y_bid / np.maximum(peer[:, 2], eps)) * clarity
    gain -= mine[y, 2] / np.maximum(bid * outgoing[y], eps)
    positive = gain > 0
    positive[y] = False
    return np.packbits(np.pad(positive, (0, 128-len(positive))), bitorder="little").view("<u8")


def edge(n, resident, overflow=False):
    """First slot re-acquired by the original peer; second slot is unchanged."""
    rng = np.random.default_rng(42 + n)
    k, agents = 3, 5
    prices = rng.uniform(.1, 5, (agents,n,3)).astype(np.float32)
    prices[:, :, 0] = 1
    # Appending exactly equal prices and neighbours on both sides of zero.
    prices[0, :, 1:] = 1
    prices[2, :, 1:] = 1
    prices[3, :, 1:] = 1
    prices[2, 0, 1] = np.float32(2)
    if n > 3:
        prices[3, 1, 1] = np.nextafter(np.float32(1), np.float32(0))
        prices[3, 2, 1] = np.nextafter(np.float32(1), np.float32(2))
    peers = np.full((agents,k), -1, np.int32)
    peers[:2] = [[2,3,-1], [3,4,0]]
    start = peers.copy()
    start[1, 1] = 2
    clarity = rng.uniform(.2, 1, (agents,k,n)).astype(np.float32)
    clarity[0] = 1
    outgoing = rng.uniform(.2, 1, (2,k,n)).astype(np.float32)
    outgoing[0] = 1
    initial = np.float32(.25)
    cap = 1 if overflow else n*k
    handle = workspace(n,k,2,cap,True,0,True,True,True,resident,2)
    snap = start_book(start, clarity) if resident else None
    original = prices.copy()
    original[3, :, 1] = .125
    book = publish(None, 0, bits(original).reshape(-1))
    handle.prices[:3*n] = bits(prices[3]).reshape(-1)
    expected = []
    different_without_reset = 0
    handle.upload.fill(0)
    for a, row in enumerate(handle.upload.reshape(2,-1)):
        row[:2] = a, bits(initial).item()
        q = row[10+8*k:]
        expected.append([])
        for s, p in enumerate(peers[a]):
            if p < 0:
                row[11+s*8] = np.uint32(0xffffffff)
                continue
            reset = s == 0
            raw = (np.full(n, initial, dtype=np.float32) if reset or start[a,s]!=p
                   else clarity[a,s])
            if not resident:
                q[s*n:(s+1)*n] = bits(raw)
            gate = row[10+s*8:18+s*8]
            gate[:3] = len(expected[-1]), p, reset
            for y in range(n):
                if s and y%3 == 1 and y+1<n:
                    continue
                gate[4+y//32] |= np.uint32(1 << (y%32))
                offset = len(expected[-1])
                if offset < cap:
                    q[(0 if resident else n*k)+offset] = bits(outgoing[a,s,y])
                pair = oracle(prices[a],prices[p],raw,outgoing[a,s],y)
                if reset and start[a,s]==p:
                    old = oracle(prices[a],prices[p],clarity[a,s],outgoing[a,s],y)
                    different_without_reset += int(np.any(old!=pair))
                expected[-1].append(pair)
    if n>1 and not different_without_reset:
        raise AssertionError("Reset example no longer tests an economic change")
    handle.submit(book, 9*n, 3*n, snap)
    counts, actual = handle.finish()
    expected_hash = hashlib.sha256()
    for a, pairs in enumerate(expected):
        if bool(counts[a]) != (len(pairs)>cap):
            raise AssertionError("An incomplete row must trigger full fallback")
        if not counts[a]:
            ref=np.asarray(pairs,dtype=np.uint64).reshape(-1)
            np.testing.assert_array_equal(actual[a,:ref.size],ref)
            expected_hash.update(ref.tobytes())
    return dict(n=n, slots=k, resident=resident, forced_overflow=overflow,
                overflow=counts.tolist(), certificates=[len(v) for v in expected],
                different_without_reset=different_without_reset,
                expected_sha256=expected_hash.hexdigest() if not overflow else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    data = dict(scope=__doc__,priority=priority(),device_kernel=digest(SOURCE),
                checker=digest(Path(__file__)),options=OPTIONS,rows=[])
    with AwakeGuard():
        import cupy
        data["gpu"]=cupy.cuda.runtime.getDeviceProperties(cupy.cuda.Device().id)["name"].decode()
        for resident in [False, True]:
            for n in (1,2,7,8,9,30,31,32,33,34,64,65,99,100,127,128):
                data["rows"].append(edge(n,resident))
            data["rows"].append(edge(100,resident,True))
    _atomic_write_json(args.out,data)
    print("Validated CUDA payment certificates:",len(data["rows"]),data["gpu"])


if __name__=="__main__":
    main()

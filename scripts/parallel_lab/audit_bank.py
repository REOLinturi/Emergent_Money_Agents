"""Audit lossless on-device directed history buffers separately from timing.

Worst-case and subnormal pages, duplicate purchases, insertion between earlier
columns, allocator overflow, a full drop/reuse, malformed state, and the entire
float32 [0.5, 1] range, including the exactly transparent case.
"""
import argparse
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.long_run import _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.parallel_lab import day
from scripts.parallel_lab.private_nvrtc import precise, options


EXERCISE = """
extern "C" __global__ void scramble(int n,const int* picks,int updates,BOOK_INPUTS) {
    const Books dict=BOOK_STATE;
    const int eid=blockIdx.x;
    for(int j=0;j<updates;++j)dict.add(eid,n,picks[eid*updates+j]);
}
extern "C" __global__ void cancel(BOOK_INPUTS) {
    const Books dict=BOOK_STATE;
    if((blockIdx.x%3)==1)dict.drop(blockIdx.x);
}
"""


def state(n, k, g):
    return SimpleNamespace(friend_purchased=np.zeros((n,k,g),np.float32),
                           friend_sold=np.zeros((n,k,g),np.float32))


def check(cp):
    fun = day.Kernels(cp,13,True)
    src = day.program(13, True)+EXERCISE
    module = precise(cp,src)
    scramble, cancel = (module.get_function(k) for k in ("scramble","cancel"))
    n,k,g = 73,63,100
    slots = n*k
    s = state(n,k,g)
    s.friend_purchased[:,:,88] = np.nextafter(np.float32(0.),np.float32(1.))
    s.friend_purchased[:,:,89] = np.float32(-0.)
    s.friend_sold[:,:,95] = np.float32(4.875)
    s.friend_sold[:,:,0] = np.float32(.1)
    rng = np.random.default_rng(2161)
    book = day.Pages(cp,fun,s,13)
    dense = np.concatenate([s.friend_purchased,s.friend_sold],axis=2).reshape(slots,2*g)
    points = []
    sha = sha256()

    def compare():
        used = book.check()
        book.transfer(s,False)
        for actual, ref in ((s.friend_purchased,dense[:,:g]),(s.friend_sold,dense[:,g:])):
            raw = actual.view(np.uint32).reshape(slots,g)
            np.testing.assert_array_equal(raw,ref.view(np.uint32))
            sha.update(raw)
        points.append(used)

    def simulate(picks):
        scramble((slots,), (1,), (np.int32(g),cp.asarray(picks),np.int32(picks.shape[1]),*book.args))
        np.add.at(dense, (np.arange(slots)[:,None],picks), np.float32(1.))
        compare()

    compare()
    simulate(rng.integers(0,200,(slots,90),dtype=np.int32))
    simulate(np.broadcast_to(np.arange(199,-1,-1,dtype=np.int32),(slots,200)).copy())
    assert points[-1]==13*slots
    cancel((slots,), (1,), book.args)
    dense[1::3,:] = 0.
    compare()
    simulate(rng.integers(0,200,(slots,67),dtype=np.int32))
    simulate(np.broadcast_to(np.arange(200,dtype=np.int32),(slots,200)).copy())
    assert points[-1]==13*slots
    try:
        day.Pages(cp, fun, s, 12)
    except MemoryError:
        pass
    else:
        raise AssertionError("High-water overflow accepted")

    # Exercise all mantissas in memory chunks, including a partial last chunk.
    items = np.arange(0x3f000000,0x3f800001,dtype=np.uint32)
    width = k*g
    rows = (items.size+width-1)//width
    host = np.ones((rows,k,g),np.float32)
    host.view(np.uint32).ravel()[:len(items)] = items
    tx = cp.empty((rows,k,g,3),cp.uint8)
    storage = day.Pages(cp,fun,state(rows,k,g),1)
    storage.visibility(tx,host,True)
    out = np.empty_like(host)
    storage.visibility(tx,out,False)
    np.testing.assert_array_equal(host.view(np.uint32),out.view(np.uint32))
    for bad in (.49,1.001,float("nan"),float("inf")):
        host[-1,-1,-1] = bad
        try:
            storage.visibility(tx,host,True)
        except ValueError:
            pass
        else:
            raise AssertionError("Out-of-range visibility accepted")
    return dict(kernel=fun.sha256, test_kernel=sha256(src.encode()).hexdigest(),
                link_count=slots, bytes_tx=tx.nbytes, patterns=items.size,
                page_counts=points, digest=sha.hexdigest(), rejected_overflow=True,
                rejected_invalid=4, roundtrip=True)


def dated(cp, half=False):
    # Just one address per owner, so no artificial parallel writers.
    # This includes the code-to-exception transition, shifts of live
    # exceptional cells across page boundaries and their daily release.
    n, g = 7, 100
    s = state(n,1,g)
    s.friend_sold[:,0,99] = np.float32(.725)
    fun = day.Kernels(cp,13,True,True,half)
    src = day.program(13, True, True, half)+EXERCISE+"""
extern "C" __global__ void finish_test(int n,BOOK_INPUTS) {
    const Books dict=BOOK_STATE;
    const int eid=blockIdx.x;
    for(int col=0;col<2*n;col++)dict.discount(eid,n,col,decay);
#if HALF_TAG
    dict.clear_tags(eid);
#endif
    extras[eid*SparseBooks::STRIDE]=0;
    finished[eid]=1;
}
"""
    mod = precise(cp,src)
    scramble, finish = (mod.get_function(name) for name in ("scramble","finish_test"))
    book = day.Pages(cp,fun,s,13,.8)
    gold = np.concatenate((s.friend_purchased[:,0],s.friend_sold[:,0]),1)
    sizes = [1, 14, 15, 16, 255, 256, 4097] if half else [1, 222, 223, 224, 255, 256, 4097]
    sha = sha256()

    def compare():
        book.check()
        book.transfer(s,False)
        result = np.concatenate((s.friend_purchased[:,0],s.friend_sold[:,0]),1)
        np.testing.assert_array_equal(result.view(np.uint32),gold.view(np.uint32))
        sha.update(result)

    def visit(columns):
        picks = np.asarray(columns, dtype=np.int32)
        scramble((n,), (1,), (np.int32(g),cp.asarray(picks),np.int32(picks.shape[1]),*book.args))
        np.add.at(gold,(np.arange(n)[:,None],picks),np.float32(1.))
        compare()

    def close():
        finish((n,),(1,),(np.int32(g),*book.args))
        gold[:] *= np.float32(.8)
        compare()
        if book.extras[:,0].any():
            raise AssertionError("Reclaimed too early or too late")

    visit([[199]*x+[100]*(max(sizes)-x) for x in sizes])
    visit(np.tile(np.arange(198,-1,-1),(n,1)))
    close()
    maximum = 128 if half else 32
    many = np.tile(np.repeat(np.arange(199,199-maximum,-1),300),(n,1))
    visit(many)
    close()
    book.finished.fill(0)
    book.seeded.fill(1)
    visit(many)
    if half:
        mod.get_function("cancel")((n,), (1,), book.args)
        gold[1::3]=0.
        compare()
        visit(np.tile(np.repeat(np.arange(199,199-maximum,-1),17),(n,1)))
    more = cp.full((n,224),1,dtype=cp.int32)
    scramble((n,), (1,), (np.int32(g),more,np.int32(224),*book.args))
    try:
        book.check()
    except OverflowError:
        pass
    else:
        raise AssertionError("Exhausted exception directory was accepted")
    return dict(kernel=fun.sha256, test_kernel=sha256(src.encode()).hexdigest(),
                increments=sizes, concurrent_exceptions=maximum, rejected_next=True,
                comparisons=8 if half else 6, digest=sha.hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a new report")
    _worker_setup(8)
    with AwakeGuard():
        import cupy as cp
        result = check(cp)
        result["dated"] = dated(cp)
        result["half"] = dated(cp,True)
        result.update(script=sha256(Path(__file__).read_bytes()).hexdigest(),
                      flags=options(cp),complete=True)
        _atomic_write_json(args.out,result)
        print(result)


if __name__=="__main__":
    main()

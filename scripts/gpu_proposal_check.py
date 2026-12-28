"""Synthetic, single-owner unit tests for the proposal-budget G60 inventory kernel.

No run directory, checkpoint, Git, queue, day simulation or model source is written.
The diagnostic sample exists only during this process. Outputs contain aggregates.
"""
from pathlib import Path
import sys
import os
import hashlib
import json

import numpy as np

HERE = Path(__file__).resolve().parent
root = HERE.parent
nv = Path(sys.executable).resolve().parents[1] / "Lib/site-packages/nvidia"
os.environ["CUDA_PATH"] = str(nv / "cuda_runtime")
os.environ["CUPY_CACHE_DIR"] = str(root / "tmp" / "cupy_tower_cache")
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
dlls = [os.add_dll_directory(str(d / "bin")) for d in (nv / "cuda_runtime", nv / "cuda_nvrtc")
        if (d / "bin").exists()]
sys.path[:0] = [str(root), str(root / "src"), str(root / "tmp" / "tower_native")]
import cupy as cp
from scripts.parallel_lab.private_nvrtc import precise, options
from scripts.parallel_lab.inventory import VARIANTS, settlements, schema
from scripts.parallel_lab import day, money_flow as flow

EXPECTED = "6fd3ad357ca24749e2c2bb42b8f5e3c63bbd744cc90bb2940630fd6c72014893"
OBSERVER = "294b11278f48bb99adb4cc42650367d33f824ca183c5221d5f97d3cb421b5330"

N = K = 100
CAP = N*K
I, F, D = np.int32, np.float32, np.float64
CFG = np.array([4, 2, 0, 1, 2, .5, 1/3], D)
X, Y, Z = 0, 1, 2
SRC = root / "scripts/parallel_lab/inventory.cu"


def compile_variant(variant="delta"):
    source='#define SHARED_COUNTER 1\n#define INVENTORY_PASS 1\n'+VARIANTS[variant]+SRC.read_text(encoding="utf-8")
    return precise(cp,source).get_function("inventory")

def fixture(room=10.,z_stock=50000.,x_stock=10000.,t=.95):
    # Synthetic packet. A can exchange X for Z and Y for X at one retailer.
    # The other 99 slots normally have nothing to sell.
    info=np.zeros(9*N+K*(1+8*N),F)
    a=info[:9*N].reshape(9,N)
    p=info[9*N:].reshape(K,-1)
    p[:,0]=np.arange(1,K+1)
    f=p[:,1:].reshape(K,8,N)
    a[0]=10.
    a[1:3]=1.
    a[3]=11.
    a[4]=30.
    a[1:3,:3]=[1.,.04,3.]
    a[4,:3]=[12000.,1.e6,1.e5]
    f[:,0]=10.
    f[:,1:3]=1.
    f[:,3]=10.
    f[:,4]=20.
    f[:,5:7]=t
    b=f[0]
    b[1:3,:3]=[1.,.15,1.6]
    b[3,:3]=11.
    b[4,:3]=[10.+room,1.e6,1.e5]
    wallet=np.full((K+1,N),10.,D)
    wallet[0,:3]=[x_stock,1.e6,10.]
    wallet[1,Z]+=z_stock
    return info,wallet

def simulate(kernel,info,wallet,stale=False,*,space=None,fault=None,offset=0,mode=1):
    space = space or (flow.TAPE if isinstance(kernel,day.Kernels) else CAP)
    bank=cp.asarray(wallet)
    opening=cp.asarray(wallet.copy())
    # Optional: opening quote includes a product no longer available when locked.
    if stale:
        opening[2,3]+=20
        info=info.copy()
        q=info[9*N:].reshape(K,-1)[:,1:].reshape(K,8,N)
        q[1,1,Y]=q[1,2,Y]=10.
        q[1,3,Y]=11
        q[1,4,Y]=100.
        q[1,2,3]=q[1,1,3]=.1
    schema(np.array([0],I),CFG,info,wallet.ravel(),N,K)
    log=cp.full((space+1,13),-77.,D)
    positions=cp.empty_like(bank)
    counts=cp.empty(1,I)
    paid=cp.empty(1,I)
    locks=cp.zeros(K+1,I)
    serial=cp.full(1,offset,cp.uint32)
    tickets=cp.full(space+1,0xffffffff,cp.uint32)
    misses=cp.empty(space,I)
    caps=cp.zeros(2,I)
    if fault == -3:
        locks[1]=I(1)
    losses=cp.zeros_like(bank)
    status=cp.zeros((K+1,3),I)
    back=cp.full((K+1,K),-1,I)
    back[0,0]=0
    back[1,0]=0
    dev=(I(N),I(K),I(space),I(mode),cp.asarray(np.array([0],I)),cp.asarray(CFG),
         cp.asarray(info),opening,positions,cp.empty((K,N),F),counts,log,
         paid,log,locks,bank,serial,tickets,misses,I(3 if fault == -3 else 65536),
         cp.zeros((K+1,9,N),F),cp.zeros((K+1,K,N),F),
         back,losses,status)
    if isinstance(kernel,day.Kernels):
        nn=K+1
        pages=day.Pages(cp,kernel,None,8,.8,empty_shape=(nn,K,N))
        cells=cp.zeros((nn,32,N),F)
        over=cp.zeros(1,I)
        inputs=(I(1),cp.zeros((nn,N),F),cells,cp.zeros((nn,9,N),D),
                cp.zeros((nn,K),F),pages.b,cp.zeros((nn,K),D),cp.zeros((nn,13),D),
                I(1),cp.full(nn,-1,I),cp.full(nn,-1,I),cp.full(nn*K,-2,I),
                cp.zeros(nn*K,D),over,I(0),cp.zeros(1,F),*pages.args,caps)
        kernel.inventory((1,),(128,),dev+inputs)
        pages.check()
        assert over.get()[0]==0
    else:
        kernel((1,),(128,),dev)
    assert np.all(log.get()[-1]==-77.) and tickets.get()[-1]==0xffffffff
    if fault is not None:
        assert status.get()[0,0]==counts.get()[0]==fault and not caps.get().any()
        return
    assert not locks.get().any()
    result=status.get()[0].tolist()
    if not mode:
        assert serial.get()[0]==offset
        return result,bank.get(),losses.get(),caps.get().tolist()
    n=int(serial.get()[0])-offset
    records=log.get()[:n]
    assert n == (space if result[0]==-1 else result[0])
    assert n<=space and counts.get()[0]==result[0] and paid.get()[0]==result[1]
    assert result[1]==np.count_nonzero(records[:,6]==0)
    assert result[2]==np.count_nonzero(records[:,6]==7)
    np.testing.assert_array_equal(tickets.get()[:n],np.arange(n)+offset)
    if isinstance(kernel,day.Kernels):
        counts_cpu = cells.get()
        assert counts_cpu[:,18,:].sum()==counts_cpu[:,19,:].sum()==2*result[1]
    else:
        assert not misses.get()[:n].any()
    return result,records,bank.get(),losses.get(),caps.get().tolist()


NATIVE = "8bbf069831af75b438dda9e6fb5272b69b0042e94f09c0c85542d79b7599f273"


def rust_single(info,wallet):
    # Independent serial Rust session, actor 0 only. No engine or calendar.
    from types import SimpleNamespace
    from scripts.measure_price_cycles import scaled_config
    from scripts.parallel_lab.inventory import constants
    binary=root/"tmp/tower_native/_legacy_native_search/_legacy_native_search.pyd"
    assert hashlib.sha256(binary.read_bytes()).hexdigest()==NATIVE
    import _legacy_native_search as native
    assert Path(native._legacy_native_search.__file__).resolve()==binary.resolve()
    nn=K+1
    cfg=scaled_config(2161,"retail",nn,N,K)
    np.testing.assert_array_equal(constants(cfg),CFG)
    trader=SimpleNamespace()
    for name in ("friend_slot","target_agent","need_good","offer_good"):
        setattr(trader,"proposal_"+name,np.zeros(nn,I))
    for name in ("proposal_quantity","proposal_score","accepted_quantity"):
        setattr(trader,name,np.zeros(nn,F))
    trader.accepted_mask=np.zeros(nn,bool)
    grid=info[9*N:].reshape(K,-1)[:,1:].reshape(K,8,N)
    owner=info[:9*N].reshape(9,N)
    s=SimpleNamespace(stock=wallet.copy(),trade=trader,needs_level=np.ones(nn,F),
                      price_observations=np.zeros((nn,N,9),D))
    for row,name in enumerate(("base_need","purchase_price","sales_price","role","stock_limit")):
        arr=np.vstack([owner[row],grid[:,row]])
        setattr(s,name,arr.astype(I if name=="role" else F))
    for name in ("need","recent_production","recent_sales","recent_purchases","sold_this_period",
                 "purchased_this_period","recent_inventory_inflow","recent_purchase_value",
                 "recent_sales_value","recent_inventory_inflow_value","purchase_times","sales_times",
                 "sum_period_purchase_value","sum_period_sales_value"):
        setattr(s,name,np.zeros((nn,N),I if name.endswith("_times") else F))
    s.friend_id=np.full((nn,K),-1,I)
    s.friend_id[0]=np.arange(1,nn)
    s.friend_id[1:,0]=0
    s.transparency=np.full((nn,K,N),F(.7),F)
    s.transparency[0]=grid[:,5]
    s.transparency[1:,0]=grid[:,6]
    s.friend_activity=np.zeros((nn,K),F)
    s.friend_sold=np.zeros((nn,K,N),F)
    s.friend_purchased=np.zeros((nn,K,N),F)
    market=SimpleNamespace(elastic_need=np.zeros(N,F),periodic_tce_cost=np.zeros(N,D))
    runner=SimpleNamespace(state=s,config=cfg,market=market)
    trace=[]
    stats=native.run_phenomenon_session_stage(runner,1,np.array([0],I),CAP,trace=trace)
    return stats,np.asarray(trace),s.stock,market.periodic_tce_cost


def observe(records, length):
    """Run the real monetary count_legs on invented receipts, never on a failed day."""
    source = flow.SOURCE.read_text(encoding="utf-8")
    assert hashlib.sha256(source.encode()).hexdigest() == OBSERVER
    count = precise(cp, source).get_function("count_legs")
    n = 103  # Array extent of a standalone accounting fixture, one owner active.
    size = flow.capacity(n)
    tape = cp.empty((flow.TAPE,13),D)
    tape[:len(records)] = cp.asarray(records)
    keys = cp.zeros(size,cp.uint64)
    totals = cp.zeros((flow.SHARDS,len(flow.DAILY),N),D)
    ledger = cp.zeros((8,n,N),D)
    fault = cp.zeros(1,I)
    links = cp.full((n,K),-1,I)
    links[0] = cp.asarray(np.arange(1,K+1,dtype=I))
    back = cp.full((n,K),-1,I)
    back[0,0] = 0
    asks = cp.ones((n,N),F)
    asks[0,:3] = cp.asarray([1.,.04,3.],dtype=F)
    asks[1,:3] = cp.asarray([1.,.15,1.6],dtype=F)
    args = (I(n),I(flow.TAPE),I(1),cp.zeros(1,I),cp.asarray(np.array([length],I)),tape,
            asks,cp.zeros(n,I),links,back,cp.zeros((2,n,N),D),cp.full((n,N),256,I),
            cp.full((2,n,N),-1,I),totals,cp.zeros((N,N),I),ledger,
            keys,cp.zeros(size,D),cp.zeros(size,D),np.uint64(size-1),fault,
            cp.zeros((n,K,4),cp.uint32))
    count((1,), (128,), args)
    sums = totals.get().sum(axis=0)
    if length < 0:
        assert fault.get()[0]==2 and not sums.any() and not ledger.get().any()
        return 2
    assert length == len(records) and fault.get()[0]==0
    return dict(zip(flow.DAILY,sums)),ledger.get()


def verify_books(info, wallet, run):
    status, receipts, bank, losses, caps = run
    ok = receipts[receipts[:,6]==0]
    assert (ok[:,9] >= CFG[5]).all() and (ok[:,7] > 0).all()
    np.testing.assert_array_equal(settlements(wallet,[receipts],N,K)[0], bank)
    residual = float(np.max(np.abs((bank-wallet).sum(axis=0)+losses.sum(axis=0))))
    assert residual < 1.e-6
    sell = info[2*N:3*N].astype(D)
    credit = ok[:,9]*sell[ok[:,3].astype(int)]
    debit = ok[:,9]*ok[:,10]/ok[:,12]*sell[ok[:,5].astype(int)]
    gains = credit-debit
    assert gains.min() > 0
    np.testing.assert_allclose(gains.sum(), (bank[0]-wallet[0])@sell, rtol=1.e-10)
    adjacent = ok[:-1,3]==ok[1:,5]
    same = ok[:-1,4]==ok[1:,4]
    reverse = ok[:-1,5]==ok[1:,3]
    # The order of the four physical transfers is checked above. This second
    # accounting test discards nothing in G60; it just compares independent
    # summaries from the same synthetic deals on the CPU and GPU.
    return dict(status=status, checks=len(receipts), proposals=len(receipts)-status[2],
                transitions_same_three=int((adjacent & same & ~reverse).sum()),
                transitions_same_two=int((adjacent & same & reverse).sum()),
                minimum_private_gain=round(float(gains.min()),8),
                maximum_balance_residual=residual, cpu_wallet_equal=True,
                synthetic_receipt_sha256=hashlib.sha256(receipts.tobytes()).hexdigest())


def run_tests():
    if not __debug__:
        raise RuntimeError("Run without -O so the checks are active.")
    if cp.cuda.runtime.memGetInfo()[0] < 2_000_000_000:
        raise RuntimeError("Insufficient free GPU memory for the isolated diagnostic.")
    assert 2*CAP==flow.TAPE==20000
    assert hashlib.sha256(day.program(8,True,True).encode()).hexdigest()==EXPECTED
    gpu=day.Kernels(cp,8,True,True)
    base=compile_variant("base")
    assert gpu.sha256==EXPECTED
    cases={
        "narrow": (10.,1.e6,False,[10000,10000,0],1),
        "tenfold_room": (100.,1.e6,False,[1319,1317,0],0),
        "one_stale": (10.,1.e6,True,[10001,10000,1],1),
        "natural_end": (10.,683760.,False,[9999,9997,0],0),
        "natural_at_boundary": (10.,683760.,True,[10000,9997,1],0),
        "strict_spread_090": (10.,1.e6,False,[10000,10000,0],1),
        "strict_spread_095": (10.,1.e6,False,[10000,10000,0],1),
        "strict_spread_085": (10.,1.e6,False,[6905,6903,0],0),
        "reject_at_end": (10.,683900.,False,[10000,9999,0],1),
        "reject_and_stale": (10.,683900.,True,[10001,9999,1],1),
    }
    details={}
    logs={}
    for name,(room,y,stale,expected,capped) in cases.items():
        spread = name.startswith("strict_spread_")
        t = int(name[-3:])/100 if spread else .95
        info,w=fixture(room=room,t=t)
        w[0,Y]=y
        if spread:
            info[N:2*N]*=F(.95)
            info[9*N:].reshape(K,-1)[:,1:].reshape(K,8,N)[:,1]*=F(.95)
        test=simulate(gpu,info,w,stale,offset=2**31-5)
        assert test[0]==expected and test[4]==[0,capped], (name,test[0],test[4])
        details[name]=verify_books(info,w,test)
        details[name]["proposal_caps"]=test[4]
        logs[name]=test[1]
        # An independent, unmodified non-full-day variant still uses the
        # strict trace capacity. With no spare buffer it rejects these tails.
        original=simulate(base,info,w,stale)
        first=original[1]
        np.testing.assert_array_equal(first,test[1][:len(first)])
        assert original[0][0]==(-1 if capped else expected[0])
        if not capped:
            np.testing.assert_array_equal(original[2],test[2])
        details[name]["uncached_prefix_agrees"]=True
        # The synthetic stale pre-check cannot affect the live stock. Rust
        # sees only the up-to-date packet, never the deliberately stale quote.
        stats,trace,final,tce=rust_single(info,w)
        proposed=test[1][test[1][:,6]!=7]
        assert stats[:2]==(len(proposed),test[0][1])
        np.testing.assert_array_equal(trace,proposed[:,3:])
        np.testing.assert_array_equal(final,test[2])
        np.testing.assert_array_equal(tce,test[3].sum(axis=0))
        details[name]["rust_counts"]=list(stats[:2])
        details[name]["rust_trace_wallet_tce_equal"]=True
        if name in ("narrow","one_stale","natural_end"):
            plain=simulate(gpu,info,w,stale,mode=0)
            for x1,x2 in zip(plain,(test[0],test[2],test[3],test[4])):
                np.testing.assert_array_equal(x1,x2)
            fields,ledger=observe(test[1],test[0][0])
            assert fields["same_three"][X]==details[name]["transitions_same_three"]
            assert fields["same_two"].sum()==0 and fields["same_centres"][X]==1
            assert fields["active"].sum()==fields["change"].sum()==test[0][1]
            np.testing.assert_allclose(fields["leg_loss"],test[3].sum(axis=0),rtol=1.e-10)
            delta=ledger[2]+ledger[3]-ledger[0]-ledger[1]
            np.testing.assert_allclose(delta[:K+1],test[2]-w,rtol=1.e-9,atol=1.e-6)
            if name=="narrow":
                clean=fields,ledger
            if name=="one_stale":
                for key in flow.DAILY:
                    np.testing.assert_allclose(clean[0][key],fields[key],rtol=1.e-10,atol=1.e-8)
                np.testing.assert_allclose(clean[1],ledger,rtol=1.e-10,atol=1.e-8)
    for raw,normal in (("one_stale","narrow"),("natural_at_boundary","natural_end"),
                       ("reject_and_stale","reject_at_end")):
        new=logs[raw]
        assert new[0,6]==7 and (new[1:,6]!=7).all()
        np.testing.assert_array_equal(new[1:],logs[normal])
    a,w=fixture()
    simulate(gpu,a,w,space=3,fault=-1)
    simulate(gpu,a,w,True,space=CAP,fault=-1)
    simulate(gpu,a,w,fault=-3)
    w[0,Y]=1.e30
    simulate(gpu,a,w,fault=-2)
    assert observe(logs["narrow"],-1)==2
    # Lower the stale guard in a separate test-only compiled image, then
    # exercise its failure path. The production variant stays pinned.
    source=day.program(8,True,True)
    pattern='else if(best && outdated>=n*k)'
    assert source.count(pattern)==1
    old=gpu.inventory
    try:
        gpu.inventory=precise(cp,source.replace(pattern,'else if(best && outdated>=1)')).get_function("inventory")
        a,w=fixture()
        simulate(gpu,a,w,True,fault=-4)
    finally:
        gpu.inventory=old
    return dict(kernel=gpu.sha256,observer=OBSERVER,rust_binary=NATIVE,compiler_flags=list(options(cp)),
                tests=details,negative_guard_checks=[-1,-2,-3,-4],
                negative_length_observer_fault=2,isolated_scanner_agrees=True,
                stale_has_no_payment_effect=True,signed_ticket_crossing=True,complete=True)


if __name__=="__main__":
    print(json.dumps(run_tests(),indent=2,allow_nan=False))

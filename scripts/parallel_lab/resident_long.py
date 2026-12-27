"""Long resident GPU run: directed contact churn and realised economic outcomes.

The breadth accounting below is never read by the economy; it accepts
a copy of the active ids and completed-day outcomes only. An outgoing
choice is not the same thing as a transaction, and a one-way customer
is not automatically on their supplier's list. No voluntary cancellation
of low-frequency contacts or global stock/price input.
"""
import argparse
from contextlib import nullcontext
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter
import shutil

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, array_fields, native_binary_path
from emergent_money.long_run import _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.benchmark_price_search import priority
from scripts.measure_price_cycles import scaled_config
from scripts.parallel_lab import contact_journal, day, network, resident
from scripts.parallel_lab.ensembles import memory_windows
from scripts.parallel_lab.phenomena import observe, describe
from scripts.parallel_lab.private_nvrtc import options


def summary(x):
    return dict(mean=float(np.mean(x)), p10_p50_p90=np.percentile(x,[10,50,90]).tolist(),
                minimum=int(x.min()), maximum=int(x.max()))


def corr(x,y):
    if not (x.std()>0 and y.std()>0):
        return None
    return float(np.corrcoef(x,y)[0,1])


class Retention:
    """Compare recorded choices of customers and exploratory contacts.

    Only completed follow-up windows are used. A relationship may end
    and later reappear; its original spell is still treated as ended.
    """
    def __init__(self,n,k):
        self.born = np.zeros((n,k),np.int32)
        self.customer = np.zeros((n,k),np.bool_)
        self.horizons = np.array([1,10,50,100,500],np.int32)
        self.entries = []
        self.survival = np.zeros((2,2,len(self.horizons)),np.int64)
        self.set = np.arange(n)
        self.day = 0

    def observe(self, slots, nominations):
        n,k = self.born.shape
        self.day += 1
        items = self.set,slots
        origin = self.born[items]
        elapsed = self.day-origin
        if self.day>k:
            if origin.min()<1:
                raise ValueError("Uninitialised outgoing spell")
            # A contact selected at the close of t can be used on day
            # t+1. Retention for lag 1 is measured after that day closes.
            self.count(origin,self.customer[items],elapsed,completed=True)
        self.entries.append(int(nominations.sum()))
        self.born[items] = self.day
        self.customer[items] = nominations

    def count(self,origin,source,elapsed,completed):
        cohort = ((origin>self.born.shape[1]).astype(np.int32)*2+source)
        for j,h in enumerate(self.horizons):
            eligible = self.day-origin>=h
            alive = (elapsed>h) if completed else eligible
            self.survival[:,:,j] += np.bincount(cohort[eligible&alive],minlength=4).reshape(2,2)

    def finish(self):
        # Finished connections observed near the launch may have dropped
        # before later horizons became observable. Use a matched denominator
        # by date of entry for every horizon, including those early drops.
        active = self.born>0
        origin = self.born[active]
        self.count(origin,self.customer[active],self.day-origin,completed=False)
        n,k=self.born.shape
        result=[]
        entered = np.asarray(self.entries,dtype=np.int64)
        for j,h in enumerate(self.horizons):
            for after,name in enumerate(("filling","replacement")):
                lo = k if after else 0
                hi = min(self.day-int(h),self.day if after else k)
                if hi<=lo:
                    continue
                chosen = int(entered[lo:hi].sum())
                for customer,count in enumerate(((hi-lo)*n-chosen,chosen)):
                    retained = int(self.survival[after,customer,j])
                    if not 0<=retained<=count:
                        raise ValueError("Impossible number of retained addresses")
                    result.append(dict(period=name,source="caller" if customer else "random",
                                       lag=int(h),selected=count,retained=retained,
                                       share=retained/count if count else None))
        return result


class AddressStudy:
    """Up to one individual change per day; no inbound/outbound symmetry."""
    def __init__(self,n,k,*,writer=None):
        self.prev = np.full((n,k),-1,np.int32)
        self.writer = writer
        self.ever = np.zeros((n,(n+7)//8),np.uint8) if writer is None else None
        self.owners = np.arange(n)
        self.days = 0
        self.retention = Retention(n,k)
        self.original = np.zeros(n,np.int32)

    def revise(self, ids, nominations=None):
        if ids.shape!=self.prev.shape or len(ids)<=ids.shape[1]+1:
            raise ValueError("Unexpected address layout")
        n,k = ids.shape
        changed = ids!=self.prev
        slot = changed.argmax(1)
        if not (changed.sum()==n and changed[self.owners,slot].all()):
            raise ValueError("Expected one new address per person")
        current = ids[self.owners,slot]
        if (current.min()<0 or current.max()>=n or np.any(current==self.owners) or
                np.any(self.prev==current[:,None])):
            raise ValueError("Not a new valid contact")
        if np.any((ids>=0).sum(axis=1)!=min(k,self.days+1)):
            raise ValueError("Contacts were not filled before replacement")
        # A new return address may already have this person on its list.
        # This is measured BEFORE simultaneous changes by either end.
        mutual = np.any(self.prev[current]==self.owners[:,None],axis=1)
        started = self.prev[self.owners,slot]<0
        if nominations is not None:
            if nominations.shape!=(n,) or np.any(nominations & ~mutual):
                raise ValueError("Claimed a customer who could not contact the owner")
            self.retention.observe(slot,nominations)
        event = dict(selected_by_prior_contact=int(mutual.sum()), filling=int(started.sum()))
        if self.writer is None:
            selected = self.owners, current>>3
            tag = np.left_shift(np.uint8(1), (current&7).astype(np.uint8))
            new = (self.ever[selected]&tag)==0
            self.ever[selected] |= tag
            self.original += new
            event.update(first_time=int(new.sum()),return_visit=int((~new).sum()),
                         new_as_reply=int((new&mutual).sum()))
        else:
            self.writer.append(current)
        self.days += 1
        self.prev[:] = ids
        return event

    def snapshot(self, living):
        graph = network.graph_stats(self.prev)
        active = self.prev[self.prev>=0]
        degree = np.bincount(active,minlength=len(living))
        graph.update(cycle=self.days,in_vs_living=corr(degree,living))
        if self.writer is not None:
            return graph
        if self.days>=self.prev.shape[1] and np.any(self.original<self.prev.shape[1]):
            raise ValueError("Too few distinct contacts in accounting")
        graph.update(unique_outgoing=summary(self.original),
                     unique_outgoing_share=float(self.original.mean()/(len(living)-1)),
                     distinct_out_vs_living=corr(self.original,living),
                     in_vs_out_breadth=corr(degree,self.original))
        return graph


def complete_from_journal(folder, panel, living):
    outgoing,incoming,daily=contact_journal.counts(folder)
    n=len(outgoing)
    if len(daily)!=len(panel["clocks"]) or len(living)!=n:
        raise ValueError("Wrong number of choices")
    for day_index,(first,info) in enumerate(zip(daily,panel["clocks"]),1):
        info["contacts"].update(first_time=int(first),return_visit=int(n-first))
        if day_index<=100 and int(first)!=n:
            raise ValueError("Revisited a contact before the book had filled")
    panel["samples"][-1].update(
        unique_outgoing=summary(outgoing), unique_incoming=summary(incoming),
        unique_outgoing_share=float(outgoing.mean()/(n-1)),
        distinct_in_vs_living=corr(incoming,living),
        distinct_out_vs_living=corr(outgoing,living))
    panel["journal"]=dict(bytes=4*len(daily)*n, distinct_pairs=int(outgoing.sum()),
                          digest=digest(folder/"metadata.json"))


def execute(cp, args):
    t0=perf_counter()
    c=scaled_config(args.seed, "retail", args.population, 100, 100)
    kernels=day.Kernels(cp,args.pages,True,True,args.half)
    codec=resident.Archive(cp,args.half)
    e=resident.fresh(c)
    dev=day.Day(cp,kernels,e,width=args.width,both=True,fast_schedule=True,device_report=True)
    choices=args.root/"choices"
    writer=contact_journal.Journal(choices,c.population,args.days) if args.journal else None
    stats=AddressStudy(c.population,c.acquaintances,writer=writer)
    name=cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"].decode()
    panel=dict(config=asdict(c),allocation=dev.allocated, width=args.width, mode=dev.mode,
               host=sum(x.nbytes for _,x in array_fields(e.state)),
               used_by_observer=((stats.ever.nbytes if writer is None else 0)+stats.prev.nbytes+stats.original.nbytes+
                                 stats.retention.born.nbytes+stats.retention.customer.nbytes),
               readout=dev.readout.sha256, rows=[], clocks=[], checks=[], samples=[], archives=[])
    report=dict(scope=__doc__, script=digest(Path(__file__)), runtime=digest(Path(day.__file__)),
                storage=digest(Path(resident.__file__)), device=kernels.sha256, archive=codec.digest,
                flags=options(cp), gpu=name, pages=args.pages, half=args.half, seed=args.seed,
                sample=args.sample, days=args.days, priority=priority(), restart=args.restart,
                library=digest(native_binary_path()), save=args.save, path=str(args.root), panels=[panel],
                journal_source=digest(Path(contact_journal.__file__)) if writer is not None else None)
    first=perf_counter()
    panel["startup"]=first-t0
    with (writer if writer is not None else nullcontext()), (args.root/"metrics.jsonl").open("x", encoding="utf-8") as file:
        for i in range(1,args.days+1):
            t=perf_counter()
            snap, info = dev.step(e,full=False)
            advanced=perf_counter()
            record=dev.readout.record(e,snap)
            file.write(json.dumps(record,allow_nan=False)+"\n")
            file.flush()
            shown=perf_counter()
            save=0.
            store=i%args.save==0 or i==args.days
            if store:
                where, item = codec.save(e,dev,args.root)
                panel["archives"].append(item)
                save=perf_counter()-shown
            end=perf_counter()
            stock=e.state.stock
            if not np.isfinite(stock).all() or stock.min()<0.:
                raise ValueError("Invalid wallet")
            info.update(wall=end-t,step=advanced-t,save=save,report=shown-advanced,
                        free=int(cp.cuda.runtime.memGetInfo()[0]),memory=memory_windows())
            panel["rows"].append(observe(e,snap,record))
            nominated=dev.changes[:,1].get().astype(bool)
            info["contacts"]=stats.revise(e.state.friend_id,nominated)
            info["contacts"].update(nominated=e._desk_revisions[3], random=e._desk_revisions[2],
                    positive_replaced=e._desk_revisions[4], nominated_replaced=e._desk_revisions[5],
                    callers_considered=e._desk_revisions[6])
            if i>c.acquaintances:
                # The replacement can be exploratory even when the weakest
                # outgoing address had a strictly positive private payoff.
                choice=dev.changes[:,2].get().astype(bool)
                nrandom=int(np.count_nonzero(choice&~nominated))
                info["contacts"]["positive_to_random"]=nrandom
                info["contacts"]["positive_to_caller"]=int(choice.sum())-nrandom
                if int(choice.sum())!=e._desk_revisions[4]:
                    raise ValueError("Wrong number of replaced beneficial addresses")
            if (int(nominated.sum())!=info["contacts"]["nominated"] or
                    info["contacts"]["nominated"]>info["contacts"]["selected_by_prior_contact"] or
                    sum(e._desk_revisions[2:4])!=c.population):
                raise ValueError("Unobserved nomination")
            if i%args.sample==0 or store:
                sample=stats.snapshot(dev.readout.last[2][:,1])
                sample.update(posted=e._desk_revisions)
                panel["samples"].append(sample)
            info["observation"]=perf_counter()-end
            panel["clocks"].append(info)
            if i==1 or i%args.sample==0 or store:
                report["elapsed"]=perf_counter()-first
                _atomic_write_json(args.out,report)
                print(i, info["accepted"], round(info["wall"],3),
                      round(info["page_count"]/(100*c.population),3),
                      round(record["living_standard_mean"],2),
                      round(report["elapsed"],1), flush=True)
            if i==args.restart:
                del e,dev
                from scripts.parallel_lab.resident_trial import clear
                clear(cp)
                begin=perf_counter()
                e,dev=codec.restore(where,kernels)
                cp.cuda.get_current_stream().synchronize()
                if e.history[-1]!=snap or not np.array_equal(e.state.friend_id,stats.prev):
                    raise AssertionError("Wrong day or changed private addresses")
                panel["checks"].append(dict(day=i,restore=perf_counter()-begin))
    report["elapsed"]=perf_counter()-first
    panel["means"]={k:float(np.mean([x[k] for x in panel["clocks"]])) for k in (
        "wall","step","device","setup","export","market","report","save","observation","accepted",
        "proposed","stale","directed_trades")}
    if writer is not None:
        complete_from_journal(choices,panel,dev.readout.last[2][:,1])
    panel["final"]=panel["samples"][-1]
    panel["retention"]=stats.retention.finish()
    panel["peak_pages"]=max(t["page_count"] for t in panel["clocks"])/(args.population*100)
    panel["min_free"]=min(t["free"] for t in panel["clocks"])
    if args.days>=200:
        panel["economy"]=describe(panel["rows"],100)
    report["complete"]=True
    report["total_with_startup"]=perf_counter()-t0
    _atomic_write_json(args.out,report)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--root",required=True,type=Path,help="New lab folder; use a different run id for each job")
    parser.add_argument("--seed",type=int,default=2161)
    parser.add_argument("--population",type=int,default=20_000)
    parser.add_argument("--days",type=int,default=3000)
    parser.add_argument("--sample",type=int,default=50)
    parser.add_argument("--save",type=int,default=500)
    parser.add_argument("--restart",type=int,default=1500)
    parser.add_argument("--width",type=int,default=512)
    parser.add_argument("--pages",type=int,default=8)
    parser.add_argument("--half",action="store_true")
    parser.add_argument("--journal",action="store_true",help="Stream outgoing choices to disk instead of N squared bits")
    args=parser.parse_args()
    if (args.out.exists() or args.root.exists() or not 102<args.population<=(100000 if args.journal else 50000) or
            min(args.days,args.save,args.sample,args.width,args.pages)<1 or args.seed<0 or
            args.days>65535 or args.pages>13 or args.width>4096 or
            not 0<=args.restart<args.days or args.restart%args.save or
            args.save%args.sample or not args.root.parent.is_dir()):
        parser.error("Provide fresh destinations and valid measurement intervals")
    # Each live page stores 16 counts, a bit per increment and up to
    # 16 uint32 deltas. Reserve all pages plus the manifest and base.
    generation=(26_000+28*100+132*100*args.pages)*args.population+24_000_000
    expected=((args.days+args.save-1)//args.save)*generation+2_000_000_000
    if args.journal:
        expected+=4*args.days*args.population
    if shutil.disk_usage(args.root.parent).free<expected:
        parser.error("Not enough disk headroom for this run")
    _worker_setup(8)
    args.root.mkdir()
    with AwakeGuard():
        import cupy as cp
        execute(cp,args)


if __name__=="__main__":
    main()

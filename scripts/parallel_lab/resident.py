"""Streaming checkpoints for the dated GPU experiment, not production files.

Works at a completed day boundary. Each address is private and directed.
The manifest is written *last*. Restore checks size, source/schema, frame
lengths, live address ranges and SHA-256; it never deserializes Python objects.
A day checkpoint is not a GPU execution schedule: a continued concurrent
run may have a different legal sale order even though its opening is exact.
"""
from dataclasses import asdict, fields
from hashlib import sha256
import json
from pathlib import Path
import shutil

import numpy as np

from emergent_money.agent_wave_probe import array_fields
from emergent_money.backend import create_backend
from emergent_money.engine import SimulationEngine
from emergent_money.initialization import create_initial_state
from emergent_money.long_run import _atomic_write_json
from emergent_money.metrics import MetricsSnapshot
from scripts.measure_price_cycles import scaled_config
from scripts.parallel_lab import day
from scripts.parallel_lab.private_nvrtc import precise


CONTACT = ("friend_purchased", "friend_sold", "transparency")
# 'older' is overwritten from 'old' before the first transaction. Back
# addresses, clearing workspace and the latest report are likewise scratch.
GPU = ("live", "memory", "period", "wallet", "pending", "score", "links",
       "v", "signal", "old", "stamp", "prior_activity")
METRICS = ("_cycle_need_total", "_proposed_trade_count", "_accepted_trade_count",
           "_accepted_trade_volume", "_production_total", "_surplus_output_total",
           "_stock_consumption_total", "_leisure_extra_need_total", "_inventory_trade_volume")
BLOCK = 256
BYTE_COUNT = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)


class EmptyHistory:
    """Use the original talent draw and all ordinary initial values."""
    transparency_shape = (0, 0, 0)

    def __init__(self, config):
        self.config = config

    def __getattr__(self, field):
        return getattr(self.config, field)


def fresh(c):
    if (c!=scaled_config(c.seed,"retail",c.population,100,100) or
            not 100<c.population<=100_000):
        raise ValueError("This host has been sized for R, up to 100k with 100 goods and 100 contacts")
    backend = create_backend("numpy")
    state = create_initial_state(EmptyHistory(c), backend)
    e = SimulationEngine(c,backend,state)
    if any(getattr(e.state,key).size for key in CONTACT):
        raise ValueError("Host contact history was allocated")
    e._thin_device = True
    e._day_full = False
    return e


def full_for_test(e, dev):
    if e.config.population>10_000 or e.cycle<1 or e.cycle!=dev.cycle:
        raise ValueError("Full mirror only on small, completed verification days")
    if getattr(e, "_thin_device", False):
        for name in CONTACT:
            setattr(e.state, name, np.empty(e.config.transparency_shape, np.float32))
        e._thin_device = False
    dev.export(e, full=True, after_step=True)


def validate_links(links):
    n, k = links.shape
    for lo in range(0,n,2048):
        x = links[lo:lo+2048]
        y = np.sort(x,axis=1)
        if (x.min() < -1 or x.max() >= n or np.any(x==np.arange(lo,lo+len(x))[:,None]) or
                np.any((y[:,1:]==y[:,:-1]) & (y[:,1:]>=0))):
            raise ValueError("Invalid address in checkpoint")


def prefix(mask):
    if mask.dtype!=np.uint32 or mask.ndim!=2 or mask.shape[1]!=7 or np.any(mask[:,6]>255):
        raise ValueError("Expected 200 history bits per address")
    lengths = BYTE_COUNT[mask.view(np.uint8)].sum(axis=1, dtype=np.int32)
    rows = np.zeros(len(lengths)+1,np.int32)
    np.cumsum(lengths, out=rows[1:])
    return rows


def blocks(count):
    for lo in range(0,count,BLOCK):
        yield slice(lo,min(lo+BLOCK,count))


def state_tables(e, dev):
    for name in GPU:
        yield name, getattr(dev,name)
    for name in ("innate_efficiency", "cycle_time_budget"):
        yield name, getattr(e.state,name)
    for field in fields(e.state.market):
        x = getattr(e.state.market,field.name)
        if isinstance(x,np.ndarray):
            yield "market."+field.name, x
    # Active slot displays are derived on a full host export. Candidate
    # buffers are reset to zero and never read by this all-contact branch.
    for name in (*day.POSTINGS, "accepted_mask", "accepted_quantity"):
        yield "trade."+name, getattr(e.state.trade,name)


def layout(e, dev):
    return [[name, list(t.shape), t.dtype.str] for name,t in state_tables(e,dev)]


def fingerprint(info):
    body = {k:v for k,v in info.items() if k!="manifest_sha256"}
    return sha256(json.dumps(body,sort_keys=True,allow_nan=False).encode()).hexdigest()


class Stream:
    def __init__(self, file):
        self.file = file
        self.sha = sha256()

    def send(self, a):
        if not a.size:
            return
        data = memoryview(np.ascontiguousarray(a)).cast("B")
        self.sha.update(data)
        if self.file.write(data)!=len(data):
            raise OSError("Truncated snapshot write")

    def get(self, shape, dtype):
        a = np.empty(shape,dtype=dtype)
        if a.size:
            data = memoryview(a).cast("B")
            if self.file.readinto(data)!=len(data):
                raise ValueError("Truncated snapshot read")
            self.sha.update(data)
        return a


def packed_deltas(x):
    present = x > 0
    return np.packbits(present), x[present]


def read_deltas(reader, length):
    bits = reader.get((length+7)//8,np.uint8)
    present = np.unpackbits(bits)
    if present[length:].any():
        raise ValueError("Illegal padding")
    present = present[:length].astype(bool)
    y = reader.get(int(present.sum()), np.uint32)
    # A relationship has at most two 10k-offer stages per endpoint.
    # Since a close it can span its own turn and two counterparty turns.
    if np.any(y>60_000) or np.any(y==0):
        raise ValueError("Invalid number of later receipts")
    x = np.zeros(length, np.uint32)
    x[present] = y
    return x


class Archive:
    def __init__(self, cp, half=False):
        self.cp = cp
        self.half = half
        src = day.program(1,True,True,half)+"\n"+Path(__file__).with_suffix(".cu").read_text(encoding="utf-8")
        self.digest = sha256(src.encode()).hexdigest()
        self.module = precise(cp,src)
        self.pull = self.module.get_function("export_raw")
        self.push = self.module.get_function("import_raw")

    def write(self, dev, stream):
        cp = self.cp
        book = dev.pages
        mask, directory = book.args[:2]
        total = changed = exceptional = 0
        # Max scratch is independent of population, including the last
        # partial block. Never export unwritten buffer capacity.
        values = cp.empty(BLOCK*book.k*200,cp.float32)
        delta = cp.empty(values.size,cp.uint32)
        for group in blocks(book.n):
            lo,hi = group.start*book.k,group.stop*book.k
            words = mask[lo:hi].get()
            ptr = prefix(words)
            if not np.array_equal(directory[lo:hi,0].get(), np.diff(ptr)):
                raise ValueError("Divergent page directory")
            size = int(ptr[-1])
            self.pull(((hi-lo+127)//128,), (128,), (
                day.I(lo),day.I(hi-lo),cp.asarray(ptr),values,delta,*book.args))
            stream.send(words)
            raw = values[:size].get()
            if np.any(raw<0) or not np.isfinite(raw).all():
                raise ValueError("Non-physical counter")
            stream.send(raw)
            bits, hits = packed_deltas(delta[:size].get())
            stream.send(bits)
            stream.send(hits)
            total += size
            changed += len(hits)
            exceptional += int(np.sum(hits>=(15 if self.half else 224)))
        return dict(cells=total, changed=changed, exceptional=exceptional)

    def read(self, dev, stream):
        cp = self.cp
        book = dev.pages
        mask = book.args[0]
        if book.check()!=0:
            raise ValueError("Storage must start empty")
        values = cp.empty(BLOCK*book.k*200,cp.float32)
        delta = cp.empty(values.size,cp.uint32)
        for group in blocks(book.n):
            lo,hi = group.start*book.k,group.stop*book.k
            words = stream.get((hi-lo,7), np.uint32)
            ptr = prefix(words)
            size = int(ptr[-1])
            raw = stream.get(size, np.float32)
            if not np.isfinite(raw).all() or np.any(raw<0):
                raise ValueError("Invalid stored counter")
            increments = read_deltas(stream,size)
            mask[lo:hi].set(words)
            if size:
                values[:size].set(raw)
                delta[:size].set(increments)
                self.push(((group.stop-group.start+63)//64,), (64,), (
                    day.I(lo),day.I(hi-lo),cp.asarray(ptr),values,delta,*book.args))
        book.check()
        book.finished.fill(1)
        book.seeded.fill(1)

    def save(self, e, dev, root):
        if (self.half!=dev.fun.half or dev.config!=e.config or dev.cycle!=e.cycle or not e.history or
                e.history[-1].cycle!=dev.cycle or dev.recognise or
                not dev.fun.dated or dev.tx.size!=1 or not dev.readout or
                not dev.both or not dev.fast_schedule or getattr(dev,"at_boundary",False) is not e or
                not np.all(dev.pages.finished.get()==1) or not dev.pages.seeded.get()[0]):
            raise ValueError("This is not a completed Both dated GPU day")
        c = e.config
        if c.goods!=100 or c.acquaintances!=100:
            raise ValueError("Only 100/100 is supported")
        root = Path(root)
        root.mkdir(parents=True,exist_ok=True)
        folder = root/f"gpu_{dev.cycle:07d}"
        used = dev.pages.check()
        peak_bytes = 26_000*c.population+28*c.population*c.acquaintances+132*used
        if shutil.disk_usage(root).free < peak_bytes+500_000_000:
            raise OSError("Need room for a new generation")
        folder.mkdir()
        validate_links(e.state.friend_id)
        scalar = {x.name:getattr(e.state.market,x.name) for x in fields(e.state.market)
                  if not isinstance(getattr(e.state.market,x.name),np.ndarray)}
        with (folder/"body.bin").open("xb") as file:
            stream = Stream(file)
            for name, a in state_tables(e,dev):
                for piece in blocks(len(a)):
                    w = a[piece]
                    stream.send(w if isinstance(w,np.ndarray) else w.get())
            base_bytes = file.tell()
            counts = self.write(dev,stream)
            size = file.tell()
        doc = dict(version=1, cycle=e.cycle, config=asdict(c), mode=dev.mode,
                   block=BLOCK, width=dev.width, pages=dev.fun.pages, recorded=used,
                   schema=layout(e,dev), kernel=dev.fun.sha256, archive=self.digest,
                   counts=counts, base_bytes=base_bytes, bytes=size, sha256=stream.sha.hexdigest(),
                   history=[asdict(x) for x in e.history], scalar=scalar,
                   metrics={key:getattr(e,key) for key in METRICS}, revisions=e._desk_revisions)
        doc["manifest_sha256"] = fingerprint(doc)
        _atomic_write_json(folder/"manifest.json", doc)
        return folder, dict(day=e.cycle, bytes=size, meta=(folder/"manifest.json").stat().st_size,
                            base=base_bytes, sha256=doc["sha256"], **counts)

    def restore(self, root, kernels):
        root = Path(root)
        doc = json.loads((root/"manifest.json").read_bytes())
        if (doc.get("manifest_sha256")!=fingerprint(doc) or doc["version"]!=1 or
                doc["kernel"]!=kernels.sha256 or doc["archive"]!=self.digest or
                doc["mode"]!="Both" or doc["block"]!=BLOCK or
                self.half!=kernels.half or not kernels.dated or doc["pages"]!=kernels.pages):
            raise ValueError("Incompatible checkpoint metadata or implementation")
        path = root/"body.bin"
        if path.stat().st_size!=doc["bytes"]:
            raise ValueError("Wrong length for checkpoint")
        cfg = doc["config"]
        if not 100<cfg["population"]<=100_000:
            raise ValueError("Population outside supported range")
        c = scaled_config(cfg["seed"],"retail",cfg["population"],100,100)
        if json.loads(json.dumps(asdict(c)))!=cfg:
            raise ValueError("Not a supported configuration")
        e = fresh(c)
        dev = day.Day(self.cp,kernels,e,width=doc["width"],both=True,fast_schedule=True,device_report=True)
        if doc["schema"]!=layout(e,dev):
            raise ValueError("Incompatible active layout")
        with path.open("rb") as file:
            reader = Stream(file)
            for name,a in state_tables(e,dev):
                for part in blocks(len(a)):
                    x = reader.get(a[part].shape,a.dtype)
                    if np.issubdtype(x.dtype, np.floating) and not np.isfinite(x).all():
                        raise ValueError("Non-finite snapshot: "+name)
                    if name=="stamp" and (x.min() < -1 or x.max()>1):
                        raise ValueError("Invalid close order")
                    if isinstance(a,np.ndarray):
                        a[part]=x
                    else:
                        a[part].set(x)
            if file.tell()!=doc["base_bytes"]:
                raise ValueError("Misaligned private records")
            self.read(dev,reader)
            if (file.tell()!=doc["bytes"] or reader.sha.hexdigest()!=doc["sha256"] or
                    dev.pages.check()!=doc["recorded"]):
                raise ValueError("Checkpoint payload checksum or allocation mismatch")
        e.cycle = dev.cycle = int(doc["cycle"])
        e.history = [MetricsSnapshot(**x) for x in doc["history"]]
        if e.history[-1].cycle!=e.cycle:
            raise ValueError("Wrong last day")
        e._desk_revisions = doc["revisions"]
        for key in METRICS:
            setattr(e,key,doc["metrics"][key])
        for x in fields(e.state.market):
            if not isinstance(getattr(e.state.market,x.name),np.ndarray):
                setattr(e.state.market,x.name,doc["scalar"][x.name])
        dev.elastic.set(e.state.market.elastic_need)
        dev.export(e,full=False,after_step=True)
        validate_links(e.state.friend_id)
        dev.at_boundary = e
        return e,dev

"""Laboratory GPU day: independently selected address books, no forced reciprocal.

No CPU exchange search, transfers or end-of-turn decisions. The driver
schedules nonadjacent owners, calls the existing cultural basket/metrics
calculation on the host and can export an entire state for validation.
Only the explicitly supported R configuration is accepted.
"""
from copy import copy
from dataclasses import replace
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np

from emergent_money.legacy_cycle import LegacyCycleRunner
from scripts.measure_price_cycles import scaled_config
from scripts.parallel_lab import population
from scripts.parallel_lab.inventory import constants, VARIANTS
from scripts.parallel_lab.owner import FIELDS
from scripts.parallel_lab.private_nvrtc import precise


WIDE = FIELDS.index("memory0")
I = np.int32
F = np.float32
D = np.float64
MASK = (1 << 64) - 1
CALENDAR = ("needs_level", "recent_needs_increment", "period_time_debt", "time_remaining",
            "timeout", "period_failure", "periodic_spoilage")
POSTINGS = ("proposal_target_agent", "proposal_friend_slot", "proposal_need_good",
            "proposal_offer_good", "proposal_quantity", "proposal_score")
REPORT = ("produced_this_period", "efficiency", "purchase_price", "sales_price",
          "recent_purchases", "recent_sales", "recent_inventory_inflow", "role",
          "recent_purchase_value", "recent_sales_value", "recent_inventory_inflow_value",
          "sold_this_period", "purchased_last_period", "sold_last_period", "spoilage")
LOT = "lanes+deskserial1+ready+draw+daily+accounts+inbox+own"


def draw(stream):
    stream = (stream+0x9e3779b97f4a7c15) & MASK
    x = stream
    x = ((x ^ (x >> 30))*0xbf58476d1ce4e5b9) & MASK
    x = ((x ^ (x >> 27))*0x94d049bb133111eb) & MASK
    return stream, x ^ (x >> 31)


def calendar(n, seed, period):
    """Same independently generated day permutation as the Rust control."""
    state = int(seed) ^ 0x2deff38c6d130aa1 ^ 0xadca562c1e9c11da
    state = ((state + period*0xd1b54a32d192ed03) ^ (n*0xa7887a29ded95f4b)) & MASK
    ids = list(range(n))
    for upper in range(n, 1, -1):
        while True:
            state, x = draw(state)
            if x >= (1 << 64) % upper:
                break
        j = x % upper
        ids[j], ids[upper-1] = ids[upper-1], ids[j]
    return np.array(ids, dtype=I)


def parameters(c, base):
    if (c != scaled_config(c.seed, "retail", c.population, c.goods, c.acquaintances)
            or not 64 <= c.goods <= 128 or not 1 <= c.acquaintances <= 128
            or c.seed < 0 or c.population > 100_000 or not (base == base[0]).all()):
        raise ValueError("This trial implements only the R valuation and consumption rules")
    h = c.experimental_endogenous_standardization_need_power
    mean = sum(float(x) for x in base[0])/c.goods
    scale = [max(1., c.history*(float(x)/mean)**h) for x in base[0]]
    owner = [c.initial_efficiency, c.gifted_efficiency_floor, c.initial_transparency,
             F(c.stock_limit_multiplier), c.activity_discount, c.stock_spoil_threshold,
             c.price_reduction, F(c.price_hike), c.price_leap, c.min_trade_quantity,
             c.max_stocklimit_decrease, c.max_stocklimit_increase, c.max_efficiency_downgrade,
             c.max_efficiency_upgrade, c.use_value_price_floor_fraction,
             c.experimental_endogenous_standardization_strength, c.experimental_retail_hold_bid]
    head = np.array([*owner, *scale, *c.storage_spoilage_rates(), *c.storage_target_multipliers()], D)
    rules = np.array([c.cycle_time_budget, c.max_needs_increase, c.max_needs_reduction,
                      c.lifestyle_promotion_threshold, c.small_needs_increase,
                      c.small_needs_reduction, c.switch_time, c.history], F)
    return head, rules, constants(c)


def program(pages=False, small=False, dated=False, half=False):
    def read(name):
        return Path(__file__).with_name(name+".cu").read_text(encoding="utf-8")
    src = (("#define HALF_TAG 1\n" if half else "")+f"#define DATED {int(dated)}\n#define PACK_TX {int(small)}\n#define BIT_BOOK {int(small)}\n#define PAGES {int(bool(pages))}\n#define FULL_DAY 1\n#define SHARED_COUNTER 1\n#define INVENTORY_PASS 1\n" +
           VARIANTS["delta"]+"namespace closing {\n"+read("owner")+"\n}\n")
    # Keep one basket implementation, including the previous stand-alone
    # pass and its replay tests. Insert the bank after the base types.
    head, sep, body = read("inventory").partition("struct Market {")
    if not sep:
        raise ValueError("Missing common bank insertion point")
    paging = read("day_pages")+"\n" if pages else ""
    lookup = read("day_quotes")+"\n" if dated else ""
    return src+head+read("day_visibility")+"\n"+paging+lookup+read("day_book")+"\n"+sep+body+"\n"+read("day")


class Kernels:
    def __init__(self, cp, pages=0, small=False, dated=False, half=False):
        if half and not dated:
            raise ValueError("Half tags need the dated bank")
        self.half = half
        if dated and not small:
            raise ValueError("Dated bank requires bit-indexed counts")
        self.dated = dated
        if small and not pages:
            raise ValueError("Compressed device needs a positive page count")
        self.small = small
        self.pages = pages
        source = program(pages, small, dated, half)
        self.sha256 = hashlib.sha256(source.encode()).hexdigest()
        self.module = precise(cp, source)
        for key in ("publish", "morning", "prepare", "supply", "packet", "inventory", "finish", "contacts", "circulation"):
            setattr(self, key, self.module.get_function(key))


        if dated:
            self.assemble_tx = self.module.get_function("assemble_tx")
        if small:
            self.load_tx = self.module.get_function("load_tx")
            self.store_tx = self.module.get_function("store_tx")
        if pages:
            for key in ("init_pages", "pack_history", "unpack_history"):
                setattr(self, key, self.module.get_function(key))


class Pages:
    """The index and the page pool contain every changed f32 bit pattern.

    Each block owns a range of at most 16 cells for a single directed
    address. Allocation occurs during trades; reclamation is only allowed
    after the last trade of the day. An overflow invalidates the run.
    """
    def __init__(self, cp, kernels, s, pages, discount=None, *, empty_shape=None):
        self.cp, self.fun = cp, kernels
        n, k, g = s.friend_sold.shape if empty_shape is None else empty_shape
        self.n, self.k, self.g = n, k, I(g)
        self.cap = n*k*pages
        self.small = kernels.small
        if not (1 <= pages <= 13 and 1 <= g <= 100 and (self.cap if kernels.small else self.cap * 16) < 2**31):
            raise ValueError("Invalid history page count, index width or product layout")
        self.block = min(n, 512)
        self.b = cp.empty((self.block, k, g), F)
        self.h = cp.empty_like(self.b)
        self.head = cp.zeros(2, I)
        pool = cp.empty(self.cap*16, F)
        directory = cp.zeros((n*k, 14), I)
        lookup = cp.zeros((n*k, 7), cp.uint32) if self.small else cp.zeros((n*k, 2*g), cp.uint8)
        slots = cp.empty(self.cap, I)
        self.args = (lookup, directory, pool, slots, self.head, I(self.cap))
        if kernels.dated:
            if not discount or not 0. < discount <= 1.:
                raise ValueError("Invalid daily discount")
            self.finished = cp.zeros(n, I)
            self.seeded = cp.zeros(1, I)
            self.later = cp.empty(self.cap*(8 if kernels.half else 16), cp.uint8)
            self.extras = cp.zeros((n, 129 if kernels.half else 33), cp.uint32)
            self.args += self.later, self.extras, self.finished, self.seeded, F(discount), I(k)
        kernels.init_pages(((self.cap+255)//256,), (256,), (I(self.cap), slots))
        if empty_shape is None:
            self.transfer(s, True)
        self.start = self.check()

    def check(self):
        used, failed = self.head.get().tolist()
        if failed == 3:
            raise ValueError("Missing address or product in exception bank")
        if failed == 2:
            raise OverflowError("History exception capacity exhausted: reject this entire run")
        if failed or used < 0 or used > self.cap:
            raise MemoryError(f"History page limit {self.cap}, high-water failure: reject this entire run")
        return used

    def visibility(self, tensor, host, upload):
        # Stream through the counter staging buffer. Nothing is rounded
        # and a checkpoint with out-of-range values must be rejected.
        if not self.small or host.dtype != F or host.shape != (self.n, self.k, self.g):
            raise ValueError("Unexpected visibility table")
        fault = self.cp.zeros(1, I)
        for start in range(0, self.n, self.block):
            hi = min(start+self.block, self.n)
            chunk = self.b[:hi-start]
            inputs = (np.uint64(start*self.k*int(self.g)), I(chunk.size))
            grid = ((chunk.size+255)//256,)
            if upload:
                chunk.set(host[start:hi])
                self.fun.store_tx(grid, (256,), (*inputs, chunk, tensor, fault))
            else:
                self.fun.load_tx(grid, (256,), (*inputs, chunk, tensor))
                chunk.get(out=host[start:hi])
        if upload and int(fault.get()[0]):
            raise ValueError("Visibility outside lossless domain")

    def transfer(self, s, upload):
        for start in range(0, self.n, self.block):
            hi = min(start+self.block, self.n)
            count = hi-start
            selection = slice(start, hi)
            b = s.friend_purchased[selection]
            h = s.friend_sold[selection]
            task = (I(start*self.k), I(count*self.k), self.g, self.b, self.h, *self.args)
            if upload:
                self.b[:count].set(b)
                self.h[:count].set(h)
                self.fun.pack_history(((count*self.k+127)//128,), (128,), task)
            else:
                self.fun.unpack_history(((count*self.k*int(self.g)+127)//128,), (128,), task)
                self.b[:count].get(out=b)
                self.h[:count].get(out=h)


class Day:
    def __init__(self, cp, kernels, e, *, width=256, trace_limit=0, both=False, fast_schedule=False, recognise=False,
                 device_report=False):
        self.cp = cp
        self.fun = kernels
        self.both = both
        self.recognise = recognise
        if recognise and e.cycle != 0:
            raise ValueError("Receiver memory experiment must start with an empty economy")
        self.fast_schedule = fast_schedule
        self.mode = "Both" if both else "Own"
        self.stream = cp.cuda.get_current_stream()
        self.width = width
        self.trace_limit = trace_limit
        self.cycle = e.cycle
        self.config = c = e.config
        s = e.state
        n, g, k = c.population, c.goods, c.acquaintances
        self.p, self.g, self.k = I(n), I(g), I(k)
        pars = parameters(c, s.base_need)
        if not (1 <= width <= 4096 and 0 <= trace_limit <= k*g):
            raise ValueError("Invalid trial or trace width")
        thin = getattr(e, "_thin_device", False)
        if thin:
            if (not kernels.dated or not device_report or e.cycle or np.any(s.friend_id!=-1) or
                    s.friend_sold.size or s.friend_purchased.size or s.transparency.size):
                raise ValueError("Empty private book only on a fresh resident GPU economy")
        else:
            population.reverse_slots(s.friend_id)
        self.at_boundary = None
        cells = n*g
        if (s.stock.dtype != D or s.price_observations.shape != (n, g, 9) or
                s.transparency.dtype != F or s.friend_id.dtype != I):
            raise ValueError("Unexpected device schema")
        if not thin and getattr(e, "_day_full", True) is False:
            raise ValueError("Incomplete host report cannot initialize a device day")
        cp.get_default_memory_pool().free_all_blocks()
        free = cp.cuda.runtime.memGetInfo()[0]
        books = n*k*g*8
        if kernels.pages:
            books = n*k*((28 if kernels.small else g*2)+14*4+kernels.pages*68) + min(n, 512)*k*g*8
        estimated = (n*k*g*(3 if kernels.small else 4) + books + (WIDE*4+9*8)*cells + n*k*(32+8*int(recognise)) + cells*45 + 10_000_000 +
                     width*((9*g+k*(1+8*g))*4+2*(k+1)*g*8+k*g*4+240*trace_limit))
        initial_tx = True
        if kernels.dated:
            initial_tx = not thin and not all(np.all(s.transparency[i:i+512]==F(c.initial_transparency))
                                 for i in range(0,n,512))
            estimated += n*k*(16*kernels.pages+8)+cells*16+n*140
            if not initial_tx:
                estimated -= n*k*g*3
            if kernels.half:
                estimated += n*384 - n*k*8*kernels.pages
        if free < estimated*1.1 + 500_000_000:
            raise MemoryError(f"Device memory insufficient: {estimated} plus safety vs {free}")
        start = cp.get_default_memory_pool().used_bytes()
        self.c, self.rules, self.cfg = map(cp.asarray, pars)
        self.live = cp.empty((n, WIDE, g), F)
        self.memory = cp.empty((n, 9, g), D)
        for lo in range(0, n, 1024):
            piece = slice(lo, min(n, lo+1024))
            packed = np.empty((piece.stop-lo, WIDE, g), F)
            for j, field in enumerate(FIELDS[:WIDE]):
                if field in ("effective_need", "stock"):
                    packed[:, j] = 0.
                else:
                    raw = getattr(s, field)[piece]
                    if raw.dtype == I and np.max(np.abs(raw.astype(np.int64))) >= (1 << 24):
                        raise ValueError("Counter cannot be packed exactly")
                    packed[:, j] = raw
            self.memory[piece].set(np.ascontiguousarray(s.price_observations[piece].transpose(0, 2, 1)))
            self.live[piece].set(packed)
        self.period = cp.asarray(np.column_stack([getattr(s, key) for key in CALENDAR]), dtype=F)
        self.wallet = cp.asarray(s.stock)
        self.pending = cp.empty_like(self.wallet, dtype=F)
        self.elastic = cp.asarray(s.market.elastic_need)
        self.signal = cp.empty_like(self.wallet)
        self.seen = cp.empty_like(self.wallet, dtype=F)
        self.links = cp.asarray(s.friend_id)
        self.back = cp.empty_like(self.links)
        self.v = cp.asarray(s.friend_activity)
        self.pages = (Pages(cp, kernels, s, kernels.pages, c.activity_discount,
                            empty_shape=(n,k,g) if thin else None) if kernels.pages else None)
        self.extra = self.pages.args if self.pages else ()
        self.b = self.pages.b if self.pages else cp.asarray(s.friend_purchased)
        self.h = self.pages.h if self.pages else cp.asarray(s.friend_sold)
        if kernels.small:
            if not (.5 <= c.initial_transparency <= 1. and
                    0. <= c.experimental_endogenous_standardization_strength <= 1.):
                raise ValueError("The reduced representation does not apply to this rule")
            if initial_tx:
                self.tx = cp.empty((n,k,g,3), cp.uint8)
                self.pages.visibility(self.tx, s.transparency, True)
            else:
                self.tx = cp.empty(1, cp.uint8)
        else:
            self.tx = cp.asarray(s.transparency)
        if hasattr(e, "_desk_scores"):
            if e._desk_day+1 != self.cycle or e._desk_mode != self.mode:
                raise ValueError("Wrong restart book")
            self.score = cp.asarray(e._desk_scores.reshape(n, k))
        else:
            self.score = cp.zeros((n, k), D)
        self.changes = cp.empty((n,5), I)
        self.calls = cp.zeros(n*k if recognise else 1, F)
        self.prior_calls = cp.empty_like(self.calls)
        self.customer = (I(both), cp.empty(n, I), cp.empty(n, I), cp.empty(n*k if both else 1, I),
                         cp.empty(n*k if both else 1, D), cp.zeros(1, I), I(recognise), self.calls)
        self.totals = cp.empty((n, 13), D)
        self.losses = cp.empty((n, g), D)
        self.status = cp.empty((2, n, 3), I)
        self.locks = cp.zeros(n, I)
        self.idle = cp.empty(width, I)
        self.pay = cp.empty(width, I)
        self.image = cp.empty((width, (k+1)*g), D)
        self.local = cp.empty_like(self.image)
        self.evidence = cp.empty((width, k*g), F)
        self.info = cp.empty((width, 9*g+k*(1+8*g)), F)
        self.trace = cp.empty((width, max(1, trace_limit), 13), D)
        self.serial = cp.zeros(1, I)
        self.tickets = cp.empty((width, max(1, trace_limit)), I)
        self.order = cp.empty(n, I)
        self.readout = None
        if device_report:
            from scripts.parallel_lab.readout import Reports
            self.readout = Reports(self)
        self.fun.publish((n,), (128,), (self.g, self.live, self.c, self.signal))
        self.quote_inputs = self.finish_inputs = self.contact_inputs = ()
        if kernels.dated:
            self.stamp = cp.full((n,k), -2 if initial_tx else -1, I)
            self.prior_activity = cp.empty((n,k), F)
            self.finish_rank = cp.empty(n, I)
            self.older = self.signal.copy()
            self.old = self.signal.copy()
            self.quote_inputs = (self.prior_activity,self.stamp,self.older,self.old,
                                 self.signal,self.c,self.finish_rank)
            self.finish_inputs = (self.prior_activity,self.stamp,self.finish_rank)
            self.contact_inputs = (self.stamp,)
        self.stream.synchronize()
        self.allocated = cp.get_default_memory_pool().used_bytes()-start

    def begin_quotes(self, ordered):
        self.cp.copyto(self.older, self.old)
        self.cp.copyto(self.old, self.signal)
        self.pages.finished.fill(0)
        # Non-neighbours may share one service group. Directly connected
        # persons never do, so their relative positions give the right date.
        rank = np.empty_like(ordered)
        rank[ordered] = np.arange(len(rank),dtype=I)
        self.finish_rank.set(rank)

    def decode_quotes(self, table):
        pages = self.pages
        for start in range(0, pages.n, pages.block):
            hi = min(start+pages.block,pages.n)
            chunk = pages.b[:hi-start]
            inputs = (I(start*pages.k), I((hi-start)*pages.k), self.g, self.k,
                      self.links, self.live, self.tx, chunk, *self.extra,*self.quote_inputs)
            self.fun.assemble_tx(((chunk.size+255)//256,), (256,), inputs)
            chunk.get(out=table[start:hi])

    def schedule(self, e):
        n = self.config.population
        if self.width == 1:
            ids = calendar(n, self.config.seed, self.cycle)
            return ids, np.ones(n, dtype=I), dict(groups=n, peak=1, mean=1.)
        links = e.state.friend_id
        seed = self.config.seed+1_000_003*self.cycle
        if self.fast_schedule:
            groups, stats = population.fast_batches(links, seed, self.width)
        else:
            groups, stats = population.batches(links, self.back.get(), "colour", seed, self.width)
        return np.concatenate(groups), np.asarray([len(group) for group in groups], I), stats

    def trade(self, ids, stage):
        count = len(ids)
        grid, workers = (count,), (128,)
        g, k = self.g, self.k
        cap = self.trace_limit or int(g*k)
        self.fun.packet((count, int(k)+1), workers, (g, k, ids, self.links, self.back,
            self.live, self.tx, self.h, self.wallet, F(self.config.initial_transparency),
            I(stage), self.info, self.image, I(self.recognise), self.prior_calls, *self.extra, *self.quote_inputs))
        self.fun.inventory(grid, workers, (g, k, I(cap), I(bool(self.trace_limit)),
            ids, self.cfg, self.info, self.image, self.local, self.evidence, self.idle,
            self.trace, self.pay, self.trace, self.locks, self.wallet, self.serial,
            self.tickets, self.idle, I(65536), self.info, self.h, self.back, self.losses,
            self.status[stage], I(stage), self.pending, self.live, self.memory, self.v, self.b, self.score, self.totals, *self.customer, *self.extra))
        if self.trace_limit:
            length = self.idle[:count].get()
            if np.any(length < 0):
                raise ValueError("Incomplete owner search", stage, length)
            mask = np.arange(self.trace_limit)[None, :] < length[:, None]
            traces = self.trace[:count].get()[mask]
            if len(traces):
                self.journal.append(traces)
                self.ticket.append(self.tickets[:count].get()[mask])

    def visit(self, ids):
        m = len(ids)
        grid, workers = ((m+31)//32,), (32,)
        first = (I(m), self.g, ids)
        terms = (self.rules, self.c)
        personal = (self.live, self.period, self.wallet, self.pending, self.totals)
        self.fun.prepare(grid, workers, (*first, *terms, self.elastic, *personal))
        self.trade(ids, 0)
        self.fun.supply(grid, workers, (*first, I(0), *terms, *personal))
        self.trade(ids, 1)
        self.fun.supply(grid, workers, (*first, I(1), *terms, *personal))
        self.fun.finish((m,), (128,), (self.g, self.k, ids, self.links, self.c, self.live, self.memory,
                 self.period, self.wallet, self.v, self.b, self.h, self.tx, self.signal, *self.extra, *self.finish_inputs))

    def export(self, e, *, full, after_step=False):
        if full and getattr(e, "_thin_device", False):
            raise ValueError("No complete contact mirror")
        s = e.state
        self.links.get(out=s.friend_id)
        self.v.get(out=s.friend_activity)
        self.wallet.get(out=s.stock)
        self.pending.get(out=s.need)
        self.period_host = self.period.get()
        for j, key in enumerate(CALENDAR):
            getattr(s, key)[:] = self.period_host[:, j]
        if full:
            for lo in range(0, int(self.p), 1024):
                selection = slice(lo, lo+1024)
                block = self.live[selection].get()
                for j, field in enumerate(FIELDS[:WIDE]):
                    if field not in ("effective_need", "stock"):
                        getattr(s, field)[selection] = block[:, j]
                s.price_observations[selection] = self.memory[selection].get().transpose(0, 2, 1)
            if self.pages:
                self.pages.transfer(s, False)
            else:
                self.b.get(out=s.friend_purchased)
                self.h.get(out=s.friend_sold)
            if self.fun.dated:
                self.decode_quotes(s.transparency)
            elif self.fun.small:
                self.pages.visibility(self.tx, s.transparency, False)
            else:
                self.tx.get(out=s.transparency)
            e._desk_scores = self.score.get().ravel()
            e._desk_mode = self.mode
            e._desk_day = self.cycle-1 if after_step else self.cycle
            if after_step and self.readout:
                e._prepare_trade_frontier()
        else:
            # Market, scalar metrics, inequality and role diagnostics only.
            # Do not publish this partial host state or let it be resumed.
            fields = ("role", "produced_this_period", "efficiency", "spoilage") if self.readout else REPORT
            for field in fields:
                j = FIELDS.index(field)
                getattr(s, field)[:] = self.cp.ascontiguousarray(self.live[:, j]).get()
        e._day_full = full
        e._receiver_trial = self.recognise

    def compact_snapshot(self, e):
        self.fun.circulation((int(self.p),), (128,), (self.g, self.k, self.links,
            self.b, self.h, self.seen, *self.extra))
        m = self.seen.get()[:, None, :]
        # Only the read-only, global headline uses this view, never an
        # individual seller, a checkpoint or the more detailed local report.
        shell = copy(e)
        shell.state = replace(e.state, friend_id=np.zeros((len(m), 1), I),
                              friend_purchased=m, friend_sold=np.zeros_like(m))
        shell._network_density = e._network_density
        return shell.snapshot_metrics()

    def step(self, e, *, full=True, verify_compact=False):
        if e.cycle != self.cycle or e.config != self.config:
            raise ValueError("Stale host or incompatible configuration")
        if full and getattr(e, "_thin_device", False):
            raise ValueError("This host has no full history mirror")
        self.at_boundary = None
        fun, c = self.fun, self.config
        start = perf_counter()
        runner = LegacyCycleRunner(e)
        runner._reset_cycle_state()
        if self.both:
            self.customer[1].fill(-1)
            self.customer[2].fill(-1)
            self.customer[3].fill(-2)
        if self.recognise:
            self.cp.copyto(self.prior_calls, self.calls)
        self.losses.fill(0.)
        self.totals.fill(0.)
        self.status.fill(-10)
        self.serial.fill(0)
        self.journal, self.ticket = [], []
        fun.morning((int(self.p),), (128,), (self.g, self.k, self.rules, self.c, self.elastic,
            self.live, self.period, self.score, self.links, self.back))
        ordered, widths, stats = self.schedule(e)
        if self.fun.dated:
            self.begin_quotes(ordered)
        self.order.set(ordered)
        self.stream.synchronize()
        setup = perf_counter()
        pos = 0
        for width in widths.tolist():
            self.visit(self.order[pos:pos+width])
            pos += width
        if self.recognise:
            self.calls *= F(c.activity_discount)
        fun.contacts((int(self.p),), (128,), (self.p, self.g, self.k, np.uint64(c.seed),
            np.uint64(self.cycle), F(c.initial_transparency), self.links, self.score,
            self.v, self.b, self.h, self.tx, self.changes, *self.customer, *self.extra, *self.contact_inputs))
        if fun.dated:
            self.pages.seeded.fill(1)
            if self.tx.size>1:
                # After the first day both endpoints' prior quotes can be
                # recovered from local records. No original table required.
                self.tx = self.cp.empty(1,self.cp.uint8)
        self.stream.synchronize()
        usage = self.pages.check() if self.pages else None
        device = perf_counter()
        self.counts = status = self.status.get()
        if self.customer[5].get()[0]:
            raise OverflowError("Inexact counter increment: reject this entire run")
        if np.any(status < 0) or self.locks.get().any() or pos != self.p:
            raise ValueError("Incomplete or unsafe settlement", np.argwhere(status < 0)[:5])
        self.export(e, full=full)
        output = perf_counter()
        self.ordered = ordered
        self.ledger = rows = self.totals.get()
        agg = rows[ordered].sum(0)
        e._cycle_need_total, e._stock_consumption_total = map(float, agg[:2])
        e._production_total = float(agg[2]+agg[3])
        e._surplus_output_total = float(agg[3])
        e._accepted_trade_volume = float(agg[4])
        e._inventory_trade_volume = float(agg[5])
        attempted, accepted, stale = map(int, status.sum((0, 1)))
        e._proposed_trade_count = attempted-stale
        e._accepted_trade_count = accepted
        trade = e.state.trade
        active = status[:, :, 1].sum(0)>0
        for j, field in enumerate(POSTINGS):
            getattr(trade, field)[active] = rows[active, j+6]
        trade.accepted_mask[:] = active
        trade.accepted_quantity[:] = trade.proposal_quantity
        one_way = int(agg[12])
        e._desk_revisions = [one_way, accepted-one_way, *self.changes.get().sum(0).tolist()]
        market = e.state.market
        market.periodic_tce_cost[:] = self.losses.get()[ordered].sum(0)
        market.periodic_spoilage[:] = e.state.spoilage[ordered].sum(0)
        if self.readout and not full:
            # Nothing on the device reads the host's ranked slot display.
            # Every contact is still eligible. Rebuild on every full export.
            runner._evaluate_market_prices()
            market.losers = int(np.count_nonzero(e.state.period_time_debt < -runner.period_length))
        else:
            runner._finalize_cycle_after_agent_loop()
        self.elastic.set(market.elastic_need)
        e.cycle += 1
        self.cycle += 1
        if self.readout:
            snapshot = self.readout.snapshot(self, e)
        else:
            snapshot = e.snapshot_metrics() if full else self.compact_snapshot(e)
        if verify_compact and not self.readout:
            if not full or snapshot != self.compact_snapshot(e):
                raise AssertionError("Compact and original metrics differ")
        market.total_stock_previous = snapshot.stock_total
        e.history.append(snapshot)
        self.stream.synchronize()
        end = perf_counter()
        data = dict(setup=setup-start, device=device-setup, export=output-device,
                    market=end-output, total=end-start, layout=stats, population=c.population,
                    page_count=usage, start=e.cycle-1, full=full, accepted=accepted, proposed=attempted-stale,
                    stale=stale, directed_trades=int(agg[12]), peak=int(status[:, :, 0].max()),
                    inventory=int(status[1, :, 1].sum()), consumption=int(status[0, :, 1].sum()))
        self.at_boundary = e
        return snapshot, data

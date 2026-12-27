"""Identify new inventory from actual production batches, not a difference of large balances."""
import struct

import numpy as np

from scripts.price_assortment_fills import audit_fills
from scripts.price_chain_events import (Recorder, domestic, events, settlements, MADE, OPEN,
                                       SPOIL, USE)
from scripts.price_material_audit import flows
from scripts.price_supplier_focus import F, OPENING, choose, opening_turn

KEYS = (*OPENING, "purchase_price")


def add_movements(stock, who, item, gross, other, net):
    """Match the order of sales and receipts for each cell, including interleaved uses."""
    if np.any(item==other) or np.any(gross<0.) or np.any(net<0.):
        raise ValueError("Invalid pair or amount")
    indices = who.repeat(2),np.column_stack((item,other)).ravel()
    np.add.at(stock,indices,np.column_stack((-gross,net)).ravel())
    if stock.min() < 0.:
        raise ValueError("Negative stock in trade log")


def trained(c, pre, s, t, tick, batches=None):
    plan = opening_turn(c,pre,s,t)
    r = choose(c,pre,s.talent_mask,s.base_need,plan)
    extra,partial = audit_fills(c,pre,plan,r,tick)
    counted = plan["own"] + r["exact"]
    for a,row in partial.items():
        counted[a] = row
    physical = r["exact"].astype(float)
    stock = plan["before"] + physical
    for log in extra:
        a = log["actor"]
        for fill in log["batches"]:
            g = fill["good"]
            # The stock takes two f32-sized receipts into f64. The published
            # counter may round away the entire second batch.
            if batches is not None:
                batches.append((a,g,fill["first"],fill["refill"]))
            physical[a,g] = fill["first"]+fill["refill"]
            stock[a,g] = (plan["before"][a,g]+fill["first"])+fill["refill"]
    return stock,physical,counted,plan["own"],r["remaining"],len(extra)


def spare_batches(stock, counted, time, limit, bids, talent):
    """After trading surplus, a spare-time batch costs one time unit per item."""
    eligible = (talent<=0.) & (bids>=0.)
    produced = np.zeros_like(stock)
    # A full shelf cannot be selected again: a cap <= the period budget
    # rounds by less than one unit. Check progress even on unexpected inputs.
    left = time.copy()
    if not np.isfinite(left).all() or np.max(left) >= 2**24:
        raise ValueError("Invalid time or potentially repeated untrained fill")
    for turn in range(stock.shape[1]+1):
        ids = np.flatnonzero(left >= 1.)
        if not len(ids):
            break
        room = (limit[ids].astype(float)-stock[ids]).astype(F)
        scores = np.where(eligible[ids] & (room>1.), bids[ids], -np.inf)
        g = scores.shape[1]-1-scores[:,::-1].argmax(axis=1)
        pos = np.flatnonzero(scores[np.arange(len(ids)),g] >= 0.)
        if not len(pos):
            break
        ix = ids[pos],g[pos]
        amount = np.minimum(left[ix[0]],room[pos,g[pos]])
        if np.any(produced[ix]>0.) or turn>=stock.shape[1]:
            raise ValueError("Unexpected second spare fill")
        produced[ix] = amount
        stock[ix] += amount
        counted[ix] += amount
        left[ix[0]] -= amount
    return produced,left


def close_shelf(c, s, stock):
    """Forward spoilage at the end of the turn, before later counterparties."""
    rate = np.asarray(c.storage_spoilage_rates(), dtype=F).astype(float)
    multiple = np.asarray(c.storage_target_multipliers(),dtype=F).astype(float)
    if np.any((rate<0.)|(rate>1.)) or np.any(multiple<0.):
        raise ValueError("Invalid storage settings")
    needs = s.base_need+(s.needs_level[:,None]-F(1.)).clip(min=0)*s.market.previous_elastic_need
    limit = s.stock_limit.astype(float)
    reserve = float(F(c.stock_limit_multiplier))*multiple*needs
    applies = (stock>reserve)&(stock>c.stock_spoil_threshold*limit)&(stock>limit)
    loss = np.where(applies,(stock-limit)*rate,0.)
    np.testing.assert_array_equal(loss.astype(F),s.spoilage)
    stock -= loss
    return loss


def forward(c, pre, s, t, tick, opening):
    if (pre["stock"].dtype!=np.float64 or c.legacy_extra_demand_round or not c.basic_round_elastic
            or c.experimental_consumption_rule!="baseline" or c.initial_efficiency!=1.):
        raise ValueError("Expected serial, precise, baseline-first accounts")
    delta,start = flows(pre["stock"],t)
    target = s.base_need+(s.needs_level[:,None]-F(1.)).clip(min=0)*s.market.previous_elastic_need
    low = s.needs_level < F(c.small_needs_increase)
    target[low] = s.base_need[low]
    taken = np.minimum(start,target)
    a,b,x,y = (t[k] for k in ("actor","peer","x","y"))
    direct = np.zeros_like(start)
    inv = t["inventory"]
    np.add.at(direct,(a[~inv],x[~inv]),t["x_net"][~inv])
    batches = []
    stock, skill, counted, own, time, extra = trained(c,pre,s,t,tick,batches)
    add_movements(stock,a[inv],y[inv],t["y_gross"][inv],x[inv],t["x_net"][inv])
    spare,left = spare_batches(stock,counted,time,pre["stock_limit"],pre["purchase_price"],s.talent_mask)
    np.testing.assert_array_equal(counted,s.produced_this_period)
    np.testing.assert_array_equal(left,s.time_remaining)
    spoiled = close_shelf(c,s,stock)
    late = a>b
    add_movements(stock,b[late],x[late],t["x_gross"][late],y[late],t["y_net"][late])
    np.testing.assert_array_equal(stock,s.stock)
    made = skill + spare
    residual = s.stock-pre["stock"]-delta+direct+taken+spoiled
    report = dict(cycle=tick, cells=int(stock.size), repeated=extra,
                  negative=int(np.sum(residual < -1.e-7)),
                  ghost=int(np.sum((made==0.)&(residual>=1.e-9))),
                  ghost_units=float(residual[(made==0.)&(residual>=1.e-9)].sum()),
                  minimum=float(residual.min()), maximum=float(np.abs(residual-made).max()))
    # Addition into the scalar stock must also see the two distinct credits.
    trained_events = []
    if batches:
        refill = np.zeros_like(skill)
        for i,j,initial,tail in batches:
            if refill[i,j]>0.:
                raise ValueError("Unexpected third trained batch")
            skill[i,j],refill[i,j] = initial,tail
        trained_events.append(domestic(refill,MADE,2))
    groups = ([domestic(pre["stock"],OPEN,-1)] if opening else []) + [
        domestic(taken,USE,0), settlements(t), domestic(skill,MADE,2), *trained_events,
        domestic(spare,MADE,4), domestic(spoiled,SPOIL,5)]
    k,rows = map(np.concatenate,zip(*groups))
    ledger = rows[np.argsort(k,kind="stable")]
    counts = dict(own=own.sum(axis=0,dtype=float),stock=taken.sum(axis=0),direct=direct.sum(axis=0),
                  production=made.sum(axis=0),spoiled=spoiled.sum(axis=0),
                  received=direct.sum(axis=0)+taken.sum(axis=0))
    return ledger,counts,report


class Chronological(Recorder):
    """Keep the original 30-good control intact, verify it independently against actual batches."""
    def record(self, e, pre, trades, *, keep_original=True):
        n = e.cycle
        if n!=self.first+len(self.rows) or n>self.last:
            raise ValueError("Out-of-order cycle")
        rows,counts,checked = forward(e.config,pre,e.state,trades,n,n==self.first)
        if self.goods==30 and keep_original:
            prior,old = events(e.config,pre["stock"],pre["efficiency"],e.state,trades,n==self.first)
            for k,amount in counts.items():
                np.testing.assert_allclose(amount,old[k],rtol=2.e-9,atol=1.e-6)
            # Retain bit-identical book of the signed 30-product reference.
            rows, counts = prior, old
        self.rows.append(counts)
        self.write(struct.pack("<II",n,len(rows)))
        self.write(rows.tobytes())
        self.write(e.state.stock.astype("<f8",copy=False).tobytes())
        return checked

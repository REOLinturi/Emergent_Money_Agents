//! Offline observation only. No simulated agent sees these results.
use super::*;

/// Unpublished terms at the opening or close of the consumption session.
/// Only the payer's balance is left unbounded; the offline ledger supplies it.
#[derive(Default)]
pub(super) struct Quotes {
    pub(super) before: bool,
    pub(super) reserve: bool,
    pub(super) substitutes: Vec<f64>,
    pub(super) trades: Vec<f64>,
    pub(super) opened: Vec<f64>,
    pub(super) closed: Vec<f64>,
    pub(super) rows: Vec<f64>,
}

impl Quotes {
    pub(super) fn finish(self, engine: &Bound<'_, PyAny>) -> PyResult<()> {
        let py = engine.py();
        if self.reserve {
            engine.setattr("_reserve_rows", self.substitutes.into_pyarray_bound(py))?;
        }
        engine.setattr("_quote_trades", self.trades.into_pyarray_bound(py))?;
        engine.setattr("_quote_opened", self.opened.into_pyarray_bound(py))?;
        engine.setattr("_quote_closed", self.closed.into_pyarray_bound(py))?;
        engine.setattr("_quote_rows", self.rows.into_pyarray_bound(py))
    }

    /// Shadow quote only: keep the original net purchase, change its payment.
    /// No candidate is fed back to the search or to the agent's memory.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn reserve_options<S: Stock>(
        &mut self, a: usize, x: usize, paid: usize, actual: &PlannedExchangeInternal,
        max_need: f64, initial: f64, terms: TradeTerms<'_>, minimum: f64, buffer: f64,
        elastic: ArrayView1<'_, f32>, base: ArrayView2<'_, f32>, levels: ArrayView1<'_, f32>,
        stock: ArrayView2<'_, S>, limit: ArrayView2<'_, f32>, role: ArrayView2<'_, i32>,
        ask: ArrayView2<'_, f32>, bid: ArrayView2<'_, f32>, transparency: ArrayView3<'_, f32>,
        ids: ArrayView2<'_, i32>, forbidden: &[bool], blocked: &[(usize, usize, usize)],
    ) {
        let floor = |i, g| effective_need_value(base, elastic, levels, i, g);
        let q = actual.max_exchange;
        if stock[[a, paid]].wide() - q * actual.switch_average / actual.receiving_transparency
            > (floor(a, paid) + 1.) as f64 {
            return;
        }
        let index = self.trades.len() / 5;
        let goods = stock.ncols();
        let mut matched = false;
        for (slot, &id) in ids.row(a).iter().enumerate() {
            if id < 0 { continue; }
            let b = id as usize;
            if stock[[b, x]].wide() <= (floor(b, x) + 1.) as f64 { continue; }
            let back = find_friend_slot_scan_internal(ids, b, a as i32);
            let tx = terms.quote(transparency[[a, slot, x]], a, b, x);
            for y in 0..goods {
                if y == x || forbidden[x * goods + y] || blocked.contains(&(x, slot, y)) {
                    continue;
                }
                let held = stock[[a, y]].wide();
                if held <= (floor(a, y) + 1.) as f64 { continue; }
                let ceiling = if role[[b, y]] == ROLE_RETAILER { limit[[b, y]] } else { floor(b, y) };
                let receiver = stock[[b, y]].wide();
                if receiver >= (ceiling - 1.) as f64 { continue; }
                let ty = terms.quote(if back < 0 { initial as f32 } else {
                    transparency[[b, back as usize, y]]
                }, b, a, y);
                let score = bid[[b, y]] / ask[[b, x]].max(EPSILON) * tx
                    - ask[[a, y]] / (bid[[a, x]] * ty).max(EPSILON);
                if score <= 0. { continue; }
                let candidate = BasketCandidate {
                    need_good: x as i32, offer_good: y as i32, friend_slot: slot as i32,
                    friend_id: id, order: 0, score,
                };
                let Some(p) = plan_specific_exchange_candidate(
                    a, x, initial, terms, max_need, minimum, buffer, elastic, base, stock,
                    role, limit, bid, ask, levels, transparency, ids, candidate,
                ) else { continue; };
                if p.reason_code != PLAN_OK || p.max_exchange < q { continue; }
                let give = q * p.switch_average;
                let debit = give / p.receiving_transparency;
                let supply = stock[[b, x]].wide();
                let rest = supply - q / p.need_transparency;
                if !(held - debit >= 0. && held - debit < held && rest >= 0. && rest < supply
                    && (receiver + give).is_finite() && receiver + give > receiver) { continue; }
                if y == paid {
                    if id == actual.candidate.friend_id && p.max_exchange == q
                        && p.switch_average == actual.switch_average {
                        matched = true;
                    }
                    continue;
                }
                self.substitutes.extend([
                    index as f64, id as f64, y as f64, debit, held, floor(a, y) as f64,
                    ask[[a, y]] as f64, ask[[a, paid]] as f64, p.max_exchange,
                    bid[[a, x]] as f64, role[[a, paid]] as f64, role[[a, y]] as f64,
                ]);
            }
        }
        // Include a sentinel for every decision, including those with no alternative.
        self.substitutes.extend([index as f64, -1., -1., matched as u8 as f64,
                                 0., 0., 0., 0., 0., 0., 0., 0.]);
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn scan<S: Stock>(
        &mut self, a: usize, minimum: f64, buffer: f64, initial: f64,
        elastic: ArrayView1<'_, f32>, base: ArrayView2<'_, f32>, levels: ArrayView1<'_, f32>,
        need: ArrayView2<'_, f32>, stock: ArrayView2<'_, S>, limit: ArrayView2<'_, f32>,
        role: ArrayView2<'_, i32>, ask: ArrayView2<'_, f32>, bid: ArrayView2<'_, f32>,
        transparency: ArrayView3<'_, f32>, ids: ArrayView2<'_, i32>, efficiency: ArrayView2<'_, f32>,
    ) {
        let floor = |i, g| effective_need_value(base, elastic, levels, i, g);
        for x in 0..stock.ncols() {
            let demand = need[[a, x]] as f64;
            if demand < minimum + buffer {
                continue;
            }
            for (slot, &id) in ids.row(a).iter().enumerate() {
                if id < 0 {
                    continue;
                }
                let b = id as usize;
                let available = stock[[b, x]].wide();
                if available <= (floor(b, x) + 1.) as f64 {
                    continue;
                }
                let back = find_friend_slot_scan_internal(ids, b, a as i32);
                let tx = transparency[[a, slot, x]];
                let supply = (available - floor(b, x) as f64) * tx as f64;
                for y in 0..stock.ncols() {
                    if x == y {
                        continue;
                    }
                    let ceiling = if role[[b, y]] == ROLE_RETAILER {
                        limit[[b, y]]
                    } else {
                        floor(b, y)
                    };
                    if stock[[b, y]].wide() >= (ceiling - 1.) as f64 {
                        continue;
                    }
                    let ty = if back < 0 { initial as f32 } else { transparency[[b, back as usize, y]] };
                    let score = bid[[b, y]] / ask[[b, x]].max(EPSILON) * tx
                        - ask[[a, y]] / (bid[[a, x]] * ty).max(EPSILON);
                    if score <= 0. {
                        continue;
                    }
                    let rate = (ask[[b, x]] as f64 / (bid[[b, y]] as f64 * tx as f64).max(EPSILON as f64)
                        + bid[[a, x]] as f64 * ty as f64 / (ask[[a, y]] as f64).max(EPSILON as f64)) / 2.;
                    let cap = demand.min(supply).min((ceiling as f64 - stock[[b, y]].wide()) / rate.max(EPSILON as f64));
                    if ((cap - buffer) as f32 as f64) < minimum {
                        continue;
                    }
                    self.rows.extend([
                        a as f64, b as f64, x as f64, y as f64, cap, rate, ty as f64,
                        tx as f64, stock[[a, y]].wide(), floor(a, y) as f64, efficiency[[a, x]] as f64,
                    ]);
                }
            }
        }
    }
}

pub(super) struct Access {
    shadow: ndarray::Array3<f64>,
    slot: usize,
    measure: bool,
    rows: Vec<f64>,
    exposures: Vec<f64>,
    spare: Vec<f64>,
    selected: Option<HashMap<usize, usize>>,
    increments: HashMap<usize, (usize, f64)>,
    tags: Vec<usize>,
    index: usize,
}

#[derive(Default)]
struct Options {
    best: f64,
    cheapest: f64,
    sum: f64,
    partial: Vec<(f64, usize, usize)>,
}

impl Options {
    fn add(&mut self, q: f64, target: f64, cost: f64, peer: usize, y: usize) {
        self.sum += q;
        self.best = self.best.max(q);
        if q >= target {
            if self.cheapest == 0. || cost < self.cheapest {
                self.cheapest = cost;
            }
        } else if self.best < target {
            self.partial.push((q, peer, y));
        }
    }

    fn emit(mut self, rows: &mut Vec<f64>, target: f64, need: f64, buffer: f64, minimum: f64) {
        let mut cover = self.best.min(target);
        if cover < target && self.partial.len() > 1 {
            // Distinct suppliers AND distinct payment goods: no shared budget.
            self.partial.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
            let mut used = Vec::new();
            cover = 0.;
            for (cap, peer, y) in self.partial {
                if used.iter().any(|&(p, g)| p == peer || g == y) {
                    continue;
                }
                let take = cap.min((need - cover - buffer) as f32 as f64);
                if take < minimum {
                    break;
                }
                cover += take;
                if cover >= target {
                    break;
                }
                used.push((peer, y));
            }
        }
        rows.extend([self.best, self.sum, cover, self.cheapest]);
    }
}

impl Access {
    pub(super) fn start(engine: &Bound<'_, PyAny>, n: usize, goods: usize) -> PyResult<Self> {
        let src: PyReadonlyArray3<'_, f64> = engine.getattr("_payment_access")?.extract()?;
        let slot: usize = engine.getattr("_payment_slot")?.extract()?;
        let depth = src.as_array().len_of(Axis(0));
        if slot >= 6 || depth < 6 || src.as_array().dim() != (depth, n, goods) {
            return Err(PyValueError::new_err("Invalid payment window"));
        }
        let mut shadow = src.as_array().to_owned();
        let selected = if engine.hasattr("_payment_picks")? {
            Some(
                engine
                    .getattr("_payment_picks")?
                    .extract::<HashMap<usize, usize>>()?,
            )
        } else {
            if depth != 6 {
                return Err(PyValueError::new_err("Expected six rolling balances"));
            }
            shadow.index_axis_mut(Axis(0), slot).fill(0.);
            None
        };
        let increments: HashMap<usize, (usize, f64)> = if engine.hasattr("_payment_increments")? {
            engine.getattr("_payment_increments")?.extract()?
        } else {
            HashMap::new()
        };
        if selected
            .iter()
            .flat_map(|m| m.values())
            .any(|&h| h >= depth)
            || increments.iter().any(|(i, &(h, v))| {
                h >= depth
                    || !v.is_finite()
                    || v <= 0.
                    || selected
                        .as_ref()
                        .and_then(|m| m.get(i))
                        .map_or(true, |&whole| whole == h)
            })
        {
            return Err(PyValueError::new_err("Invalid payment lot or increment"));
        }
        Ok(Self {
            shadow,
            slot: if selected.is_some() {
                0
            } else {
                (slot + 1) % 6
            },
            selected,
            increments,
            tags: Vec::new(),
            index: 0,
            measure: engine.getattr("_payment_observe")?.extract()?,
            rows: Vec::new(),
            exposures: vec![0.; goods * 3],
            spare: vec![0.; n],
        })
    }

    pub(super) fn finish(self, engine: &Bound<'_, PyAny>) -> PyResult<()> {
        let py = engine.py();
        if self.selected.is_some() {
            engine.setattr("_payment_tags", self.tags)?;
        }
        engine.setattr("_payment_access", self.shadow.into_pyarray_bound(py))?;
        engine.setattr("_payment_rows", self.rows.into_pyarray_bound(py))?;
        engine.setattr("_payment_exposures", self.exposures.into_pyarray_bound(py))?;
        engine.setattr("_payment_spare", self.spare.into_pyarray_bound(py))
    }

    pub(super) fn clamp<S: Stock>(&mut self, a: usize, stock: ArrayView2<'_, S>) {
        for ((_, g), amount) in self.shadow.index_axis_mut(Axis(1), a).indexed_iter_mut() {
            *amount = amount.min(stock[[a, g]].wide().max(0.));
        }
    }

    pub(super) fn exposure<S: Stock>(
        &mut self,
        a: usize,
        stock: ArrayView2<'_, S>,
        ask: ArrayView2<'_, f32>,
        base: ArrayView2<'_, f32>,
        elastic: ArrayView1<'_, f32>,
        levels: ArrayView1<'_, f32>,
    ) {
        if self.measure {
            for y in 0..stock.ncols() {
                let floor = effective_need_value(base, elastic, levels, a, y);
                let held = stock[[a, y]].wide();
                if held > (floor + 1.) as f64 {
                    let free = held - floor as f64;
                    let recent = self.shadow[[self.slot, a, y]].min(free);
                    self.exposures[3 * y] += 1.;
                    self.exposures[3 * y + 1] += (recent > 0.) as u8 as f64;
                    self.exposures[3 * y + 2] += recent * ask[[a, y]] as f64;
                }
            }
        }
    }

    pub(super) fn slack(
        &mut self,
        a: usize,
        time: f32,
        efficiency: ArrayView2<'_, f32>,
        need: ArrayView2<'_, f32>,
    ) {
        let mut left = 0f32;
        for g in 0..need.ncols() {
            if need[[a, g]] > 0. {
                left += need[[a, g]] / efficiency[[a, g]].max(EPSILON);
            }
        }
        self.spare[a] = (time.max(0.) - left) as f64;
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn observe<S: Stock>(
        &mut self,
        a: usize,
        kind: i32,
        x: usize,
        paid: usize,
        actual: &PlannedExchangeInternal,
        max_need: f64,
        initial: f64,
        standards: &[f32],
        minimum: f64,
        buffer: f64,
        elastic: ArrayView1<'_, f32>,
        base: ArrayView2<'_, f32>,
        stock: ArrayView2<'_, S>,
        role: ArrayView2<'_, i32>,
        limit: ArrayView2<'_, f32>,
        bid: ArrayView2<'_, f32>,
        ask: ArrayView2<'_, f32>,
        levels: ArrayView1<'_, f32>,
        transparency: ArrayView3<'_, f32>,
        ids: ArrayView2<'_, i32>,
        friends: &[i32],
        forbidden: &[bool],
        blocked: &[(usize, usize, usize)],
    ) {
        let b = actual.candidate.friend_id as usize;
        let q = actual.max_exchange;
        let gift = q * actual.switch_average / actual.receiving_transparency.max(EPSILON as f64);
        let sent = q / actual.need_transparency.max(EPSILON as f64);
        let floor = |i, g| effective_need_value(base, elastic, levels, i, g);
        let held = |i: usize, g: usize| stock[[i, g]].wide();
        let goods = stock.ncols();
        if self.measure && kind == CONSUMPTION_DEAL {
            let slots = if self.selected.is_some() {
                0..self.shadow.len_of(Axis(0))
            } else {
                self.slot..self.slot + 1
            };
            for h in slots {
                let removed = self.shadow[[h, a, paid]];
                if self.selected.is_some() {
                    if removed == 0. {
                        continue;
                    }
                    self.tags.extend([self.index, h]);
                }
                let mut no_lot = Options::default();
                let mut no_good = Options::default();
                let mut no_recent = Options::default();
                let mut matched = false;
                let mut original = 0.;
                for (slot, &id) in friends.iter().enumerate() {
                    if id < 0 {
                        continue;
                    }
                    let peer = id as usize;
                    if held(peer, x) <= (floor(peer, x) + 1.) as f64 {
                        continue;
                    }
                    let back = find_friend_slot_scan_internal(ids, peer, a as i32);
                    let tx = effective_trade_transparency(transparency[[a, slot, x]], standards, x);
                    for y in 0..goods {
                        if x == y || forbidden[x * goods + y] || blocked.contains(&(x, slot, y)) {
                            continue;
                        }
                        let reserve = floor(a, y);
                        let gate = (reserve + 1.) as f64;
                        if held(a, y) <= gate {
                            continue;
                        }
                        let threshold = if role[[peer, y]] == ROLE_RETAILER {
                            limit[[peer, y]]
                        } else {
                            floor(peer, y)
                        };
                        if held(peer, y) >= (threshold - 1.) as f64 {
                            continue;
                        }
                        let ty = effective_trade_transparency(
                            if back < 0 {
                                initial as f32
                            } else {
                                transparency[[peer, back as usize, y]]
                            },
                            standards,
                            y,
                        );
                        let score = bid[[peer, y]] / ask[[peer, x]].max(EPSILON) * tx
                            - ask[[a, y]] / (bid[[a, x]] * ty).max(EPSILON);
                        if score <= 0. {
                            continue;
                        }
                        let alternative = BasketCandidate {
                            need_good: x as i32,
                            offer_good: y as i32,
                            friend_slot: slot as i32,
                            friend_id: id,
                            order: 0,
                            score,
                        };
                        let Some(p) = plan_specific_exchange_candidate(
                            a,
                            x,
                            initial,
                            TradeTerms::plain(standards),
                            max_need,
                            minimum,
                            buffer,
                            elastic,
                            base,
                            stock,
                            role,
                            limit,
                            bid,
                            ask,
                            levels,
                            transparency,
                            ids,
                            alternative,
                        ) else {
                            continue;
                        };
                        if p.reason_code != PLAN_OK {
                            continue;
                        }
                        let price =
                            p.switch_average / p.receiving_transparency * ask[[a, y]] as f64;
                        let feasible = |balance: f64, size: f64| {
                            let amount = size * p.switch_average;
                            let give =
                                balance - amount / p.receiving_transparency.max(EPSILON as f64);
                            let release =
                                held(peer, x) - size / p.need_transparency.max(EPSILON as f64);
                            let accept = held(peer, y) + amount;
                            give >= 0.
                                && give < balance
                                && release >= 0.
                                && release < held(peer, x)
                                && accept.is_finite()
                                && accept > held(peer, y)
                        };
                        if !feasible(held(a, y), p.max_exchange) {
                            continue;
                        }
                        // Changing only the payer's balance can only tighten this bound.
                        let balance = held(a, y) - self.shadow[[h, a, y]];
                        let cap = ((balance - reserve as f64) * p.receiving_transparency
                            / p.switch_average.max(EPSILON as f64)
                            - buffer) as f32 as f64;
                        let partial = cap.min(p.max_exchange);
                        let partial =
                            if balance > gate && partial >= minimum && feasible(balance, partial) {
                                partial
                            } else {
                                0.
                            };
                        if slot == actual.candidate.friend_slot as usize && y == paid {
                            original = partial;
                            matched =
                                p.max_exchange == q && p.switch_average == actual.switch_average;
                        }
                        if y != paid {
                            no_good.add(p.max_exchange, q, price, peer, y);
                            no_lot.add(p.max_exchange, q, price, peer, y);
                        } else if partial > 0. {
                            no_lot.add(partial, q, price, peer, y);
                        }
                        if partial > 0. {
                            no_recent.add(partial, q, price, peer, y);
                        }
                    }
                }
                self.rows.extend([
                    a as f64,
                    b as f64,
                    x as f64,
                    paid as f64,
                    q,
                    gift,
                    held(a, paid),
                    floor(a, paid) as f64,
                    removed,
                    original,
                    gift / q * ask[[a, paid]] as f64,
                    matched as u8 as f64,
                ]);
                for options in [no_lot, no_good, no_recent] {
                    options.emit(&mut self.rows, q, max_need, buffer, minimum);
                }
            }
        }
        // Only deliberate net additions above one own basket enter the shadow.
        // Preserve actual prior debits and both parties' private reserve floors.
        for h in 0..self.shadow.len_of(Axis(0)) {
            for (i, g, d) in [(a, paid, gift), (b, x, sent)] {
                let v = &mut self.shadow[[h, i, g]];
                *v = v.min((held(i, g) - d - floor(i, g) as f64).max(0.));
            }
            if kind == SURPLUS_DEAL && self.selected.is_none() {
                let v = &mut self.shadow[[h, a, x]];
                *v = (*v + q).min((held(a, x) + q - floor(a, x) as f64).max(0.));
            }
        }
        // Independent, non-additive counterfactuals for the whole lot and
        // just the quantity attributable to the payment-count channel.
        if kind == SURPLUS_DEAL {
            if let Some(&h) = self.selected.as_ref().and_then(|m| m.get(&self.index)) {
                self.shadow[[h, a, x]] = q;
            }
            if let Some(&(h, amount)) = self.increments.get(&self.index) {
                self.shadow[[h, a, x]] = amount.min(q);
            }
        }
        self.index += 1;
    }
}

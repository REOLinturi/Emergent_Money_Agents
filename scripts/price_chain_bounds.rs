//! Conservative lower bounds, independent of how fungible goods are picked off the shelf.
//! Read the same DCH2 event stream as price_chain_ledger.rs. No network optimization.
use std::io::{self, BufReader, Read};
const K: usize = 4;
#[derive(Clone, Copy)]
struct Cell {
    stock: f64,
    possible: [f64; K],
    local: [f64; K],
    free: f64,
    required: f64,
}
impl Cell {
    fn new() -> Self {
        Self {
            stock: 0.,
            possible: [0.; K],
            local: [0.; K],
            free: 0.,
            required: 0.,
        }
    }
    fn add(&mut self, amount: f64, supply: [f64; K]) {
        self.stock += amount;
        for (u, y) in self.possible.iter_mut().zip(supply) {
            *u += y;
        }
        for (u, y) in self.local.iter_mut().zip(supply) {
            *u += y;
        }
    }
    fn use_amount(&mut self, amount: f64, consume: bool, bound: &mut [f64; K]) {
        self.stock -= amount;
        assert!(self.stock >= -1.0e-6 - amount * 1.0e-9);
        self.stock = self.stock.max(0.);
        for (j, p) in self.possible.iter_mut().enumerate() {
            // Outgoing short-path capacity is an independent per-leg upper bound.
            // Never deplete it by a hypothetical choice made to credit local use.
            *p = p.min(self.stock);
            let u = &mut self.local[j];
            if consume {
                bound[j] += (amount - *u).max(0.);
                *u = (*u - amount).max(0.);
            }
            *u = u.min(self.stock);
        }
    }
}
#[derive(Clone, Copy)]
struct Step {
    seller: usize,
    receiver: usize,
    // At most this many short units could have arrived on the leg.
    cap: f64,
    // Available at the destination before this event.
    prev: f64,
    net: f64,
    kind: u32,
}
struct Study {
    db: Vec<Cell>,
    steps: Vec<Step>,
    first: [Vec<f64>; K],
    delivered: Vec<f64>,
    by_shipper: Vec<f64>,
    goods: usize,
}

impl Study {
    fn new(n: usize, g: usize) -> Self {
        Self {
            db: vec![Cell::new(); n * g],
            steps: vec![],
            first: std::array::from_fn(|_| vec![0.; g]),
            delivered: vec![0.; g],
            by_shipper: vec![0.; g],
            goods: g,
        }
    }
    fn observe(&mut self, i: usize, j: usize, k: u32, q: f64, y: f64, sample: bool) {
        let g = i % self.goods;
        assert!(g == j % self.goods && q >= y && y >= 0.);
        if k <= 1 {
            self.db[i].add(y, [y; K]);
            self.steps.push(Step {
                seller: i,
                receiver: i,
                cap: 0.,
                prev: 0.,
                net: y,
                kind: k,
            });
            return;
        }
        let direct = k == 5;
        let mut cap = [0.; K];
        if k >= 4 {
            for z in 1..K {
                // Even if all friction fell on the long units, at most
                // min(net, available short stock) can take the short route.
                cap[z] = y.min(self.db[i].possible[z - 1]);
            }
        }
        let mut bound = [0.; K];
        self.db[i].use_amount(q, k == 2 && sample, &mut bound);
        if k >= 4 && !direct {
            let prev = self.db[j].stock;
            self.db[j].add(y, cap);
            self.steps.push(Step {
                seller: i,
                receiver: j,
                cap: 0.,
                prev,
                net: y,
                kind: k,
            });
        } else if sample && (k == 2 || direct) {
            self.delivered[g] += y;
            if direct {
                for z in 0..K {
                    bound[z] += y - cap[z];
                }
            }
            self.steps.push(Step {
                seller: i,
                receiver: j,
                cap: if direct { y } else { 0. },
                prev: 0.,
                net: y,
                kind: k,
            });
        }
        for z in 0..K {
            self.first[z][g] += bound[z];
        }
    }
    fn last_sender(&mut self) {
        // Walk consumption backwards. A receipt must contribute at least
        // required - previous stock, even if everything else could be eaten first.
        for x in self.steps.iter_mut().rev() {
            let need = &mut self.db[x.receiver].required;
            if x.kind == 2 {
                *need += x.net;
            } else if x.kind != 5 {
                if x.kind >= 4 {
                    x.cap = (*need - x.prev).max(0.).min(x.net);
                }
                *need = (*need - x.net).max(0.);
            }
        }
        // Maximal credit for own production. It can cover one shipment only,
        // but is optimistically never consumed at home, lost or spoiled.
        for x in &self.steps {
            let free = &mut self.db[x.seller].free;
            if x.kind <= 1 {
                *free += x.net;
            } else if x.kind >= 4 {
                self.by_shipper[x.seller % self.goods] += (x.cap - *free).max(0.);
                *free = (*free - x.cap).max(0.);
            }
        }
    }
}

fn number(r: &[u8], i: usize) -> usize {
    u32::from_le_bytes(r[i..i + 4].try_into().unwrap()) as usize
}
fn main() -> io::Result<()> {
    let mut r = BufReader::new(io::stdin().lock());
    let mut header = [0; 24];
    r.read_exact(&mut header)?;
    assert_eq!(&header[..4], b"DCH2");
    let (n, g) = (number(&header, 4), number(&header, 8));
    let mut s = Study::new(n, g);
    let mut rows = Vec::new();
    let mut stocks = vec![0; n * g * 8];
    let mut err = 0_f64;
    let (first, start, end) = (
        number(&header, 12),
        number(&header, 16),
        number(&header, 20),
    );
    assert!(first <= start && start <= end && n > 0 && g > 0);
    for cycle in first..=end {
        r.read_exact(&mut header[..8])?;
        assert_eq!(number(&header, 0), cycle);
        rows.resize(number(&header, 4) * 32, 0);
        r.read_exact(&mut rows)?;
        for z in rows.chunks_exact(32) {
            let item = number(z, 8);
            let mode = number(z, 12);
            assert!(item < g && mode <= 6 && (mode > 0 || cycle == first));
            s.observe(
                number(z, 0) * g + item,
                number(z, 4) * g + item,
                mode as u32,
                f64::from_le_bytes(z[16..24].try_into().unwrap()),
                f64::from_le_bytes(z[24..32].try_into().unwrap()),
                cycle >= start,
            );
        }
        r.read_exact(&mut stocks)?;
        for (c, v) in s.db.iter().zip(stocks.chunks_exact(8)) {
            let want = f64::from_le_bytes(v.try_into().unwrap());
            let e = (c.stock - want).abs();
            assert!(e < 1.0e-6 + 1.0e-9 * want);
            err = err.max(e);
        }
    }
    assert_eq!(r.read(&mut header)?, 0);
    s.last_sender();
    println!(
        "{{\"threshold\":{:?},\"source\":{:?},\"consumed\":{:?},\"max_error\":{:?}}}",
        s.first, s.by_shipper, s.delivered, err
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn four_steps_reach_an_end_user() {
        let mut b = Study::new(5, 1);
        b.observe(0, 0, 1, 6., 6., false);
        b.observe(0, 1, 4, 6., 5., false);
        b.observe(1, 2, 6, 5., 4., false);
        b.observe(2, 3, 4, 4., 3., true);
        b.observe(3, 4, 5, 3., 2., true);
        b.last_sender();
        for row in &b.first {
            assert_eq!(row[0], 2.);
        }
        assert_eq!(b.by_shipper[0], 2.);
    }

    #[test]
    fn one_produced_lot_does_not_cover_two_shipments() {
        let mut b = Study::new(4, 1);
        b.observe(0, 0, 0, 1., 1., false);
        b.observe(1, 1, 1, 1., 1., false);
        b.observe(0, 1, 4, 1., 1., false);
        b.observe(1, 2, 4, 1., 1., true);
        b.observe(1, 3, 4, 1., 1., true);
        b.observe(2, 2, 2, 1., 1., true);
        b.observe(3, 3, 2, 1., 1., true);
        b.last_sender();
        assert_eq!(b.first[1][0], 0.);
        assert_eq!(b.by_shipper[0], 1.);
    }

    #[test]
    fn prior_use_cannot_force_a_longer_route() {
        let mut b = Study::new(5, 1);
        b.observe(0, 0, 0, 1., 1., false);
        b.observe(3, 3, 0, 1., 1., false);
        for i in 0..3 {
            b.observe(i, i + 1, 4, 1., 1., false);
        }
        b.observe(3, 3, 2, 1., 1., true);
        b.observe(3, 4, 5, 1., 1., true);
        b.last_sender();
        assert_eq!(b.first[3][0], 0.);
        assert_eq!(b.by_shipper[0], 0.);
    }

    // Exhaustively label unit parcels in tiny chronological economies. Enumerate
    // all shelf picks, including which unit vanishes when a transfer loses one.
    type Op = (usize, usize, u32, usize, usize, bool);
    fn explore(q: &mut [Vec<usize>], ops: &[Op], sample: [usize; 4], best: &mut [usize; 4]) {
        if ops.is_empty() {
            for j in 0..K {
                best[j] = best[j].min(sample[j]);
            }
            return;
        }
        let (i, j, kind, gross, net, warm) = ops[0];
        if kind <= 1 {
            for _ in 0..gross {
                q[i].push(0);
            }
            explore(q, &ops[1..], sample, best);
            for _ in 0..gross {
                q[i].pop();
            }
            return;
        }
        for u in 0..q[i].len() {
            let hops = q[i].remove(u);
            for v in 0..if gross > 1 { q[i].len() } else { 1 } {
                let lost = if gross > 1 {
                    Some(q[i].remove(v))
                } else {
                    None
                };
                let mut next = sample;
                if net > 0 {
                    let distance = hops + (kind >= 4) as usize;
                    if kind == 4 || kind == 6 {
                        q[j].push(distance);
                    } else if warm {
                        for x in next.iter_mut().take(distance) {
                            *x += 1;
                        }
                    }
                }
                explore(q, &ops[1..], next, best);
                if kind == 4 || kind == 6 {
                    q[j].pop();
                }
                if let Some(y) = lost {
                    q[i].insert(v, y);
                }
            }
            q[i].insert(u, hops);
        }
    }
    #[test]
    fn no_overclaim_across_feasible_assignments() {
        for mask in 0..64 {
            let mut list = vec![
                (0, 0, 0, 2, 2, false),
                (1, 1, 1, 1, 1, false),
                (2, 2, 1, 1, 1, false),
                (3, 3, 0, 1, 1, false),
                (0, 1, 4, 1, 1, false),
                (0, 1, 4, 1, 1, false),
            ];
            for i in 1..4 {
                let loss = (mask >> (i - 1)) & 1;
                list.push((i, i + 1, 4, 1 + loss, 1, i > 1));
                if loss == 0 {
                    list.push((i, i, 2, 1, 1, mask & (1 << (i + 2)) != 0));
                }
            }
            list.push((4, 4, 2, 1, 1, true));
            let mut b = Study::new(5, 1);
            for &(i, j, k, x, y, t) in &list {
                b.observe(i, j, k, x as f64, y as f64, t);
            }
            let mut best = [usize::MAX; 4];
            explore(&mut vec![vec![]; 5], &list, [0; 4], &mut best);
            b.last_sender();
            for j in 0..4 {
                assert!(best[j] != usize::MAX && b.first[j][0] <= best[j] as f64);
            }
            assert!(b.by_shipper[0] <= best[1] as f64);
        }
    }
}

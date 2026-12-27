//! Necessary upstream diversity, without choosing FIFO, LIFO or a random stock order.
//! Input: DCH2. Output: one byte per directed transfer, with two sets of four flags.
use std::io::{self, BufReader, BufWriter, Read, Write};

#[derive(Default)]
struct Caps {
    free: f64,
    named: Vec<(u32, f64)>,
}

impl Caps {
    fn receive(&mut self, source: u32, known: f64, unknown: f64) {
        self.free += unknown;
        if known <= 0. {
            return;
        }
        if let Some((_, q)) = self.named.iter_mut().find(|(id, _)| *id == source) {
            *q += known;
        } else {
            self.named.push((source, known));
        }
    }

    fn keep(&mut self, balance: f64) {
        self.free = self.free.min(balance);
        if balance == 0. {
            self.named.clear();
        } else {
            for (_, amount) in &mut self.named {
                *amount = amount.min(balance);
            }
        }
    }

    fn unavoidable(&self, net: f64) -> u8 {
        // Grant all free units to the most favorable explanation. Each named upper
        // bound may even use the same shelf space. Charge all friction elsewhere.
        let (mut top, mut second) = (0_f64, 0_f64);
        for &(_, q) in &self.named {
            if q >= top {
                second = top;
                top = q;
            } else {
                second = second.max(q);
            }
        }
        let margin = 1.0e-6 + net * 1.0e-9;
        let other = net - self.free - top;
        ((other > margin) as u8)
            | (((other - second > margin) as u8) << 1)
            | (((other > 0.1 * net + margin) as u8) << 2)
            | (((other > 0.25 * net + margin) as u8) << 3)
    }
}

#[derive(Default)]
struct Cell {
    stock: f64,
    external: f64,
    suppliers: Caps,
    producers: Caps,
}

impl Cell {
    fn make(&mut self, q: f64, opening: bool) {
        self.stock += q;
        self.suppliers.free += q;
        self.producers.free += q;
        if opening {
            self.external += q;
        }
    }

    fn receive(&mut self, source: u32, net: f64, unknown: f64) {
        self.stock += net;
        self.external += net;
        self.suppliers.receive(source, net, 0.);
        // At most 'unknown' could have been bought in, or be old unidentified stock.
        // Mark only the unavoidable remainder as direct production by this supplier.
        self.producers.receive(source, net - unknown, unknown);
    }

    fn debit(&mut self, gross: f64, net: f64, sample: bool) -> (f64, u8) {
        let flags = if sample {
            self.suppliers.unavoidable(net) | (self.producers.unavoidable(net) << 4)
        } else {
            0
        };
        let ambiguous = self.external.min(net);
        self.stock -= gross;
        assert!(self.stock >= -1.0e-6 - gross * 1.0e-9);
        self.stock = self.stock.max(0.);
        self.external = self.external.min(self.stock);
        self.suppliers.keep(self.stock);
        self.producers.keep(self.stock);
        (ambiguous, flags)
    }
}

fn number(bytes: &[u8], at: usize) -> usize {
    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as usize
}

#[derive(Clone, Copy, Default)]
struct Summary {
    count: [u64; 9],
    amount: [f64; 9],
}

impl Summary {
    fn record(&mut self, mask: u8, qty: f64) {
        for j in 0..9 {
            if j == 0 || (mask & (1 << (j - 1))) != 0 {
                self.count[j] += 1;
                self.amount[j] += qty;
            }
        }
    }
}

fn main() -> io::Result<()> {
    let mut r = BufReader::new(io::stdin().lock());
    let mut out = BufWriter::with_capacity(1 << 20, io::stdout().lock());
    let mut header = [0; 24];
    r.read_exact(&mut header)?;
    assert_eq!(&header[..4], b"DCH2");
    let (n, g) = (number(&header, 4), number(&header, 8));
    let (first, start, end) = (number(&header, 12), number(&header, 16), number(&header, 20));
    assert!(first <= start && start <= end && n > 0 && g > 0);
    let mut db: Vec<Cell> = (0..n*g).map(|_| Cell::default()).collect();
    let mut raw = Vec::new();
    let mut counts = vec![Summary::default(); 2 * g * 3];
    let mut stocks = vec![0; n*g*8];
    for tick in first..=end {
        r.read_exact(&mut header[..8])?;
        assert_eq!(number(&header, 0), tick);
        raw.resize(number(&header, 4)*32, 0);
        r.read_exact(&mut raw)?;
        for z in raw.chunks_exact(32) {
            let (src, dst, good, k) = (number(z, 0), number(z, 4), number(z, 8), number(z, 12));
            let x = f64::from_le_bytes(z[16..24].try_into().unwrap());
            let y = f64::from_le_bytes(z[24..32].try_into().unwrap());
            assert!(src < n && dst < n && good < g && k <= 6 && (k != 0 || tick == first));
            assert!((src == dst) == (k < 4) && x.is_finite() && x >= y && y >= 0. && x > 0.);
            let a = &mut db[src*g+good];
            if k <= 1 {
                assert_eq!(x, y);
                a.make(x, k == 0);
            } else {
                let (external, flags) = a.debit(x, y, tick >= start && k >= 4);
                if k >= 4 {
                    assert!(y > 0.);
                    out.write_all(&[flags])?;
                    if tick >= start {
                        let group = (tick > start+(end-start)/2) as usize;
                        counts[(group*g + good)*3 + (k-4)].record(flags, y);
                    }
                    if k != 5 {
                        db[dst*g+good].receive(src as u32, y, external);
                    }
                }
            }
        }
        r.read_exact(&mut stocks)?;
        for (c, bytes) in db.iter().zip(stocks.chunks_exact(8)) {
            let want = f64::from_le_bytes(bytes.try_into().unwrap());
            assert!((c.stock-want).abs() <= 1.0e-6 + 1.0e-9*want);
        }
    }
    assert_eq!(r.read(&mut header)?, 0);
    // Fixed-size trailer: two half periods, product, trade type, threshold.
    for s in &counts {
        for j in 0..9 {
            out.write_all(&s.count[j].to_le_bytes())?;
            out.write_all(&s.amount[j].to_le_bytes())?;
        }
    }
    out.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_supplier_cannot_become_three_by_splitting() {
        let mut a = Cell::default();
        for _ in 0..3 {
            a.receive(5, 1., 0.);
        }
        assert_eq!(a.debit(3., 3., true).1, 0);
        for i in 0..3 {
            a.receive(i, 1., 0.);
        }
        assert_eq!(a.debit(3., 3., true).1, 255);
    }

    #[test]
    fn two_wholesalers_do_not_prove_two_producers() {
        let mut a = Cell::default();
        a.receive(1, 4., 4.);
        a.receive(2, 4., 4.);
        assert_eq!(a.debit(8., 7., true).1, 13);
    }

    #[test]
    fn maximum_credit_for_own_goods_opening_and_friction() {
        let mut a = Cell::default();
        a.make(2., false);
        a.make(3., true);
        a.receive(1, 1., 0.);
        a.receive(2, 1., 0.);
        assert_eq!(a.debit(7., 6., true), (5., 0));
        a.make(2., false);
        assert_eq!(a.debit(2., 2., true), (0., 0));
    }

    #[test]
    fn all_stock_orders_support_the_claimed_source_count() {
        // Every labeling of a four-unit receipt history, every remaining subset,
        // including unidentified units (id 0), and every transfer loss.
        for pattern in 0u32..256 {
            let id: [u32; 4] = std::array::from_fn(|i| (pattern >> (2*i)) & 3);
            for left in 1_u32..16 {
                let mut a = Cell::default();
                for i in id {
                    if i == 0 {
                        a.make(1., true);
                    } else {
                        a.receive(i, 1., 0.);
                    }
                }
                let count = left.count_ones() as f64;
                a.debit(4.-count, 0., false);
                for keep in 1_u32..16 {
                    if keep & !left != 0 {
                        continue;
                    }
                    let mut amounts = [0.; 4];
                    for (j, i) in id.iter().enumerate() {
                        if keep & (1 << j) != 0 {
                            amounts[*i as usize] += 1.;
                        }
                    }
                    let q = keep.count_ones() as f64;
                    let known = amounts[1..].iter().filter(|&&v| v > 0.).count();
                    let other = q - amounts[0] - amounts[1..].iter().copied().fold(0., f64::max);
                    let mask = a.producers.unavoidable(q);
                    assert!(mask & 1 == 0 || known >= 2);
                    assert!(mask & 2 == 0 || known >= 3);
                    assert!(mask & 4 == 0 || other > 0.1*q);
                    assert!(mask & 8 == 0 || other > 0.25*q);
                }
            }
        }
    }
}

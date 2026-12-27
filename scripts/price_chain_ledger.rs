//! Offline parcel ledger. Compile with rustc --edition=2021 -O. No simulation code is linked.
use std::collections::VecDeque;
use std::env;
use std::fs::OpenOptions;
use std::io::{self, BufReader, BufWriter, Read, Write};

const LIMIT: usize = 12;
const UNKNOWN: u16 = 1;
const RETURN: u16 = 2;
const LONG: u16 = 4;
const PAYMENT: u16 = 8;
const DIRECT: u16 = 16;

#[derive(Clone, Copy, Debug)]
struct Lot {
    amount: f64,
    birth: u32,
    len: u16,
    flags: u16,
    pay_mask: u16,
    route: [u16; LIMIT],
    second: u32,
    penultimate: u32,
    latest: u32,
    first: u32,
    first_net: f64,
    second_gross: f64,
    second_yield: f64,
    retained: f64,
}

impl Lot {
    fn new(who: usize, amount: f64, birth: u32, unknown: bool) -> Self {
        let mut route = [u16::MAX; LIMIT];
        route[0] = who as u16;
        Lot {
            amount,
            birth,
            len: 1,
            flags: if unknown { UNKNOWN } else { 0 },
            pay_mask: 0,
            route,
            second: 0,
            penultimate: 0,
            latest: 0,
            first: 0,
            first_net: 0.,
            second_gross: 0.,
            second_yield: 0.,
            retained: 1.,
        }
    }

    fn forward(&mut self, to: usize, payment: bool, serial: u32, gross: f64, net: f64) {
        assert!(serial > self.latest);
        self.retained *= net / gross;
        if self.len == 1 {
            self.first = serial;
            self.first_net = net;
        }
        if self.len == 2 {
            self.second = serial;
            self.second_gross = gross;
            self.second_yield = net / gross;
        }
        self.penultimate = self.latest;
        self.latest = serial;
        let len = self.len as usize;
        if payment {
            self.flags |= PAYMENT;
            if len <= LIMIT {
                self.pay_mask |= 1u16 << (len - 1);
            }
        }
        if len < LIMIT {
            if self.route[..len].contains(&(to as u16)) {
                self.flags |= RETURN;
            }
            self.route[len] = to as u16;
        } else {
            // Keep the mass but do not infer a role from a truncated path.
            self.flags |= LONG;
        }
        self.len = self.len.saturating_add(1);
    }

    fn eat<W: Write>(&self, w: &mut W, g: usize, tick: u32, detailed: bool) -> io::Result<()> {
        w.write_all(&self.amount.to_le_bytes())?;
        w.write_all(&self.birth.to_le_bytes())?;
        w.write_all(&tick.to_le_bytes())?;
        for x in [g as u16, self.len, self.flags, self.pay_mask] {
            w.write_all(&x.to_le_bytes())?;
        }
        for x in self.route {
            w.write_all(&x.to_le_bytes())?;
        }
        for x in [self.second, self.penultimate, self.latest] {
            w.write_all(&x.to_le_bytes())?;
        }
        if detailed {
            w.write_all(&self.first.to_le_bytes())?;
            for x in [
                self.first_net,
                self.second_gross,
                self.second_yield,
                self.retained,
            ] {
                w.write_all(&x.to_le_bytes())?;
            }
        }
        Ok(())
    }
}

struct Ledger<W: Write> {
    goods: usize,
    queues: Vec<VecDeque<Lot>>,
    lifo: bool,
    start: u32,
    out: W,
    // By good: unknown opening, new output to stock, TCE, spoilage,
    // consumption including warm-up, rounding fills, final stock, unknown closing,
    // unknown TCE, unknown spoiled, unknown consumed, sampled consumption.
    totals: Vec<[f64; 12]>,
    max_err: f64,
    serial: u32,
    detailed: bool,
}

impl<W: Write> Ledger<W> {
    fn new(n: usize, goods: usize, lifo: bool, start: u32, out: W) -> Self {
        assert!((1..=65535).contains(&n) && (1..=65535).contains(&goods));
        Self {
            goods,
            queues: vec![VecDeque::new(); n * goods],
            lifo,
            start,
            out,
            totals: vec![[0.; 12]; goods],
            max_err: 0.,
            serial: 0,
            detailed: false,
        }
    }

    fn apply(&mut self, tick: u32, e: Event) -> io::Result<()> {
        let Event {
            from,
            to,
            g,
            kind,
            gross,
            net,
        } = e;
        let src = from * self.goods + g;
        let dst = to * self.goods + g;
        assert!(src < self.queues.len() && dst < self.queues.len() && g < self.goods);
        assert!(gross.is_finite() && gross > 0. && net.is_finite() && net >= 0. && net <= gross);
        let totals = &mut self.totals[g];
        if kind <= 1 {
            assert!(from == to && gross == net);
            self.queues[src].push_back(Lot::new(from, gross, tick, kind == 0));
            totals[kind] += gross;
            return Ok(());
        }
        // 2 use stock, 3 spoil, 4 transfer to storage, 5 direct use, 6 pay for direct use.
        assert!((2..=6).contains(&kind) && ((from == to) == (kind < 4)));
        assert!(if kind == 3 {
            net == 0.
        } else if kind == 2 {
            net == gross
        } else {
            net > 0.
        });
        if kind >= 4 {
            self.serial = self
                .serial
                .checked_add(1)
                .expect("Too many transfers in a window");
        }
        let mut left = gross;
        while left > 0. {
            let q = &mut self.queues[src];
            let end = if self.lifo {
                q.back_mut()
            } else {
                q.front_mut()
            };
            let mut part = match end {
                Some(x) if x.amount > left => {
                    let mut part = *x;
                    part.amount = left;
                    x.amount -= left;
                    part
                }
                Some(_) => if self.lifo {
                    q.pop_back()
                } else {
                    q.pop_front()
                }
                .unwrap(),
                None => {
                    assert!(
                        left <= 1.0e-6 + 1.0e-9 * gross,
                        "Overdraw: tick {tick}, actor {from}, g{g}, missing {left} of {gross}"
                    );
                    totals[5] += left;
                    Lot::new(from, left, tick, true)
                }
            };
            left -= part.amount;
            let unknown = part.flags & UNKNOWN != 0;
            if kind == 3 {
                totals[3] += part.amount;
                if unknown {
                    totals[9] += part.amount;
                }
                continue;
            }
            if kind >= 4 {
                let received = part.amount * (net / gross);
                let lost = part.amount - received;
                totals[2] += lost;
                if unknown {
                    totals[8] += lost;
                }
                part.amount = received;
                part.forward(to, kind == 6, self.serial, gross, net);
                if kind != 5 {
                    self.queues[dst].push_back(part);
                    continue;
                }
                part.flags |= DIRECT;
            }
            totals[4] += part.amount;
            if unknown {
                totals[10] += part.amount;
            }
            if tick >= self.start {
                part.eat(&mut self.out, g, tick, self.detailed)?;
                totals[11] += part.amount;
            }
        }
        Ok(())
    }

    fn check(&mut self, tick: u32, stocks: &[u8], last: bool) {
        assert_eq!(stocks.len(), self.queues.len() * 8);
        for (i, (q, c)) in self.queues.iter().zip(stocks.chunks_exact(8)).enumerate() {
            let want = f64::from_le_bytes(c.try_into().unwrap());
            let got: f64 = q.iter().map(|x| x.amount).sum();
            let err = (want - got).abs();
            self.max_err = self.max_err.max(err);
            assert!(
                want >= 0. && want.is_finite() && err <= 1.0e-6 + 1.0e-9 * want,
                "Stock mismatch: tick {tick}, cell {i}, wanted {want}, have {got}"
            );
            if last {
                self.totals[i % self.goods][6] += got;
                self.totals[i % self.goods][7] += q
                    .iter()
                    .filter(|x| x.flags & UNKNOWN != 0)
                    .map(|x| x.amount)
                    .sum::<f64>();
            }
        }
    }

    fn finish(mut self) -> io::Result<()> {
        self.out.flush()?;
        for t in &self.totals {
            let available = t[0] + t[1] + t[5];
            let unknown = t[0] + t[5];
            assert!((available - t[2] - t[3] - t[4] - t[6]).abs() <= 1.0e-7 + 1.0e-9 * available);
            assert!((unknown - t[7] - t[8] - t[9] - t[10]).abs() <= 1.0e-7 + 1.0e-9 * unknown);
        }
        println!(
            "{{\"lifo\":{},\"max_err\":{:?},\"by_good\":{:?}}}",
            self.lifo, self.max_err, self.totals
        );
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct Event {
    from: usize,
    to: usize,
    g: usize,
    kind: usize,
    gross: f64,
    net: f64,
}

fn index(row: &[u8], at: usize) -> usize {
    u32::from_le_bytes(row[at..at + 4].try_into().unwrap()) as usize
}

fn main() -> io::Result<()> {
    let mut args: Vec<_> = env::args().collect();
    let detailed = args.len() == 4 && args[3] == "--parcel-costs";
    if detailed {
        args.pop();
    }
    assert_eq!(
        args.len(),
        3,
        "Expected two fresh files for FIFO and LIFO records"
    );
    let mut r = BufReader::new(io::stdin().lock());
    let mut header = [0; 24];
    r.read_exact(&mut header)?;
    assert_eq!(&header[..4], b"DCH2");
    let n = index(&header, 4);
    let goods = index(&header, 8);
    let first = index(&header, 12);
    let start = index(&header, 16);
    let last = index(&header, 20);
    assert!(first >= 1 && first <= start && start <= last);
    let mut books = Vec::new();
    for (j, f) in args[1..].iter().enumerate() {
        let out = BufWriter::with_capacity(
            1024 * 1024,
            OpenOptions::new().write(true).create_new(true).open(f)?,
        );
        let mut book = Ledger::new(n, goods, j == 1, start as u32, out);
        book.detailed = detailed;
        books.push(book);
    }
    let mut checks = vec![0; n * goods * 8];
    let mut rows = vec![];
    for cycle in first..=last {
        r.read_exact(&mut header[..8])?;
        assert_eq!(index(&header, 0), cycle);
        rows.resize(index(&header, 4) * 32, 0);
        r.read_exact(&mut rows)?;
        for row in rows.chunks_exact(32) {
            let ev = Event {
                from: index(row, 0),
                to: index(row, 4),
                g: index(row, 8),
                kind: index(row, 12),
                gross: f64::from_le_bytes(row[16..24].try_into().unwrap()),
                net: f64::from_le_bytes(row[24..32].try_into().unwrap()),
            };
            assert!(ev.kind != 0 || cycle == first);
            for b in &mut books {
                b.apply(cycle as u32, ev)?;
            }
        }
        r.read_exact(&mut checks)?;
        for b in &mut books {
            b.check(cycle as u32, &checks, cycle == last);
        }
    }
    assert_eq!(r.read(&mut header)?, 0, "Unexpected extra events");
    for b in books {
        b.finish()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn event(a: usize, b: usize, k: usize, x: f64, y: f64) -> Event {
        Event {
            from: a,
            to: b,
            g: 0,
            kind: k,
            gross: x,
            net: y,
        }
    }

    fn emit(b: &mut Ledger<Vec<u8>>, ev: Event) {
        b.apply(1, ev).unwrap();
    }

    #[test]
    fn collecting_splitting_and_consuming_is_not_new_production() {
        let mut b = Ledger::new(8, 1, false, 1, vec![]);
        for i in 0..3 {
            emit(&mut b, event(i, i, 1, 10., 10.));
            emit(&mut b, event(i, 3, 4, 10., 8.));
        }
        emit(&mut b, event(3, 4, 4, 24., 18.));
        emit(&mut b, event(4, 5, 4, 18., 12.));
        emit(&mut b, event(5, 6, 5, 6., 5.));
        emit(&mut b, event(5, 7, 6, 6., 5.));
        emit(&mut b, event(7, 7, 2, 5., 5.));
        assert_eq!(b.out.len(), 4 * 60);
        assert_eq!(b.totals[0][1], 30.);
        assert_eq!(b.totals[0][2], 20.);
        assert_eq!(b.totals[0][4], 10.);
        let ids = |start: usize| {
            (0..5)
                .map(|k| {
                    u16::from_le_bytes(
                        b.out[start + 24 + 2 * k..start + 26 + 2 * k]
                            .try_into()
                            .unwrap(),
                    )
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(ids(0), vec![0, 3, 4, 5, 6]);
        assert_eq!(ids(180), vec![2, 3, 4, 5, 7]);
        for j in 0..4 {
            assert_eq!(index(&b.out, 60 * j + 48), 4);
            assert_eq!(index(&b.out, 60 * j + 52), 5);
            assert_eq!(index(&b.out, 60 * j + 56), if j < 2 { 6 } else { 7 });
        }
        assert_eq!(b.out[20], DIRECT as u8);
        assert_eq!(b.out[180 + 20], PAYMENT as u8);
        assert_eq!(b.out[180 + 22], 8);
        b.check(1, &[0; 64], true);
    }

    #[test]
    fn costs_follow_splits_without_multiplying_incoming_volume() {
        let mut b = Ledger::new(6, 1, false, 1, vec![]);
        b.detailed = true;
        for i in 0..2 {
            emit(&mut b, event(i, i, 1, 10., 10.));
            emit(&mut b, event(i, 2, 4, 10., 8.));
        }
        emit(&mut b, event(2, 3, 4, 16., 12.));
        emit(&mut b, event(3, 4, 5, 9., 7.5));
        emit(&mut b, event(3, 5, 5, 3., 2.5));
        assert_eq!(b.out.len(), 3 * 96);
        let mut origin = 0.;
        for (i, p) in b.out.chunks_exact(96).enumerate() {
            let value = |a| f64::from_le_bytes(p[a..a + 8].try_into().unwrap());
            assert_eq!(index(p, 60), if i == 0 { 1 } else { 2 });
            assert_eq!(value(64), 8.);
            assert_eq!(value(72), 16.);
            assert_eq!(value(80), 0.75);
            assert!((value(88) - 0.5).abs() < 1e-14);
            origin += value(0) / value(88);
        }
        assert!((origin - 20.).abs() < 1e-12);
        b.check(1, &[0; 48], true);
    }

    #[test]
    fn unknown_and_new_stocks_do_not_mix_silently() {
        for last in [true, false] {
            let mut b = Ledger::new(2, 1, last, 2, vec![]);
            emit(&mut b, event(0, 0, 0, 2., 2.));
            emit(&mut b, event(0, 0, 1, 2., 2.));
            emit(&mut b, event(0, 0, 3, 1., 0.));
            emit(&mut b, event(0, 1, 4, 1., 1.));
            assert!(b.out.is_empty());
            b.apply(2, event(1, 0, 5, 1., 1.)).unwrap();
            assert_eq!(b.totals[0][9], if last { 0. } else { 1. });
            assert_eq!(
                b.out[20],
                (RETURN | DIRECT | if last { 0 } else { UNKNOWN }) as u8
            );
            b.check(
                2,
                &[2_f64.to_le_bytes(), 0_f64.to_le_bytes()].concat(),
                true,
            );
        }
    }

    #[test]
    fn long_routes_preserve_mass_without_fabricating_links() {
        let mut b = Ledger::new(20, 1, false, 1, vec![]);
        emit(&mut b, event(0, 0, 1, 1., 1.));
        for a in 0..17 {
            emit(&mut b, event(a, a + 1, 4, 1., 1.));
        }
        emit(&mut b, event(17, 17, 2, 1., 1.));
        assert_eq!(b.out[20], LONG as u8);
        assert_eq!(b.out[18], 18);
        assert_eq!(b.totals[0][4], 1.);
    }

    #[test]
    #[should_panic(expected = "Overdraw")]
    fn later_production_cannot_be_advanced() {
        let mut b = Ledger::new(2, 1, false, 1, vec![]);
        emit(&mut b, event(0, 1, 5, 1., 1.));
    }
}

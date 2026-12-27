// For a fixed payment, consecutive possible purchases need just two vector
// loads from the peer's tile. A one-good tail is handled with the same scalar
// expression as all other live rescoring.
impl Market {
    #[inline]
    fn add_linear(&mut self, x: usize, s: usize, y: usize) -> bool {
        let n = self.rows.len();
        let tile = 3 * n + s * (1 + 5 * n) + 1;
        let q = &self.inputs;
        let f = |i: usize| f32::from_bits(q[i]);
        let mut v = (f(tile + n + y) / f(tile + 2 * n + x).max(EPSILON)) * f(tile + 3 * n + x);
        v -= f(3 * y + 2) / (f(3 * x + 1) * f(tile + 4 * n + y)).max(EPSILON);
        v *= q[3 * y] as i32 as f32;
        v *= q[tile + x] as i32 as f32;
        if q[3 * x] == ROLE_PRODUCER as u32 {
            v /= 2.;
        }
        self.rows[x].push(s, y, v)
    }

    fn add_block(&mut self, s: usize, wants: u128, payments: u128, reopen: bool) {
        if wants == 0 || payments == 0 {
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if self.linear && wants.count_ones() >= 8 && std::is_x86_feature_detected!("avx2") {
            // SAFETY: this method requires transposed inputs; the constructor
            // sets linear only for the transposed packet.
            unsafe {
                self.block_avx(s, wants, payments, reopen);
            }
            return;
        }
        for y in Bits(payments) {
            for x in Bits(wants & !(1 << y)) {
                if (!reopen || self.rows[x].filled) && self.add(x, s, y) && reopen {
                    self.finalists.invalidate(x);
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn block_avx(&mut self, s: usize, wants: u128, payments: u128, reopen: bool) {
        use std::arch::x86_64::*;
        let n = self.rows.len();
        let tile = 3 * n + s * (1 + 5 * n) + 1;
        let q = &self.inputs;
        let f = |i: usize| f32::from_bits(q[i]);
        let eps = _mm256_set1_ps(EPSILON);
        // Share the two arrays across all eligible payments.
        let price = &self.limits;
        let load = |p: &[u32]| {
            // SAFETY: callers pass slices with exactly eight elements. Bit
            // casts through integer registers do not touch the mantissa.
            debug_assert_eq!(p.len(), 8);
            unsafe { _mm256_castsi256_ps(_mm256_loadu_si256(p.as_ptr().cast())) }
        };
        let mut remaining = wants;
        while remaining != 0 {
            let start = (remaining.trailing_zeros() as usize) & !7usize;
            if start + 8 > n {
                break;
            }
            let used = (remaining >> start) as u32 & 255;
            remaining &= !(255u128 << start);
            let at = tile + 2 * n + start;
            let a = _mm256_max_ps(load(&q[at..at + 8]), eps);
            let t = load(&q[at + n..at + n + 8]);
            let p = load(&price[start..start + 8]);
            for y in Bits(payments) {
                let bid = _mm256_set1_ps(f(tile + n + y));
                let factor = _mm256_set1_ps(f(tile + 4 * n + y));
                let cost = _mm256_set1_ps(f(3 * y + 2));
                let gross = _mm256_mul_ps(_mm256_div_ps(bid, a), t);
                let net = _mm256_sub_ps(
                    gross,
                    _mm256_div_ps(cost, _mm256_max_ps(_mm256_mul_ps(p, factor), eps)),
                );
                let mut mask =
                    _mm256_movemask_ps(_mm256_cmp_ps(net, _mm256_setzero_ps(), _CMP_GT_OQ)) as u32
                        & used;
                if mask == 0 {
                    continue;
                }
                let mut values = [0f32; 8];
                // SAFETY: eight lanes fit exactly in the stack array.
                unsafe {
                    _mm256_storeu_ps(values.as_mut_ptr(), net);
                }
                while mask != 0 {
                    let lane = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let x = start + lane;
                    if x == y || (reopen && !self.rows[x].filled) {
                        continue;
                    }
                    let mut v = values[lane] * q[3 * y] as i32 as f32;
                    v *= q[tile + x] as i32 as f32;
                    if q[3 * x] == ROLE_PRODUCER as u32 {
                        v /= 2.;
                    }
                    if self.rows[x].push(s, y, v) && reopen {
                        self.finalists.invalidate(x);
                    }
                }
            }
        }
        for y in Bits(payments) {
            for x in Bits(remaining & !(1 << y)) {
                if (!reopen || self.rows[x].filled) && self.add_linear(x, s, y) && reopen {
                    self.finalists.invalidate(x);
                }
            }
        }
    }

    pub(super) fn check_linear(&self, packed: &[u32]) {
        assert_eq!(
            self.inputs,
            transpose(packed, self.rows.len(), self.accept.len())
        );
    }

    pub(super) fn set_linear(&mut self) {
        self.linear = true;
        self.limits = (0..self.rows.len())
            .map(|x| self.inputs[3 * x + 1])
            .collect();
    }
}

fn transpose(q: &[u32], n: usize, k: usize) -> Vec<u32> {
    let mut out = q[..3 * n].to_vec();
    for s in 0..k {
        let tile = 3 * n + s * (5 * n + 1);
        out.push(q[tile]);
        for i in 0..5 {
            out.extend((0..n).map(|x| q[tile + 1 + 5 * x + i]));
        }
    }
    out
}

// A certificate excludes only nonpositive scores. Positive bits still face
// all live gates and the ordinary price calculation. If a buyer rejects an
// offer and later accepts it, the price certificate remains valid. Repricing,
// a different partner or a changed reciprocal link invalidates a whole tile.
#[derive(Default)]
struct Signs {
    offsets: Vec<usize>,
    accepted: Vec<u128>,
    masks: Vec<u128>,
}

impl Signs {
    #[inline]
    fn filter(&self, s: usize, y: usize) -> u128 {
        let bit = 1u128 << y;
        let old = self.accepted[s];
        if old & bit == 0 {
            return u128::MAX;
        }
        self.masks[self.offsets[s] + (old & (bit - 1)).count_ones() as usize]
    }
}

impl Market {
    fn sign_open(&mut self, active: u128) {
        for x in Bits(active) {
            self.rows[x].filled = true;
        }
        for s in 0..self.accept.len() {
            let wants = self.supply_by_slot[s] & active;
            if wants == 0 {
                continue;
            }
            for y in Bits(self.own & self.accept[s]) {
                let possible = self.signs.as_ref().unwrap().filter(s, y) & wants & !(1 << y);
                for x in Bits(possible) {
                    self.add(x, s, y);
                }
            }
        }
    }

    fn verify_signs(&self) {
        for s in 0..self.accept.len() {
            for y in Bits(self.accept[s]) {
                let expected = self.direct_sign(s, y, 0);
                assert_eq!(self.signs.as_ref().unwrap().filter(s, y), expected);
            }
        }
    }
}

impl Market {
    fn cpu_signs(&mut self, verify: bool) {
        let n = self.rows.len();
        let k = self.accept.len();
        let mut masks =
            Vec::with_capacity(self.accept.iter().map(|m| m.count_ones() as usize).sum());
        let mut offsets = Vec::with_capacity(k);
        for s in 0..k {
            offsets.push(masks.len());
            if self.accept[s] == 0 {
                continue;
            }
            #[cfg(target_arch = "x86_64")]
            if self.linear && std::is_x86_feature_detected!("avx2") {
                // SAFETY: architecture checked and inputs are in linear format.
                unsafe {
                    self.sign_avx(s, n, &mut masks);
                }
                continue;
            }
            for y in Bits(self.accept[s]) {
                masks.push(self.direct_sign(s, y, 0));
            }
        }
        self.signs = Some(Signs {
            accepted: self.accept.clone(),
            offsets,
            masks,
        });
        if verify {
            self.verify_signs();
        }
    }

    fn direct_sign(&self, s: usize, y: usize, first: usize) -> u128 {
        let n = self.rows.len();
        let tile = 3 * n + s * (1 + 5 * n) + 1;
        let f = |i: usize| f32::from_bits(self.inputs[i]);
        let at = |x: usize, c: usize| tile + if self.linear { n * c + x } else { 5 * x + c };
        let mut expected = 0u128;
        for x in first..n {
            let mut net = f(at(y, 1)) / f(at(x, 2)).max(EPSILON) * f(at(x, 3));
            net -= f(3 * y + 2) / (f(3 * x + 1) * f(at(y, 4))).max(EPSILON);
            if net > 0. && x != y {
                expected |= 1u128 << x;
            }
        }
        expected
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn sign_avx(&self, s: usize, n: usize, masks: &mut Vec<u128>) {
        use std::arch::x86_64::*;
        let tile = 3 * n + s * (1 + 5 * n) + 1;
        let a = &self.inputs[tile + 2 * n..tile + 3 * n];
        let t = &self.inputs[tile + 3 * n..tile + 4 * n];
        let prices = &self.limits[..n];
        let f = |i: usize| f32::from_bits(self.inputs[i]);
        let eps = _mm256_set1_ps(EPSILON);
        let last = if n >= 8 { n.div_ceil(8) * 8 } else { 0 };
        let read = |data: &[u32]| {
            // SAFETY: the loop only passes full eight-element subslices.
            debug_assert_eq!(data.len(), 8);
            unsafe { _mm256_castsi256_ps(_mm256_loadu_si256(data.as_ptr().cast())) }
        };
        for y in Bits(self.accept[s]) {
            let bid = _mm256_set1_ps(f(tile + n + y));
            let factor = _mm256_set1_ps(f(tile + 4 * n + y));
            let cost = _mm256_set1_ps(f(3 * y + 2));
            let mut mask = 0u128;
            for lane in (0..last).step_by(8) {
                let x = lane.min(n - 8);
                let ask = _mm256_max_ps(read(&a[x..x + 8]), eps);
                let incoming = _mm256_mul_ps(_mm256_div_ps(bid, ask), read(&t[x..x + 8]));
                let value = _mm256_max_ps(_mm256_mul_ps(read(&prices[x..x + 8]), factor), eps);
                let net = _mm256_sub_ps(incoming, _mm256_div_ps(cost, value));
                let bits = _mm256_movemask_ps(_mm256_cmp_ps(net, _mm256_setzero_ps(), _CMP_GT_OQ));
                mask |= (bits as u128) << x;
            }
            if n < 8 {
                mask |= self.direct_sign(s, y, 0);
            }
            masks.push(mask & !(1 << y));
        }
    }
}

#[cfg(test)]
mod fixtures {
    use super::*;
    pub(super) fn market(n: usize, k: usize) -> Market {
        let mut data = vec![];
        let mut random = 17u32;
        let mut price = || {
            random = random.wrapping_mul(1664525).wrapping_add(1013904223);
            (match random % 47 {
                0 => 0.0,
                1 => 1.0e-8,
                2 => f32::from_bits(1),
                3 => 1.0,
                _ => (random % 511) as f32 / 47.0,
            })
            .to_bits()
        };
        for x in 0..n {
            data.extend([10 + (x % 3) as u32, price(), price()]);
        }
        for s in 0..k {
            data.push(s as u32);
            for x in 0..n {
                data.extend([
                    10 + ((x + s) % 3) as u32,
                    price(),
                    price(),
                    price(),
                    price(),
                ]);
            }
        }
        let own: Vec<_> = (0..n).map(|i| i % 4 != 3).collect();
        let supply: Vec<_> = (0..k * n).map(|i| i % 11 != 3).collect();
        let accept: Vec<_> = (0..k * n).map(|i| i % 7 != 4).collect();
        Market::new(n, k, data, &own, &supply, &accept)
    }

    pub(super) fn check(mut a: Market, mut b: Market, active: u128) {
        let ids = (0..a.accept.len() as i32).collect::<Vec<_>>();
        let blocked = vec![false; a.rows.len()];
        for x in Bits(active) {
            a.first(x, &ids, &blocked, &[]);
            b.first(x, &ids, &blocked, &[]);
            assert_eq!(a.rows[x].peek(), b.rows[x].peek(), "winner x={x}");
            a.rows[x].candidates.sort_unstable();
            b.rows[x].candidates.sort_unstable();
            assert_eq!(
                a.rows[x].candidates, b.rows[x].candidates,
                "runner-ups x={x}"
            );
        }
    }
}

#[test]
fn same_signs_on_both_layouts() {
    for n in [1, 2, 7, 8, 9, 16, 30, 34, 65, 99, 100, 127, 128] {
        let mut ordinary = fixtures::market(n, 7);
        let mut packed = fixtures::market(n, 7);
        packed.inputs = transpose(&packed.inputs, n, 7);
        packed.set_linear();
        ordinary.cpu_signs(true);
        packed.cpu_signs(true);
        assert!(ordinary.signs.as_ref().unwrap().masks == packed.signs.as_ref().unwrap().masks);
        packed.sign_open(u128::MAX >> (128 - n));
        fixtures::check(ordinary, packed, u128::MAX >> (128 - n));
    }
}

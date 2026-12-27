// The score is a function of one actor, one peer and two products.
// Reorder the *visits*, but keep the score operations and the tie key.
#[derive(Clone,Copy,Debug,Default,PartialEq)]
pub(super) enum Kernel {
    #[default]
    Reference,
    Column,
    Lanes,
}

impl Kernel {
    pub(super) fn requested() -> pyo3::PyResult<Self> {
        match std::env::var("EM_LAB_KERNEL").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("reference") => Ok(Self::Reference),
            Ok("column") => Ok(Self::Column),
            #[cfg(target_arch="x86_64")]
            Ok("lanes") if std::is_x86_feature_detected!("avx2") => Ok(Self::Lanes),
            _ => Err(pyo3::exceptions::PyValueError::new_err("Unsupported EM_LAB_KERNEL or CPU")),
        }
    }

    pub(super) fn enabled(self) -> bool { self != Self::Reference }

    pub(super) fn name(self) -> &'static str {
        match self { Self::Reference => "reference", Self::Column => "column", Self::Lanes => "lanes" }
    }
}

impl Market {
    pub(super) fn seed(&mut self, active: u128, kernel: Kernel) {
        if active == 0 { return; }
        for x in Bits(active) { self.rows[x].filled = true; }
        if self.linear {
            for s in 0..self.accept.len() {
                self.add_block(s,self.supply_by_slot[s] & active,self.own & self.accept[s],false);
            }
            return;
        }
        #[cfg(target_arch="x86_64")]
        if kernel == Kernel::Lanes && std::is_x86_feature_detected!("avx2") {
            // SAFETY: feature checked above. A Market has at most 128 goods.
            unsafe { self.seed_avx(active); }
            return;
        }
        for s in 0..self.accept.len() {
            let wants = self.supply_by_slot[s] & active;
            for y in Bits(self.own & self.accept[s]) {
                for x in Bits(wants & !(1 << y)) {
                    self.add(x,s,y);
                }
            }
        }
    }

    #[cfg(target_arch="x86_64")]
    #[target_feature(enable="avx2")]
    unsafe fn seed_avx(&mut self, active: u128) {
        use std::arch::x86_64::*;
        let n = self.rows.len();
        let data = &self.inputs;
        let f = |i: usize| f32::from_bits(data[i]);
        // Remaining lanes in the last group are ignored. These slots always
        // live in initialized arrays, even when the tail contains one item.
        let mut ids = [0usize;128];
        let mut ask = [1f32;128];
        let mut trust = [1f32;128];
        let mut price = [1f32;128];
        let eps = _mm256_set1_ps(EPSILON);
        for s in 0..self.accept.len() {
            let offers = self.own & self.accept[s];
            if offers == 0 { continue; }
            let tile = 3*n + s*(1+5*n) + 1;
            let wants = self.supply_by_slot[s] & active;
            let count = wants.count_ones() as usize;
            for (p,x) in Bits(wants).enumerate() {
                ids[p] = x;
                ask[p] = f(tile+5*x+2).max(EPSILON);
                trust[p] = f(tile+5*x+3);
                price[p] = f(3*x+1);
            }
            for y in Bits(offers) {
                let bid = _mm256_set1_ps(f(tile+5*y+1));
                let factor = _mm256_set1_ps(f(tile+5*y+4));
                let cost = _mm256_set1_ps(f(3*y+2));
                for j in (0..count).step_by(8) {
                    // SAFETY: j is a multiple of eight in 0..=120. MAXPS
                    // selects the second input for a NaN, matching f32::max.
                    let (a,t,b) = unsafe {
                        (_mm256_loadu_ps(ask.as_ptr().add(j)),
                         _mm256_loadu_ps(trust.as_ptr().add(j)),
                         _mm256_loadu_ps(price.as_ptr().add(j)))
                    };
                    let gross = _mm256_mul_ps(_mm256_div_ps(bid,a),t);
                    let net = _mm256_sub_ps(gross, _mm256_div_ps(cost,
                        _mm256_max_ps(_mm256_mul_ps(b,factor),eps)));
                    let mut mask = _mm256_movemask_ps(_mm256_cmp_ps(
                        net, _mm256_setzero_ps(), _CMP_GT_OQ)) as u32;
                    if mask == 0 { continue; }
                    let mut values = [0f32;8];
                    // SAFETY: the unaligned store writes precisely eight floats.
                    unsafe { _mm256_storeu_ps(values.as_mut_ptr(),net); }
                    while mask != 0 {
                        let lane = mask.trailing_zeros() as usize;
                        mask &= mask-1;
                        if j+lane >= count { break; }
                        let x = ids[j+lane];
                        if y == x { continue; }
                        // Valid role codes are all positive (10, 11, 12).
                        let mut score = values[lane] * data[3*y] as i32 as f32;
                        score *= data[tile+5*x] as i32 as f32;
                        if data[3*x] == ROLE_PRODUCER as u32 { score /= 2.; }
                        self.rows[x].push(s,y,score);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod lab_tests {
    use super::*;
    pub(super) fn market(n: usize, k: usize) -> Market {
        let mut data = vec![];
        let mut random = 17u32;
        let mut price = || {
            random = random.wrapping_mul(1664525).wrapping_add(1013904223);
            (match random%47 {
                0 => 0.0, 1 => 1.0e-8, 2 => f32::from_bits(1), 3 => 1.0, _ => (random%511) as f32 / 47.0
            }).to_bits()
        };
        for x in 0..n { data.extend([10+(x%3) as u32,price(),price()]); }
        for s in 0..k {
            data.push(s as u32);
            for x in 0..n { data.extend([10+((x+s)%3) as u32,price(),price(),price(),price()]); }
        }
        let own: Vec<_> = (0..n).map(|i| i%4!=3).collect();
        let supply: Vec<_> = (0..k*n).map(|i| i%11!=3).collect();
        let accept: Vec<_> = (0..k*n).map(|i| i%7!=4).collect();
        Market::new(n,k,data,&own,&supply,&accept)
    }

    pub(super) fn check(mut a: Market, mut b: Market, active: u128) {
        let ids = (0..a.accept.len() as i32).collect::<Vec<_>>();
        let blocked = vec![false;a.rows.len()];
        for x in Bits(active) {
            a.first(x,&ids,&blocked,&[]);
            b.first(x,&ids,&blocked,&[]);
            assert_eq!(a.rows[x].peek(),b.rows[x].peek(),"winner x={x}");
            a.rows[x].candidates.sort_unstable();
            b.rows[x].candidates.sort_unstable();
            assert_eq!(a.rows[x].candidates,b.rows[x].candidates,"runner-ups x={x}");
        }
    }

    #[test]
    fn exact_keys_after_column_and_vector_search() {
        for n in [1,2,7,8,9,15,16,30,34,65,100,127,128] {
            let k = if n==34 {128} else {7};
            let all = u128::MAX >> (128-n);
            for mask in [all,all & 0x8181_7766_0011_3344_8899_9988_7766_1111,0] {
                for kernel in [Kernel::Column,Kernel::Lanes] {
                    let mut b = market(n,k);
                    b.seed(mask,kernel);
                    check(market(n,k),b,mask);
                }
            }
        }
    }
}

// Preserve the first (lowest need index) winner even on exact score ties.
// The candidate keys are positive f32 bits; zeros are inactive.
#[cfg(target_arch="x86_64")]
#[target_feature(enable="avx2")]
unsafe fn leader(values:&[u32]) -> Option<usize> {
    use std::arch::x86_64::*;
    debug_assert_eq!(values.len()%8,0);
    let load=|v:&[u32]| {
        // SAFETY: every slice is an exact chunk of eight u32 values.
        unsafe { _mm256_loadu_si256(v.as_ptr().cast()) }
    };
    let mut best=_mm256_setzero_si256();
    for q in values.chunks_exact(8) { best=_mm256_max_epu32(best,load(q)); }
    let h = _mm_max_epu32(_mm256_extracti128_si256::<1>(best),_mm256_castsi256_si128(best));
    let h = _mm_max_epu32(h,_mm_shuffle_epi32::<0x4e>(h));
    let h = _mm_max_epu32(h,_mm_shuffle_epi32::<0xb1>(h));
    if _mm_cvtsi128_si32(h)==0 { return None; }
    let all=_mm256_broadcastd_epi32(h);
    for (i,q) in values.chunks_exact(8).enumerate() {
        let ties = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(load(q),all)));
        if ties!=0 { return Some(i*8 + ties.trailing_zeros() as usize); }
    }
    None
}

#[test]
#[cfg(target_arch="x86_64")]
fn vector_maximum_respects_order() {
    if !std::is_x86_feature_detected!("avx2") { return; }
    let mut keys = vec![0;128];
    assert_eq!(unsafe {leader(&keys)}, None);
    for j in (0..128).rev() {
        keys[j]=0x41000000;
        assert_eq!(unsafe {leader(&keys)}, Some(j));
    }
}

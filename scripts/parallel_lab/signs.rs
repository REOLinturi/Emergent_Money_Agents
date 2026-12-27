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
    fn new(snapshot:&[u128], words:&[u64]) -> Option<Self> {
        let mut offsets=Vec::with_capacity(snapshot.len());
        let mut total=0usize;
        for mask in snapshot {
            offsets.push(total);
            total+=mask.count_ones() as usize;
        }
        if total*2>words.len(){return None;}
        let masks=words[..2*total].chunks_exact(2)
            .map(|w|w[0] as u128 | ((w[1] as u128)<<64)).collect();
        Some(Self { offsets, accepted:snapshot.to_vec(), masks })
    }

    #[inline]
    fn filter(&self,s:usize,y:usize)->u128 {
        let bit=1u128<<y;
        let old=self.accepted[s];
        if old&bit==0 {return u128::MAX;}
        self.masks[self.offsets[s]+(old&(bit-1)).count_ones() as usize]
    }
}

impl Market {
    fn sign_open(&mut self,active:u128) {
        for x in Bits(active) { self.rows[x].filled=true; }
        for s in 0..self.accept.len() {
            let wants=self.supply_by_slot[s]&active;
            if wants==0 {continue;}
            for y in Bits(self.own & self.accept[s]) {
                let possible=self.signs.as_ref().unwrap().filter(s,y) & wants & !(1<<y);
                if self.slim && possible!=0 {
                    self.add_block(s,possible,1<<y,false);
                    continue;
                }
                for x in Bits(possible) { self.add(x,s,y); }
            }
        }
    }

    fn verify_signs(&self) {
        for s in 0..self.accept.len() {
            for y in Bits(self.accept[s]) {
                let expected=self.direct_sign(s,y,0);
                let actual=self.signs.as_ref().unwrap().filter(s,y);
                if actual!=expected {
                    let x=(actual^expected).trailing_zeros() as usize;
                    let tile=3*self.rows.len()+s*(1+5*self.rows.len());
                    let at=tile+1+if self.linear {3*self.rows.len()+x} else {5*x+3};
                    panic!("mismatch on s={s} peer={} x={x} y={y} t={} expected={expected:X} actual={actual:X}",
                        self.inputs[tile] as i32,f32::from_bits(self.inputs[at]));
                }
            }
        }
    }
}

#[test]
fn certificates_respect_edges_new_goods_and_capacity() {
    let a=(1u128<<127)|1;
    let inputs=[a,0,8];
    let words=[4u64,5,6,7,8,9];
    assert!(Signs::new(&inputs,&words[..5]).is_none());
    let mut signs=Signs::new(&inputs,&words).unwrap();
    assert_eq!(signs.filter(0,0),4|(5u128<<64));
    assert_eq!(signs.filter(0,127),6|(7u128<<64));
    assert_eq!(signs.filter(1,1),u128::MAX);
    assert_eq!(signs.filter(2,3),8|(9u128<<64));
    signs.accepted[0]=0;
    assert_eq!(signs.filter(0,127),u128::MAX);
    assert_eq!(signs.filter(2,3),8|(9u128<<64));
}

// Negative comparisons found by parallel workers can be reused after a
// refill. Only the identity and quote must be stable, not the inventories.
impl Market {
    fn cpu_signs(&mut self, verify:bool) {
        self.certify::<false>(verify);
    }

    fn certify<const JOIN: bool>(&mut self, verify:bool) {
        if JOIN {for r in &mut self.rows {r.filled = true;}}
        let n=self.rows.len();
        let k=self.accept.len();
        let mut masks=Vec::with_capacity(self.accept.iter().map(|m|m.count_ones() as usize).sum());
        let mut offsets=Vec::with_capacity(k);
        for s in 0..k {
            offsets.push(masks.len());
            if self.accept[s]==0 {continue;}
            #[cfg(target_arch="x86_64")]
            if n>=8 && self.linear && std::is_x86_feature_detected!("avx2") {
                // SAFETY: architecture checked and inputs are in linear format.
                unsafe {self.sign_avx::<JOIN>(s,n,&mut masks);}
                continue;
            }
            for y in Bits(self.accept[s]) {
                let mask = self.direct_sign(s,y,0);
                if JOIN && self.own & (1<<y) != 0 {
                    for x in Bits(mask & self.supply_by_slot[s]) {self.add(x,s,y);}
                }
                masks.push(mask);
            }
        }
        self.signs=Some(Signs{accepted:self.accept.clone(),offsets,masks});
        if verify {
            self.verify_signs();
            if JOIN {self.check_open();}
        }
    }

    fn check_open(&mut self) {
        // Check the entire multiset, not just the winning candidate.
        let mut saved=Vec::with_capacity(self.rows.len());
        for r in &mut self.rows {
            assert!(r.filled && r.heap.is_none());
            saved.push((std::mem::take(&mut r.candidates),r.leader));
            r.leader=0;
        }
        self.sign_open(u128::MAX >> (128-self.rows.len()));
        for (r,(keys,leader)) in self.rows.iter_mut().zip(saved) {
            let mut sorted = keys.clone();
            sorted.sort_unstable();
            r.candidates.sort_unstable();
            assert_eq!(r.leader,leader);
            assert_eq!(r.candidates,sorted);
            r.candidates=keys;
        }
    }

    fn direct_sign(&self,s:usize,y:usize,first:usize)->u128 {
        let n=self.rows.len();
        let tile=3*n+s*(1+5*n)+1;
        let f=|i:usize|f32::from_bits(self.inputs[i]);
        let at=|x:usize,c:usize|tile+if self.linear {n*c+x} else {5*x+c};
        let mut expected=0u128;
        for x in first..n {
            let mut net=f(at(y,1))/f(at(x,2)).max(EPSILON)*f(at(x,3));
            net-=f(3*y+2)/(f(3*x+1)*f(at(y,4))).max(EPSILON);
            if net>0. && x!=y {expected|=1u128<<x;}
        }
        expected
    }

    #[cfg(target_arch="x86_64")]
    #[target_feature(enable="avx2")]
    unsafe fn sign_avx<const JOIN:bool>(&mut self,s:usize,n:usize,masks:&mut Vec<u128>) {
        use std::arch::x86_64::*;
        let tile=3*n+s*(1+5*n)+1;
        let a=&self.inputs[tile+2*n..tile+3*n];
        let t=&self.inputs[tile+3*n..tile+4*n];
        let prices=&self.limits[..n];
        let f=|i:usize| f32::from_bits(self.inputs[i]);
        let eps=_mm256_set1_ps(EPSILON);
        let last=n.div_ceil(8)*8;
        let read=|data:&[u32]| {
            // SAFETY: the loop only passes full eight-element subslices.
            debug_assert_eq!(data.len(),8);
            unsafe {_mm256_castsi256_ps(_mm256_loadu_si256(data.as_ptr().cast()))}
        };
        for y in Bits(self.accept[s]) {
            let bid=_mm256_set1_ps(f(tile+n+y));
            let factor=_mm256_set1_ps(f(tile+4*n+y));
            let cost=_mm256_set1_ps(f(3*y+2));
            let mut mask=0u128;
            let good = JOIN && self.own & (1<<y) != 0;
            let eligible = self.supply_by_slot[s] & !(1<<y);
            for lane in (0..last).step_by(8) {
                let x=lane.min(n-8);
                let ask=_mm256_max_ps(read(&a[x..x+8]),eps);
                let incoming=_mm256_mul_ps(_mm256_div_ps(bid,ask),read(&t[x..x+8]));
                let value=_mm256_max_ps(_mm256_mul_ps(read(&prices[x..x+8]),factor),eps);
                let net=_mm256_sub_ps(incoming,_mm256_div_ps(cost,value));
                let bits=_mm256_movemask_ps(_mm256_cmp_ps(net,_mm256_setzero_ps(),_CMP_GT_OQ));
                let valid = (bits as u128)<<x;
                // The last vector may overlap the previous one. Publish each pair once.
                if good && valid & eligible & !mask != 0 {
                    let mut scores=[0f32;8];
                    // SAFETY: eight contiguous elements with no alignment requirement.
                    unsafe {_mm256_storeu_ps(scores.as_mut_ptr(),net);}
                    for j in Bits(valid & eligible & !mask) {
                        let mut v=scores[j-x]*self.inputs[3*y] as i32 as f32;
                        v*=self.inputs[tile+j] as i32 as f32;
                        if self.inputs[3*j]==ROLE_PRODUCER as u32 {v/=2.;}
                        self.rows[j].push(s,y,v);
                    }
                }
                mask |= valid;
            }
            masks.push(mask & !(1<<y));
        }
    }
}

#[test]
fn same_signs_on_both_layouts() {
    for n in [1,2,7,8,9,16,30,34,65,99,100,127,128] {
        let mut ordinary=lab_tests::market(n,7);
        let mut packed=lab_tests::market(n,7);
        packed.inputs=transpose(&packed.inputs,n,7);
        packed.set_linear();
        ordinary.cpu_signs(true);
        packed.cpu_signs(true);
        assert!(ordinary.signs.as_ref().unwrap().masks==packed.signs.as_ref().unwrap().masks);
        packed.sign_open(u128::MAX>>(128-n));
        lab_tests::check(ordinary,packed,u128::MAX>>(128-n));
    }
}
impl Market {
    pub(super) fn keep_open_index(&mut self) {self.slim=true;}
}

#[test]
fn certificates_and_keys_share_scores_even_on_partial_vectors() {
    for n in [1,2,7,8,9,16,30,34,65,99,100,127,128] {
        let mut m=lab_tests::market(n,7);
        m.inputs=transpose(&m.inputs,n,7);
        m.set_linear();
        m.certify::<true>(true);
        lab_tests::check(lab_tests::market(n,7),m,u128::MAX>>(128-n));
    }
}

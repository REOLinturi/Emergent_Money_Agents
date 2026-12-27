// For a fixed payment, consecutive possible purchases need just two vector
// loads from the peer's tile. A one-good tail is handled with the same scalar
// expression as all other live rescoring.
impl Market {
    #[inline]
    fn add_linear(&mut self, x:usize, s:usize, y:usize) -> bool {
        let n=self.rows.len();
        let tile=3*n+s*(1+5*n)+1;
        let q=&self.inputs;
        let f=|i:usize| f32::from_bits(q[i]);
        let mut v=(f(tile+n+y)/f(tile+2*n+x).max(EPSILON))*f(tile+3*n+x);
        v-=f(3*y+2)/(f(3*x+1)*f(tile+4*n+y)).max(EPSILON);
        v*=q[3*y] as i32 as f32;
        v*=q[tile+x] as i32 as f32;
        if q[3*x]==ROLE_PRODUCER as u32 {v/=2.;}
        self.rows[x].push(s,y,v)
    }

    fn add_block(&mut self, s:usize, wants:u128, payments:u128, reopen:bool) {
        if wants==0 || payments==0 {return;}
        #[cfg(target_arch="x86_64")]
        if self.linear && wants.count_ones()>=8 && std::is_x86_feature_detected!("avx2") {
            // SAFETY: this method requires transposed inputs; the constructor
            // sets linear only for the transposed packet.
            unsafe {self.block_avx(s,wants,payments,reopen);}
            return;
        }
        for y in Bits(payments) {
            for x in Bits(wants & !(1<<y)) {
                if (!reopen || self.rows[x].filled) && self.add(x,s,y) && reopen {
                    self.finalists.invalidate(x);
                }
            }
        }
    }

    #[cfg(target_arch="x86_64")]
    #[target_feature(enable="avx2")]
    unsafe fn block_avx(&mut self,s:usize,wants:u128,payments:u128,reopen:bool) {
        use std::arch::x86_64::*;
        let n=self.rows.len();
        let tile=3*n+s*(1+5*n)+1;
        let q=&self.inputs;
        let f=|i:usize| f32::from_bits(q[i]);
        let eps=_mm256_set1_ps(EPSILON);
        // Share the two arrays across all eligible payments.
        let price=&self.limits;
        let load = |p:&[u32]| {
            // SAFETY: callers pass slices with exactly eight elements. Bit
            // casts through integer registers do not touch the mantissa.
            debug_assert_eq!(p.len(),8);
            unsafe { _mm256_castsi256_ps(_mm256_loadu_si256(p.as_ptr().cast())) }
        };
        let mut remaining=wants;
        while remaining!=0 {
            let start=(remaining.trailing_zeros() as usize)&!7usize;
            if start+8>n {break;}
            let used=(remaining>>start) as u32 & 255;
            remaining &= !(255u128<<start);
            let at=tile+2*n+start;
            let a=_mm256_max_ps(load(&q[at..at+8]),eps);
            let t=load(&q[at+n..at+n+8]);
            let p=load(&price[start..start+8]);
            for y in Bits(payments) {
                let bid=_mm256_set1_ps(f(tile+n+y));
                let factor=_mm256_set1_ps(f(tile+4*n+y));
                let cost=_mm256_set1_ps(f(3*y+2));
                let gross=_mm256_mul_ps(_mm256_div_ps(bid,a),t);
                let net=_mm256_sub_ps(gross,_mm256_div_ps(cost,
                    _mm256_max_ps(_mm256_mul_ps(p,factor),eps)));
                let mut mask=_mm256_movemask_ps(_mm256_cmp_ps(
                    net,_mm256_setzero_ps(),_CMP_GT_OQ)) as u32 & used;
                if mask==0 {continue;}
                let mut values=[0f32;8];
                // SAFETY: eight lanes fit exactly in the stack array.
                unsafe { _mm256_storeu_ps(values.as_mut_ptr(),net); }
                while mask!=0 {
                    let lane=mask.trailing_zeros() as usize;
                    mask &= mask-1;
                    let x=start+lane;
                    if x==y || (reopen && !self.rows[x].filled) {continue;}
                    let mut v=values[lane]*q[3*y] as i32 as f32;
                    v*=q[tile+x] as i32 as f32;
                    if q[3*x]==ROLE_PRODUCER as u32 {v/=2.;}
                    if self.rows[x].push(s,y,v) && reopen { self.finalists.invalidate(x); }
                }
            }
        }
        for y in Bits(payments) {
            for x in Bits(remaining & !(1<<y)) {
                if (!reopen || self.rows[x].filled) && self.add_linear(x,s,y) && reopen {
                    self.finalists.invalidate(x);
                }
            }
        }
    }

    pub(super) fn check_linear(&self,packed:&[u32]) {
        assert_eq!(self.inputs,transpose(packed,self.rows.len(),self.accept.len()));
    }

    pub(super) fn set_linear(&mut self) {
        self.linear=true;
        self.limits=(0..self.rows.len()).map(|x|self.inputs[3*x+1]).collect();
    }
}

fn transpose(q:&[u32],n:usize,k:usize)->Vec<u32> {
    let mut out=q[..3*n].to_vec();
    for s in 0..k {
        let tile=3*n+s*(5*n+1);
        out.push(q[tile]);
        for i in 0..5 { out.extend((0..n).map(|x|q[tile+1+5*x+i])); }
    }
    out
}

#[test]
fn vectors_on_linear_quotes_and_later_reopenings() {
    for n in [1,2,7,8,9,16,30,34,65,99,100,127,128] {
        let k=if n==34 {128} else {7};
        let all=u128::MAX>>(128-n);
        for active in [all,all&0x8181_7766_0011_3344_8899_9988_7766_1111,0] {
            let mut reference=lab_tests::market(n,k);
            let mut b=lab_tests::market(n,k);
            b.inputs=transpose(&b.inputs,n,k);
            b.set_linear();
            b.seed(active,Kernel::Lanes);
            reference.seed(active,Kernel::Column);
            for g in 0..n {
                for m in [&mut reference,&mut b] {
                    m.update(g,g%k,false,true,false);
                    m.update(g,g%k,true,true,true);
                }
            }
            lab_tests::check(reference,b,active);
        }
    }
}

// One lane per good. Never reorder additions across contacts or combine
// two operations with FMA. Inputs are first summed as f32, then widened.
#[cfg(target_arch="x86_64")]
#[target_feature(enable="avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn close_lanes(bought:&[f32],sold:&[f32],talent:&[f32],out:&mut [f32],
              peer:Option<&[f64]>, familiar:f64, scale:f64, strength:f64) -> usize {
    use std::arch::x86_64::*;
    let one=_mm256_set1_pd(1.);
    let half=_mm256_set1_pd(0.5);
    let known=_mm256_set1_pd(familiar);
    let extra=_mm256_set1_pd((1.-familiar)*0.7);
    let norm=_mm256_set1_pd(scale);
    let eps=_mm256_set1_pd(EPSILON as f64);
    let coeff=_mm256_set1_pd(strength);
    let end=out.len()/4*4;
    for g in (0..end).step_by(4) {
        let load = |a:&[f32]| {
            // SAFETY: exactly four f32 elements, unaligned.
            unsafe { _mm_loadu_ps(a[g..g+4].as_ptr()) }
        };
        let count=_mm256_cvtps_pd(_mm_add_ps(load(bought),load(sold)));
        let ratio=_mm256_div_pd(count,_mm256_max_pd(_mm256_add_pd(count,norm),eps));
        let mut v=_mm256_add_pd(known,_mm256_mul_pd(extra,ratio));
        if let Some(row)=peer {
            // SAFETY: exactly four f64 values.
            let publication=unsafe { _mm256_loadu_pd(row[g..g+4].as_ptr()) };
            let adjust=_mm256_mul_pd(_mm256_sub_pd(one,v),coeff);
            v=_mm256_add_pd(v,_mm256_mul_pd(adjust,publication));
        }
        let gifted=_mm256_cmp_pd(_mm256_cvtps_pd(load(talent)),_mm256_setzero_pd(),_CMP_GT_OQ);
        let bonus=_mm256_add_pd(v,_mm256_mul_pd(_mm256_sub_pd(one,v),half));
        let result=_mm256_cvtpd_ps(_mm256_min_pd(_mm256_blendv_pd(v,bonus,gifted),one));
        // SAFETY: exactly four writable f32 values, no overlap with inputs.
        unsafe { _mm_storeu_ps(out[g..g+4].as_mut_ptr(),result); }
    }
    end
}

#[test]
#[cfg(target_arch="x86_64")]
fn ordered_closure_rounding() {
    if !std::is_x86_feature_detected!("avx2") {return;}
    for n in [1,3,4,5,7,30,34,65,99,100,127,128] {
        let row=|i:usize| (0..n).map(|g| if (g+i)%3==0 {0.} else {
            ((g+13)*(g+1)+i) as f32 / (i+1) as f32 }).collect::<Vec<_>>();
        let mut talent=row(1);
        talent[0]=1.;
        let peer=(0..n).map(|g|g as f64/n as f64).collect::<Vec<_>>();
        for scale in [1.,4.,8.] {
            for remote in [Some(peer.as_slice()),None] {
                let mut out=vec![-1.;n];
                let a=row(18);
                let b=row(99);
                let base=0.71234567890;
                let end=unsafe {close_lanes(&a,&b,&talent,&mut out,remote,base,scale,0.75)};
                assert_eq!(end,n/4*4);
                for g in 0..end {
                    let count=(a[g]+b[g]) as f64;
                    let mut value=base+((1.-base)*0.7)*(count/(count+scale).max(EPSILON as f64));
                    if let Some(r)=remote {value+=((1.-value)*0.75)*r[g];}
                    if talent[g]>0. {value+=(1.-value)*0.5;}
                    assert_eq!(out[g].to_bits(),(value.min(1.) as f32).to_bits());
                }
            }
        }
    }
}

// Pack the three personal accumulators as parallel, independent arrays.
// Addition order for a given good still follows the agent's contact order.
fn personal_lanes(a:usize,n:usize,contacts:ArrayView2<'_,i32>, sold:ArrayView3<'_,f32>,
                  clarity:ArrayView3<'_,f32>)->Option<Observations> {
    let ids=contacts.row(a);
    let amounts=sold.index_axis(Axis(0),a);
    let quotes=clarity.index_axis(Axis(0),a);
    if n==0 || n>128 || amounts.dim()!=(ids.len(),n) || quotes.dim()!=amounts.dim() {return None;}
    let deals=amounts.as_slice()?;
    let prices=quotes.as_slice()?;
    let mut known=0;
    let mut count=[0u32;128];
    let mut observations=[0f64;128];
    let mut values=[0f64;128];
    for ((&peer,v),p) in ids.iter().zip(deals.chunks_exact(n)).zip(prices.chunks_exact(n)) {
        if peer<0 {continue;}
        known+=1;
        for g in 0..n {
            observations[g]+=v[g] as f64;
            count[g]+=(v[g]>0.) as u32;
            values[g]+=if v[g]>0. {p[g] as f64} else {0.};
        }
    }
    Some(Observations{ known,goods:(0..n).map(|g|Acceptance{
        sellers:count[g] as usize,observed:observations[g],clarity:values[g],dirty:false
    }).collect() })
}

#[test]
fn own_lanes_ignore_unknown_slots_and_keep_partial_zeros() {
    let ids=ndarray::array![[1,-1,3,2]];
    let mut v=ndarray::Array3::<f32>::zeros((1,4,100));
    let mut p=v.clone();
    for x in 0..100 {for s in 0..4 {
        v[[0,s,x]]=if (s+x)%3==0 {0.} else if s==1 {1e8} else {(x+1) as f32*0.000123};
        p[[0,s,x]]=0.71+(x+s) as f32/1024.;
    }}
    let result=personal_lanes(0,100,ids.view(),v.view(),p.view()).unwrap();
    assert_eq!(result.known,3);
    for x in 0..100 {
        let mut target=Acceptance::default();
        for s in [0,2,3] {target.include(v[[0,s,x]],p[[0,s,x]]);}
        assert_eq!(target.sellers,result.goods[x].sellers);
        assert_eq!(target.observed.to_bits(),result.goods[x].observed.to_bits());
        assert_eq!(target.clarity.to_bits(),result.goods[x].clarity.to_bits());
    }
}

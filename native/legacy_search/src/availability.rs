//! Derived gates only. Buyers query their own contacts, never a global matching service.
use super::{effective_need_value, Stock, ROLE_RETAILER};
use ndarray::{ArrayView1, ArrayView2};
use rayon::prelude::*;

#[derive(Clone,Copy,Debug,Default,PartialEq)]
pub(super) struct Gates {
    pub supply: u128,
    pub accept: u128,
}

impl Gates {
    #[inline]
    pub(super) fn set(&mut self, g: usize, supply: bool, accept: bool) {
        let bit = 1u128 << g;
        self.supply = (self.supply & !bit) | ((supply as u128) << g);
        self.accept = (self.accept & !bit) | ((accept as u128) << g);
    }
}

#[inline]
pub(super) fn row<S: Stock>(
    a: usize, base: ArrayView2<'_,f32>, elastic: ArrayView1<'_,f32>,
    level: ArrayView1<'_,f32>, stock: ArrayView2<'_,S>,
    limit: ArrayView2<'_,f32>, role: ArrayView2<'_,i32>,
) -> Gates {
    let mut entry = Gates::default();
    for g in 0..base.ncols() {
        let need = effective_need_value(base,elastic,level,a,g);
        let capacity = if role[[a,g]] == ROLE_RETAILER { limit[[a,g]] } else { need };
        let held = stock[[a,g]].wide();
        entry.supply |= ((held > (need+1.) as f64) as u128) << g;
        entry.accept |= ((held < (capacity-1.) as f64) as u128) << g;
    }
    entry
}

pub(super) fn initialize<S: Stock>(
    base: ArrayView2<'_,f32>, elastic: ArrayView1<'_,f32>,
    level: ArrayView1<'_,f32>, stock: ArrayView2<'_,S>,
    limit: ArrayView2<'_,f32>, role: ArrayView2<'_,i32>,
) -> Vec<Gates> {
    (0..stock.nrows()).into_par_iter().with_min_len(128)
        .map(|a| row(a,base,elastic,level,stock,limit,role)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn thresholds_are_strict_and_retail_caps_are_individual() {
        let base = array![[4.,4.,4.,4.],[1.,1.,1.,1.]];
        let elastic = array![2.,2.,2.,2.];
        let levels = array![1.,2.];
        let stock = array![[3f64,5.,5.00000001,2.99999999],[0.,2.,3.,5.]];
        let limits = array![[12.,12.,12.,12.],[1.,1.,6.,6.]];
        let roles = array![[10,10,10,10],[11,10,11,11]];
        let v = initialize(base.view(),elastic.view(),levels.view(),stock.view(),limits.view(),roles.view());
        assert_eq!(v[0],Gates {supply:4,accept:8});
        assert_eq!(v[1],Gates {supply:8,accept:4});
    }
}

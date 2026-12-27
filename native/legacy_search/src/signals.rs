//! Derived values of the last published direct-contact observations.
//! Use only when the receiving scale is the same for every possible reader.
use super::{endogenous_standardization_need_scale, endogenous_standardization_signal, EPSILON};
use ndarray::ArrayView2;
use rayon::prelude::*;

pub(super) struct Signals {
    scale: Vec<f64>,
    table: Vec<f64>,
}

fn evaluate(out: &mut [f64], scale: &[f64], row: usize, experience: ArrayView2<'_,f32>,
            activity: ArrayView2<'_,f32>, breadth: ArrayView2<'_,f32>) {
    for (g,value) in out.iter_mut().enumerate() {
        *value = endogenous_standardization_signal(
            experience[[row,g]] as f64, activity[[row,g]] as f64, breadth[[row,g]] as f64, scale[g],
        );
    }
}

impl Signals {
    pub(super) fn uniform(base: ArrayView2<'_,f32>, history: i32, power: f64,
                          experience: ArrayView2<'_,f32>, activity: ArrayView2<'_,f32>,
                          breadth: ArrayView2<'_,f32>) -> Option<Self> {
        let n = base.ncols();
        if n == 0 || base.nrows()==0 || base.dim()!=experience.dim() || base.dim()!=activity.dim()
            || base.dim()!=breadth.dim() {
            return None;
        }
        let first = base.row(0);
        if base.rows().into_iter().skip(1).any(|r| r!=first) {
            return None;
        }
        let mean = (first.iter().fold(0.,|s,&v| s + v as f64)/n as f64).max(EPSILON as f64);
        let scale = first.iter().map(|&v| endogenous_standardization_need_scale(
            (v as f64).max(EPSILON as f64),mean,history,power)).collect::<Vec<_>>();
        let mut table = vec![0.;base.len()];
        // Each cell is a pure transformation of three already published
        // values. No agent can read an unobserved quote through this cache.
        table.par_chunks_mut(n).enumerate().with_min_len(64).for_each(|(row, out)| {
            evaluate(out, &scale, row, experience, activity, breadth)
        });
        Some(Self { scale, table })
    }

    // Only the recent-count model on contiguous arrays uses this shortcut.
    // Read each contact before discounting it; form the *next* publication
    // from discounted data, preserving contact order within each good.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn close_counts(
        &mut self, agent: usize, initial: f64, product_scale: f64, discount: f32, strength: f64,
        contacts: &[i32], talent: &[f32], activity: &mut [f32], bought: &mut [f32],
        sold: &mut [f32], transparency: &mut [f32],
        experience: &mut [f32], sales: &mut [f32], breadth: &mut [f32],
    ) {
        let n = self.scale.len();
        experience.fill(0.);
        sales.fill(0.);
        breadth.fill(0.);
        let mut known = 0;
        for (slot, &id) in contacts.iter().enumerate() {
            let tx = activity[slot] as f64;
            let mut familiar = initial;
            if tx > 0. {
                familiar += ((1. - familiar) * 0.7) * (tx / (tx + n as f64));
            }
            activity[slot] *= discount;
            let start = n * slot;
            let purchases = &mut bought[start..start+n];
            let deliveries = &mut sold[start..start+n];
            let target = &mut transparency[start..start+n];
            let peer = if id >= 0 {
                known += 1;
                Some(&self.table[n * id as usize..][..n])
            } else {
                None
            };
            for g in 0..n {
                let count = (purchases[g] + deliveries[g]) as f64;
                let mut value = familiar + ((1. - familiar) * 0.7)
                    * (count / (count + product_scale).max(EPSILON as f64));
                if let Some(row) = peer {
                    value += ((1. - value) * strength) * row[g];
                }
                if talent[g] > 0. {
                    value += (1. - value) * 0.5;
                }
                target[g] = value.min(1.) as f32;
            }
            if peer.is_some() {
                for g in 0..n {
                    purchases[g] *= discount;
                    deliveries[g] *= discount;
                    experience[g] += purchases[g] + deliveries[g];
                    sales[g] += deliveries[g];
                    breadth[g] += (deliveries[g] > EPSILON) as u8 as f32;
                }
            } else {
                for g in 0..n {
                    purchases[g] *= discount;
                    deliveries[g] *= discount;
                }
            }
        }
        let out = &mut self.table[agent*n..][..n];
        for g in 0..n {
            breadth[g] /= known.max(1) as f32;
            out[g] = endogenous_standardization_signal(
                experience[g] as f64, sales[g] as f64, breadth[g] as f64, self.scale[g]
            );
        }
    }

    pub(super) fn refresh(&mut self, agent: usize, exp: ArrayView2<'_,f32>,
                          activity: ArrayView2<'_,f32>, breadth: ArrayView2<'_,f32>) {
        let n = self.scale.len();
        evaluate(&mut self.table[agent*n..][..n], &self.scale, agent, exp, activity, breadth);
    }

    #[inline]
    pub(super) fn get(&self, agent: usize, good: usize) -> f64 {
        self.table[agent*self.scale.len()+good]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn newer_history_is_not_published_by_empty_slots() {
        let base = array![[1.,5.],[1.,5.]];
        let zeros = ndarray::Array2::zeros((2,2));
        let mut cache = Signals::uniform(base.view(),4,0.5,zeros.view(),zeros.view(),zeros.view()).unwrap();
        let mut tx = [8.,0.];
        let mut bought = [2.,6.,20.,30.];
        let mut sold = [0.,4.,5.,90.];
        let mut quotes = [0.;4];
        let (mut exp,mut sales,mut breadth) = ([0.;2],[0.;2],[0.;2]);
        for contacts in [[1,-1],[-1,-1]] {
            cache.close_counts(0,0.7,4.,0.5,0.5,&contacts,&[0.,1.],&mut tx,&mut bought,
                &mut sold,&mut quotes,&mut exp,&mut sales,&mut breadth);
            if contacts[0] == 1 {
                assert_eq!(exp,[1.,5.]);
                assert_eq!(sales,[0.,2.]);
                assert_eq!(breadth,[0.,1.]);
                assert_eq!(tx,[4.,0.]);
                let f = 0.7 + (1.-0.7) * 0.7 * (8./10.);
                assert_eq!(quotes[0],(f+(1.-f)*0.7*(2./6.)) as f32);
            } else {
                assert_eq!(exp,[0.;2]);
                assert_eq!(sales,[0.;2]);
                assert_eq!(breadth,[0.;2]);
                assert_eq!(sold,[0.,1.,1.25,22.5]);
            }
        }
    }

    #[test]
    fn only_a_published_row_changes_and_a_private_scale_disables_reuse() {
        let mut base = array![[1.,5.],[1.,5.]];
        let mut exp = array![[1.,0.],[8.,3.]];
        let activity = array![[1.,0.],[2.,2.]];
        let breadth = array![[1.,0.],[0.2,0.5]];
        let init = |b:&ndarray::Array2<f32>,x:&ndarray::Array2<f32>|
            Signals::uniform(b.view(),4,0.5,x.view(),activity.view(),breadth.view());
        let mut signals = init(&base,&exp).unwrap();
        let other = signals.get(0,0);
        let prev = signals.get(1,1);
        exp[[1,1]] += 1.;
        assert_eq!(signals.get(1,1),prev);
        signals.refresh(1,exp.view(),activity.view(),breadth.view());
        assert_ne!(signals.get(1,1),prev);
        assert_eq!(signals.get(0,0),other);
        assert_eq!(signals.table,init(&base,&exp).unwrap().table);
        base[[1,1]] += 0.001;
        assert!(init(&base,&exp).is_none());
    }
}

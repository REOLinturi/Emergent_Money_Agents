//! Private last-resort production after this agent's consumption trades.
use super::EPSILON;
use ndarray::ArrayView1;

#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) enum Rule {
    Proportional,
    Residual,
    Baseline,
}

impl Rule {
    pub(super) fn parse(value: &str) -> Option<Self> {
        Some(match value {
            "proportional" => Self::Proportional,
            "residual" => Self::Residual,
            "baseline" => Self::Baseline,
            _ => return None,
        })
    }

    #[inline]
    pub(super) fn remaining(self, pending: f32, received: f32, min_lot: f32) -> f32 {
        let left = pending - received;
        if self == Self::Proportional && left < min_lot { 0. } else { left.max(0.) }
    }
}

pub(super) struct Allocation {
    basic: f64,
    extra: f64,
    level: f32,
}

impl Allocation {
    // The target was rounded to f32 on publication. Recover its increment
    // from that same sum, not from an unrounded elastic quantity.
    #[inline]
    fn essential(&self, pending: f32, base: f32, elastic: f32) -> f64 {
        let increment = (base + self.level * elastic) - base;
        ((pending as f64) - (increment as f64)).clamp(0., base as f64)
    }

    pub(super) fn plan(pending: ArrayView1<'_,f32>, base: ArrayView1<'_,f32>,
                       elastic: ArrayView1<'_,f32>, efficiency: ArrayView1<'_,f32>,
                       active_level: f32, available: f32) -> Self {
        let mut plan = Self { basic: 0., extra: 0., level: (active_level-1.).max(0.) };
        let mut basic_time = 0.;
        let mut extra_time = 0.;
        for (g,&left) in pending.iter().enumerate() {
            if left <= 0. { continue; }
            let basic = plan.essential(left,base[g],elastic[g]);
            let speed = efficiency[g].max(EPSILON) as f64;
            basic_time += basic / speed;
            extra_time += (left as f64 - basic) / speed;
        }
        let time = available.max(0.) as f64;
        plan.basic = if basic_time <= time { 1. } else { time/basic_time };
        let rest = (time-basic_time).max(0.);
        plan.extra = if extra_time <= rest { 1. } else { rest/extra_time };
        plan
    }

    #[inline]
    pub(super) fn output(&self, pending: f32, base: f32, elastic: f32) -> f32 {
        let first = self.essential(pending,base,elastic);
        (first*self.basic + (pending as f64-first)*self.extra) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn a_sub_lot_is_not_a_free_delivery() {
        for rule in [Rule::Residual,Rule::Baseline] {
            assert_eq!(rule.remaining(1.,0.875,0.5),0.125);
            assert_eq!(rule.remaining(1.,1.00001,0.5),0.);
        }
        assert_eq!(Rule::Proportional.remaining(1.,0.875,0.5),0.);
        assert_eq!(Rule::Proportional.remaining(1.,0.5,0.5),0.5);
    }

    #[test]
    fn cover_only_the_missing_part_then_share_the_remaining_time() {
        // At level 2 the chosen basket is [4,12,10]. Previously received
        // [3,0,6] meets the entire basic need for the first and third goods.
        let base = array![2.,4.,5.];
        let weights = array![2.,8.,5.];
        let left = array![1.,12.,4.];
        let speed = array![1.,2.,4.];
        for (budget,expected) in [
            (0.,[0.,0.,0.]), (1.,[0.,2.,0.]), (2.,[0.,4.,0.]),
            (5.,[0.5,8.,2.]), (8.,[1.,12.,4.]), (10.,[1.,12.,4.]),
        ] {
            let p = Allocation::plan(left.view(),base.view(),weights.view(),speed.view(),2.,budget);
            for g in 0..3 {
                assert_eq!(p.output(left[g],base[g],weights[g]), expected[g]);
            }
        }
    }

    #[test]
    fn budgets_hold_for_unequal_speeds_and_inactive_elastic_demand() {
        let base = array![1.,4.,9.,16.];
        let weights = array![11.,9.,0.25,9.75];
        let speed = array![0.9,2.,9.1,1.];
        for level in [1.,1.05,3.,22.3] {
            let target = &base + &weights * (level-1.);
            let left = &target * &array![1.,0.,0.75,0.9];
            let cost = (&left/&speed).sum();
            for i in 0..501 {
                let budget = i as f32 * 0.25;
                let p = Allocation::plan(left.view(),base.view(),weights.view(),speed.view(),level,budget);
                let mut time = 0.;
                for g in 0..4 {
                    let output = p.output(left[g],base[g],weights[g]);
                    assert!(output >= 0. && output <= left[g]);
                    time += output/speed[g];
                    if budget >= 30. {
                        assert!(output + target[g]-left[g] >= base[g]-1e-4);
                    }
                }
                assert!((time-budget.min(cost)).abs() < 2e-5);
            }
        }
    }
}

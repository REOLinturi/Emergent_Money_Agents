//! Experimental private budgets for the next consumption target.
//! No changes to reservation prices, available stock or execution of the purchases.

#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) enum Rule {
    Legacy,
    Clamp,
    Passive,
    Bounded,
    Uses,
    Ready,
    Working,
    Gradual,
    GradualWorking,
    Modest,
    Split,
    Prudent,
    Steady,
    SelfFunded,
    Turnover,
    Cover,
    Buffer,
    Pause,
    Staged,
    Stocked,
}

impl Rule {
    pub(super) fn parse(value: &str) -> Option<Self> {
        Some(match value {
            "legacy" => Self::Legacy,
            "clamp" => Self::Clamp,
            "passive" => Self::Passive,
            "bounded" => Self::Bounded,
            "uses" => Self::Uses,
            "ready" => Self::Ready,
            "working" => Self::Working,
            "gradual" => Self::Gradual,
            "gradual-working" => Self::GradualWorking,
            "modest" => Self::Modest,
            "split" => Self::Split,
            "prudent" => Self::Prudent,
            "steady" => Self::Steady,
            "self-funded" => Self::SelfFunded,
            "turnover" => Self::Turnover,
            "cover" => Self::Cover,
            "buffer" => Self::Buffer,
            "pause" => Self::Pause,
            "staged" => Self::Staged,
            "stocked" => Self::Stocked,
            _ => return None,
        })
    }

    pub(super) fn previous(self) -> bool {
        matches!(self, Self::Passive | Self::Bounded)
    }

    pub(super) fn gradual(self) -> bool {
        self.proposes() || matches!(self, Self::Gradual | Self::GradualWorking)
    }

    pub(super) fn proposes(self) -> bool {
        matches!(self, Self::Modest | Self::Split | Self::Prudent | Self::Steady
            | Self::SelfFunded | Self::Turnover | Self::Cover | Self::Buffer | Self::Pause | Self::Staged | Self::Stocked)
    }

    pub(super) fn reserves_time(self) -> bool {
        matches!(self, Self::Prudent | Self::Steady | Self::SelfFunded | Self::Turnover)
    }

    pub(super) fn keeps_level(self) -> bool {
        matches!(self, Self::Pause | Self::Staged | Self::Stocked)
    }

    pub(super) fn uses_replacement_budget(self) -> bool {
        matches!(self, Self::Buffer | Self::Pause | Self::Staged | Self::Stocked)
    }

    #[inline]
    pub(super) fn cost(self, gap: f32, price: f32, speed: f32, seen: f32) -> f32 {
        // Only previously observed quantities justify relying on cheaper purchases.
        // Price the uncovered part as own work, not the entire lot at a single rate.
        debug_assert!(gap >= 0. && seen >= 0. && speed > 0.);
        if matches!(self, Self::SelfFunded | Self::Cover | Self::Buffer | Self::Pause | Self::Staged | Self::Stocked)
            || price >= 1. / speed {
            return gap / speed;
        }
        let buy = seen.min(gap);
        buy * price + (gap - buy) / speed
    }

    #[inline]
    pub(super) fn available(self, stock: f64, sales: f32, weight: f32) -> f64 {
        // This is a private affordability estimate, not a sequestration of
        // physical units. Never charge for goods that are not on the shelf.
        if matches!(self, Self::Working | Self::GradualWorking) {
            (stock - (sales*weight) as f64).max(0.)
        } else {
            stock
        }
    }

    #[inline]
    pub(super) fn positive(
        self, excess: f32, need: f32, own_limit: f32, cost: f32, ask: f32,
        sales: f32, sales_change: f32, multiplier: f32, weight: f32,
    ) -> f32 {
        debug_assert!(excess >= 0.);
        if self == Self::Turnover {
            return excess.min(sales * weight) * ask;
        }
        if self.proposes() || matches!(self,Self::Ready | Self::Working | Self::Gradual | Self::GradualWorking) {
            return 0.;
        }
        let own_use = excess.min(own_limit) * cost;
        if self == Self::Uses {
            // The same units can cover own future use OR be exchanged, not both.
            let resale = excess.min(sales * weight) * ask;
            own_use.max(resale)
        } else if sales > excess {
            let limit = multiplier * (sales_change + need);
            let cap = if matches!(self, Self::Clamp | Self::Bounded) {
                limit.max(0.)
            } else {
                limit
            };
            excess.min(cap) * ask
        } else {
            own_use
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Rule::*;

    #[test]
    fn negative_legacy_cap_is_separate_from_the_observation_interval() {
        let v = |rule: super::Rule, change| {
            rule.positive(3., 2., 3., 0.75, 1., 12., change, 2., 0.2)
        };
        assert_eq!(v(Legacy, -12.), -20.);
        assert_eq!(v(Clamp, -12.), 0.);
        assert_eq!(v(Passive, -12.), -20.);
        assert_eq!(v(Bounded, -12.), 0.);
        assert_eq!(v(Legacy, 0.), v(Clamp, 0.));
        assert_eq!(v(Passive, 0.), v(Bounded, 0.));
        assert_eq!(v(Uses, -12.), 2.4);
    }

    #[test]
    fn commitments_are_affordable_stock_not_a_debt_or_imputed_sale() {
        for rule in [Ready,Working,Gradual,GradualWorking] {
            assert_eq!(rule.positive(30.,4.,6.,0.75,2.,10.,10.,2.,0.2),0.);
            assert_eq!(rule.available(7.5,0.,0.2),7.5);
            assert_eq!(rule.available(0.,10.,0.2),0.);
        }
        assert_eq!(Ready.available(1.,10.,0.2),1.);
        assert_eq!(Working.available(1.,10.,0.2),0.);
        assert_eq!(Working.available(7.5,10.,0.2),5.5);
        assert_eq!(GradualWorking.available(7.5,10.,0.2),5.5);
        assert!(Gradual.gradual() && !Ready.gradual());
    }

    #[test]
    fn gap_only_credits_the_quantity_seen_and_only_if_it_is_cheaper() {
        for policy in [Split, Prudent, Steady, Turnover] {
            for quantity in [0., 0.5, 6., 12.] {
                let c = policy.cost(6., 0.125, 4., quantity);
                assert_eq!(c, 1.5 - quantity.min(6.) * 0.125);
                assert_eq!(policy.cost(6., 0.5, 4., quantity), 1.5);
            }
            assert!(policy.cost(4., 0.5, 4., 4.) >= policy.cost(3.5, 0.5, 4., 4.));
        }
        assert_eq!(SelfFunded.cost(10., 0.1, 2., 10.), 5.);
        assert_eq!(Turnover.positive(6., 3., 1., 1., 2., 10., 1., 4., 0.2), 4.);
        assert_eq!(Prudent.positive(6., 3., 1., 1., 2., 10., 1., 4., 0.2), 0.);
        assert!(Modest.gradual() && !Split.reserves_time() && Prudent.reserves_time());
    }

    #[test]
    fn proposals_dont_impute_cash_from_trading_before_it_happens() {
        for p in [Cover,Buffer,Pause,Staged,Stocked] {
            assert!(p.proposes() && p.gradual() && !p.reserves_time());
            assert_eq!(p.cost(16.,0.0625,4.,16.),4.);
            assert_eq!(p.positive(1000.,10.,15.,0.1,0.2,100.,0.,4.,0.2),0.);
        }
        assert!(!Cover.uses_replacement_budget() && Buffer.uses_replacement_budget());
        assert!(!Buffer.keeps_level() && Pause.keeps_level() && Staged.keeps_level());
        assert_eq!(Split.cost(20.,0.25,2.,4.),9.);
    }

    #[test]
    fn uses_is_monotone_and_never_credits_the_same_lot_twice() {
        let v = |x, sales| Uses.positive(x, 2., 3., 0.75, 2., sales, 0., 2., 0.2);
        assert_eq!(v(0., 10.), 0.);
        assert_eq!(v(5., 0.), 2.25);
        assert_eq!(v(5., 10.), 4.);
        for n in 0..100 {
            let x = n as f32 * 0.5;
            for sales in [0., 0.5, 1., 8., 20., 100.] {
                assert!(v(x, sales) <= v(x + 0.5, sales));
                assert!(v(x, sales) <= x * 2.);
            }
        }
        let old = |x| Clamp.positive(x, 2., 3., 0.75, 2., 3., 0., 2., 0.2);
        assert!(old(2.5) > old(3.));
    }
}

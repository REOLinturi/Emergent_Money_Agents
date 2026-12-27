//! Private per-agent price observations; global reporting still uses calendar cycles.
use super::*;

pub(super) struct Memory<'py> {
    data: PyReadwriteArray3<'py, f64>,
    window: usize,
    replacement: bool,
    pub(super) in_scarcity: bool,
    pub(super) step: bool,
    gross_outflow: bool,
    producer_deliveries: bool,
    pub(super) complete: bool,
    pub(super) hold_bid: bool,
    pub(super) surplus: surplus::Rule,
    pub(super) consumption: consumption::Rule,
}

impl<'py> Memory<'py> {
    pub(super) fn load(
        config: &Bound<'py, PyAny>,
        state: &Bound<'py, PyAny>,
    ) -> PyResult<Option<Self>> {
        if !config.getattr("experimental_personal_prices")?.extract::<bool>()? {
            return Ok(None);
        }
        let data: PyReadwriteArray3<'py, f64> = state.getattr("price_observations")?.extract()?;
        let pop = config.getattr("population")?.extract::<usize>()?;
        let goods = config.getattr("goods")?.extract::<usize>()?;
        let window = config.getattr("experimental_retail_price_window")?.extract::<usize>()?;
        let replacement = config.getattr("experimental_retail_replacement_floor")?.extract::<bool>()?;
        let in_scarcity = config.getattr("experimental_retail_floor_in_scarcity")?.extract::<bool>()?;
        let step = config.getattr("experimental_retail_step")?.extract::<bool>()?;
        let gross_outflow = config.getattr("experimental_price_gross_outflow")?.extract::<bool>()?;
        let producer_deliveries = config.getattr("experimental_producer_deliveries")?.extract::<bool>()?;
        let complete = config.getattr("experimental_complete_price_observations")?.extract::<bool>()?;
        let hold_bid = config.getattr("experimental_retail_hold_bid")?.extract::<bool>()?;
        let policy = config.getattr("experimental_consumption_rule")?.extract::<String>()?;
        let consumption = consumption::Rule::parse(&policy)
            .ok_or_else(|| PyValueError::new_err("Invalid consumption policy"))?;
        let policy = config.getattr("experimental_surplus_rule")?.extract::<String>()?;
        let surplus = surplus::Rule::parse(&policy)
            .ok_or_else(|| PyValueError::new_err("Invalid surplus valuation policy"))?;
        let width = 2*(window + replacement as usize) + producer_deliveries as usize
            + surplus.previous() as usize;
        if !matches!(window, 1 | 4) || (step && window != 1) || (in_scarcity && !replacement)
            || ((surplus != surplus::Rule::Legacy || consumption != consumption::Rule::Proportional) && !complete)
            || (surplus.proposes() && consumption != consumption::Rule::Baseline)
            || (hold_bid && (!gross_outflow || !complete || replacement))
            || ((producer_deliveries || surplus.previous()) && !gross_outflow)
            || data.as_array().dim() != (pop, goods, width) {
            return Err(PyValueError::new_err("Invalid personal price memory shape"));
        }
        Ok(Some(Self { data, window, replacement, in_scarcity, step, gross_outflow,
                       producer_deliveries, complete, surplus, consumption, hold_bid }))
    }

    pub(super) fn passive_change(&mut self, a: usize, g: usize) -> f32 {
        // Read before this actor starts bidding. Its own previous close reset
        // column 0; only actual counterparties have added to it since then.
        let mut v = self.data.as_array_mut();
        let k = v.dim().2 - 1;
        let change = v[[a,g,0]] - v[[a,g,k]];
        v[[a,g,k]] = v[[a,g,0]];
        change as f32
    }

    pub(super) fn record(&mut self, a: usize, b: usize, x: usize, y: usize,
                         x_net: f64, x_gross: f64, y_net: f64, y_gross: f64,
                         a_stocks: bool, a_ask_y: f32, b_ask_x: f32) {
        // The old convention measures the initiator's net delivery, not its own debit.
        let mut v = self.data.as_array_mut();
        v[[a, y, 0]] += if self.gross_outflow { y_gross } else { y_net };
        v[[a, x, 1]] += x_net;
        v[[b, x, 0]] += x_gross;
        v[[b, y, 1]] += y_net;
        // The new role is only known at the close. Delivery is not a debit.
        if self.producer_deliveries {
            v[[a, y, 2*self.window]] += y_net;
            v[[b, x, 2*self.window]] += x_net;
        }
        if self.replacement {
            // Only own reservation value actually given up per net unit received.
            // The initiator can buy for immediate consumption; the peer always stores.
            let j = 2*self.window + self.producer_deliveries as usize;
            if a_stocks {
                v[[a, x, j]] += y_gross * a_ask_y as f64;
                v[[a, x, j+1]] += x_net;
            }
            v[[b, y, j]] += x_gross * b_ask_x as f64;
            v[[b, y, j+1]] += y_net;
        }
    }

    pub(super) fn replacement_cost(&mut self, a: usize, g: usize, production: f64,
                                  eligible: bool, volume: f64, discount: f64) -> f64 {
        if !self.replacement { return production; }
        let j = 2*self.window + self.producer_deliveries as usize;
        let mut v = self.data.as_array_mut();
        let (paid, received) = (v[[a,g,j]], v[[a,g,j+1]]);
        v[[a,g,j]] *= discount;
        v[[a,g,j+1]] *= discount;
        if !eligible || received <= 0. || paid <= 0. { return production; }
        // Local replenishment can substitute for making only the covered share.
        let landed = paid / received;
        if landed >= production { return production; }
        let share = (received / volume).min(1.0);
        production * (1.0-share) + landed * share
    }

    pub(super) fn close(&mut self, a: usize, g: usize, role: i32) -> (f64, f64) {
        let mut v = self.data.as_array_mut();
        let mut sold = v[[a, g, 0]];
        if self.producer_deliveries {
            if role == ROLE_PRODUCER { sold = v[[a, g, 2*self.window]]; }
            v[[a, g, 2*self.window]] = 0.;
        }
        let amounts = (sold, v[[a, g, 1]]);
        v[[a, g, 0]] = 0.;
        v[[a, g, 1]] = 0.;
        amounts
    }

    // Keep actual observations, not successive smoothed prices. The private
    // reference price is the same for all periods, including quiet ones.
    pub(super) fn sales_estimate(&mut self, a: usize, g: usize, sum: f32, count: i32,
                                base: f64, leap: f64) -> Option<f64> {
        if self.window == 1 { return None; }
        let mut v = self.data.as_array_mut();
        let period = |value: f64, n: f64| ((base + value)/(1. + n)).min(base*leap);
        let mut total = period(sum as f64, count as f64);
        for i in (1..self.window).rev() {
            let j = 2*i;
            total += period(v[[a,g,j]], v[[a,g,j+1]]);
            if i > 1 {
                v[[a,g,j]] = v[[a,g,j-2]];
                v[[a,g,j+1]] = v[[a,g,j-1]];
            }
        }
        v[[a,g,2]] = sum as f64;
        v[[a,g,3]] = count as f64;
        Some(total / self.window as f64)
    }
}

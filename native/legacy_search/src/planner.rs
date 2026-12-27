//! Report-only capacity estimates. Each ordering has a private copy of
//! the available time; no projected allocation is exposed to agents.
use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

#[pyfunction]
pub(super) fn planner_greedy_bound(
    rates: PyReadonlyArray2<'_, f64>,
    budget: PyReadonlyArray1<'_, f64>,
    demand: PyReadonlyArray1<'_, f64>,
    by_good: PyReadonlyArray2<'_, i64>,
    orders: PyReadonlyArray2<'_, i64>,
    upper: f64,
    iterations: usize,
    epsilon: f64,
) -> PyResult<f64> {
    let rates = rates.as_array();
    let budget = budget.as_array();
    let demand = demand.as_array();
    let by_good = by_good.as_array();
    let orders = orders.as_array();
    let (agents, goods) = rates.dim();
    if agents != budget.len() || goods != demand.len() || by_good.dim() != (goods,agents)
        || orders.iter().any(|&g| g as usize >= goods)
        || by_good.iter().any(|&a| a as usize >= agents)
    {
        return Err(PyValueError::new_err("Invalid planner dimensions or index"));
    }

    // Keep the Python operation order within each bisection. Successive
    // demands share one time budget, so they cannot be allocated in parallel.
    let solve = |choice: usize| {
        let mut time = budget.to_vec();
        let mut feasible = |level: f64| {
            for (dest,&initial) in time.iter_mut().zip(budget.iter()) {
                *dest = initial;
            }
            for &id in orders.row(choice) {
                let g = id as usize;
                let mut needed = level * demand[g];
                if needed <= epsilon { continue; }
                for &index in by_good.row(g) {
                    let a = index as usize;
                    if time[a] <= epsilon { continue; }
                    let rate = rates[[a,g]];
                    if rate <= epsilon { continue; }
                    let output = rate * time[a];
                    if output >= needed {
                        time[a] -= needed / rate;
                        needed = 0.;
                        break;
                    }
                    time[a] = 0.;
                    needed -= output;
                }
                if needed > epsilon { return false; }
            }
            true
        };
        let (mut low, mut high) = (0., upper);
        for _ in 0..iterations {
            let midpoint = (low + high) * 0.5;
            if feasible(midpoint) { low = midpoint; } else { high = midpoint; }
        }
        low
    };
    Ok((0..orders.nrows()).into_par_iter().map(solve).reduce(|| 0., f64::max))
}

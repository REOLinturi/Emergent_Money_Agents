//! Detached consumption baskets. No shadow offer is published to the live model.
use super::*;
use ndarray::{Array1, Array2, Array3};

#[derive(Default)]
pub(super) struct Probe {
    mode: usize,
    trigger: Option<(usize, usize, usize, usize, bool)>,
    trades: Vec<[f64; 8]>,
}

type Choice = (usize, usize, PlannedExchangeInternal, f64);

fn debit(p: PlannedExchangeInternal) -> f64 {
    p.max_exchange * p.switch_average / p.receiving_transparency.max(EPSILON as f64)
}

fn better(best: &mut Option<Choice>, v: Choice, bid: ArrayView2<'_, f32>, ask: ArrayView2<'_, f32>) {
    let surplus = |(x, y, p, _): Choice| p.max_exchange * bid[[0,x]] as f64 - debit(p) * ask[[0,y]] as f64;
    if surplus(v) > best.map_or(0., surplus) {
        *best = Some(v);
    }
}

impl Probe {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn choose<S: Stock>(
        &mut self, x: usize, y: usize, plan: PlannedExchangeInternal, max_need: f64,
        initial: f64, minimum: f64, buffer: f64, elastic: ArrayView1<'_, f32>,
        base: ArrayView2<'_, f32>, levels: ArrayView1<'_, f32>, needs: ArrayView2<'_, f32>,
        stock: ArrayView2<'_, S>, role: ArrayView2<'_, i32>, limit: ArrayView2<'_, f32>,
        bid: ArrayView2<'_, f32>, ask: ArrayView2<'_, f32>, tr: ArrayView3<'_, f32>,
        ids: ArrayView2<'_, i32>, forbidden: &[bool], blocked: &[(usize, usize, usize)],
    ) -> Choice {
        let mut selected = (x, y, plan, max_need);
        let goods = stock.ncols();
        let floor = |i, g| effective_need_value(base, elastic, levels, i, g);
        if self.mode != 0 && self.trigger.is_none() {
            let mut other_pay = None;
            let mut priority = None;
            let mut tight = None;
            let remaining = stock[[0,y]].wide() - debit(plan);
            for g in 0..goods {
                let demand = needs[[0,g]] as f64;
                if demand < 1. || stock[[0,g]].wide() >= floor(0,g) as f64 { continue; }
                let mut only_y = None;
                let mut different = None;
                'peers: for (slot, &id) in ids.row(0).iter().enumerate() {
                    if id < 0 { continue; }
                    let b = id as usize;
                    if stock[[b,g]].wide() <= (floor(b,g)+1.) as f64 { continue; }
                    let back = find_friend_slot_scan_internal(ids, b, 0);
                    let tx = tr[[0,slot,g]];
                    for z in 0..goods {
                        if z == g || forbidden[g*goods+z] || blocked.contains(&(g,slot,z))
                            || stock[[0,z]].wide() <= (floor(0,z)+1.) as f64 { continue; }
                        let ceiling = if role[[b,z]] == ROLE_RETAILER { limit[[b,z]] } else { floor(b,z) };
                        if stock[[b,z]].wide() >= (ceiling-1.) as f64 { continue; }
                        let ty = if back < 0 { initial as f32 } else { tr[[b,back as usize,z]] };
                        let score = bid[[b,z]] / ask[[b,g]].max(EPSILON)*tx
                            - ask[[0,z]] / (bid[[0,g]]*ty).max(EPSILON);
                        if score <= 0. { continue; }
                        let c = BasketCandidate { score, need_good:g as i32, offer_good:z as i32,
                            friend_id:id, friend_slot:slot as i32, order:0 };
                        let Some(p) = plan_specific_exchange_candidate(
                            0,g,initial,TradeTerms::plain(&[]),demand,minimum,buffer,
                            elastic,base,stock,role,limit,bid,ask,levels,tr,ids,c,
                        ) else { continue; };
                        if p.reason_code != PLAN_OK { continue; }
                        let gift = p.max_exchange*p.switch_average;
                        let have = stock[[0,z]].wide();
                        let supply = stock[[b,g]].wide();
                        let accepts = stock[[b,z]].wide();
                        if !(have-debit(p) >= 0. && have-debit(p) < have
                            && supply-p.max_exchange/p.need_transparency >= 0.
                            && supply-p.max_exchange/p.need_transparency < supply
                            && accepts+gift > accepts && (accepts+gift).is_finite()) { continue; }
                        if z == y {
                            better(&mut only_y, (g,z,p,demand), bid, ask);
                        } else {
                            better(&mut different, (g,z,p,demand), bid, ask);
                            if g != x && different.is_some() { break 'peers; }
                        }
                    }
                }
                if g == x {
                    other_pay = different;
                } else if different.is_none() {
                    if let Some(v) = only_y {
                        better(&mut priority, v, bid, ask);
                        let q = ((remaining-floor(0,y) as f64)*v.2.receiving_transparency
                            /v.2.switch_average.max(EPSILON as f64) - buffer) as f32;
                        if remaining <= (floor(0,y)+1.) as f64 || (q as f64) < v.2.max_exchange {
                            better(&mut tight, v, bid, ask);
                        }
                    }
                }
            }
            // One diversion at most. All later choices are native replans.
            let exclusive = if self.mode == 1 { priority } else { tight };
            if let (Some(urgent), Some(alt)) = (exclusive, other_pay) {
                self.trigger = Some((self.trades.len(), x, y, urgent.0, tight.is_some()));
                selected = if self.mode == 3 { alt } else { urgent };
            }
        }
        let (g,z,p,_) = selected;
        self.trades.push([p.candidate.friend_id as f64, g as f64, z as f64, p.max_exchange,
            debit(p), p.max_exchange/p.need_transparency, p.max_exchange*p.switch_average,
            p.candidate.friend_slot as f64]);
        selected
    }
}

// Compress the real neighbourhood into rows 1..=k. Only the reciprocal
// transparency into the payer matters. A missing link starts at initial.
#[allow(clippy::too_many_arguments)]
pub(super) fn inspect<S: Stock>(
    out: &mut Vec<f64>, a: usize, initial: f64, minimum: f64, buffer: f64,
    attempts: usize, initial_transactions: f32, elastic: ArrayView1<'_, f32>,
    base: ArrayView2<'_, f32>, stock: ArrayView2<'_, S>, role: ArrayView2<'_, i32>,
    limit: ArrayView2<'_, f32>, bid: ArrayView2<'_, f32>, ask: ArrayView2<'_, f32>,
    level: ArrayView1<'_, f32>, tr: ArrayView3<'_, f32>, ids: ArrayView2<'_, i32>,
    need: ArrayView2<'_, f32>, eff: ArrayView2<'_, f32>, time: f32,
    prepared: Option<&PreparedBasketScores>, options: BasketSearchOptions,
    disable_prefilter: bool, pairwise: bool,
) -> PyResult<()> {
    let k = ids.ncols();
    let g = stock.ncols();
    let mut group = vec![a];
    let mut links = Array2::from_elem((k+1,k), -1);
    let mut transparency = Array3::from_elem((k+1,k,g), initial as f32);
    transparency.index_axis_mut(Axis(0),0).assign(&tr.index_axis(Axis(0),a));
    for (slot,&id) in ids.row(a).iter().enumerate() {
        if id < 0 { continue; }
        let b = id as usize;
        if group.contains(&b) { return Err(PyValueError::new_err("Repeated local partner")); }
        let row = group.len();
        links[[0,slot]] = row as i32;
        group.push(b);
        let back = find_friend_slot_scan_internal(ids,b,a as i32);
        if back >= 0 {
            links[[row,0]] = 0;
            transparency.slice_mut(ndarray::s![row,0,..]).assign(&tr.slice(ndarray::s![b,back as usize,..]));
        }
    }
    let take = |arr: ArrayView2<'_, f32>| arr.select(Axis(0), &group);
    let (b0, lim, buy, sell) = (take(base), take(limit), take(bid), take(ask));
    let roles = role.select(Axis(0),&group);
    let levels = level.select(Axis(0),&group);
    let opening = stock.select(Axis(0),&group);
    let wants = take(need);
    let shape = opening.dim();
    let n = group.len();
    let mut reference = Vec::new();
    for mode in 0..=3 {
        let mut scores = prepared.cloned();
        let mut probe = SearchProbeStats {
            order: Some(Probe { mode, ..Default::default() }), ..Default::default()
        };
        let mut wallet = opening.clone();
        let mut pending = wants.clone();
        let mut local_ids = links.clone();
        let mut trans = transparency.clone();
        let mut totals = ExchangeStageTotals::default();
        let mut tce = Array1::zeros(g);
        // The consumption stage never consults sales histories. Its writes
        // go to private scratch arrays, including reciprocal link changes.
        run_basket_session_internal(
            0, CONSUMPTION_DEAL, g,k,initial,initial as f32,1,0.,0.,0.,0.,0.,0.,
            TradeTerms::plain(&[]),true,false,disable_prefilter,pairwise,1,
            minimum,buffer,attempts,initial_transactions,elastic,b0.view(),
            &mut TceLedger::Wide(tce.view_mut()), &mut wallet.view_mut(), roles.view(),
            lim.view(),buy.view(),sell.view(),levels.view(), &mut trans.view_mut(),
            &mut local_ids.view_mut(), &mut pending.view_mut(), Array2::zeros(shape).view(),
            &mut Array2::zeros(shape).view_mut(), &mut Array2::zeros(shape).view_mut(),
            &mut Array2::zeros(shape).view_mut(), &mut Array2::zeros(shape).view_mut(),
            &mut Array2::zeros(shape).view_mut(), &mut Array2::zeros(shape).view_mut(),
            &mut Array2::zeros(shape).view_mut(), &mut Array2::zeros(shape).view_mut(),
            &mut Array2::zeros(shape).view_mut(), &mut Array2::zeros(shape).view_mut(),
            &mut Array2::zeros(shape).view_mut(), &mut Array2::zeros(shape).view_mut(),
            &mut Array2::zeros((n,k)).view_mut(),
            &mut Array3::zeros((n,k,g)).view_mut(), &mut Array3::zeros((n,k,g)).view_mut(),
            &mut Array1::zeros(n).view_mut(), &mut Array1::zeros(n).view_mut(),
            &mut Array1::zeros(n).view_mut(), &mut Array1::zeros(n).view_mut(),
            &mut Array1::zeros(n).view_mut(), &mut Array1::zeros(n).view_mut(),
            &mut Array1::from_elem(n,false).view_mut(), &mut Array1::zeros(n).view_mut(),
            &mut HashSet::new(), &mut totals, scores.as_mut(), options,
            false,false,None,&mut probe,None,
        );
        let run = probe.order.unwrap();
        if mode == 0 { reference = run.trades.clone(); }
        if run.trigger.is_none() && run.trades != reference {
            return Err(PyValueError::new_err("Untriggered branch differs from control"));
        }
        let (at,x,y,h,tight) = run.trigger.unwrap_or((usize::MAX,0,0,0,false));
        let begin = if run.trigger.is_some() { at as f64 } else { -1. };
        let mut required = 0.0_f32;
        for l in 0..g {
            required += pending[[0,l]] / eff[[a,l]].max(EPSILON);
        }
        out.extend([a as f64, mode as f64, begin, x as f64,y as f64,h as f64,
            tight as u8 as f64, run.trades.len() as f64, time as f64, required as f64]);
        for row in &run.trades {
            out.push(group[row[0] as usize] as f64);
            out.extend_from_slice(&row[1..7]);
        }
        for l in 0..g {
            out.extend([wants[[0,l]] as f64,pending[[0,l]] as f64,
                opening[[0,l]].wide()-wallet[[0,l]].wide(),buy[[0,l]] as f64,
                sell[[0,l]] as f64,eff[[a,l]] as f64]);
        }
    }
    Ok(())
}

use ndarray::{
    ArrayView1, ArrayView2, ArrayView3, ArrayViewMut1, ArrayViewMut2, ArrayViewMut3, Axis,
};
use numpy::{
    IntoPyArray, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3, PyReadwriteArray1,
    PyReadwriteArray2, PyReadwriteArray3,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyList;
use rayon::prelude::*;
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::time::Instant;

mod payment_access;
mod basket_order;
mod personal_prices;
mod surplus;
mod consumption;
mod signals;
mod basket_gates;
mod live_basket;
mod availability;
mod planner;

// Keep the original f32 arithmetic available as an exact control. Only the
// physical stock ledger uses wider units in the precision experiment.
trait Stock: numpy::Element + Copy + Send + Sync + From<f32>
    + std::ops::AddAssign + std::ops::SubAssign
{
    const WIDE: bool;
    fn wide(self) -> f64;
    fn amount(value: f64) -> Self;
    fn capacity(limit: f32, held: Self) -> f64;
}

impl Stock for f32 {
    const WIDE: bool = false;
    fn wide(self) -> f64 { self as f64 }
    fn amount(value: f64) -> Self { value as f32 }
    fn capacity(limit: f32, held: Self) -> f64 { (limit - held) as f64 }
}

impl Stock for f64 {
    const WIDE: bool = true;
    fn wide(self) -> f64 { self }
    fn amount(value: f64) -> Self { value }
    fn capacity(limit: f32, held: Self) -> f64 { limit as f64 - held }
}

const ROLE_CONSUMER: i32 = 10;
const ROLE_RETAILER: i32 = 11;
const ROLE_PRODUCER: i32 = 12;
const EPSILON: f32 = 1.0e-6;
const PLAN_OK: i32 = 0;
const PLAN_OFFER_SURPLUS_BELOW_MIN: i32 = 1;
const PLAN_FRIEND_SUPPLY_BELOW_MIN: i32 = 2;
const PLAN_PARTNER_CAPACITY_BELOW_MIN: i32 = 3;
const PLAN_PARTNER_NEED_BELOW_MIN: i32 = 4;
const PLAN_ROUNDING_BUFFER_BELOW_MIN: i32 = 5;
const PLAN_UNBOOKABLE: i32 = 6;
const PLAN_ACTOR_REPURCHASE: i32 = 7;
const PLAN_PEER_REPURCHASE: i32 = 8;
const PARALLEL_SEARCH_MIN_CELLS: usize = 8_192;
const PARALLEL_BASKET_MIN_CELLS: usize = 65_536;

fn endogenous_standardization_need_scale(
    base_need_value: f64,
    mean_base_need: f64,
    history: i32,
    need_power: f64,
) -> f64 {
    let need_ratio = (base_need_value / mean_base_need.max(EPSILON as f64)).max(EPSILON as f64);
    ((history.max(1) as f64) * need_ratio.powf(need_power.max(0.0))).max(1.0)
}

fn endogenous_standardization_signal(
    experience: f64,
    seller_activity: f64,
    seller_breadth: f64,
    need_scale: f64,
) -> f64 {
    let experience_signal = experience / (experience + need_scale).max(EPSILON as f64);
    let seller_activity_signal =
        seller_activity / (seller_activity + need_scale).max(EPSILON as f64);
    let seller_signal = seller_breadth.max(0.0) * seller_activity_signal;
    (0.5 * experience_signal + 0.5 * seller_signal.sqrt()).clamp(0.0, 1.0)
}

fn refresh_reputation_signals_internal(
    agent_id: usize,
    goods: usize,
    acquaintances: usize,
    friend_id: ArrayView2<'_, i32>,
    friend_purchased: ArrayView3<'_, f32>,
    friend_sold: ArrayView3<'_, f32>,
    mut reputation_product_experience: ArrayViewMut2<'_, f32>,
    mut reputation_seller_activity: ArrayViewMut2<'_, f32>,
    mut reputation_seller_breadth: ArrayViewMut2<'_, f32>,
) {
    let mut known_count = 0_usize;
    for friend_slot in 0..acquaintances {
        if friend_id[[agent_id, friend_slot]] >= 0 {
            known_count += 1;
        }
    }

    if known_count == 0 {
        for good_id in 0..goods {
            reputation_product_experience[[agent_id, good_id]] = 0.0;
            reputation_seller_activity[[agent_id, good_id]] = 0.0;
            reputation_seller_breadth[[agent_id, good_id]] = 0.0;
        }
        return;
    }

    let known_count_f = known_count as f32;
    for good_id in 0..goods {
        let mut product_experience = 0.0_f32;
        let mut seller_activity = 0.0_f32;
        let mut seller_breadth = 0_usize;
        for friend_slot in 0..acquaintances {
            if friend_id[[agent_id, friend_slot]] < 0 {
                continue;
            }
            let sold = friend_sold[[agent_id, friend_slot, good_id]];
            let purchased = friend_purchased[[agent_id, friend_slot, good_id]];
            product_experience += purchased + sold;
            seller_activity += sold;
            if sold > EPSILON {
                seller_breadth += 1;
            }
        }
        reputation_product_experience[[agent_id, good_id]] = product_experience;
        reputation_seller_activity[[agent_id, good_id]] = seller_activity;
        reputation_seller_breadth[[agent_id, good_id]] = (seller_breadth as f32) / known_count_f;
    }
}

fn effective_need_value(
    base_need: ArrayView2<'_, f32>,
    elastic_need: ArrayView1<'_, f32>,
    needs_level: ArrayView1<'_, f32>,
    agent_id: usize,
    good_id: usize,
) -> f32 {
    if agent_id >= base_need.nrows()
        || good_id >= base_need.ncols()
        || good_id >= elastic_need.len()
    {
        return 0.0;
    }
    let extra_level = (needs_level[agent_id] - 1.0).max(0.0);
    base_need[[agent_id, good_id]] + (extra_level * elastic_need[good_id])
}

fn standardization_for_good(standardization_scores: &[f32], good_id: usize) -> f32 {
    if good_id >= standardization_scores.len() {
        return 0.0;
    }
    let score = standardization_scores[good_id];
    if !score.is_finite() {
        0.0
    } else {
        score.clamp(0.0, 1.0)
    }
}

fn effective_trade_transparency(
    raw_transparency: f32,
    standardization_scores: &[f32],
    good_id: usize,
) -> f32 {
    let standardization = standardization_for_good(standardization_scores, good_id);
    if standardization <= 0.0 {
        return raw_transparency;
    }
    let raw = raw_transparency.clamp(0.0, 1.0);
    raw + ((1.0 - raw) * standardization)
}

// The recipient's own recent experience is a term of this quote only.
// It must not be written back into the learned transparency table.
type ReceiverHistory = (ndarray::Array2<f32>, ndarray::Array2<bool>);

#[derive(Clone, Copy)]
struct TradeTerms<'a> {
    standards: &'a [f32],
    familiarity: Option<&'a ReceiverHistory>,
    single_inflow: bool,
}

impl<'a> TradeTerms<'a> {
    fn plain(standards: &'a [f32]) -> Self {
        Self { standards, familiarity: None, single_inflow: false }
    }

    #[inline]
    fn quote(self, raw: f32, receiver: usize, sender: usize, good: usize) -> f32 {
        let base = effective_trade_transparency(raw, self.standards, good);
        if let Some((relief, known)) = self.familiarity {
            if !known[[receiver, sender]] {
                return base + (1.0 - base) * relief[[receiver, good]];
            }
        }
        base
    }
}

fn extract_standardization_scores(config: &Bound<'_, PyAny>, goods: usize) -> PyResult<Vec<f32>> {
    let scores_obj = config.call_method0("exchange_standardization_scores")?;
    let scores_array: PyReadonlyArray1<'_, f32> = scores_obj.extract()?;
    let mut scores = scores_array.as_array().to_vec();
    if scores.len() < goods {
        scores.resize(goods, 0.0);
    }
    for score in scores.iter_mut().take(goods) {
        if !score.is_finite() {
            *score = 0.0;
        } else {
            *score = score.clamp(0.0, 1.0);
        }
    }
    Ok(scores)
}

fn extract_config_f32_vector(
    config: &Bound<'_, PyAny>,
    method_name: &str,
    goods: usize,
    default_value: f32,
) -> PyResult<Vec<f32>> {
    let values_obj = config.call_method0(method_name)?;
    let values_array: PyReadonlyArray1<'_, f32> = values_obj.extract()?;
    let mut values = values_array.as_array().to_vec();
    if values.len() < goods {
        values.resize(goods, default_value);
    }
    for value in values.iter_mut().take(goods) {
        if !value.is_finite() {
            *value = default_value;
        }
    }
    Ok(values)
}

fn vector_value_or_default(values: &[f32], good_id: usize, default_value: f64) -> f64 {
    values
        .get(good_id)
        .copied()
        .filter(|value| value.is_finite())
        .map(f64::from)
        .unwrap_or(default_value)
}

fn mul_assign_like_numpy_float32(value: f64, factor: f64) -> f64 {
    ((value as f32) * (factor as f32)) as f64
}

fn add_assign_like_numpy_float32(cell: &mut f32, delta: f64) {
    *cell = ((*cell as f32) + (delta as f32)) as f32;
}

fn exchange_value_to_me_like_numpy_float32(
    my_need_purchase_price: f32,
    my_offer_sales_price: f32,
    switch_average: f64,
    receiving_transparency: f64,
) -> f64 {
    // Python evaluates the float/float ratio first, then NumPy casts the
    // product with the float32 price back to float32.
    let transparency = receiving_transparency.max(EPSILON as f64);
    let denominator =
        (((switch_average / transparency) as f32) * my_offer_sales_price).max(EPSILON);
    (my_need_purchase_price / denominator) as f64
}

fn exchange_value_to_friend_like_numpy_float32(
    friend_offer_purchase_price: f32,
    friend_need_sales_price: f32,
    switch_average: f64,
    need_transparency: f64,
) -> f64 {
    let numerator = friend_offer_purchase_price * (switch_average as f32);
    let denominator =
        (friend_need_sales_price / (need_transparency as f32).max(EPSILON)).max(EPSILON);
    (numerator / denominator) as f64
}

fn div_like_numpy_float32(numerator: f32, denominator: f64) -> f64 {
    (numerator / (denominator as f32)) as f64
}

fn mul_like_numpy_float32(value: f32, factor: f64) -> f64 {
    (value * (factor as f32)) as f64
}

#[derive(Clone, Copy)]
struct SearchCandidate {
    score: f32,
    friend_slot: i32,
    friend_id: i32,
    offer_good: i32,
    reciprocal_slot: i32,
}

#[allow(clippy::too_many_arguments)]
fn search_best_exchange_internal(
    goods: usize,
    need_good: usize,
    initial_transparency: f32,
    elastic_need: ArrayView1<'_, f32>,
    candidate_offer_goods: ArrayView1<'_, i32>,
    friend_ids: ArrayView1<'_, i32>,
    reciprocal_slots: ArrayView1<'_, i32>,
    my_sales_price: ArrayView1<'_, f32>,
    my_purchase_price: ArrayView1<'_, f32>,
    my_role: ArrayView1<'_, i32>,
    my_transparency: ArrayView2<'_, f32>,
    stock: ArrayView2<'_, f32>,
    role: ArrayView2<'_, i32>,
    stock_limit: ArrayView2<'_, f32>,
    purchase_price: ArrayView2<'_, f32>,
    sales_price: ArrayView2<'_, f32>,
    needs_level: ArrayView1<'_, f32>,
    transparency: ArrayView3<'_, f32>,
) -> Option<SearchCandidate> {
    if need_good >= goods {
        return None;
    }

    let my_need_purchase_price = my_purchase_price[need_good];
    let my_need_is_producer = my_role[need_good] == ROLE_PRODUCER;
    let friend_count = friend_ids.len();
    let offer_count = candidate_offer_goods.len();
    if friend_count.saturating_mul(offer_count) >= PARALLEL_SEARCH_MIN_CELLS {
        return search_best_exchange_internal_parallel(
            goods,
            need_good,
            initial_transparency,
            elastic_need,
            candidate_offer_goods,
            friend_ids,
            reciprocal_slots,
            my_sales_price,
            my_purchase_price,
            my_role,
            my_transparency,
            stock,
            role,
            stock_limit,
            purchase_price,
            sales_price,
            needs_level,
            transparency,
            my_need_purchase_price,
            my_need_is_producer,
        );
    }
    if let (
        Some(elastic_need_slice),
        Some(candidate_offer_goods_slice),
        Some(friend_ids_slice),
        Some(reciprocal_slots_slice),
        Some(my_sales_price_slice),
        Some(my_purchase_price_slice),
        Some(my_role_slice),
        Some(my_transparency_slice),
        Some(stock_slice),
        Some(role_slice),
        Some(stock_limit_slice),
        Some(purchase_price_slice),
        Some(sales_price_slice),
        Some(needs_level_slice),
        Some(transparency_slice),
    ) = (
        elastic_need.as_slice_memory_order(),
        candidate_offer_goods.as_slice_memory_order(),
        friend_ids.as_slice_memory_order(),
        reciprocal_slots.as_slice_memory_order(),
        my_sales_price.as_slice_memory_order(),
        my_purchase_price.as_slice_memory_order(),
        my_role.as_slice_memory_order(),
        my_transparency.as_slice_memory_order(),
        stock.as_slice_memory_order(),
        role.as_slice_memory_order(),
        stock_limit.as_slice_memory_order(),
        purchase_price.as_slice_memory_order(),
        sales_price.as_slice_memory_order(),
        needs_level.as_slice_memory_order(),
        transparency.as_slice_memory_order(),
    ) {
        let (_population, transparency_acquaintances, transparency_goods) = transparency.dim();
        return search_best_exchange_internal_slice(
            goods,
            need_good,
            initial_transparency,
            elastic_need_slice,
            candidate_offer_goods_slice,
            friend_ids_slice,
            reciprocal_slots_slice,
            my_sales_price_slice,
            my_purchase_price_slice,
            my_role_slice,
            my_transparency_slice,
            my_transparency.ncols(),
            stock_slice,
            stock.ncols(),
            role_slice,
            role.ncols(),
            stock_limit_slice,
            stock_limit.ncols(),
            purchase_price_slice,
            purchase_price.ncols(),
            sales_price_slice,
            sales_price.ncols(),
            needs_level_slice,
            transparency_slice,
            transparency_acquaintances,
            transparency_goods,
            my_need_purchase_price,
            my_need_is_producer,
        );
    }

    let mut best_score = -1.0_f32;
    let mut best_candidate: Option<SearchCandidate> = None;

    for (friend_slot, friend_id_raw) in friend_ids.iter().enumerate() {
        let friend_id = *friend_id_raw;
        if friend_id < 0 {
            continue;
        }
        let fid = friend_id as usize;
        let friend_stock = stock.row(fid);
        let friend_role = role.row(fid);
        let friend_stock_limit = stock_limit.row(fid);
        let friend_purchase_price = purchase_price.row(fid);
        let friend_sales_price = sales_price.row(fid);
        let friend_needs_level = needs_level[fid];
        if friend_stock[need_good] <= (elastic_need[need_good] * friend_needs_level + 1.0) {
            continue;
        }

        let reciprocal_slot = reciprocal_slots[friend_slot];
        let need_transparency = my_transparency[[friend_slot, need_good]];
        let friend_need_role = friend_role[need_good] as f32;
        let friend_need_sales_price = friend_sales_price[need_good];

        for offer_good_raw in candidate_offer_goods.iter() {
            let offer_good_i32 = *offer_good_raw;
            if offer_good_i32 < 0 {
                continue;
            }
            let offer_good = offer_good_i32 as usize;
            if offer_good >= goods || offer_good == need_good {
                continue;
            }

            let gift_max_level = if friend_role[offer_good] == ROLE_RETAILER {
                friend_stock_limit[offer_good] - 1.0
            } else {
                elastic_need[offer_good] * friend_needs_level - 1.0
            };
            if friend_stock[offer_good] >= gift_max_level {
                continue;
            }

            let mut receiving_transparency = initial_transparency;
            if reciprocal_slot >= 0 {
                receiving_transparency = transparency[[fid, reciprocal_slot as usize, offer_good]];
            }

            let mut score = (friend_purchase_price[offer_good]
                / friend_need_sales_price.max(EPSILON))
                * need_transparency;
            score -= my_sales_price[offer_good]
                / (my_need_purchase_price * receiving_transparency).max(EPSILON);
            score *= my_role[offer_good] as f32;
            score *= friend_need_role;
            if my_need_is_producer {
                score /= 2.0;
            }

            if score > best_score {
                best_score = score;
                best_candidate = Some(SearchCandidate {
                    score,
                    friend_slot: friend_slot as i32,
                    friend_id,
                    offer_good: offer_good_i32,
                    reciprocal_slot,
                });
            }
        }
    }

    if best_score <= 0.0 {
        return None;
    }
    best_candidate
}

#[allow(clippy::too_many_arguments)]
fn search_best_exchange_internal_slice(
    goods: usize,
    need_good: usize,
    initial_transparency: f32,
    elastic_need: &[f32],
    candidate_offer_goods: &[i32],
    friend_ids: &[i32],
    reciprocal_slots: &[i32],
    my_sales_price: &[f32],
    my_purchase_price: &[f32],
    my_role: &[i32],
    my_transparency: &[f32],
    my_transparency_cols: usize,
    stock: &[f32],
    stock_cols: usize,
    role: &[i32],
    role_cols: usize,
    stock_limit: &[f32],
    stock_limit_cols: usize,
    purchase_price: &[f32],
    purchase_price_cols: usize,
    sales_price: &[f32],
    sales_price_cols: usize,
    needs_level: &[f32],
    transparency: &[f32],
    transparency_acquaintances: usize,
    transparency_goods: usize,
    my_need_purchase_price: f32,
    my_need_is_producer: bool,
) -> Option<SearchCandidate> {
    if need_good >= goods
        || need_good >= elastic_need.len()
        || need_good >= my_purchase_price.len()
        || need_good >= my_role.len()
    {
        return None;
    }

    let mut best_score = -1.0_f32;
    let mut best_candidate: Option<SearchCandidate> = None;

    for (friend_slot, friend_id) in friend_ids.iter().copied().enumerate() {
        if friend_id < 0 {
            continue;
        }
        let fid = friend_id as usize;
        if fid >= needs_level.len() {
            continue;
        }
        let friend_stock_offset = fid * stock_cols;
        let friend_role_offset = fid * role_cols;
        let friend_stock_limit_offset = fid * stock_limit_cols;
        let friend_purchase_price_offset = fid * purchase_price_cols;
        let friend_sales_price_offset = fid * sales_price_cols;
        let friend_needs_level = needs_level[fid];
        if stock[friend_stock_offset + need_good]
            <= (elastic_need[need_good] * friend_needs_level + 1.0)
        {
            continue;
        }

        let reciprocal_slot = reciprocal_slots[friend_slot];
        let need_transparency = my_transparency[(friend_slot * my_transparency_cols) + need_good];
        let friend_need_role = role[friend_role_offset + need_good] as f32;
        let friend_need_sales_price = sales_price[friend_sales_price_offset + need_good];

        for offer_good_i32 in candidate_offer_goods.iter().copied() {
            if offer_good_i32 < 0 {
                continue;
            }
            let offer_good = offer_good_i32 as usize;
            if offer_good >= goods || offer_good == need_good {
                continue;
            }

            let gift_max_level = if role[friend_role_offset + offer_good] == ROLE_RETAILER {
                stock_limit[friend_stock_limit_offset + offer_good] - 1.0
            } else {
                elastic_need[offer_good] * friend_needs_level - 1.0
            };
            if stock[friend_stock_offset + offer_good] >= gift_max_level {
                continue;
            }

            let receiving_transparency = if reciprocal_slot >= 0 {
                let transparency_index = ((fid * transparency_acquaintances
                    + reciprocal_slot as usize)
                    * transparency_goods)
                    + offer_good;
                transparency[transparency_index]
            } else {
                initial_transparency
            };

            let mut score = (purchase_price[friend_purchase_price_offset + offer_good]
                / friend_need_sales_price.max(EPSILON))
                * need_transparency;
            score -= my_sales_price[offer_good]
                / (my_need_purchase_price * receiving_transparency).max(EPSILON);
            score *= my_role[offer_good] as f32;
            score *= friend_need_role;
            if my_need_is_producer {
                score /= 2.0;
            }

            if score > best_score {
                best_score = score;
                best_candidate = Some(SearchCandidate {
                    score,
                    friend_slot: friend_slot as i32,
                    friend_id,
                    offer_good: offer_good_i32,
                    reciprocal_slot,
                });
            }
        }
    }

    if best_score <= 0.0 {
        return None;
    }
    best_candidate
}

#[allow(clippy::too_many_arguments)]
fn search_best_exchange_internal_parallel(
    goods: usize,
    need_good: usize,
    initial_transparency: f32,
    elastic_need: ArrayView1<'_, f32>,
    candidate_offer_goods: ArrayView1<'_, i32>,
    friend_ids: ArrayView1<'_, i32>,
    reciprocal_slots: ArrayView1<'_, i32>,
    my_sales_price: ArrayView1<'_, f32>,
    _my_purchase_price: ArrayView1<'_, f32>,
    my_role: ArrayView1<'_, i32>,
    my_transparency: ArrayView2<'_, f32>,
    stock: ArrayView2<'_, f32>,
    role: ArrayView2<'_, i32>,
    stock_limit: ArrayView2<'_, f32>,
    purchase_price: ArrayView2<'_, f32>,
    sales_price: ArrayView2<'_, f32>,
    needs_level: ArrayView1<'_, f32>,
    transparency: ArrayView3<'_, f32>,
    my_need_purchase_price: f32,
    my_need_is_producer: bool,
) -> Option<SearchCandidate> {
    let offer_count = candidate_offer_goods.len();
    if offer_count == 0 {
        return None;
    }

    (0..friend_ids.len())
        .into_par_iter()
        .filter_map(|friend_slot| {
            let friend_id = friend_ids[friend_slot];
            if friend_id < 0 {
                return None;
            }
            let fid = friend_id as usize;
            let friend_needs_level = needs_level[fid];
            if stock[[fid, need_good]] <= (elastic_need[need_good] * friend_needs_level + 1.0) {
                return None;
            }

            let mut best_for_friend: Option<(usize, SearchCandidate)> = None;
            for offer_index in 0..offer_count {
                let offer_good_i32 = candidate_offer_goods[offer_index];
                if offer_good_i32 < 0 {
                    continue;
                }
                let offer_good = offer_good_i32 as usize;
                if offer_good >= goods || offer_good == need_good {
                    continue;
                }

                let gift_max_level = if role[[fid, offer_good]] == ROLE_RETAILER {
                    stock_limit[[fid, offer_good]] - 1.0
                } else {
                    elastic_need[offer_good] * friend_needs_level - 1.0
                };
                if stock[[fid, offer_good]] >= gift_max_level {
                    continue;
                }

                let reciprocal_slot = reciprocal_slots[friend_slot];
                let receiving_transparency = if reciprocal_slot >= 0 {
                    transparency[[fid, reciprocal_slot as usize, offer_good]]
                } else {
                    initial_transparency
                };
                let need_transparency = my_transparency[[friend_slot, need_good]];
                let friend_need_role = role[[fid, need_good]] as f32;
                let friend_need_sales_price = sales_price[[fid, need_good]];

                let mut score = (purchase_price[[fid, offer_good]]
                    / friend_need_sales_price.max(EPSILON))
                    * need_transparency;
                score -= my_sales_price[offer_good]
                    / (my_need_purchase_price * receiving_transparency).max(EPSILON);
                score *= my_role[offer_good] as f32;
                score *= friend_need_role;
                if my_need_is_producer {
                    score /= 2.0;
                }
                if score <= 0.0 {
                    continue;
                }

                let linear_index = (friend_slot * offer_count) + offer_index;
                let candidate = SearchCandidate {
                    score,
                    friend_slot: friend_slot as i32,
                    friend_id,
                    offer_good: offer_good_i32,
                    reciprocal_slot,
                };
                match best_for_friend {
                    Some((best_index, best_candidate))
                        if best_candidate.score > score
                            || (best_candidate.score == score && best_index < linear_index) =>
                    {
                        best_for_friend = Some((best_index, best_candidate));
                    }
                    _ => best_for_friend = Some((linear_index, candidate)),
                }
            }

            best_for_friend
        })
        .reduce_with(|left, right| {
            if right.1.score > left.1.score || (right.1.score == left.1.score && right.0 < left.0) {
                right
            } else {
                left
            }
        })
        .map(|(_, candidate)| candidate)
}

#[allow(clippy::too_many_arguments)]
fn search_best_exchange_all_offer_goods_internal<S: Stock>(
    goods: usize,
    need_good: usize,
    initial_transparency: f32,
    terms: TradeTerms<'_>,
    agent_id: usize,
    forbidden_offer_by_need: &[bool],
    available_offer_goods: &[usize],
    friend_ids: ArrayView1<'_, i32>,
    reciprocal_slots: ArrayView1<'_, i32>,
    my_stock: ArrayView1<'_, S>,
    my_sales_price: ArrayView1<'_, f32>,
    my_purchase_price: ArrayView1<'_, f32>,
    my_role: ArrayView1<'_, i32>,
    my_transparency: ArrayView2<'_, f32>,
    my_needs_level: f32,
    my_base_need: ArrayView1<'_, f32>,
    elastic_need: ArrayView1<'_, f32>,
    base_need: ArrayView2<'_, f32>,
    stock: ArrayView2<'_, S>,
    role: ArrayView2<'_, i32>,
    stock_limit: ArrayView2<'_, f32>,
    purchase_price: ArrayView2<'_, f32>,
    sales_price: ArrayView2<'_, f32>,
    needs_level: ArrayView1<'_, f32>,
    transparency: ArrayView3<'_, f32>,
    allow_parallel: bool,
) -> Option<SearchCandidate> {
    if need_good >= goods || forbidden_offer_by_need.len() < goods.saturating_mul(goods) {
        return None;
    }

    let my_need_purchase_price = my_purchase_price[need_good];
    let my_need_is_producer = my_role[need_good] == ROLE_PRODUCER;
    let cell_count = friend_ids.len().saturating_mul(available_offer_goods.len());
    if allow_parallel && cell_count >= PARALLEL_SEARCH_MIN_CELLS {
        return search_best_exchange_all_offer_goods_internal_parallel(
            goods,
            need_good,
            initial_transparency,
            terms,
            agent_id,
            forbidden_offer_by_need,
            available_offer_goods,
            friend_ids,
            reciprocal_slots,
            my_stock,
            my_sales_price,
            my_role,
            my_transparency,
            my_needs_level,
            my_base_need,
            elastic_need,
            base_need,
            stock,
            role,
            stock_limit,
            purchase_price,
            sales_price,
            needs_level,
            transparency,
            my_need_purchase_price,
            my_need_is_producer,
        );
    }

    let mut best: Option<(usize, SearchCandidate)> = None;
    for friend_slot in 0..friend_ids.len() {
        let friend_id = friend_ids[friend_slot];
        if friend_id < 0 {
            continue;
        }
        let fid = friend_id as usize;
        let friend_need_scale =
            effective_need_value(base_need, elastic_need, needs_level, fid, need_good);
        if stock[[fid, need_good]].wide() <= (friend_need_scale + 1.0) as f64 {
            continue;
        }

        for &offer_good in available_offer_goods {
            if offer_good >= goods {
                continue;
            }
            if offer_good == need_good || forbidden_offer_by_need[(need_good * goods) + offer_good]
            {
                continue;
            }
            let my_offer_need = if offer_good < my_base_need.len() {
                my_base_need[offer_good]
                    + ((my_needs_level - 1.0).max(0.0) * elastic_need[offer_good])
            } else {
                0.0
            };
            if my_stock[offer_good].wide() <= (my_offer_need + 1.0) as f64 {
                continue;
            }

            let gift_max_level = if role[[fid, offer_good]] == ROLE_RETAILER {
                stock_limit[[fid, offer_good]] - 1.0
            } else {
                effective_need_value(base_need, elastic_need, needs_level, fid, offer_good) - 1.0
            };
            if stock[[fid, offer_good]].wide() >= gift_max_level as f64 {
                continue;
            }

            let reciprocal_slot = reciprocal_slots[friend_slot];
            let receiving_transparency = if reciprocal_slot >= 0 {
                transparency[[fid, reciprocal_slot as usize, offer_good]]
            } else {
                initial_transparency
            };
            let receiving_transparency = terms.quote(
                receiving_transparency,
                fid, agent_id,
                offer_good,
            );
            let need_transparency = terms.quote(
                my_transparency[[friend_slot, need_good]],
                agent_id, fid,
                need_good,
            );
            let friend_need_role = role[[fid, need_good]] as f32;
            let friend_need_sales_price = sales_price[[fid, need_good]];

            let mut score = (purchase_price[[fid, offer_good]]
                / friend_need_sales_price.max(EPSILON))
                * need_transparency;
            score -= my_sales_price[offer_good]
                / (my_need_purchase_price * receiving_transparency).max(EPSILON);
            score *= my_role[offer_good] as f32;
            score *= friend_need_role;
            if my_need_is_producer {
                score /= 2.0;
            }
            if score <= 0.0 {
                continue;
            }

            let linear_index = (friend_slot * goods) + offer_good;
            let candidate = SearchCandidate {
                score,
                friend_slot: friend_slot as i32,
                friend_id,
                offer_good: offer_good as i32,
                reciprocal_slot,
            };
            match best {
                Some((best_index, best_candidate))
                    if best_candidate.score > score
                        || (best_candidate.score == score && best_index < linear_index) =>
                {
                    best = Some((best_index, best_candidate));
                }
                _ => best = Some((linear_index, candidate)),
            }
        }
    }

    best.map(|(_, candidate)| candidate)
}

#[allow(clippy::too_many_arguments)]
fn search_best_exchange_all_offer_goods_internal_parallel<S: Stock>(
    goods: usize,
    need_good: usize,
    initial_transparency: f32,
    terms: TradeTerms<'_>,
    agent_id: usize,
    forbidden_offer_by_need: &[bool],
    available_offer_goods: &[usize],
    friend_ids: ArrayView1<'_, i32>,
    reciprocal_slots: ArrayView1<'_, i32>,
    my_stock: ArrayView1<'_, S>,
    my_sales_price: ArrayView1<'_, f32>,
    my_role: ArrayView1<'_, i32>,
    my_transparency: ArrayView2<'_, f32>,
    my_needs_level: f32,
    my_base_need: ArrayView1<'_, f32>,
    elastic_need: ArrayView1<'_, f32>,
    base_need: ArrayView2<'_, f32>,
    stock: ArrayView2<'_, S>,
    role: ArrayView2<'_, i32>,
    stock_limit: ArrayView2<'_, f32>,
    purchase_price: ArrayView2<'_, f32>,
    sales_price: ArrayView2<'_, f32>,
    needs_level: ArrayView1<'_, f32>,
    transparency: ArrayView3<'_, f32>,
    my_need_purchase_price: f32,
    my_need_is_producer: bool,
) -> Option<SearchCandidate> {
    (0..friend_ids.len())
        .into_par_iter()
        .filter_map(|friend_slot| {
            let friend_id = friend_ids[friend_slot];
            if friend_id < 0 {
                return None;
            }
            let fid = friend_id as usize;
            let friend_need_scale =
                effective_need_value(base_need, elastic_need, needs_level, fid, need_good);
            if stock[[fid, need_good]].wide() <= (friend_need_scale + 1.0) as f64 {
                return None;
            }

            let mut best_for_friend: Option<(usize, SearchCandidate)> = None;
            for &offer_good in available_offer_goods {
                if offer_good >= goods {
                    continue;
                }
                if offer_good == need_good
                    || forbidden_offer_by_need[(need_good * goods) + offer_good]
                {
                    continue;
                }
                let my_offer_need = if offer_good < my_base_need.len() {
                    my_base_need[offer_good]
                        + ((my_needs_level - 1.0).max(0.0) * elastic_need[offer_good])
                } else {
                    0.0
                };
                if my_stock[offer_good].wide() <= (my_offer_need + 1.0) as f64 {
                    continue;
                }

                let gift_max_level = if role[[fid, offer_good]] == ROLE_RETAILER {
                    stock_limit[[fid, offer_good]] - 1.0
                } else {
                    effective_need_value(base_need, elastic_need, needs_level, fid, offer_good)
                        - 1.0
                };
                if stock[[fid, offer_good]].wide() >= gift_max_level as f64 {
                    continue;
                }

                let reciprocal_slot = reciprocal_slots[friend_slot];
                let receiving_transparency = if reciprocal_slot >= 0 {
                    transparency[[fid, reciprocal_slot as usize, offer_good]]
                } else {
                    initial_transparency
                };
                let receiving_transparency = terms.quote(
                    receiving_transparency,
                    fid, agent_id,
                    offer_good,
                );
                let need_transparency = terms.quote(
                    my_transparency[[friend_slot, need_good]],
                    agent_id, fid,
                    need_good,
                );
                let friend_need_role = role[[fid, need_good]] as f32;
                let friend_need_sales_price = sales_price[[fid, need_good]];

                let mut score = (purchase_price[[fid, offer_good]]
                    / friend_need_sales_price.max(EPSILON))
                    * need_transparency;
                score -= my_sales_price[offer_good]
                    / (my_need_purchase_price * receiving_transparency).max(EPSILON);
                score *= my_role[offer_good] as f32;
                score *= friend_need_role;
                if my_need_is_producer {
                    score /= 2.0;
                }
                if score <= 0.0 {
                    continue;
                }

                let linear_index = (friend_slot * goods) + offer_good;
                let candidate = SearchCandidate {
                    score,
                    friend_slot: friend_slot as i32,
                    friend_id,
                    offer_good: offer_good as i32,
                    reciprocal_slot,
                };
                match best_for_friend {
                    Some((best_index, best_candidate))
                        if best_candidate.score > score
                            || (best_candidate.score == score && best_index < linear_index) =>
                    {
                        best_for_friend = Some((best_index, best_candidate));
                    }
                    _ => best_for_friend = Some((linear_index, candidate)),
                }
            }

            best_for_friend
        })
        .reduce_with(|left, right| {
            if right.1.score > left.1.score || (right.1.score == left.1.score && right.0 < left.0) {
                right
            } else {
                left
            }
        })
        .map(|(_, candidate)| candidate)
}

#[derive(Clone, Copy)]
struct BasketCandidate {
    score: f32,
    need_good: i32,
    friend_slot: i32,
    friend_id: i32,
    offer_good: i32,
    order: u32,
}

#[derive(Clone, Copy)]
struct StaticBasketCandidate {
    score: f32,
    friend_slot: i32,
    offer_good: i32,
    order: u32,
}

impl StaticBasketCandidate {
    fn with_need_good(self, need_good: usize, friend_id: i32) -> BasketCandidate {
        BasketCandidate {
            score: self.score,
            need_good: need_good as i32,
            friend_slot: self.friend_slot,
            friend_id,
            offer_good: self.offer_good,
            order: self.order,
        }
    }
}

fn basket_candidate_order(
    need_good: usize,
    friend_slot: usize,
    offer_good: usize,
    goods: usize,
    acquaintances: usize,
) -> u32 {
    ((need_good * acquaintances) + friend_slot)
        .saturating_mul(goods)
        .saturating_add(offer_good)
        .min(u32::MAX as usize) as u32
}

#[derive(Clone, Copy)]
struct ParallelPhenomenonCandidate {
    score: f32,
    agent_id: i32,
    need_good: i32,
    max_need: f64,
    friend_slot: i32,
    friend_id: i32,
    offer_good: i32,
    reciprocal_slot: i32,
    max_exchange: f64,
    switch_average: f64,
    need_transparency: f64,
    receiving_transparency: f64,
    order: usize,
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn plan_exchange_basket(
    agent_id: usize,
    deal_type: i32,
    goods: usize,
    acquaintances: usize,
    initial_transparency: f32,
    history: i32,
    local_liquidity_stock_bias: f64,
    local_liquidity_min_sales: f64,
    aspirational_stock_target: f64,
    exchange_media_reserve_bias: f64,
    exchange_media_reserve_min_acceptance: f64,
    exchange_media_reserve_bootstrap_floor: f64,
    standardization_scores: PyReadonlyArray1<'_, f32>,
    disable_offer_prefilter: bool,
    market_elastic_need: PyReadonlyArray1<'_, f32>,
    base_need: PyReadonlyArray2<'_, f32>,
    forbidden_offer_by_need: PyReadonlyArray2<'_, bool>,
    stock: PyReadonlyArray2<'_, f32>,
    role: PyReadonlyArray2<'_, i32>,
    stock_limit: PyReadonlyArray2<'_, f32>,
    purchase_price: PyReadonlyArray2<'_, f32>,
    sales_price: PyReadonlyArray2<'_, f32>,
    needs_level: PyReadonlyArray1<'_, f32>,
    transparency: PyReadonlyArray3<'_, f32>,
    friend_id: PyReadonlyArray2<'_, i32>,
    need: PyReadonlyArray2<'_, f32>,
    recent_sales: PyReadonlyArray2<'_, f32>,
    recent_purchases: PyReadonlyArray2<'_, f32>,
    recent_inventory_inflow: PyReadonlyArray2<'_, f32>,
    recent_production: PyReadonlyArray2<'_, f32>,
    friend_sold: PyReadonlyArray3<'_, f32>,
) -> PyResult<Vec<(f32, i32, i32, i32, i32)>> {
    if deal_type != CONSUMPTION_DEAL && deal_type != SURPLUS_DEAL {
        return Err(PyValueError::new_err(
            "deal_type must be 1 (surplus) or 2 (consumption)",
        ));
    }

    let elastic_need = market_elastic_need.as_array();
    let base_need = base_need.as_array();
    let forbidden_offer_by_need = forbidden_offer_by_need.as_array();
    let stock = stock.as_array();
    let role = role.as_array();
    let stock_limit = stock_limit.as_array();
    let purchase_price = purchase_price.as_array();
    let sales_price = sales_price.as_array();
    let needs_level = needs_level.as_array();
    let transparency = transparency.as_array();
    let friend_id = friend_id.as_array();
    let need = need.as_array();
    let recent_sales = recent_sales.as_array();
    let recent_purchases = recent_purchases.as_array();
    let recent_inventory_inflow = recent_inventory_inflow.as_array();
    let recent_production = recent_production.as_array();
    let friend_sold = friend_sold.as_array();
    let mut standardization_scores = standardization_scores.as_array().to_vec();
    if standardization_scores.len() < goods {
        standardization_scores.resize(goods, 0.0);
    }

    if agent_id >= stock.nrows()
        || goods > stock.ncols()
        || goods > forbidden_offer_by_need.nrows()
        || goods > forbidden_offer_by_need.ncols()
    {
        return Ok(Vec::new());
    }

    let friend_ids_row = friend_id.row(agent_id);
    if friend_ids_row.len() != acquaintances {
        return Err(PyValueError::new_err(
            "acquaintances must match friend_id row length",
        ));
    }

    let mut reciprocal_slots = vec![-1_i32; acquaintances];
    let mut has_known_partner = false;
    for friend_slot in 0..acquaintances {
        let fid = friend_ids_row[friend_slot];
        if fid >= 0 {
            has_known_partner = true;
            reciprocal_slots[friend_slot] =
                find_friend_slot_scan_internal(friend_id, fid as usize, agent_id as i32);
        }
    }
    if !has_known_partner {
        return Ok(Vec::new());
    }

    let my_stock = stock.row(agent_id);
    let my_sales_price = sales_price.row(agent_id);
    let my_purchase_price = purchase_price.row(agent_id);
    let my_role = role.row(agent_id);
    let my_transparency = transparency.index_axis(Axis(0), agent_id);
    let my_needs_level = needs_level[agent_id];
    let available_offer_goods = collect_available_offer_goods(
        agent_id,
        goods,
        elastic_need,
        base_need,
        stock,
        needs_level,
        disable_offer_prefilter,
    );
    if available_offer_goods.is_empty() {
        return Ok(Vec::new());
    }
    let reciprocal_slots_view = ArrayView1::from(&reciprocal_slots[..]);

    let forbidden_offer_slice = forbidden_offer_by_need.as_slice_memory_order();
    let basket_cell_count = goods.saturating_mul(goods).saturating_mul(acquaintances);
    let mut candidates: Vec<BasketCandidate> = if let Some(forbidden_offer_slice) =
        forbidden_offer_slice
    {
        if basket_cell_count >= PARALLEL_BASKET_MIN_CELLS {
            (0..goods)
                .into_par_iter()
                .filter_map(|need_good| {
                    plan_one_basket_candidate_from_cached_links(
                        agent_id,
                        need_good,
                        deal_type,
                        goods,
                        acquaintances,
                        initial_transparency,
                        history,
                        local_liquidity_stock_bias,
                        local_liquidity_min_sales,
                        aspirational_stock_target,
                        exchange_media_reserve_bias,
                        exchange_media_reserve_min_acceptance,
                        exchange_media_reserve_bootstrap_floor,
                        TradeTerms::plain(&standardization_scores),
                        forbidden_offer_slice,
                        &available_offer_goods,
                        elastic_need,
                        base_need,
                        stock,
                        role,
                        stock_limit,
                        purchase_price,
                        sales_price,
                        needs_level,
                        transparency,
                        friend_ids_row,
                        reciprocal_slots_view,
                        need,
                        recent_sales,
                        recent_purchases,
                        recent_inventory_inflow,
                        recent_production,
                        friend_id,
                        friend_sold,
                        my_stock,
                        my_sales_price,
                        my_purchase_price,
                        my_role,
                        my_transparency,
                        my_needs_level,
                        false,
                    )
                })
                .collect()
        } else {
            (0..goods)
                .filter_map(|need_good| {
                    plan_one_basket_candidate_from_cached_links(
                        agent_id,
                        need_good,
                        deal_type,
                        goods,
                        acquaintances,
                        initial_transparency,
                        history,
                        local_liquidity_stock_bias,
                        local_liquidity_min_sales,
                        aspirational_stock_target,
                        exchange_media_reserve_bias,
                        exchange_media_reserve_min_acceptance,
                        exchange_media_reserve_bootstrap_floor,
                        TradeTerms::plain(&standardization_scores),
                        forbidden_offer_slice,
                        &available_offer_goods,
                        elastic_need,
                        base_need,
                        stock,
                        role,
                        stock_limit,
                        purchase_price,
                        sales_price,
                        needs_level,
                        transparency,
                        friend_ids_row,
                        reciprocal_slots_view,
                        need,
                        recent_sales,
                        recent_purchases,
                        recent_inventory_inflow,
                        recent_production,
                        friend_id,
                        friend_sold,
                        my_stock,
                        my_sales_price,
                        my_purchase_price,
                        my_role,
                        my_transparency,
                        my_needs_level,
                        true,
                    )
                })
                .collect()
        }
    } else {
        (0..goods)
            .filter_map(|need_good| {
                if basket_stage_max_need(
                    agent_id,
                    need_good,
                    deal_type,
                    false,
                    history,
                    local_liquidity_stock_bias,
                    local_liquidity_min_sales,
                    aspirational_stock_target,
                    exchange_media_reserve_bias,
                    exchange_media_reserve_min_acceptance,
                    exchange_media_reserve_bootstrap_floor,
                    elastic_need,
                    base_need,
                    stock,
                    stock_limit,
                    purchase_price,
                    sales_price,
                    needs_level,
                    need,
                    recent_sales,
                    recent_purchases,
                    recent_inventory_inflow,
                    recent_production,
                    friend_id,
                    friend_sold,
                    transparency,
                ) <= 0.0
                {
                    return None;
                }

                let mut candidate_offer_goods: Vec<i32> =
                    Vec::with_capacity(goods.saturating_sub(1));
                for offer_good in 0..goods {
                    if offer_good == need_good || forbidden_offer_by_need[[need_good, offer_good]] {
                        continue;
                    }
                    let offer_need = effective_need_value(
                        base_need,
                        elastic_need,
                        needs_level,
                        agent_id,
                        offer_good,
                    );
                    if my_stock[offer_good] <= (offer_need + 1.0) {
                        continue;
                    }
                    candidate_offer_goods.push(offer_good as i32);
                }
                if candidate_offer_goods.is_empty() {
                    return None;
                }

                let search_candidate = search_best_exchange_internal(
                    goods,
                    need_good,
                    initial_transparency,
                    elastic_need,
                    ArrayView1::from(&candidate_offer_goods[..]),
                    friend_ids_row,
                    reciprocal_slots_view,
                    my_sales_price,
                    my_purchase_price,
                    my_role,
                    my_transparency,
                    stock,
                    role,
                    stock_limit,
                    purchase_price,
                    sales_price,
                    needs_level,
                    transparency,
                )?;

                let order = basket_candidate_order(
                    need_good,
                    search_candidate.friend_slot as usize,
                    search_candidate.offer_good as usize,
                    goods,
                    acquaintances,
                );
                Some(BasketCandidate {
                    score: search_candidate.score,
                    need_good: need_good as i32,
                    friend_slot: search_candidate.friend_slot,
                    friend_id: search_candidate.friend_id,
                    offer_good: search_candidate.offer_good,
                    order,
                })
            })
            .collect()
    };

    candidates.sort_by(|left, right| {
        right
            .score
            .partial_cmp(&left.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| left.order.cmp(&right.order))
    });

    Ok(candidates
        .into_iter()
        .map(|candidate| {
            (
                candidate.score,
                candidate.need_good,
                candidate.friend_slot,
                candidate.friend_id,
                candidate.offer_good,
            )
        })
        .collect())
}

#[allow(clippy::too_many_arguments)]
fn plan_agent_parallel_phenomenon_candidates(
    proposer_order: usize,
    agent_id: usize,
    deal_type: i32,
    goods: usize,
    acquaintances: usize,
    initial_transparency: f32,
    initial_transparency_for_execution: f64,
    history: i32,
    local_liquidity_stock_bias: f64,
    local_liquidity_min_sales: f64,
    aspirational_stock_target: f64,
    exchange_media_reserve_bias: f64,
    exchange_media_reserve_min_acceptance: f64,
    exchange_media_reserve_bootstrap_floor: f64,
    min_trade_quantity: f64,
    trade_rounding_buffer: f64,
    blocked_partner_mask: &[bool],
    elastic_need: ArrayView1<'_, f32>,
    base_need: ArrayView2<'_, f32>,
    stock: ArrayView2<'_, f32>,
    role: ArrayView2<'_, i32>,
    stock_limit: ArrayView2<'_, f32>,
    purchase_price: ArrayView2<'_, f32>,
    sales_price: ArrayView2<'_, f32>,
    needs_level: ArrayView1<'_, f32>,
    transparency: ArrayView3<'_, f32>,
    friend_id: ArrayView2<'_, i32>,
    need: ArrayView2<'_, f32>,
    recent_sales: ArrayView2<'_, f32>,
    recent_purchases: ArrayView2<'_, f32>,
    recent_inventory_inflow: ArrayView2<'_, f32>,
    recent_production: ArrayView2<'_, f32>,
    friend_sold: ArrayView3<'_, f32>,
    one_candidate_per_agent: bool,
) -> Vec<ParallelPhenomenonCandidate> {
    if agent_id >= stock.nrows() || goods > stock.ncols() || acquaintances > friend_id.ncols() {
        return Vec::new();
    }

    let mut agent_friend_ids = vec![-1_i32; acquaintances];
    let mut reciprocal_slots = vec![-1_i32; acquaintances];
    let mut has_known_partner = false;
    for friend_slot in 0..acquaintances {
        let fid = friend_id[[agent_id, friend_slot]];
        if fid < 0 {
            continue;
        }
        let friend_idx = fid as usize;
        if blocked_partner_mask
            .get(friend_idx)
            .copied()
            .unwrap_or(false)
        {
            continue;
        }
        has_known_partner = true;
        agent_friend_ids[friend_slot] = fid;
        reciprocal_slots[friend_slot] =
            find_friend_slot_scan_internal(friend_id, friend_idx, agent_id as i32);
    }
    if !has_known_partner {
        return Vec::new();
    }

    let friend_ids_view = ArrayView1::from(&agent_friend_ids[..]);
    let reciprocal_slots_view = ArrayView1::from(&reciprocal_slots[..]);
    let my_stock = stock.row(agent_id);
    let my_sales_price = sales_price.row(agent_id);
    let my_purchase_price = purchase_price.row(agent_id);
    let my_role = role.row(agent_id);
    let my_transparency = transparency.index_axis(Axis(0), agent_id);
    let my_needs_level = needs_level[agent_id];
    let available_offer_goods = collect_available_offer_goods(
        agent_id,
        goods,
        elastic_need,
        base_need,
        stock,
        needs_level,
        false,
    );
    if available_offer_goods.is_empty() {
        return Vec::new();
    }
    let mut forbidden_offer_by_need = vec![false; goods.saturating_mul(goods)];
    let mut candidates: Vec<ParallelPhenomenonCandidate> = Vec::new();

    for need_good in 0..goods {
        let max_need = basket_stage_max_need(
            agent_id,
            need_good,
            deal_type,
            false,
            history,
            local_liquidity_stock_bias,
            local_liquidity_min_sales,
            aspirational_stock_target,
            exchange_media_reserve_bias,
            exchange_media_reserve_min_acceptance,
            exchange_media_reserve_bootstrap_floor,
            elastic_need,
            base_need,
            stock,
            stock_limit,
            purchase_price,
            sales_price,
            needs_level,
            need,
            recent_sales,
            recent_purchases,
            recent_inventory_inflow,
            recent_production,
            friend_id,
            friend_sold,
            transparency,
        );
        if max_need <= 0.0 {
            continue;
        }

        let mut attempts = 0usize;
        while attempts < goods {
            let Some(candidate) = plan_one_basket_candidate_from_cached_links(
                agent_id,
                need_good,
                deal_type,
                goods,
                acquaintances,
                initial_transparency,
                history,
                local_liquidity_stock_bias,
                local_liquidity_min_sales,
                aspirational_stock_target,
                exchange_media_reserve_bias,
                exchange_media_reserve_min_acceptance,
                exchange_media_reserve_bootstrap_floor,
                TradeTerms::plain(&[]),
                &forbidden_offer_by_need,
                &available_offer_goods,
                elastic_need,
                base_need,
                stock,
                role,
                stock_limit,
                purchase_price,
                sales_price,
                needs_level,
                transparency,
                friend_ids_view,
                reciprocal_slots_view,
                need,
                recent_sales,
                recent_purchases,
                recent_inventory_inflow,
                recent_production,
                friend_id,
                friend_sold,
                my_stock,
                my_sales_price,
                my_purchase_price,
                my_role,
                my_transparency,
                my_needs_level,
                false,
            ) else {
                break;
            };

            if candidate.offer_good < 0 {
                break;
            }
            let offer_good = candidate.offer_good as usize;
            if offer_good >= goods {
                break;
            }
            let forbidden_index = (need_good * goods) + offer_good;
            let plan = plan_specific_exchange_candidate(
                agent_id,
                need_good,
                initial_transparency_for_execution,
                TradeTerms::plain(&[]),
                max_need,
                min_trade_quantity,
                trade_rounding_buffer,
                elastic_need,
                base_need,
                stock,
                role,
                stock_limit,
                purchase_price,
                sales_price,
                needs_level,
                transparency,
                friend_id,
                candidate,
            );

            let Some(plan) = plan else {
                forbidden_offer_by_need[forbidden_index] = true;
                attempts += 1;
                continue;
            };
            if plan.reason_code != PLAN_OK {
                forbidden_offer_by_need[forbidden_index] = true;
                attempts += 1;
                continue;
            }

            let order = proposer_order
                .saturating_mul(goods)
                .saturating_mul(acquaintances)
                .saturating_mul(goods)
                .saturating_add(candidate.order as usize);
            candidates.push(ParallelPhenomenonCandidate {
                score: plan.candidate.score,
                agent_id: agent_id as i32,
                need_good: need_good as i32,
                max_need,
                friend_slot: plan.candidate.friend_slot,
                friend_id: plan.candidate.friend_id,
                offer_good: plan.candidate.offer_good,
                reciprocal_slot: plan.candidate.reciprocal_slot,
                max_exchange: plan.max_exchange,
                switch_average: plan.switch_average,
                need_transparency: plan.need_transparency,
                receiving_transparency: plan.receiving_transparency,
                order,
            });
            break;
        }
    }

    candidates.sort_by(|left, right| {
        right
            .score
            .partial_cmp(&left.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| left.order.cmp(&right.order))
    });
    if one_candidate_per_agent && candidates.len() > 1 {
        candidates.truncate(1);
    }
    candidates
}

#[allow(clippy::too_many_arguments)]
fn plan_agent_parallel_phenomenon_candidates_cached_links(
    proposer_order: usize,
    agent_id: usize,
    deal_type: i32,
    goods: usize,
    acquaintances: usize,
    initial_transparency: f32,
    initial_transparency_for_execution: f64,
    history: i32,
    local_liquidity_stock_bias: f64,
    local_liquidity_min_sales: f64,
    aspirational_stock_target: f64,
    exchange_media_reserve_bias: f64,
    exchange_media_reserve_min_acceptance: f64,
    exchange_media_reserve_bootstrap_floor: f64,
    min_trade_quantity: f64,
    trade_rounding_buffer: f64,
    elastic_need: ArrayView1<'_, f32>,
    base_need: ArrayView2<'_, f32>,
    stock: ArrayView2<'_, f32>,
    role: ArrayView2<'_, i32>,
    stock_limit: ArrayView2<'_, f32>,
    purchase_price: ArrayView2<'_, f32>,
    sales_price: ArrayView2<'_, f32>,
    needs_level: ArrayView1<'_, f32>,
    transparency: ArrayView3<'_, f32>,
    friend_id: ArrayView2<'_, i32>,
    need: ArrayView2<'_, f32>,
    recent_sales: ArrayView2<'_, f32>,
    recent_purchases: ArrayView2<'_, f32>,
    recent_inventory_inflow: ArrayView2<'_, f32>,
    recent_production: ArrayView2<'_, f32>,
    friend_sold: ArrayView3<'_, f32>,
    agent_friend_ids: ArrayView1<'_, i32>,
    reciprocal_slots_view: ArrayView1<'_, i32>,
    one_candidate_per_agent: bool,
) -> Vec<ParallelPhenomenonCandidate> {
    if agent_id >= stock.nrows() || goods > stock.ncols() || acquaintances > agent_friend_ids.len()
    {
        return Vec::new();
    }
    if !agent_friend_ids.iter().any(|friend_id| *friend_id >= 0) {
        return Vec::new();
    }

    let my_stock = stock.row(agent_id);
    let my_sales_price = sales_price.row(agent_id);
    let my_purchase_price = purchase_price.row(agent_id);
    let my_role = role.row(agent_id);
    let my_transparency = transparency.index_axis(Axis(0), agent_id);
    let my_needs_level = needs_level[agent_id];
    let available_offer_goods = collect_available_offer_goods(
        agent_id,
        goods,
        elastic_need,
        base_need,
        stock,
        needs_level,
        false,
    );
    if available_offer_goods.is_empty() {
        return Vec::new();
    }
    let mut forbidden_offer_by_need = vec![false; goods.saturating_mul(goods)];
    let mut candidates: Vec<ParallelPhenomenonCandidate> = Vec::new();

    for need_good in 0..goods {
        let max_need = basket_stage_max_need(
            agent_id,
            need_good,
            deal_type,
            false,
            history,
            local_liquidity_stock_bias,
            local_liquidity_min_sales,
            aspirational_stock_target,
            exchange_media_reserve_bias,
            exchange_media_reserve_min_acceptance,
            exchange_media_reserve_bootstrap_floor,
            elastic_need,
            base_need,
            stock,
            stock_limit,
            purchase_price,
            sales_price,
            needs_level,
            need,
            recent_sales,
            recent_purchases,
            recent_inventory_inflow,
            recent_production,
            friend_id,
            friend_sold,
            transparency,
        );
        if max_need <= 0.0 {
            continue;
        }

        let mut attempts = 0usize;
        while attempts < goods {
            let Some(candidate) = plan_one_basket_candidate_from_cached_links(
                agent_id,
                need_good,
                deal_type,
                goods,
                acquaintances,
                initial_transparency,
                history,
                local_liquidity_stock_bias,
                local_liquidity_min_sales,
                aspirational_stock_target,
                exchange_media_reserve_bias,
                exchange_media_reserve_min_acceptance,
                exchange_media_reserve_bootstrap_floor,
                TradeTerms::plain(&[]),
                &forbidden_offer_by_need,
                &available_offer_goods,
                elastic_need,
                base_need,
                stock,
                role,
                stock_limit,
                purchase_price,
                sales_price,
                needs_level,
                transparency,
                agent_friend_ids,
                reciprocal_slots_view,
                need,
                recent_sales,
                recent_purchases,
                recent_inventory_inflow,
                recent_production,
                friend_id,
                friend_sold,
                my_stock,
                my_sales_price,
                my_purchase_price,
                my_role,
                my_transparency,
                my_needs_level,
                false,
            ) else {
                break;
            };

            if candidate.offer_good < 0 {
                break;
            }
            let offer_good = candidate.offer_good as usize;
            if offer_good >= goods {
                break;
            }
            let forbidden_index = (need_good * goods) + offer_good;
            let plan = plan_specific_exchange_candidate(
                agent_id,
                need_good,
                initial_transparency_for_execution,
                TradeTerms::plain(&[]),
                max_need,
                min_trade_quantity,
                trade_rounding_buffer,
                elastic_need,
                base_need,
                stock,
                role,
                stock_limit,
                purchase_price,
                sales_price,
                needs_level,
                transparency,
                friend_id,
                candidate,
            );

            let Some(plan) = plan else {
                forbidden_offer_by_need[forbidden_index] = true;
                attempts += 1;
                continue;
            };
            if plan.reason_code != PLAN_OK {
                forbidden_offer_by_need[forbidden_index] = true;
                attempts += 1;
                continue;
            }

            let order = proposer_order
                .saturating_mul(goods)
                .saturating_mul(acquaintances)
                .saturating_mul(goods)
                .saturating_add(candidate.order as usize);
            candidates.push(ParallelPhenomenonCandidate {
                score: plan.candidate.score,
                agent_id: agent_id as i32,
                need_good: need_good as i32,
                max_need,
                friend_slot: plan.candidate.friend_slot,
                friend_id: plan.candidate.friend_id,
                offer_good: plan.candidate.offer_good,
                reciprocal_slot: plan.candidate.reciprocal_slot,
                max_exchange: plan.max_exchange,
                switch_average: plan.switch_average,
                need_transparency: plan.need_transparency,
                receiving_transparency: plan.receiving_transparency,
                order,
            });
            break;
        }
    }

    candidates.sort_by(|left, right| {
        right
            .score
            .partial_cmp(&left.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| left.order.cmp(&right.order))
    });
    if one_candidate_per_agent && candidates.len() > 1 {
        candidates.truncate(1);
    }
    candidates
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn plan_parallel_phenomenon_candidates(
    deal_type: i32,
    goods: usize,
    acquaintances: usize,
    initial_transparency: f64,
    history: i32,
    local_liquidity_stock_bias: f64,
    local_liquidity_min_sales: f64,
    aspirational_stock_target: f64,
    exchange_media_reserve_bias: f64,
    exchange_media_reserve_min_acceptance: f64,
    exchange_media_reserve_bootstrap_floor: f64,
    min_trade_quantity: f64,
    trade_rounding_buffer: f64,
    proposer_ids: PyReadonlyArray1<'_, i32>,
    blocked_partner_ids: PyReadonlyArray1<'_, i32>,
    market_elastic_need: PyReadonlyArray1<'_, f32>,
    base_need: PyReadonlyArray2<'_, f32>,
    stock: PyReadonlyArray2<'_, f32>,
    role: PyReadonlyArray2<'_, i32>,
    stock_limit: PyReadonlyArray2<'_, f32>,
    purchase_price: PyReadonlyArray2<'_, f32>,
    sales_price: PyReadonlyArray2<'_, f32>,
    needs_level: PyReadonlyArray1<'_, f32>,
    transparency: PyReadonlyArray3<'_, f32>,
    friend_id: PyReadonlyArray2<'_, i32>,
    need: PyReadonlyArray2<'_, f32>,
    recent_sales: PyReadonlyArray2<'_, f32>,
    recent_purchases: PyReadonlyArray2<'_, f32>,
    recent_inventory_inflow: PyReadonlyArray2<'_, f32>,
    recent_production: PyReadonlyArray2<'_, f32>,
    friend_sold: PyReadonlyArray3<'_, f32>,
    one_candidate_per_agent: bool,
) -> PyResult<Vec<(f32, i32, i32, f64, i32, i32, i32, i32, f64, f64, f64, f64)>> {
    if deal_type != CONSUMPTION_DEAL && deal_type != SURPLUS_DEAL {
        return Err(PyValueError::new_err(
            "deal_type must be 1 (surplus) or 2 (consumption)",
        ));
    }

    let proposer_ids = proposer_ids.as_array();
    let blocked_partner_ids = blocked_partner_ids.as_array();
    let elastic_need = market_elastic_need.as_array();
    let base_need = base_need.as_array();
    let stock = stock.as_array();
    let role = role.as_array();
    let stock_limit = stock_limit.as_array();
    let purchase_price = purchase_price.as_array();
    let sales_price = sales_price.as_array();
    let needs_level = needs_level.as_array();
    let transparency = transparency.as_array();
    let friend_id = friend_id.as_array();
    let need = need.as_array();
    let recent_sales = recent_sales.as_array();
    let recent_purchases = recent_purchases.as_array();
    let recent_inventory_inflow = recent_inventory_inflow.as_array();
    let recent_production = recent_production.as_array();
    let friend_sold = friend_sold.as_array();

    if goods > stock.ncols()
        || goods > role.ncols()
        || goods > purchase_price.ncols()
        || goods > sales_price.ncols()
        || goods > elastic_need.len()
        || acquaintances > friend_id.ncols()
    {
        return Ok(Vec::new());
    }

    let mut blocked_partner_mask = vec![false; stock.nrows()];
    for raw_partner_id in blocked_partner_ids.iter() {
        if *raw_partner_id >= 0 {
            let partner_id = *raw_partner_id as usize;
            if partner_id < blocked_partner_mask.len() {
                blocked_partner_mask[partner_id] = true;
            }
        }
    }

    let proposer_list: Vec<(usize, usize)> = proposer_ids
        .iter()
        .enumerate()
        .filter_map(|(order, raw_agent_id)| {
            if *raw_agent_id < 0 {
                return None;
            }
            let agent_id = *raw_agent_id as usize;
            if agent_id >= stock.nrows() {
                return None;
            }
            Some((order, agent_id))
        })
        .collect();
    if proposer_list.is_empty() {
        return Ok(Vec::new());
    }

    let initial_transparency_for_execution = initial_transparency;
    let initial_transparency = initial_transparency as f32;
    let mut candidates: Vec<ParallelPhenomenonCandidate> = proposer_list
        .par_iter()
        .flat_map_iter(|(proposer_order, agent_id)| {
            plan_agent_parallel_phenomenon_candidates(
                *proposer_order,
                *agent_id,
                deal_type,
                goods,
                acquaintances,
                initial_transparency,
                initial_transparency_for_execution,
                history,
                local_liquidity_stock_bias,
                local_liquidity_min_sales,
                aspirational_stock_target,
                exchange_media_reserve_bias,
                exchange_media_reserve_min_acceptance,
                exchange_media_reserve_bootstrap_floor,
                min_trade_quantity,
                trade_rounding_buffer,
                &blocked_partner_mask,
                elastic_need,
                base_need,
                stock,
                role,
                stock_limit,
                purchase_price,
                sales_price,
                needs_level,
                transparency,
                friend_id,
                need,
                recent_sales,
                recent_purchases,
                recent_inventory_inflow,
                recent_production,
                friend_sold,
                one_candidate_per_agent,
            )
        })
        .collect();

    candidates.sort_by(|left, right| left.order.cmp(&right.order));
    Ok(candidates
        .into_iter()
        .map(|candidate| {
            (
                candidate.score,
                candidate.agent_id,
                candidate.need_good,
                candidate.max_need,
                candidate.friend_slot,
                candidate.friend_id,
                candidate.offer_good,
                candidate.reciprocal_slot,
                candidate.max_exchange,
                candidate.switch_average,
                candidate.need_transparency,
                candidate.receiving_transparency,
            )
        })
        .collect())
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn find_best_exchange(
    goods: usize,
    need_good: usize,
    initial_transparency: f32,
    elastic_need: PyReadonlyArray1<'_, f32>,
    candidate_offer_goods: PyReadonlyArray1<'_, i32>,
    friend_ids: PyReadonlyArray1<'_, i32>,
    reciprocal_slots: PyReadonlyArray1<'_, i32>,
    my_stock: PyReadonlyArray1<'_, f32>,
    my_sales_price: PyReadonlyArray1<'_, f32>,
    my_purchase_price: PyReadonlyArray1<'_, f32>,
    my_role: PyReadonlyArray1<'_, i32>,
    my_transparency: PyReadonlyArray2<'_, f32>,
    my_needs_level: f32,
    stock: PyReadonlyArray2<'_, f32>,
    role: PyReadonlyArray2<'_, i32>,
    stock_limit: PyReadonlyArray2<'_, f32>,
    purchase_price: PyReadonlyArray2<'_, f32>,
    sales_price: PyReadonlyArray2<'_, f32>,
    needs_level: PyReadonlyArray1<'_, f32>,
    transparency: PyReadonlyArray3<'_, f32>,
) -> PyResult<Option<(f32, i32, i32, i32)>> {
    let _ = my_stock;
    let _ = my_needs_level;
    let candidate = search_best_exchange_internal(
        goods,
        need_good,
        initial_transparency,
        elastic_need.as_array(),
        candidate_offer_goods.as_array(),
        friend_ids.as_array(),
        reciprocal_slots.as_array(),
        my_sales_price.as_array(),
        my_purchase_price.as_array(),
        my_role.as_array(),
        my_transparency.as_array(),
        stock.as_array(),
        role.as_array(),
        stock_limit.as_array(),
        purchase_price.as_array(),
        sales_price.as_array(),
        needs_level.as_array(),
        transparency.as_array(),
    );
    Ok(candidate.map(|item| {
        (
            item.score,
            item.friend_slot,
            item.friend_id,
            item.offer_good,
        )
    }))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn plan_best_exchange(
    goods: usize,
    need_good: usize,
    initial_transparency: f64,
    elastic_need: PyReadonlyArray1<'_, f32>,
    candidate_offer_goods: PyReadonlyArray1<'_, i32>,
    friend_ids: PyReadonlyArray1<'_, i32>,
    reciprocal_slots: PyReadonlyArray1<'_, i32>,
    my_stock: PyReadonlyArray1<'_, f32>,
    my_sales_price: PyReadonlyArray1<'_, f32>,
    my_purchase_price: PyReadonlyArray1<'_, f32>,
    my_role: PyReadonlyArray1<'_, i32>,
    my_transparency: PyReadonlyArray2<'_, f32>,
    my_needs_level: f32,
    stock: PyReadonlyArray2<'_, f32>,
    role: PyReadonlyArray2<'_, i32>,
    stock_limit: PyReadonlyArray2<'_, f32>,
    purchase_price: PyReadonlyArray2<'_, f32>,
    sales_price: PyReadonlyArray2<'_, f32>,
    needs_level: PyReadonlyArray1<'_, f32>,
    transparency: PyReadonlyArray3<'_, f32>,
    max_need: f64,
    min_trade_quantity: f64,
    trade_rounding_buffer: f64,
) -> PyResult<Option<(i32, f32, i32, i32, i32, i32, f64, f64, f64, f64)>> {
    if need_good >= goods {
        return Ok(None);
    }

    let elastic_need = elastic_need.as_array();
    let candidate_offer_goods = candidate_offer_goods.as_array();
    let friend_ids = friend_ids.as_array();
    let reciprocal_slots = reciprocal_slots.as_array();
    let my_stock = my_stock.as_array();
    let my_sales_price = my_sales_price.as_array();
    let my_purchase_price = my_purchase_price.as_array();
    let my_role = my_role.as_array();
    let my_transparency = my_transparency.as_array();
    let stock = stock.as_array();
    let role = role.as_array();
    let stock_limit = stock_limit.as_array();
    let purchase_price = purchase_price.as_array();
    let sales_price = sales_price.as_array();
    let needs_level = needs_level.as_array();
    let transparency = transparency.as_array();

    let Some(candidate) = search_best_exchange_internal(
        goods,
        need_good,
        initial_transparency as f32,
        elastic_need,
        candidate_offer_goods,
        friend_ids,
        reciprocal_slots,
        my_sales_price,
        my_purchase_price,
        my_role,
        my_transparency,
        stock,
        role,
        stock_limit,
        purchase_price,
        sales_price,
        needs_level,
        transparency,
    ) else {
        return Ok(None);
    };

    let fid = candidate.friend_id as usize;
    let offer_good = candidate.offer_good as usize;
    let need_transparency = my_transparency[[candidate.friend_slot as usize, need_good]] as f64;
    let receiving_transparency = if candidate.reciprocal_slot >= 0 {
        transparency[[fid, candidate.reciprocal_slot as usize, offer_good]] as f64
    } else {
        initial_transparency
    };
    let my_need_purchase_price = my_purchase_price[need_good] as f64;
    let my_offer_sales_price = my_sales_price[offer_good] as f64;
    let friend_need_sales_price = sales_price[[fid, need_good]] as f64;
    let friend_offer_purchase_price = purchase_price[[fid, offer_good]] as f64;

    let switch_average = ((friend_need_sales_price
        / (friend_offer_purchase_price * need_transparency).max(EPSILON as f64))
        + ((my_need_purchase_price * receiving_transparency)
            / my_offer_sales_price.max(EPSILON as f64)))
        / 2.0;

    let friend_needs_level = needs_level[fid] as f64;
    let mut max_exchange = (((my_stock[offer_good] as f64)
        - ((elastic_need[offer_good] as f64) * (my_needs_level as f64)))
        * receiving_transparency)
        / switch_average.max(EPSILON as f64);
    let reason_code = if max_exchange <= min_trade_quantity {
        PLAN_OFFER_SURPLUS_BELOW_MIN
    } else {
        max_exchange = max_exchange.min(max_need);
        let friend_supply = ((stock[[fid, need_good]] as f64)
            - (friend_needs_level * (elastic_need[need_good] as f64)))
            * need_transparency;
        max_exchange = max_exchange.min(friend_supply);
        if max_exchange <= min_trade_quantity {
            PLAN_FRIEND_SUPPLY_BELOW_MIN
        } else if role[[fid, offer_good]] == ROLE_RETAILER {
            let stock_capacity = (stock_limit[[fid, offer_good]] - stock[[fid, offer_good]]) as f64;
            max_exchange = max_exchange.min(stock_capacity / switch_average.max(EPSILON as f64));
            if max_exchange <= min_trade_quantity {
                PLAN_PARTNER_CAPACITY_BELOW_MIN
            } else {
                max_exchange = (max_exchange - trade_rounding_buffer) as f32 as f64;
                if max_exchange < min_trade_quantity {
                    PLAN_ROUNDING_BUFFER_BELOW_MIN
                } else {
                    PLAN_OK
                }
            }
        } else {
            let immediate_need = (friend_needs_level * (elastic_need[offer_good] as f64))
                - (stock[[fid, offer_good]] as f64);
            max_exchange = max_exchange.min(immediate_need / switch_average.max(EPSILON as f64));
            if max_exchange <= min_trade_quantity {
                PLAN_PARTNER_NEED_BELOW_MIN
            } else {
                max_exchange = (max_exchange - trade_rounding_buffer) as f32 as f64;
                if max_exchange < min_trade_quantity {
                    PLAN_ROUNDING_BUFFER_BELOW_MIN
                } else {
                    PLAN_OK
                }
            }
        }
    };

    Ok(Some((
        reason_code,
        candidate.score,
        candidate.friend_slot,
        candidate.friend_id,
        candidate.offer_good,
        candidate.reciprocal_slot,
        max_exchange,
        switch_average,
        need_transparency,
        receiving_transparency,
    )))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn end_agent_period(
    agent_id: usize,
    cycle: usize,
    goods: usize,
    acquaintances: usize,
    history: i32,
    initial_efficiency: f64,
    gifted_efficiency_floor: f64,
    initial_transparency: f64,
    stock_limit_multiplier: f64,
    activity_discount: f64,
    spoilage_rate: f64,
    storage_spoilage_rates: PyReadonlyArray1<'_, f32>,
    storage_target_multipliers: PyReadonlyArray1<'_, f32>,
    stock_spoil_threshold: f64,
    price_reduction: f64,
    price_hike: f64,
    price_leap: f64,
    min_trade_quantity: f64,
    max_stocklimit_decrease: f64,
    max_stocklimit_increase: f64,
    max_efficiency_downgrade: f64,
    max_efficiency_upgrade: f64,
    base_need: PyReadonlyArray2<'_, f32>,
    mut stock: PyReadwriteArray2<'_, f32>,
    mut stock_limit: PyReadwriteArray2<'_, f32>,
    mut previous_stock_limit: PyReadwriteArray2<'_, f32>,
    mut efficiency: PyReadwriteArray2<'_, f32>,
    mut learned_efficiency: PyReadwriteArray2<'_, f32>,
    mut recent_production: PyReadwriteArray2<'_, f32>,
    mut recent_sales: PyReadwriteArray2<'_, f32>,
    mut recent_purchases: PyReadwriteArray2<'_, f32>,
    mut recent_inventory_inflow: PyReadwriteArray2<'_, f32>,
    mut recent_purchase_value: PyReadwriteArray2<'_, f32>,
    mut recent_sales_value: PyReadwriteArray2<'_, f32>,
    mut recent_inventory_inflow_value: PyReadwriteArray2<'_, f32>,
    mut produced_this_period: PyReadwriteArray2<'_, f32>,
    mut produced_last_period: PyReadwriteArray2<'_, f32>,
    mut sold_this_period: PyReadwriteArray2<'_, f32>,
    mut sold_last_period: PyReadwriteArray2<'_, f32>,
    mut purchased_this_period: PyReadwriteArray2<'_, f32>,
    mut purchased_last_period: PyReadwriteArray2<'_, f32>,
    mut purchase_times: PyReadwriteArray2<'_, i32>,
    mut sales_times: PyReadwriteArray2<'_, i32>,
    mut sum_period_purchase_value: PyReadwriteArray2<'_, f32>,
    mut sum_period_sales_value: PyReadwriteArray2<'_, f32>,
    mut spoilage: PyReadwriteArray2<'_, f32>,
    mut periodic_spoilage: PyReadwriteArray1<'_, f32>,
    talent_mask: PyReadonlyArray2<'_, f32>,
    mut role: PyReadwriteArray2<'_, i32>,
    mut purchase_price: PyReadwriteArray2<'_, f32>,
    mut sales_price: PyReadwriteArray2<'_, f32>,
    mut friend_activity: PyReadwriteArray2<'_, f32>,
    mut friend_purchased: PyReadwriteArray3<'_, f32>,
    mut friend_sold: PyReadwriteArray3<'_, f32>,
    friend_id: PyReadonlyArray2<'_, i32>,
    mut reputation_product_experience: PyReadwriteArray2<'_, f32>,
    mut reputation_seller_activity: PyReadwriteArray2<'_, f32>,
    mut reputation_seller_breadth: PyReadwriteArray2<'_, f32>,
    mut transparency: PyReadwriteArray3<'_, f32>,
    needs_level: PyReadonlyArray1<'_, f32>,
    market_elastic_need: PyReadonlyArray1<'_, f32>,
    mut market_periodic_spoilage: PyReadwriteArray1<'_, f32>,
    use_value_price_floor_fraction: f64,
    transparency_recent_count: bool,
    endogenous_standardization_strength: f64,
    endogenous_standardization_need_power: f64,
    legacy_price_floor: Option<f64>,
) -> PyResult<()> {
    let epsilon64 = EPSILON as f64;
    let base_need = base_need.as_array();
    let mut stock = stock.as_array_mut();
    let mut stock_limit = stock_limit.as_array_mut();
    let mut previous_stock_limit = previous_stock_limit.as_array_mut();
    let mut efficiency = efficiency.as_array_mut();
    let mut learned_efficiency = learned_efficiency.as_array_mut();
    let mut recent_production = recent_production.as_array_mut();
    let mut recent_sales = recent_sales.as_array_mut();
    let mut recent_purchases = recent_purchases.as_array_mut();
    let mut recent_inventory_inflow = recent_inventory_inflow.as_array_mut();
    let mut recent_purchase_value = recent_purchase_value.as_array_mut();
    let mut recent_sales_value = recent_sales_value.as_array_mut();
    let mut recent_inventory_inflow_value = recent_inventory_inflow_value.as_array_mut();
    let produced_this_period = produced_this_period.as_array_mut();
    let mut produced_last_period = produced_last_period.as_array_mut();
    let sold_this_period = sold_this_period.as_array_mut();
    let mut sold_last_period = sold_last_period.as_array_mut();
    let purchased_this_period = purchased_this_period.as_array_mut();
    let mut purchased_last_period = purchased_last_period.as_array_mut();
    let mut purchase_times = purchase_times.as_array_mut();
    let mut sales_times = sales_times.as_array_mut();
    let mut sum_period_purchase_value = sum_period_purchase_value.as_array_mut();
    let mut sum_period_sales_value = sum_period_sales_value.as_array_mut();
    let mut spoilage = spoilage.as_array_mut();
    let mut periodic_spoilage = periodic_spoilage.as_array_mut();
    let talent_mask = talent_mask.as_array();
    let mut role = role.as_array_mut();
    let mut purchase_price = purchase_price.as_array_mut();
    let mut sales_price = sales_price.as_array_mut();
    let mut friend_activity = friend_activity.as_array_mut();
    let mut friend_purchased = friend_purchased.as_array_mut();
    let mut friend_sold = friend_sold.as_array_mut();
    let friend_id = friend_id.as_array();
    let mut reputation_product_experience = reputation_product_experience.as_array_mut();
    let mut reputation_seller_activity = reputation_seller_activity.as_array_mut();
    let mut reputation_seller_breadth = reputation_seller_breadth.as_array_mut();
    let mut transparency = transparency.as_array_mut();
    let needs_level = needs_level.as_array();
    let market_elastic_need = market_elastic_need.as_array();
    let mut market_periodic_spoilage = market_periodic_spoilage.as_array_mut();
    let storage_spoilage_rates = storage_spoilage_rates.as_array().to_vec();
    let storage_target_multipliers = storage_target_multipliers.as_array().to_vec();

    periodic_spoilage[agent_id] = 0.0;
    let mut mean_base_need = 0.0_f64;
    for good_id in 0..goods {
        mean_base_need += base_need[[agent_id, good_id]] as f64;
    }
    mean_base_need = (mean_base_need / (goods.max(1) as f64)).max(epsilon64);

    for good_id in 0..goods {
        let effective_need = effective_need_value(
            base_need,
            market_elastic_need,
            needs_level,
            agent_id,
            good_id,
        ) as f64;
        let storage_target_multiplier =
            vector_value_or_default(&storage_target_multipliers, good_id, 1.0).max(0.0);
        let spoilage_rate_for_good =
            vector_value_or_default(&storage_spoilage_rates, good_id, spoilage_rate)
                .clamp(0.0, 1.0);
        let own_stock_days_target =
            stock_limit_multiplier * storage_target_multiplier * effective_need;
        let target_stock_limit = own_stock_days_target + (recent_sales[[agent_id, good_id]] as f64);
        let lower_limit =
            max_stocklimit_decrease * (previous_stock_limit[[agent_id, good_id]] as f64);
        let upper_limit =
            max_stocklimit_increase * (previous_stock_limit[[agent_id, good_id]] as f64);
        let updated_stock_limit = target_stock_limit.clamp(lower_limit, upper_limit) as f32;
        stock_limit[[agent_id, good_id]] = updated_stock_limit;
        previous_stock_limit[[agent_id, good_id]] = updated_stock_limit;

        if talent_mask[[agent_id, good_id]] > 0.0 {
            let previous_efficiency = efficiency[[agent_id, good_id]] as f64;
            let mut learned = (((recent_production[[agent_id, good_id]] as f64) + 1.0)
                / (((history as f64) * (base_need[[agent_id, good_id]] as f64)).max(epsilon64)))
            .max(epsilon64)
            .sqrt();
            learned = learned.max(gifted_efficiency_floor);
            learned = learned.clamp(
                previous_efficiency * max_efficiency_downgrade,
                previous_efficiency * max_efficiency_upgrade,
            );
            learned = learned.max(gifted_efficiency_floor);
            learned_efficiency[[agent_id, good_id]] = learned as f32;
            efficiency[[agent_id, good_id]] = learned as f32;
        } else {
            learned_efficiency[[agent_id, good_id]] = initial_efficiency as f32;
            efficiency[[agent_id, good_id]] = initial_efficiency as f32;
        }

        let recent_produced = recent_production[[agent_id, good_id]] as f64;
        let recent_purchased_value = recent_purchases[[agent_id, good_id]] as f64;
        let recent_sold = recent_sales[[agent_id, good_id]] as f64;
        let mut role_value = ROLE_CONSUMER;
        if recent_produced > recent_purchased_value
            && recent_sold > ((recent_produced + recent_purchased_value) / 2.0)
        {
            role_value = ROLE_PRODUCER;
        } else if recent_produced < recent_purchased_value
            && recent_sold > ((recent_produced + recent_purchased_value) / 2.0)
        {
            role_value = ROLE_RETAILER;
        }
        role[[agent_id, good_id]] = role_value;

        let production_cost = 1.0_f64 / (efficiency[[agent_id, good_id]] as f64).max(epsilon64);
        let surplus = stock[[agent_id, good_id]] as f64;
        let elastic_need = effective_need;
        let stock_limit_value = stock_limit[[agent_id, good_id]] as f64;
        let mut price_floor = 0.0_f64;
        if use_value_price_floor_fraction > 0.0 {
            let visible_need = effective_need * (history as f64);
            let visible_capacity = visible_need
                .max(stock_limit_value)
                .max(min_trade_quantity.max(epsilon64));
            let survival_fraction = (1.0 - spoilage_rate_for_good)
                .powi(history.max(1))
                .max(epsilon64);
            let spoilage_adjusted_capacity = visible_capacity / survival_fraction;
            let stock_value = surplus.max(0.0);
            let inventory_factor = if stock_value > spoilage_adjusted_capacity {
                spoilage_adjusted_capacity / stock_value.max(epsilon64)
            } else {
                1.0
            };
            price_floor =
                (production_cost * use_value_price_floor_fraction * inventory_factor).max(0.0);
        }
        if let Some(floor) = legacy_price_floor {
            price_floor = price_floor.max(floor);
        }
        let scarcity_case = i32::from(surplus > elastic_need)
            + i32::from(surplus > (stock_limit_value + elastic_need));

        let mut purchase_price_value = purchase_price[[agent_id, good_id]] as f64;
        if scarcity_case == 0 {
            if role_value == ROLE_CONSUMER {
                if recent_purchases[[agent_id, good_id]]
                    < (recent_production[[agent_id, good_id]] + 1.0)
                {
                    purchase_price_value = production_cost;
                } else if purchase_times[[agent_id, good_id]] == 0
                    && purchase_price[[agent_id, good_id]] < production_cost as f32
                {
                    purchase_price_value =
                        mul_assign_like_numpy_float32(purchase_price_value, price_leap);
                }
            } else if role_value == ROLE_RETAILER {
                let purchased = purchased_this_period[[agent_id, good_id]] as f64;
                let sold = sold_this_period[[agent_id, good_id]] as f64;
                let tolerance = min_trade_quantity.max(EPSILON as f64);
                let sell_through = sold > 0.0 && sold + tolerance >= purchased;
                let has_room_for_hike = purchase_price_value * (price_hike as f64)
                    < sales_price[[agent_id, good_id]] as f64;
                if sell_through && has_room_for_hike {
                    purchase_price_value =
                        mul_assign_like_numpy_float32(purchase_price_value, price_hike);
                } else if purchased > sold + tolerance {
                    purchase_price_value =
                        mul_assign_like_numpy_float32(purchase_price_value, price_reduction);
                }
            }
        } else if scarcity_case == 1 {
            if role_value == ROLE_RETAILER {
                if purchase_times[[agent_id, good_id]] > 1
                    && purchased_this_period[[agent_id, good_id]]
                        > (stock_limit[[agent_id, good_id]] / 2.0)
                {
                    purchase_price_value = ((sum_period_purchase_value[[agent_id, good_id]]
                        + ((history as f32) * purchase_price[[agent_id, good_id]]))
                        / ((purchase_times[[agent_id, good_id]] + history) as f32))
                        as f64;
                }
                if purchase_price_value > sales_price[[agent_id, good_id]] as f64 {
                    purchase_price_value = mul_assign_like_numpy_float32(
                        sales_price[[agent_id, good_id]] as f64,
                        price_reduction,
                    );
                }
                let purchased = purchased_this_period[[agent_id, good_id]] as f64;
                let sold = sold_this_period[[agent_id, good_id]] as f64;
                if purchased > sold + min_trade_quantity.max(EPSILON as f64) {
                    purchase_price_value =
                        mul_assign_like_numpy_float32(purchase_price_value, price_reduction);
                }
            } else if role_value == ROLE_PRODUCER
                && purchased_this_period[[agent_id, good_id]]
                    > produced_this_period[[agent_id, good_id]]
            {
                purchase_price_value =
                    mul_assign_like_numpy_float32(purchase_price_value, price_reduction);
            }
        } else if role_value == ROLE_CONSUMER {
            purchase_price_value =
                mul_assign_like_numpy_float32(purchase_price_value, price_reduction);
        } else if (role_value == ROLE_RETAILER || role_value == ROLE_PRODUCER)
            && purchase_times[[agent_id, good_id]] > 0
        {
            purchase_price_value =
                mul_assign_like_numpy_float32(purchase_price_value, price_reduction);
        }
        if price_floor > 0.0 {
            purchase_price_value = purchase_price_value.max(price_floor);
            let sales_floor = if role_value == ROLE_RETAILER {
                price_floor / (price_reduction as f64).max(epsilon64)
            } else {
                price_floor
            };
            if (sales_price[[agent_id, good_id]] as f64) < sales_floor {
                sales_price[[agent_id, good_id]] = sales_floor as f32;
            }
        }
        if role_value == ROLE_RETAILER
            && purchase_price_value as f32 >= sales_price[[agent_id, good_id]]
        {
            let discounted_purchase = mul_assign_like_numpy_float32(
                sales_price[[agent_id, good_id]] as f64,
                price_reduction,
            );
            if discounted_purchase >= price_floor {
                purchase_price_value = discounted_purchase;
            } else {
                purchase_price_value = price_floor;
                let sales_floor = price_floor / (price_reduction as f64).max(epsilon64);
                if (sales_price[[agent_id, good_id]] as f64) < sales_floor {
                    sales_price[[agent_id, good_id]] = sales_floor as f32;
                }
            }
        }
        purchase_price[[agent_id, good_id]] = purchase_price_value as f32;

        let mut sales_price_value = sales_price[[agent_id, good_id]] as f64;
        let previous_sales_price = sales_price_value;
        if scarcity_case == 0 {
            if role_value == ROLE_CONSUMER {
                let target = production_cost.min(purchase_price[[agent_id, good_id]] as f64);
                if sales_price_value < target {
                    sales_price_value = price_hike * target;
                }
            } else if role_value == ROLE_RETAILER {
                let purchased = purchased_this_period[[agent_id, good_id]] as f64;
                let sold = sold_this_period[[agent_id, good_id]] as f64;
                let tolerance = min_trade_quantity.max(EPSILON as f64);
                let sell_through = sold > 0.0 && sold + tolerance >= purchased;
                if sales_times[[agent_id, good_id]] > 1 && sell_through {
                    let blended_price = ((sum_period_sales_value[[agent_id, good_id]]
                        + sales_price[[agent_id, good_id]])
                        / ((sales_times[[agent_id, good_id]] + 1) as f32))
                        as f64;
                    sales_price_value = blended_price.min(price_leap * previous_sales_price);
                }
                if sales_price_value < purchase_price[[agent_id, good_id]] as f64 {
                    sales_price_value = purchase_price[[agent_id, good_id]] as f64;
                }
                if sales_times[[agent_id, good_id]] == 0 && surplus > tolerance {
                    sales_price_value =
                        mul_assign_like_numpy_float32(sales_price_value, price_reduction);
                }
            } else if role_value == ROLE_PRODUCER && sales_price_value < production_cost {
                sales_price_value = price_hike * production_cost;
            }
        } else if scarcity_case == 1 {
            if role_value == ROLE_CONSUMER {
                sales_price_value = production_cost.max(purchase_price[[agent_id, good_id]] as f64);
                if surplus > (stock_limit_value / 2.0) {
                    sales_price_value =
                        ((purchase_price[[agent_id, good_id]] as f64) * 2.0).min(production_cost);
                }
            } else if role_value == ROLE_RETAILER {
                if sold_this_period[[agent_id, good_id]] < elastic_need as f32 {
                    sales_price_value =
                        mul_assign_like_numpy_float32(sales_price_value, price_reduction);
                }
            } else if role_value == ROLE_PRODUCER {
                if sold_this_period[[agent_id, good_id]] < elastic_need as f32 {
                    sales_price_value = production_cost;
                } else if sales_price_value < production_cost {
                    sales_price_value = price_hike * production_cost;
                }
            }
        } else if role_value == ROLE_CONSUMER {
            sales_price_value = mul_assign_like_numpy_float32(sales_price_value, price_reduction);
        } else if role_value == ROLE_RETAILER {
            if sold_this_period[[agent_id, good_id]] < elastic_need as f32 {
                if sales_price_value > purchase_price[[agent_id, good_id]] as f64 {
                    sales_price_value = purchase_price[[agent_id, good_id]] as f64;
                } else {
                    sales_price_value =
                        mul_assign_like_numpy_float32(sales_price_value, price_reduction);
                }
            }
        } else if role_value == ROLE_PRODUCER {
            if sold_this_period[[agent_id, good_id]] < elastic_need as f32 {
                if sold_this_period[[agent_id, good_id]] <= min_trade_quantity as f32 {
                    if sales_price_value > production_cost {
                        sales_price_value = production_cost;
                    } else {
                        sales_price_value =
                            mul_assign_like_numpy_float32(sales_price_value, price_reduction);
                    }
                } else {
                    sales_price_value =
                        mul_assign_like_numpy_float32(sales_price_value, price_reduction);
                }
            }
        }
        if price_floor > 0.0 {
            let sales_floor = if role_value == ROLE_RETAILER {
                price_floor / (price_reduction as f64).max(epsilon64)
            } else {
                price_floor
            };
            sales_price_value = sales_price_value.max(sales_floor);
        }
        // A tiny positive f64 spread can disappear when publishing f32 quotes.
        if role_value == ROLE_RETAILER
            && purchase_price[[agent_id, good_id]] >= sales_price_value as f32
        {
            let discounted_purchase =
                mul_assign_like_numpy_float32(sales_price_value, price_reduction);
            if discounted_purchase >= price_floor {
                purchase_price[[agent_id, good_id]] = discounted_purchase as f32;
            } else {
                purchase_price[[agent_id, good_id]] = price_floor as f32;
                sales_price_value =
                    sales_price_value.max(price_floor / (price_reduction as f64).max(epsilon64));
            }
        }
        sales_price[[agent_id, good_id]] = sales_price_value as f32;

        spoilage[[agent_id, good_id]] = 0.0;
        if (stock[[agent_id, good_id]] as f64) > own_stock_days_target {
            if (stock[[agent_id, good_id]] as f64)
                > (stock_spoil_threshold * (stock_limit[[agent_id, good_id]] as f64))
            {
                if stock[[agent_id, good_id]] > stock_limit[[agent_id, good_id]] {
                    let spoiled = ((stock[[agent_id, good_id]] as f64)
                        - (stock_limit[[agent_id, good_id]] as f64))
                        * spoilage_rate_for_good;
                    spoilage[[agent_id, good_id]] = spoiled as f32;
                    stock[[agent_id, good_id]] -= spoiled as f32;
                    periodic_spoilage[agent_id] += spoiled as f32;
                    market_periodic_spoilage[good_id] += spoiled as f32;
                }
            }
        }

        recent_production[[agent_id, good_id]] *= activity_discount as f32;
        recent_sales[[agent_id, good_id]] *= activity_discount as f32;
        recent_purchases[[agent_id, good_id]] *= activity_discount as f32;
        recent_inventory_inflow[[agent_id, good_id]] *= activity_discount as f32;
        recent_purchase_value[[agent_id, good_id]] *= activity_discount as f32;
        recent_sales_value[[agent_id, good_id]] *= activity_discount as f32;
        recent_inventory_inflow_value[[agent_id, good_id]] *= activity_discount as f32;
        purchase_times[[agent_id, good_id]] = 0;
        sales_times[[agent_id, good_id]] = 0;
        sum_period_purchase_value[[agent_id, good_id]] = 0.0;
        sum_period_sales_value[[agent_id, good_id]] = 0.0;
        produced_last_period[[agent_id, good_id]] = produced_this_period[[agent_id, good_id]];
        sold_last_period[[agent_id, good_id]] = sold_this_period[[agent_id, good_id]];
        purchased_last_period[[agent_id, good_id]] = purchased_this_period[[agent_id, good_id]];
    }

    for friend_slot in 0..acquaintances {
        for good_id in 0..goods {
            let mut transparency_value = initial_transparency;
            let transactions = friend_activity[[agent_id, friend_slot]] as f64;
            if transactions > 0.0 {
                transparency_value += ((1.0 - transparency_value) * 0.7)
                    * (transactions / (transactions + goods as f64));
            }
            if transparency_recent_count {
                let product_transactions = (friend_purchased[[agent_id, friend_slot, good_id]]
                    + friend_sold[[agent_id, friend_slot, good_id]])
                    as f64;
                let product_scale = history.max(1) as f64;
                transparency_value += ((1.0 - transparency_value) * 0.7)
                    * (product_transactions
                        / (product_transactions + product_scale).max(epsilon64));
            } else {
                let original_need = (base_need[[agent_id, good_id]] as f64).max(epsilon64);
                let purchased = friend_purchased[[agent_id, friend_slot, good_id]] as f64;
                let purchased_need_multiples =
                    purchased / (original_need * (cycle + 1) as f64).max(epsilon64);
                transparency_value += ((1.0 - transparency_value) * 0.7)
                    * ((10.0 * purchased_need_multiples)
                        / ((10.0 * purchased_need_multiples) + 1.0).max(epsilon64));
                let recent_purchased_value = recent_purchases[[agent_id, good_id]] as f64;
                let recent_need_multiples =
                    recent_purchased_value / (original_need * history.max(1) as f64).max(epsilon64);
                transparency_value += ((1.0 - transparency_value) * 0.7)
                    * (recent_need_multiples / (recent_need_multiples + 1.0).max(epsilon64));
            }
            if endogenous_standardization_strength > 0.0 {
                let direct_friend_id = friend_id[[agent_id, friend_slot]];
                if direct_friend_id >= 0 {
                    let direct_friend_id = direct_friend_id as usize;
                    let base_need_value = (base_need[[agent_id, good_id]] as f64).max(epsilon64);
                    let need_scale = endogenous_standardization_need_scale(
                        base_need_value,
                        mean_base_need,
                        history,
                        endogenous_standardization_need_power,
                    );
                    let signal = endogenous_standardization_signal(
                        reputation_product_experience[[direct_friend_id, good_id]] as f64,
                        reputation_seller_activity[[direct_friend_id, good_id]] as f64,
                        reputation_seller_breadth[[direct_friend_id, good_id]] as f64,
                        need_scale,
                    );
                    transparency_value +=
                        ((1.0 - transparency_value) * endogenous_standardization_strength) * signal;
                }
            }
            if talent_mask[[agent_id, good_id]] > 0.0 {
                transparency_value += (1.0 - transparency_value) * 0.5;
            }
            transparency[[agent_id, friend_slot, good_id]] = transparency_value.min(1.0) as f32;
        }
        if transparency_recent_count {
            friend_activity[[agent_id, friend_slot]] *= activity_discount as f32;
            for good_id in 0..goods {
                friend_purchased[[agent_id, friend_slot, good_id]] *= activity_discount as f32;
                friend_sold[[agent_id, friend_slot, good_id]] *= activity_discount as f32;
            }
        } else if friend_activity[[agent_id, friend_slot]] > 1.0 {
            friend_activity[[agent_id, friend_slot]] *= 0.9;
        }
    }

    if endogenous_standardization_strength > 0.0 {
        refresh_reputation_signals_internal(
            agent_id,
            goods,
            acquaintances,
            friend_id,
            friend_purchased.view(),
            friend_sold.view(),
            reputation_product_experience.view_mut(),
            reputation_seller_activity.view_mut(),
            reputation_seller_breadth.view_mut(),
        );
    }

    Ok(())
}

#[derive(Default)]
struct NativeStageTotals {
    cycle_need_total: f64,
    production_total: f64,
    surplus_output_total: f64,
    stock_consumption_total: f64,
    leisure_extra_need_total: f64,
}

#[derive(Default)]
struct BasketProfile {
    phase_ns: [u128; 5],
    opening_select_ns: u128,
    market_index_ns: u128,
    quote_pack_ns: u128,
    live_prepare_ns: u128,
    live_select_ns: u128,
    live_select_calls: u64,
    inventory_row_refreshes: usize,
    inventory_plan_refreshes: usize,
    sessions: u64,
    active_sessions: u64,
    attempts: u64,
    proposed: u64,
    accepted: u64,
    static_builds: u64,
    static_index_builds: u64,
    static_index_reuses: u64,
    first_valid_calls: u64,
    full_plan_calls: u64,
    max_need_calls: u64,
    specific_plan_calls: u64,
    reciprocal_scan_ns: u128,
    static_build_ns: u128,
    static_index_ns: u128,
    first_valid_ns: u128,
    full_plan_ns: u128,
    max_need_ns: u128,
    specific_plan_ns: u128,
    execute_ns: u128,
    score_prepare_ns: u128,
    score_validate_ns: u128,
}

impl BasketProfile {
    fn from_env() -> Option<Self> {
        match std::env::var("EM_PROFILE_BASKET") {
            Ok(value) if value != "0" && !value.eq_ignore_ascii_case("false") => {
                Some(Self::default())
            }
            _ => None,
        }
    }

    fn ms(ns: u128) -> f64 {
        ns as f64 / 1_000_000.0
    }

    fn print(&self, cycle: usize, population: usize, goods: usize, acquaintances: usize) {
        eprintln!(
            concat!(
                "EM_PROFILE_BASKET cycle={} population={} goods={} acquaintances={} ",
                "sessions={} active_sessions={} attempts={} proposed={} accepted={} ",
                "static_builds={} static_index_builds={} static_index_reuses={} first_valid_calls={} ",
                "full_plan_calls={} max_need_calls={} specific_plan_calls={} ",
                "reciprocal_ms={:.3} static_build_ms={:.3} static_index_ms={:.3} ",
                "first_valid_ms={:.3} full_plan_ms={:.3} max_need_ms={:.3} ",
                "specific_plan_ms={:.3} execute_ms={:.3} ",
                "score_prepare_ms={:.3} score_validate_ms={:.3} ",
                "inventory_row_refreshes={} inventory_plan_refreshes={} ",
                "live_prepare_ms={:.3} live_select_ms={:.3} live_select_calls={} ",
                "prepare_ms={:.3} consumption_ms={:.3} production_ms={:.3} ",
                "inventory_ms={:.3} closing_ms={:.3} opening_select_ms={:.3} ",
                "market_index_ms={:.3} quote_pack_ms={:.3}"
            ),
            cycle,
            population,
            goods,
            acquaintances,
            self.sessions,
            self.active_sessions,
            self.attempts,
            self.proposed,
            self.accepted,
            self.static_builds,
            self.static_index_builds,
            self.static_index_reuses,
            self.first_valid_calls,
            self.full_plan_calls,
            self.max_need_calls,
            self.specific_plan_calls,
            Self::ms(self.reciprocal_scan_ns),
            Self::ms(self.static_build_ns),
            Self::ms(self.static_index_ns),
            Self::ms(self.first_valid_ns),
            Self::ms(self.full_plan_ns),
            Self::ms(self.max_need_ns),
            Self::ms(self.specific_plan_ns),
            Self::ms(self.execute_ns),
            Self::ms(self.score_prepare_ns),
            Self::ms(self.score_validate_ns),
            self.inventory_row_refreshes,
            self.inventory_plan_refreshes,
            Self::ms(self.live_prepare_ns),
            Self::ms(self.live_select_ns),
            self.live_select_calls,
            Self::ms(self.phase_ns[0]),
            Self::ms(self.phase_ns[1]),
            Self::ms(self.phase_ns[2]),
            Self::ms(self.phase_ns[3]),
            Self::ms(self.phase_ns[4]),
            Self::ms(self.opening_select_ns),
            Self::ms(self.market_index_ns),
            Self::ms(self.quote_pack_ns),
        );
    }
}

fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut value = *state;
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d049bb133111eb);
    value ^ (value >> 31)
}

fn sample_new_friend_internal(
    agent_id: usize,
    population: usize,
    acquaintances: usize,
    seed: u64,
    cycle: usize,
    salt: u64,
    friend_id: ArrayView2<'_, i32>,
) -> i32 {
    if population <= 1 {
        return -1;
    }
    let mut rng_state = seed
        .wrapping_add(((cycle + 1) as u64).wrapping_mul(1_000_003))
        .wrapping_add((agent_id as u64).wrapping_mul(97))
        .wrapping_add(salt);
    let draws = acquaintances.saturating_mul(2).max(8);
    for _ in 0..draws {
        let candidate = (splitmix64_next(&mut rng_state) % (population as u64)) as usize;
        if candidate != agent_id
            && find_friend_slot_scan_internal(friend_id, agent_id, candidate as i32) < 0
        {
            return candidate as i32;
        }
    }
    for candidate in 0..population {
        if candidate != agent_id
            && find_friend_slot_scan_internal(friend_id, agent_id, candidate as i32) < 0
        {
            return candidate as i32;
        }
    }
    -1
}

#[allow(clippy::too_many_arguments)]
fn add_random_friend_internal(
    agent_id: usize,
    population: usize,
    acquaintances: usize,
    goods: usize,
    seed: u64,
    cycle: usize,
    initial_transparency: f32,
    initial_transactions: f32,
    friend_id: &mut ArrayViewMut2<'_, i32>,
    friend_activity: &mut ArrayViewMut2<'_, f32>,
    friend_purchased: &mut ArrayViewMut3<'_, f32>,
    friend_sold: &mut ArrayViewMut3<'_, f32>,
    transparency: &mut ArrayViewMut3<'_, f32>,
    audit: Option<&mut ChoiceAudit>,
) {
    let candidate = sample_new_friend_internal(
        agent_id,
        population,
        acquaintances,
        seed,
        cycle,
        17,
        friend_id.view(),
    );
    if candidate < 0 {
        return;
    }
    let new_to_peer = audit.is_some()
        && find_friend_slot_scan_internal(friend_id.view(), candidate as usize, agent_id as i32) < 0;
    let slot = ensure_friend_link_array_only(
        agent_id,
        candidate as usize,
        acquaintances,
        goods,
        initial_transparency,
        initial_transactions,
        friend_id,
        friend_activity,
        friend_purchased,
        friend_sold,
        transparency,
    );
    if let Some(audit) = audit.filter(|_| new_to_peer) {
        for g in 0..goods {
            audit.no_pay[[candidate as usize, slot as usize, g]] = 0.;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn surplus_production_internal<S: Stock>(
    agent_id: usize,
    goods: usize,
    switch_time: f32,
    stock_limit_multiplier: f32,
    price_hike: f32,
    base_need: ArrayView2<'_, f32>,
    mut stock: ArrayViewMut2<'_, S>,
    stock_limit: ArrayView2<'_, f32>,
    talent_mask: ArrayView2<'_, f32>,
    purchase_times: ArrayView2<'_, i32>,
    efficiency: ArrayView2<'_, f32>,
    sales_price: ArrayView2<'_, f32>,
    mut time_remaining: ArrayViewMut1<'_, f32>,
    mut recent_production: ArrayViewMut2<'_, f32>,
    mut produced_this_period: ArrayViewMut2<'_, f32>,
) -> f64 {
    let base_need_floor = base_need[[agent_id, 0]];
    let mut produced_total = 0.0_f64;
    while time_remaining[agent_id] >= 1.0 {
        let mut selected_good: Option<usize> = None;
        let mut selected_limit = 0.0_f32;
        let mut best_index = 0.0_f32;
        for good_id in 0..goods {
            if talent_mask[[agent_id, good_id]] <= 0.0 {
                continue;
            }
            let production_limit = (stock_limit[[agent_id, good_id]] as f64 - stock[[agent_id, good_id]].wide()) as f32;
            if production_limit <= 1.0 {
                continue;
            }
            let production_profitable = (purchase_times[[agent_id, good_id]] == 0
                && stock[[agent_id, good_id]].wide() > (stock_limit_multiplier * base_need_floor) as f64)
                || ((1.0 / efficiency[[agent_id, good_id]].max(EPSILON))
                    <= (price_hike * sales_price[[agent_id, good_id]]));
            if !production_profitable {
                continue;
            }
            let production_index = efficiency[[agent_id, good_id]]
                - (1.0 / sales_price[[agent_id, good_id]].max(EPSILON));
            if production_index >= best_index {
                best_index = production_index;
                selected_good = Some(good_id);
                selected_limit = production_limit;
            }
        }

        let Some(selected_good) = selected_good else {
            break;
        };

        let max_production = efficiency[[agent_id, selected_good]] * time_remaining[agent_id];
        let produced = max_production.min(selected_limit);
        if produced <= 0.0 {
            break;
        }
        stock[[agent_id, selected_good]] += S::from(produced);
        produced_this_period[[agent_id, selected_good]] += produced;
        recent_production[[agent_id, selected_good]] += produced;
        produced_total += produced as f64;

        if max_production < selected_limit {
            time_remaining[agent_id] = 0.0;
        } else {
            time_remaining[agent_id] -=
                switch_time + (produced / efficiency[[agent_id, selected_good]].max(EPSILON));
        }
    }
    produced_total
}

#[allow(clippy::too_many_arguments)]
fn leisure_production_internal<S: Stock>(
    agent_id: usize,
    goods: usize,
    mut stock: ArrayViewMut2<'_, S>,
    stock_limit: ArrayView2<'_, f32>,
    talent_mask: ArrayView2<'_, f32>,
    purchase_price: ArrayView2<'_, f32>,
    mut time_remaining: ArrayViewMut1<'_, f32>,
    mut recent_production: ArrayViewMut2<'_, f32>,
    mut produced_this_period: ArrayViewMut2<'_, f32>,
) -> f64 {
    let mut produced_total = 0.0_f64;
    while time_remaining[agent_id] >= 1.0 {
        let mut selected_good: Option<usize> = None;
        let mut selected_limit = 0.0_f32;
        let mut best_index = 0.0_f32;
        for good_id in 0..goods {
            if talent_mask[[agent_id, good_id]] > 0.0 {
                continue;
            }
            let production_limit = (stock_limit[[agent_id, good_id]] as f64 - stock[[agent_id, good_id]].wide()) as f32;
            if production_limit > 1.0 && purchase_price[[agent_id, good_id]] >= best_index {
                best_index = purchase_price[[agent_id, good_id]];
                selected_good = Some(good_id);
                selected_limit = production_limit;
            }
        }
        let Some(selected_good) = selected_good else {
            break;
        };

        let produced = time_remaining[agent_id].min(selected_limit);
        if produced <= 0.0 {
            break;
        }
        stock[[agent_id, selected_good]] += S::from(produced);
        produced_this_period[[agent_id, selected_good]] += produced;
        recent_production[[agent_id, selected_good]] += produced;
        produced_total += produced as f64;
        time_remaining[agent_id] -= produced;
    }
    produced_total
}

#[allow(clippy::too_many_arguments)]
fn end_agent_period_internal<S: Stock>(
    agent_id: usize,
    cycle: usize,
    goods: usize,
    acquaintances: usize,
    history: i32,
    initial_efficiency: f64,
    gifted_efficiency_floor: f64,
    initial_transparency: f64,
    stock_limit_multiplier: f64,
    activity_discount: f64,
    spoilage_rate: f64,
    storage_spoilage_rates: &[f32],
    storage_target_multipliers: &[f32],
    stock_spoil_threshold: f64,
    price_reduction: f64,
    price_hike: f64,
    price_leap: f64,
    min_trade_quantity: f64,
    max_stocklimit_decrease: f64,
    max_stocklimit_increase: f64,
    max_efficiency_downgrade: f64,
    max_efficiency_upgrade: f64,
    base_need: ArrayView2<'_, f32>,
    mut stock: ArrayViewMut2<'_, S>,
    mut stock_limit: ArrayViewMut2<'_, f32>,
    mut previous_stock_limit: ArrayViewMut2<'_, f32>,
    mut efficiency: ArrayViewMut2<'_, f32>,
    mut learned_efficiency: ArrayViewMut2<'_, f32>,
    mut recent_production: ArrayViewMut2<'_, f32>,
    mut recent_sales: ArrayViewMut2<'_, f32>,
    mut recent_purchases: ArrayViewMut2<'_, f32>,
    mut recent_inventory_inflow: ArrayViewMut2<'_, f32>,
    mut recent_purchase_value: ArrayViewMut2<'_, f32>,
    mut recent_sales_value: ArrayViewMut2<'_, f32>,
    mut recent_inventory_inflow_value: ArrayViewMut2<'_, f32>,
    produced_this_period: ArrayViewMut2<'_, f32>,
    mut produced_last_period: ArrayViewMut2<'_, f32>,
    sold_this_period: ArrayViewMut2<'_, f32>,
    mut sold_last_period: ArrayViewMut2<'_, f32>,
    purchased_this_period: ArrayViewMut2<'_, f32>,
    mut purchased_last_period: ArrayViewMut2<'_, f32>,
    mut purchase_times: ArrayViewMut2<'_, i32>,
    mut sales_times: ArrayViewMut2<'_, i32>,
    mut sum_period_purchase_value: ArrayViewMut2<'_, f32>,
    mut sum_period_sales_value: ArrayViewMut2<'_, f32>,
    mut spoilage: ArrayViewMut2<'_, f32>,
    mut periodic_spoilage: ArrayViewMut1<'_, f32>,
    talent_mask: ArrayView2<'_, f32>,
    mut role: ArrayViewMut2<'_, i32>,
    mut purchase_price: ArrayViewMut2<'_, f32>,
    mut sales_price: ArrayViewMut2<'_, f32>,
    mut friend_activity: ArrayViewMut2<'_, f32>,
    mut friend_purchased: ArrayViewMut3<'_, f32>,
    mut friend_sold: ArrayViewMut3<'_, f32>,
    friend_id: ArrayView2<'_, i32>,
    mut reputation_product_experience: ArrayViewMut2<'_, f32>,
    mut reputation_seller_activity: ArrayViewMut2<'_, f32>,
    mut reputation_seller_breadth: ArrayViewMut2<'_, f32>,
    mut transparency: ArrayViewMut3<'_, f32>,
    needs_level: ArrayView1<'_, f32>,
    market_elastic_need: ArrayView1<'_, f32>,
    mut market_periodic_spoilage: ArrayViewMut1<'_, f32>,
    use_value_price_floor_fraction: f64,
    legacy_price_floor: Option<f64>,
    transparency_recent_count: bool,
    endogenous_standardization_strength: f64,
    endogenous_standardization_need_power: f64,
    mut signals: Option<&mut signals::Signals>,
    mut personal: Option<&mut personal_prices::Memory<'_>>,
) {
    let epsilon64 = EPSILON as f64;
    periodic_spoilage[agent_id] = 0.0;
    let mut mean_base_need = 0.0_f64;
    for good_id in 0..goods {
        mean_base_need += base_need[[agent_id, good_id]] as f64;
    }
    mean_base_need = (mean_base_need / (goods.max(1) as f64)).max(epsilon64);

    for good_id in 0..goods {
        let effective_need = effective_need_value(
            base_need,
            market_elastic_need,
            needs_level,
            agent_id,
            good_id,
        ) as f64;
        let storage_target_multiplier =
            vector_value_or_default(storage_target_multipliers, good_id, 1.0).max(0.0);
        let spoilage_rate_for_good =
            vector_value_or_default(storage_spoilage_rates, good_id, spoilage_rate).clamp(0.0, 1.0);
        let own_stock_days_target =
            stock_limit_multiplier * storage_target_multiplier * effective_need;
        let target_stock_limit = own_stock_days_target + (recent_sales[[agent_id, good_id]] as f64);
        let lower_limit =
            max_stocklimit_decrease * (previous_stock_limit[[agent_id, good_id]] as f64);
        let upper_limit =
            max_stocklimit_increase * (previous_stock_limit[[agent_id, good_id]] as f64);
        let updated_stock_limit = target_stock_limit.clamp(lower_limit, upper_limit) as f32;
        stock_limit[[agent_id, good_id]] = updated_stock_limit;
        previous_stock_limit[[agent_id, good_id]] = updated_stock_limit;

        if talent_mask[[agent_id, good_id]] > 0.0 {
            let previous_efficiency = efficiency[[agent_id, good_id]] as f64;
            let mut learned = (((recent_production[[agent_id, good_id]] as f64) + 1.0)
                / (((history as f64) * (base_need[[agent_id, good_id]] as f64)).max(epsilon64)))
            .max(epsilon64)
            .sqrt();
            learned = learned.max(gifted_efficiency_floor);
            learned = learned.clamp(
                previous_efficiency * max_efficiency_downgrade,
                previous_efficiency * max_efficiency_upgrade,
            );
            learned = learned.max(gifted_efficiency_floor);
            learned_efficiency[[agent_id, good_id]] = learned as f32;
            efficiency[[agent_id, good_id]] = learned as f32;
        } else {
            learned_efficiency[[agent_id, good_id]] = initial_efficiency as f32;
            efficiency[[agent_id, good_id]] = initial_efficiency as f32;
        }

        let recent_produced = recent_production[[agent_id, good_id]] as f64;
        let recent_purchased_value = recent_purchases[[agent_id, good_id]] as f64;
        let recent_sold = recent_sales[[agent_id, good_id]] as f64;
        let mut role_value = ROLE_CONSUMER;
        if recent_produced > recent_purchased_value
            && recent_sold > ((recent_produced + recent_purchased_value) / 2.0)
        {
            role_value = ROLE_PRODUCER;
        } else if recent_produced < recent_purchased_value
            && recent_sold > ((recent_produced + recent_purchased_value) / 2.0)
        {
            role_value = ROLE_RETAILER;
        }
        let was_merchant = role[[agent_id, good_id]] == ROLE_RETAILER;
        role[[agent_id, good_id]] = role_value;

        let production_cost = 1.0_f64 / (efficiency[[agent_id, good_id]] as f64).max(epsilon64);
        let surplus = stock[[agent_id, good_id]].wide();
        let elastic_need = effective_need;
        let stock_limit_value = stock_limit[[agent_id, good_id]] as f64;
        let floor_cost = match personal.as_deref_mut() {
            Some(book) => book.replacement_cost(
                agent_id, good_id, production_cost,
                role_value == ROLE_RETAILER && (surplus > elastic_need || book.in_scarcity),
                recent_sold.max(elastic_need).max(min_trade_quantity).max(epsilon64),
                activity_discount,
            ),
            None => production_cost,
        };
        let mut price_floor = 0.0_f64;
        if use_value_price_floor_fraction > 0.0 {
            let visible_need = effective_need * (history as f64);
            let visible_capacity = visible_need
                .max(stock_limit_value)
                .max(min_trade_quantity.max(epsilon64));
            let survival_fraction = (1.0 - spoilage_rate_for_good)
                .powi(history.max(1))
                .max(epsilon64);
            let spoilage_adjusted_capacity = visible_capacity / survival_fraction;
            let stock_value = surplus.max(0.0);
            let inventory_factor = if stock_value > spoilage_adjusted_capacity {
                spoilage_adjusted_capacity / stock_value.max(epsilon64)
            } else {
                1.0
            };
            price_floor =
                (floor_cost * use_value_price_floor_fraction * inventory_factor).max(0.0);
        }
        if let Some(floor) = legacy_price_floor {
            price_floor = price_floor.max(floor);
        }
        let scarcity_case = i32::from(surplus > elastic_need)
            + i32::from(surplus > (stock_limit_value + elastic_need));

        let (sold, purchased) = match personal.as_deref_mut() {
            Some(book) => book.close(agent_id, good_id, role_value),
            None => (sold_this_period[[agent_id, good_id]] as f64,
                     purchased_this_period[[agent_id, good_id]] as f64),
        };
        let old_bid = purchase_price[[agent_id, good_id]];
        let mut purchase_price_value = old_bid as f64;
        if scarcity_case == 0 {
            if role_value == ROLE_CONSUMER {
                if recent_purchases[[agent_id, good_id]]
                    < (recent_production[[agent_id, good_id]] + 1.0)
                {
                    purchase_price_value = production_cost;
                } else if purchase_times[[agent_id, good_id]] == 0
                    && purchase_price[[agent_id, good_id]] < production_cost as f32
                {
                    purchase_price_value =
                        mul_assign_like_numpy_float32(purchase_price_value, price_leap);
                }
            } else if role_value == ROLE_RETAILER {
                let tolerance = min_trade_quantity.max(EPSILON as f64);
                let sell_through = sold > 0.0 && sold + tolerance >= purchased;
                let has_room_for_hike = purchase_price_value * (price_hike as f64)
                    < sales_price[[agent_id, good_id]] as f64;
                if sell_through && has_room_for_hike {
                    purchase_price_value =
                        mul_assign_like_numpy_float32(purchase_price_value, price_hike);
                } else if purchased > sold + tolerance {
                    purchase_price_value =
                        mul_assign_like_numpy_float32(purchase_price_value, price_reduction);
                }
            }
        } else if scarcity_case == 1 {
            if role_value == ROLE_RETAILER {
                if purchase_times[[agent_id, good_id]] > 1
                    && purchased
                        > (stock_limit[[agent_id, good_id]] / 2.0) as f64
                {
                    purchase_price_value = ((sum_period_purchase_value[[agent_id, good_id]]
                        + ((history as f32) * purchase_price[[agent_id, good_id]]))
                        / ((purchase_times[[agent_id, good_id]] + history) as f32))
                        as f64;
                }
                if purchase_price_value > sales_price[[agent_id, good_id]] as f64 {
                    purchase_price_value = mul_assign_like_numpy_float32(
                        sales_price[[agent_id, good_id]] as f64,
                        price_reduction,
                    );
                }
                if purchased > sold + min_trade_quantity.max(EPSILON as f64) {
                    purchase_price_value =
                        mul_assign_like_numpy_float32(purchase_price_value, price_reduction);
                }
            } else if role_value == ROLE_PRODUCER
                && purchased
                    > produced_this_period[[agent_id, good_id]] as f64
            {
                purchase_price_value =
                    mul_assign_like_numpy_float32(purchase_price_value, price_reduction);
            }
        } else if role_value == ROLE_CONSUMER {
            purchase_price_value =
                mul_assign_like_numpy_float32(purchase_price_value, price_reduction);
        } else if (role_value == ROLE_RETAILER || role_value == ROLE_PRODUCER)
            && purchase_times[[agent_id, good_id]] > 0
        {
            purchase_price_value =
                mul_assign_like_numpy_float32(purchase_price_value, price_reduction);
        }
        if price_floor > 0.0 {
            purchase_price_value = purchase_price_value.max(price_floor);
            let sales_floor = if role_value == ROLE_RETAILER {
                price_floor / (price_reduction as f64).max(epsilon64)
            } else {
                price_floor
            };
            if (sales_price[[agent_id, good_id]] as f64) < sales_floor {
                sales_price[[agent_id, good_id]] = sales_floor as f32;
            }
        }
        if role_value == ROLE_RETAILER
            && purchase_price_value as f32 >= sales_price[[agent_id, good_id]]
        {
            let discounted_purchase = mul_assign_like_numpy_float32(
                sales_price[[agent_id, good_id]] as f64,
                price_reduction,
            );
            if discounted_purchase >= price_floor {
                purchase_price_value = discounted_purchase;
            } else {
                purchase_price_value = price_floor;
                let sales_floor = price_floor / (price_reduction as f64).max(epsilon64);
                if (sales_price[[agent_id, good_id]] as f64) < sales_floor {
                    sales_price[[agent_id, good_id]] = sales_floor as f32;
                }
            }
        }
        purchase_price[[agent_id, good_id]] = purchase_price_value as f32;

        let mut sales_price_value = sales_price[[agent_id, good_id]] as f64;
        let previous_sales_price = sales_price_value;
        let moving_estimate = personal.as_deref_mut().and_then(|book| book.sales_estimate(
            agent_id, good_id, sum_period_sales_value[[agent_id,good_id]],
            sales_times[[agent_id,good_id]], previous_sales_price, price_leap,
        ));
        if scarcity_case == 0 {
            if role_value == ROLE_CONSUMER {
                let target = production_cost.min(purchase_price[[agent_id, good_id]] as f64);
                if sales_price_value < target {
                    sales_price_value = price_hike * target;
                }
            } else if role_value == ROLE_RETAILER {
                let tolerance = min_trade_quantity.max(EPSILON as f64);
                let sell_through = sold > 0.0 && sold + tolerance >= purchased;
                if sales_times[[agent_id, good_id]] > 1 && sell_through {
                    let blended_price = ((sum_period_sales_value[[agent_id, good_id]]
                        + sales_price[[agent_id, good_id]])
                        / ((sales_times[[agent_id, good_id]] + 1) as f32))
                        as f64;
                    sales_price_value = blended_price.min(price_leap * previous_sales_price);
                    if personal.as_ref().is_some_and(|book| book.step) {
                        sales_price_value = sales_price_value.min(price_hike * previous_sales_price);
                    }
                    if let Some(estimate) = moving_estimate {
                        // Do not turn old low prices into a new markdown.
                        if sales_price_value > previous_sales_price {
                            sales_price_value = estimate.max(previous_sales_price);
                        }
                    }
                }
                if sales_price_value < purchase_price[[agent_id, good_id]] as f64 {
                    sales_price_value = purchase_price[[agent_id, good_id]] as f64;
                }
                if sales_times[[agent_id, good_id]] == 0 && surplus > tolerance {
                    sales_price_value =
                        mul_assign_like_numpy_float32(sales_price_value, price_reduction);
                }
            } else if role_value == ROLE_PRODUCER && sales_price_value < production_cost {
                sales_price_value = price_hike * production_cost;
            }
        } else if scarcity_case == 1 {
            if role_value == ROLE_CONSUMER {
                sales_price_value = production_cost.max(purchase_price[[agent_id, good_id]] as f64);
                if surplus > (stock_limit_value / 2.0) {
                    sales_price_value =
                        ((purchase_price[[agent_id, good_id]] as f64) * 2.0).min(production_cost);
                }
            } else if role_value == ROLE_RETAILER {
                if sold < elastic_need {
                    sales_price_value =
                        mul_assign_like_numpy_float32(sales_price_value, price_reduction);
                }
            } else if role_value == ROLE_PRODUCER {
                if sold < elastic_need {
                    sales_price_value = production_cost;
                } else if sales_price_value < production_cost {
                    sales_price_value = price_hike * production_cost;
                }
            }
        } else if role_value == ROLE_CONSUMER {
            sales_price_value = mul_assign_like_numpy_float32(sales_price_value, price_reduction);
        } else if role_value == ROLE_RETAILER {
            if sold < elastic_need {
                if sales_price_value > purchase_price[[agent_id, good_id]] as f64 {
                    sales_price_value = purchase_price[[agent_id, good_id]] as f64;
                } else {
                    sales_price_value =
                        mul_assign_like_numpy_float32(sales_price_value, price_reduction);
                }
            }
        } else if role_value == ROLE_PRODUCER {
            if sold < elastic_need {
                if sold <= min_trade_quantity as f32 as f64 {
                    if sales_price_value > production_cost {
                        sales_price_value = production_cost;
                    } else {
                        sales_price_value =
                            mul_assign_like_numpy_float32(sales_price_value, price_reduction);
                    }
                } else {
                    sales_price_value =
                        mul_assign_like_numpy_float32(sales_price_value, price_reduction);
                }
            }
        }
        if price_floor > 0.0 {
            let sales_floor = if role_value == ROLE_RETAILER {
                price_floor / (price_reduction as f64).max(epsilon64)
            } else {
                price_floor
            };
            sales_price_value = sales_price_value.max(sales_floor);
        }
        // A tiny positive f64 spread can disappear when publishing f32 quotes.
        if role_value == ROLE_RETAILER
            && purchase_price[[agent_id, good_id]] >= sales_price_value as f32
        {
            let discounted_purchase =
                mul_assign_like_numpy_float32(sales_price_value, price_reduction);
            if discounted_purchase >= price_floor {
                purchase_price[[agent_id, good_id]] = discounted_purchase as f32;
            } else {
                purchase_price[[agent_id, good_id]] = price_floor as f32;
                sales_price_value =
                    sales_price_value.max(price_floor / (price_reduction as f64).max(epsilon64));
            }
        }
        sales_price[[agent_id, good_id]] = sales_price_value as f32;
        // Test a hold on the next replenishment bid only. Keeping goods
        // for one's own use and raising the resale floor remain possible.
        if role_value == ROLE_RETAILER && was_merchant && surplus > elastic_need
            && purchased > sold + min_trade_quantity.max(epsilon64)
            && personal.as_ref().is_some_and(|book| book.hold_bid)
        {
            purchase_price[[agent_id, good_id]] = purchase_price[[agent_id, good_id]].min(old_bid);
        }

        spoilage[[agent_id, good_id]] = 0.0;
        if (stock[[agent_id, good_id]].wide()) > own_stock_days_target {
            if (stock[[agent_id, good_id]].wide())
                > (stock_spoil_threshold * (stock_limit[[agent_id, good_id]] as f64))
            {
                if stock[[agent_id, good_id]].wide() > stock_limit[[agent_id, good_id]] as f64 {
                    let spoiled = ((stock[[agent_id, good_id]].wide())
                        - (stock_limit[[agent_id, good_id]] as f64))
                        * spoilage_rate_for_good;
                    spoilage[[agent_id, good_id]] = spoiled as f32;
                    stock[[agent_id, good_id]] -= S::amount(spoiled);
                    periodic_spoilage[agent_id] += spoiled as f32;
                    market_periodic_spoilage[good_id] += spoiled as f32;
                }
            }
        }

        recent_production[[agent_id, good_id]] *= activity_discount as f32;
        recent_sales[[agent_id, good_id]] *= activity_discount as f32;
        recent_purchases[[agent_id, good_id]] *= activity_discount as f32;
        recent_inventory_inflow[[agent_id, good_id]] *= activity_discount as f32;
        recent_purchase_value[[agent_id, good_id]] *= activity_discount as f32;
        recent_sales_value[[agent_id, good_id]] *= activity_discount as f32;
        recent_inventory_inflow_value[[agent_id, good_id]] *= activity_discount as f32;
        purchase_times[[agent_id, good_id]] = 0;
        sales_times[[agent_id, good_id]] = 0;
        sum_period_purchase_value[[agent_id, good_id]] = 0.0;
        sum_period_sales_value[[agent_id, good_id]] = 0.0;
        produced_last_period[[agent_id, good_id]] = produced_this_period[[agent_id, good_id]];
        sold_last_period[[agent_id, good_id]] = sold_this_period[[agent_id, good_id]];
        purchased_last_period[[agent_id, good_id]] = purchased_this_period[[agent_id, good_id]];
    }

    if transparency_recent_count {
        if let Some(cache) = signals.as_deref_mut() {
            if let (Some(contacts), Some(talent), Some(activity), Some(purchases),
                    Some(sales), Some(quotes), Some(experience), Some(turnover), Some(breadth)) = (
                friend_id.row(agent_id).as_slice(), talent_mask.row(agent_id).as_slice(),
                friend_activity.row_mut(agent_id).as_slice_mut(),
                friend_purchased.index_axis_mut(Axis(0),agent_id).as_slice_mut(),
                friend_sold.index_axis_mut(Axis(0),agent_id).as_slice_mut(),
                transparency.index_axis_mut(Axis(0),agent_id).as_slice_mut(),
                reputation_product_experience.row_mut(agent_id).as_slice_mut(),
                reputation_seller_activity.row_mut(agent_id).as_slice_mut(),
                reputation_seller_breadth.row_mut(agent_id).as_slice_mut(),
            ) {
                cache.close_counts(
                    agent_id, initial_transparency, history.max(1) as f64, activity_discount as f32,
                    endogenous_standardization_strength, contacts, talent, activity, purchases,
                    sales, quotes, experience, turnover, breadth,
                );
                return;
            }
        }
    }

    // The production scale is private to this receiver and good, not to
    // the counterparty. Keep the per-pair observations and time order intact.
    let need_scales: Vec<f64> = if endogenous_standardization_strength > 0. && signals.is_none() {
        (0..goods).map(|g| endogenous_standardization_need_scale(
            (base_need[[agent_id,g]] as f64).max(epsilon64), mean_base_need,
            history, endogenous_standardization_need_power,
        )).collect()
    } else {
        Vec::new()
    };
    for friend_slot in 0..acquaintances {
        let transactions = friend_activity[[agent_id, friend_slot]] as f64;
        let mut familiarity = initial_transparency;
        if transactions > 0.0 {
            familiarity += ((1.0 - familiarity) * 0.7)
                * (transactions / (transactions + goods as f64));
        }
        for good_id in 0..goods {
            let mut transparency_value = familiarity;
            if transparency_recent_count {
                let product_transactions = (friend_purchased[[agent_id, friend_slot, good_id]]
                    + friend_sold[[agent_id, friend_slot, good_id]])
                    as f64;
                let product_scale = history.max(1) as f64;
                transparency_value += ((1.0 - transparency_value) * 0.7)
                    * (product_transactions
                        / (product_transactions + product_scale).max(epsilon64));
            } else {
                let original_need = (base_need[[agent_id, good_id]] as f64).max(epsilon64);
                let purchased = friend_purchased[[agent_id, friend_slot, good_id]] as f64;
                let purchased_need_multiples =
                    purchased / (original_need * (cycle + 1) as f64).max(epsilon64);
                transparency_value += ((1.0 - transparency_value) * 0.7)
                    * ((10.0 * purchased_need_multiples)
                        / ((10.0 * purchased_need_multiples) + 1.0).max(epsilon64));
                let recent_purchased_value = recent_purchases[[agent_id, good_id]] as f64;
                let recent_need_multiples =
                    recent_purchased_value / (original_need * history.max(1) as f64).max(epsilon64);
                transparency_value += ((1.0 - transparency_value) * 0.7)
                    * (recent_need_multiples / (recent_need_multiples + 1.0).max(epsilon64));
            }
            if endogenous_standardization_strength > 0.0 {
                let direct_friend_id = friend_id[[agent_id, friend_slot]];
                if direct_friend_id >= 0 {
                    let direct_friend_id = direct_friend_id as usize;
                    let signal = if let Some(cache) = signals.as_ref() {
                        cache.get(direct_friend_id, good_id)
                    } else {
                        endogenous_standardization_signal(
                            reputation_product_experience[[direct_friend_id, good_id]] as f64,
                            reputation_seller_activity[[direct_friend_id, good_id]] as f64,
                            reputation_seller_breadth[[direct_friend_id, good_id]] as f64,
                            need_scales[good_id],
                        )
                    };
                    transparency_value +=
                        ((1.0 - transparency_value) * endogenous_standardization_strength) * signal;
                }
            }
            if talent_mask[[agent_id, good_id]] > 0.0 {
                transparency_value += (1.0 - transparency_value) * 0.5;
            }
            transparency[[agent_id, friend_slot, good_id]] = transparency_value.min(1.0) as f32;
        }
        if transparency_recent_count {
            friend_activity[[agent_id, friend_slot]] *= activity_discount as f32;
            for good_id in 0..goods {
                friend_purchased[[agent_id, friend_slot, good_id]] *= activity_discount as f32;
                friend_sold[[agent_id, friend_slot, good_id]] *= activity_discount as f32;
            }
        } else if friend_activity[[agent_id, friend_slot]] > 1.0 {
            friend_activity[[agent_id, friend_slot]] *= 0.9;
        }
    }

    if endogenous_standardization_strength > 0.0 {
        refresh_reputation_signals_internal(
            agent_id,
            goods,
            acquaintances,
            friend_id,
            friend_purchased.view(),
            friend_sold.view(),
            reputation_product_experience.view_mut(),
            reputation_seller_activity.view_mut(),
            reputation_seller_breadth.view_mut(),
        );
        if let Some(cache) = signals {
            cache.refresh(agent_id,reputation_product_experience.view(),
                          reputation_seller_activity.view(),reputation_seller_breadth.view());
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn prepare_agent_for_consumption_internal<S: Stock>(
    agent_id: usize,
    goods: usize,
    period_length: f32,
    history: i32,
    basic_round_elastic: bool,
    stock_limit_multiplier: f32,
    max_needs_increase: f32,
    max_needs_reduction: f32,
    small_needs_increase: f32,
    lifestyle_promotion_threshold: f32,
    small_needs_reduction: f32,
    base_need: ArrayView2<'_, f32>,
    mut need: ArrayViewMut2<'_, f32>,
    mut stock: ArrayViewMut2<'_, S>,
    purchase_price: ArrayView2<'_, f32>,
    sales_price: ArrayView2<'_, f32>,
    purchased_last_period: ArrayView2<'_, f32>,
    recent_sales: ArrayView2<'_, f32>,
    sold_this_period: ArrayView2<'_, f32>,
    sold_last_period: ArrayView2<'_, f32>,
    recent_purchases: ArrayView2<'_, f32>,
    efficiency: ArrayView2<'_, f32>,
    period_failure: ArrayView1<'_, bool>,
    period_time_debt: ArrayView1<'_, f32>,
    mut needs_level: ArrayViewMut1<'_, f32>,
    mut recent_needs_increment: ArrayViewMut1<'_, f32>,
    market_elastic_need: ArrayView1<'_, f32>,
    mut personal: Option<&mut personal_prices::Memory<'_>>,
    turnover_weight: f32,
) -> (f64, f64) {
    let rule = personal.as_ref().map_or(surplus::Rule::Legacy, |m| m.surplus);
    let mut current_margin = period_length;
    let mut large_margin = period_length;
    let mut padded_margin = period_length;
    let mut wealth_minus_needs = period_length;
    let mut total_needs_value = 0.0_f32;

    for good_id in 0..goods {
        let need_value = effective_need_value(
            base_need,
            market_elastic_need,
            needs_level.view(),
            agent_id,
            good_id,
        );
        // Advance the observation even for deficits and zero-volume intervals.
        let sales_change = if rule.previous() {
            personal.as_deref_mut().unwrap().passive_change(agent_id, good_id)
        } else {
            sold_this_period[[agent_id, good_id]] - sold_last_period[[agent_id, good_id]]
        };
        let available = rule.available(stock[[agent_id, good_id]].wide(),
                                       recent_sales[[agent_id, good_id]],turnover_weight);
        let proposed = if rule.proposes() {
            // Increasing the level affects only the elastic part of the basket.
            let level = needs_level[agent_id] * small_needs_increase;
            base_need[[agent_id,good_id]] + (level - 1.).max(0.) * market_elastic_need[good_id]
        } else {
            need_value * max_needs_increase
        };
        let mut surplus_value = (available - proposed as f64) as f32;
        if surplus_value < 0.0 {
            if rule.proposes() && rule != surplus::Rule::Modest {
                surplus_value = -rule.cost(-surplus_value, purchase_price[[agent_id,good_id]],
                    efficiency[[agent_id,good_id]].max(EPSILON),
                    recent_purchases[[agent_id,good_id]] * turnover_weight);
            } else if purchased_last_period[[agent_id, good_id]] > (-1.0 * surplus_value) {
                surplus_value *= purchase_price[[agent_id, good_id]];
            } else {
                surplus_value /= efficiency[[agent_id, good_id]].max(EPSILON);
            }
        } else {
            let cost = purchase_price[[agent_id, good_id]]
                .min(1.0 / efficiency[[agent_id, good_id]].max(EPSILON));
            surplus_value = rule.positive(
                surplus_value, need_value, need_value * max_needs_increase, cost,
                sales_price[[agent_id, good_id]], recent_sales[[agent_id, good_id]],
                sales_change, stock_limit_multiplier, turnover_weight,
            );
        }
        wealth_minus_needs += surplus_value;

        if rule.keeps_level() {
            let speed = efficiency[[agent_id,good_id]].max(EPSILON);
            let base = base_need[[agent_id,good_id]];
            let now = if needs_level[agent_id] >= small_needs_increase { need_value } else { base };
            current_margin -= ((now as f64 - available).max(0.) as f32) / speed;
            if rule == surplus::Rule::Stocked {
                let padded = proposed + (lifestyle_promotion_threshold - 1.) * now;
                padded_margin -= ((padded as f64 - available).max(0.) as f32) / speed;
            }
            if rule == surplus::Rule::Staged {
                let raised = needs_level[agent_id] * max_needs_increase;
                let basket = base + (raised - 1.).max(0.) * market_elastic_need[good_id];
                large_margin -= ((basket as f64 - available).max(0.) as f32) / speed;
            }
        }
        if rule.reserves_time() {
            continue;
        }
        if rule.uses_replacement_budget() {
            // Reserve against the cost of replacing this basket. An observed
            // discount applies to familiar quantities, not to the entire good.
            let now = if needs_level[agent_id] >= small_needs_increase {
                need_value
            } else {
                base_need[[agent_id,good_id]]
            };
            total_needs_value += surplus::Rule::Split.cost(
                now, purchase_price[[agent_id,good_id]],
                efficiency[[agent_id,good_id]].max(EPSILON),
                recent_purchases[[agent_id,good_id]] * turnover_weight,
            );
        } else if recent_purchases[[agent_id, good_id]] > need_value {
            total_needs_value += purchase_price[[agent_id, good_id]] * need_value;
        } else {
            total_needs_value += need_value / efficiency[[agent_id, good_id]].max(EPSILON);
        }
    }

    if rule.reserves_time() {
        total_needs_value = period_length;
    }
    let stock_level = if total_needs_value <= EPSILON {
        1.0
    } else {
        (total_needs_value + wealth_minus_needs) / total_needs_value
    };

    let previous_level = needs_level[agent_id] as f64;
    let debt = period_time_debt[agent_id] as f64;
    if rule.keeps_level() && !period_failure[agent_id] && current_margin >= 0. {
        // Keeping an affordable basket is an option, not a cut. A larger
        // change requires a separate cost check at the actual higher level.
        let fast = rule == surplus::Rule::Staged && total_needs_value > EPSILON
            && debt > (1. - max_needs_increase as f64) * period_length as f64
            && (total_needs_value + large_margin) / total_needs_value > max_needs_increase;
        let small = if rule == surplus::Rule::Stocked {
            padded_margin >= 0.
        } else {
            stock_level > lifestyle_promotion_threshold
        };
        if fast {
            needs_level[agent_id] *= max_needs_increase;
        } else if small {
            needs_level[agent_id] *= small_needs_increase;
        }
    } else if period_failure[agent_id]
        || (rule != surplus::Rule::Steady && stock_level < max_needs_reduction) {
        needs_level[agent_id] *= max_needs_reduction;
    } else if debt > ((1.0 - max_needs_increase as f64) * (period_length as f64))
        && (stock_level as f64) > (max_needs_increase as f64)
    {
        needs_level[agent_id] *= if rule.gradual() { small_needs_increase } else { max_needs_increase };
    } else if stock_level > lifestyle_promotion_threshold {
        needs_level[agent_id] *= small_needs_increase;
    } else {
        needs_level[agent_id] *= small_needs_reduction;
    }
    if needs_level[agent_id] < 1.0 {
        needs_level[agent_id] = 1.0;
    }
    if debt < (-1.0 * period_length as f64) {
        needs_level[agent_id] = 1.0;
    }
    let level_ratio = (needs_level[agent_id] as f64) / previous_level.max(EPSILON as f64);
    recent_needs_increment[agent_id] = ((level_ratio
        + ((history as f64) * (recent_needs_increment[agent_id] as f64)))
        / ((history + 1) as f64)) as f32;

    let mut cycle_need_total = 0.0_f32;
    let mut stock_consumed_total = 0.0_f32;
    let updated_level = needs_level[agent_id];
    for good_id in 0..goods {
        let need_value = if basic_round_elastic && updated_level >= small_needs_increase {
            effective_need_value(
                base_need,
                market_elastic_need,
                needs_level.view(),
                agent_id,
                good_id,
            )
        } else {
            base_need[[agent_id, good_id]]
        };
        need[[agent_id, good_id]] = need_value;
        cycle_need_total += need_value;

        let consumed = stock[[agent_id, good_id]].wide().min(need[[agent_id, good_id]] as f64);
        stock[[agent_id, good_id]] -= S::amount(consumed);
        let consumed = consumed as f32;
        need[[agent_id, good_id]] -= consumed;
        stock_consumed_total += consumed;
    }

    (cycle_need_total as f64, stock_consumed_total as f64)
}

fn produce_need_internal(
    agent_id: usize,
    goods: usize,
    efficiency: ArrayView2<'_, f32>,
    mut need: ArrayViewMut2<'_, f32>,
    mut time_remaining: ArrayViewMut1<'_, f32>,
    mut recent_production: ArrayViewMut2<'_, f32>,
    mut produced_this_period: ArrayViewMut2<'_, f32>,
    mut timeout: ArrayViewMut1<'_, i32>,
    prioritize: bool,
    base_need: ArrayView2<'_, f32>,
    elastic: ArrayView1<'_, f32>,
    active_level: f32,
) -> f64 {
    let mut required_time = 0.0_f32;
    for good_id in 0..goods {
        let pending = need[[agent_id, good_id]];
        if pending <= 0.0 {
            continue;
        }
        required_time += pending / efficiency[[agent_id, good_id]].max(EPSILON);
    }
    if required_time <= EPSILON {
        return 0.0;
    }

    let available_time = time_remaining[agent_id].max(0.0);
    let scale = if required_time <= available_time + EPSILON {
        1.0
    } else if available_time > EPSILON {
        available_time / required_time
    } else {
        0.0
    };

    let plan = (prioritize && scale < 1.).then(|| {
        consumption::Allocation::plan(need.row(agent_id),base_need.row(agent_id),elastic,
                                      efficiency.row(agent_id),active_level,available_time)
    });
    let mut produced_total = 0.0_f32;
    for good_id in 0..goods {
        let pending = need[[agent_id, good_id]];
        if pending <= 0.0 {
            continue;
        }
        let produced = if let Some(plan) = plan.as_ref() {
            plan.output(pending, base_need[[agent_id,good_id]], elastic[good_id])
        } else {
            pending * scale
        };
        recent_production[[agent_id, good_id]] += produced;
        produced_this_period[[agent_id, good_id]] += produced;
        need[[agent_id, good_id]] = pending - produced;
        produced_total += produced;
    }

    if scale >= 1.0 {
        time_remaining[agent_id] = (time_remaining[agent_id] - required_time).max(0.0);
    } else {
        time_remaining[agent_id] = 0.0;
        timeout[agent_id] += 1;
    }
    produced_total as f64
}

#[allow(clippy::too_many_arguments)]
fn prepare_leisure_round_internal(
    agent_id: usize,
    goods: usize,
    period_length: f32,
    history: i32,
    leisure_time: f32,
    max_needs_increase: f32,
    max_leisure_extra_multiplier: f32,
    small_needs_increase: f32,
    basic_round_elastic: bool,
    market_elastic_need: ArrayView1<'_, f32>,
    time_remaining: ArrayView1<'_, f32>,
    needs_level: ArrayView1<'_, f32>,
    mut recent_needs_increment: ArrayViewMut1<'_, f32>,
    mut need: ArrayViewMut2<'_, f32>,
    mut stock: ArrayViewMut2<'_, f32>,
) -> (bool, f64, f64) {
    let remaining_time = time_remaining[agent_id] as f64;
    if remaining_time <= leisure_time as f64 {
        return (false, 0.0, 0.0);
    }

    let utilized_time = ((period_length as f64) - remaining_time).max(1.0);
    let raw_increment = (period_length as f64) / utilized_time;
    let capped_increment =
        raw_increment.min((recent_needs_increment[agent_id] as f64) * (max_needs_increase as f64));
    let extra_multiplier = (capped_increment - 1.0)
        .max(0.0)
        .min(max_leisure_extra_multiplier as f64);
    if extra_multiplier <= 0.0 {
        return (false, 0.0, 0.0);
    }

    recent_needs_increment[agent_id] = ((capped_increment
        + ((history as f64) * (recent_needs_increment[agent_id] as f64)))
        / ((history + 1) as f64)) as f32;

    let needs_level_value = needs_level[agent_id];
    let apply_elastic = basic_round_elastic && needs_level_value >= small_needs_increase;
    let extra_multiplier_f32 = extra_multiplier as f32;
    let mut extra_need_total = 0.0_f32;
    let mut stock_consumed_total = 0.0_f32;
    for good_id in 0..goods {
        let baseline_need = if apply_elastic {
            market_elastic_need[good_id] * needs_level_value
        } else {
            market_elastic_need[good_id]
        };
        let extra_need = baseline_need * extra_multiplier_f32;
        need[[agent_id, good_id]] += extra_need;
        extra_need_total += extra_need;

        let consumed = stock[[agent_id, good_id]].min(need[[agent_id, good_id]]);
        stock[[agent_id, good_id]] -= consumed;
        need[[agent_id, good_id]] -= consumed;
        stock_consumed_total += consumed;
    }

    if extra_need_total <= 0.0 {
        return (false, 0.0, 0.0);
    }
    (true, extra_need_total as f64, stock_consumed_total as f64)
}

fn add_engine_metric(engine: &Bound<'_, PyAny>, name: &str, delta: f64) -> PyResult<()> {
    if delta == 0.0 {
        return Ok(());
    }
    let current: f64 = engine.getattr(name)?.extract()?;
    engine.setattr(name, current + delta)?;
    Ok(())
}

fn add_engine_i64_metric(engine: &Bound<'_, PyAny>, name: &str, delta: i32) -> PyResult<()> {
    if delta == 0 {
        return Ok(());
    }
    let current: i64 = engine.getattr(name)?.extract()?;
    engine.setattr(name, current + delta as i64)?;
    Ok(())
}

fn add_trade_stage_metrics(
    engine: &Bound<'_, PyAny>,
    proposed_count: i32,
    accepted_count: i32,
    accepted_volume: f64,
    inventory_trade_volume: f64,
) -> PyResult<()> {
    add_engine_i64_metric(engine, "_proposed_trade_count", proposed_count)?;
    add_engine_i64_metric(engine, "_accepted_trade_count", accepted_count)?;
    add_engine_metric(engine, "_accepted_trade_volume", accepted_volume)?;
    add_engine_metric(engine, "_inventory_trade_volume", inventory_trade_volume)?;
    Ok(())
}

fn set_period_failure_from_time_remaining(
    state: &Bound<'_, PyAny>,
    agent_id: usize,
) -> PyResult<()> {
    let time_remaining: PyReadonlyArray1<'_, f32> = state.getattr("time_remaining")?.extract()?;
    let mut period_failure: PyReadwriteArray1<'_, bool> =
        state.getattr("period_failure")?.extract()?;
    let time_remaining = time_remaining.as_array();
    let mut period_failure = period_failure.as_array_mut();
    period_failure[agent_id] = time_remaining[agent_id] < 0.0;
    Ok(())
}

fn apply_half_debt_adjustment(state: &Bound<'_, PyAny>, agent_id: usize) -> PyResult<()> {
    let mut period_time_debt: PyReadwriteArray1<'_, f32> =
        state.getattr("period_time_debt")?.extract()?;
    let mut time_remaining: PyReadwriteArray1<'_, f32> =
        state.getattr("time_remaining")?.extract()?;
    let mut period_time_debt = period_time_debt.as_array_mut();
    let mut time_remaining = time_remaining.as_array_mut();
    if period_time_debt[agent_id] < 0.0 {
        let half_debt = period_time_debt[agent_id] / 2.0;
        time_remaining[agent_id] += half_debt;
        period_time_debt[agent_id] = half_debt;
    }
    Ok(())
}

fn finalize_period_debt(state: &Bound<'_, PyAny>, agent_id: usize) -> PyResult<()> {
    let mut period_time_debt: PyReadwriteArray1<'_, f32> =
        state.getattr("period_time_debt")?.extract()?;
    let time_remaining: PyReadonlyArray1<'_, f32> = state.getattr("time_remaining")?.extract()?;
    let mut period_time_debt = period_time_debt.as_array_mut();
    let time_remaining = time_remaining.as_array();
    period_time_debt[agent_id] += time_remaining[agent_id];
    if period_time_debt[agent_id] > 0.0 {
        period_time_debt[agent_id] = 0.0;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_agent_cycle_owned(
    py: Python<'_>,
    engine: &Bound<'_, PyAny>,
    runner: &Bound<'_, PyAny>,
    state: &Bound<'_, PyAny>,
    market: &Bound<'_, PyAny>,
    agent_id: usize,
    goods: usize,
    period_length: f32,
    history: i32,
    basic_round_elastic: bool,
    stock_limit_multiplier: f32,
    max_needs_increase: f32,
    max_needs_reduction: f32,
    small_needs_increase: f32,
    small_needs_reduction: f32,
    leisure_time: f32,
    max_leisure_extra_multiplier: f32,
    uses_native_exchange_stage: bool,
    uses_agent_basket_planning: bool,
    totals: &mut NativeStageTotals,
) -> PyResult<()> {
    runner.call_method1("_prepare_agent_for_consumption", (agent_id,))?;
    if uses_agent_basket_planning {
        let (proposed_count, accepted_count, accepted_volume, inventory_trade_volume) =
            run_agent_basket_exchange_stage(
                py,
                runner.clone().unbind(),
                agent_id,
                CONSUMPTION_DEAL,
            )?;
        add_trade_stage_metrics(
            engine,
            proposed_count,
            accepted_count,
            accepted_volume,
            inventory_trade_volume,
        )?;
    } else if uses_native_exchange_stage {
        let (proposed_count, accepted_count, accepted_volume, inventory_trade_volume) =
            run_exchange_stage(py, runner.clone().unbind(), agent_id, CONSUMPTION_DEAL)?;
        add_trade_stage_metrics(
            engine,
            proposed_count,
            accepted_count,
            accepted_volume,
            inventory_trade_volume,
        )?;
    } else {
        runner.call_method1("_satisfy_needs_by_exchange", (agent_id,))?;
    }
    runner.call_method1("_advance_agent_to_surplus_stage", (agent_id,))?;
    if uses_agent_basket_planning {
        let (proposed_count, accepted_count, accepted_volume, inventory_trade_volume) =
            run_agent_basket_exchange_stage(py, runner.clone().unbind(), agent_id, SURPLUS_DEAL)?;
        add_trade_stage_metrics(
            engine,
            proposed_count,
            accepted_count,
            accepted_volume,
            inventory_trade_volume,
        )?;
    } else if uses_native_exchange_stage {
        let (proposed_count, accepted_count, accepted_volume, inventory_trade_volume) =
            run_exchange_stage(py, runner.clone().unbind(), agent_id, SURPLUS_DEAL)?;
        add_trade_stage_metrics(
            engine,
            proposed_count,
            accepted_count,
            accepted_volume,
            inventory_trade_volume,
        )?;
    } else {
        runner.call_method1("_make_surplus_deals", (agent_id,))?;
    }
    runner.call_method1("_complete_agent_period_after_surplus", (agent_id,))?;
    let _ = (
        py,
        engine,
        state,
        market,
        goods,
        period_length,
        history,
        basic_round_elastic,
        stock_limit_multiplier,
        max_needs_increase,
        max_needs_reduction,
        small_needs_increase,
        small_needs_reduction,
        leisure_time,
        max_leisure_extra_multiplier,
        uses_native_exchange_stage,
        uses_agent_basket_planning,
        totals,
    );
    Ok(())
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn prepare_agent_for_consumption(
    agent_id: usize,
    goods: usize,
    period_length: f32,
    history: i32,
    basic_round_elastic: bool,
    stock_limit_multiplier: f32,
    max_needs_increase: f32,
    max_needs_reduction: f32,
    small_needs_increase: f32,
    lifestyle_promotion_threshold: f32,
    small_needs_reduction: f32,
    base_need: PyReadonlyArray2<'_, f32>,
    mut need: PyReadwriteArray2<'_, f32>,
    mut stock: PyReadwriteArray2<'_, f32>,
    purchase_price: PyReadonlyArray2<'_, f32>,
    sales_price: PyReadonlyArray2<'_, f32>,
    purchased_last_period: PyReadonlyArray2<'_, f32>,
    recent_sales: PyReadonlyArray2<'_, f32>,
    sold_this_period: PyReadonlyArray2<'_, f32>,
    sold_last_period: PyReadonlyArray2<'_, f32>,
    recent_purchases: PyReadonlyArray2<'_, f32>,
    efficiency: PyReadonlyArray2<'_, f32>,
    period_failure: PyReadonlyArray1<'_, bool>,
    period_time_debt: PyReadonlyArray1<'_, f32>,
    mut needs_level: PyReadwriteArray1<'_, f32>,
    mut recent_needs_increment: PyReadwriteArray1<'_, f32>,
    market_elastic_need: PyReadonlyArray1<'_, f32>,
) -> PyResult<(f64, f64)> {
    let base_need = base_need.as_array();
    let mut need = need.as_array_mut();
    let mut stock = stock.as_array_mut();
    let purchase_price = purchase_price.as_array();
    let sales_price = sales_price.as_array();
    let purchased_last_period = purchased_last_period.as_array();
    let recent_sales = recent_sales.as_array();
    let sold_this_period = sold_this_period.as_array();
    let sold_last_period = sold_last_period.as_array();
    let recent_purchases = recent_purchases.as_array();
    let efficiency = efficiency.as_array();
    let period_failure = period_failure.as_array();
    let period_time_debt = period_time_debt.as_array();
    let mut needs_level = needs_level.as_array_mut();
    let mut recent_needs_increment = recent_needs_increment.as_array_mut();
    let market_elastic_need = market_elastic_need.as_array();

    let mut wealth_minus_needs = period_length;
    let mut total_needs_value = 0.0_f32;

    for good_id in 0..goods {
        let need_value = effective_need_value(
            base_need,
            market_elastic_need,
            needs_level.view(),
            agent_id,
            good_id,
        );
        let mut surplus_value = stock[[agent_id, good_id]] - (need_value * max_needs_increase);
        if surplus_value < 0.0 {
            if purchased_last_period[[agent_id, good_id]] > (-1.0 * surplus_value) {
                surplus_value *= purchase_price[[agent_id, good_id]];
            } else {
                surplus_value /= efficiency[[agent_id, good_id]].max(EPSILON);
            }
        } else if recent_sales[[agent_id, good_id]] > surplus_value {
            let cap = stock_limit_multiplier
                * ((sold_this_period[[agent_id, good_id]] - sold_last_period[[agent_id, good_id]])
                    + need_value);
            surplus_value = surplus_value.min(cap);
            surplus_value *= sales_price[[agent_id, good_id]];
        } else {
            surplus_value = surplus_value.min(need_value * max_needs_increase);
            surplus_value *= purchase_price[[agent_id, good_id]]
                .min(1.0 / efficiency[[agent_id, good_id]].max(EPSILON));
        }
        wealth_minus_needs += surplus_value;

        if recent_purchases[[agent_id, good_id]] > need_value {
            total_needs_value += purchase_price[[agent_id, good_id]] * need_value;
        } else {
            total_needs_value += need_value / efficiency[[agent_id, good_id]].max(EPSILON);
        }
    }

    let stock_level = if total_needs_value <= EPSILON {
        1.0
    } else {
        (total_needs_value + wealth_minus_needs) / total_needs_value
    };

    let previous_level = needs_level[agent_id] as f64;
    let debt = period_time_debt[agent_id] as f64;
    if stock_level < max_needs_reduction || period_failure[agent_id] {
        needs_level[agent_id] *= max_needs_reduction;
    } else if debt > ((1.0 - max_needs_increase as f64) * (period_length as f64))
        && (stock_level as f64) > (max_needs_increase as f64)
    {
        needs_level[agent_id] *= max_needs_increase;
    } else if stock_level > lifestyle_promotion_threshold {
        needs_level[agent_id] *= small_needs_increase;
    } else {
        needs_level[agent_id] *= small_needs_reduction;
    }
    if needs_level[agent_id] < 1.0 {
        needs_level[agent_id] = 1.0;
    }
    if debt < (-1.0 * period_length as f64) {
        needs_level[agent_id] = 1.0;
    }
    let level_ratio = (needs_level[agent_id] as f64) / previous_level.max(EPSILON as f64);
    recent_needs_increment[agent_id] = ((level_ratio
        + ((history as f64) * (recent_needs_increment[agent_id] as f64)))
        / ((history + 1) as f64)) as f32;

    let mut cycle_need_total = 0.0_f32;
    let mut stock_consumed_total = 0.0_f32;
    let updated_level = needs_level[agent_id];
    for good_id in 0..goods {
        let need_value = if basic_round_elastic && updated_level >= small_needs_increase {
            effective_need_value(
                base_need,
                market_elastic_need,
                needs_level.view(),
                agent_id,
                good_id,
            )
        } else {
            base_need[[agent_id, good_id]]
        };
        need[[agent_id, good_id]] = need_value;
        cycle_need_total += need_value;

        let consumed = stock[[agent_id, good_id]].min(need[[agent_id, good_id]]);
        stock[[agent_id, good_id]] -= consumed;
        need[[agent_id, good_id]] -= consumed;
        stock_consumed_total += consumed;
    }

    Ok((cycle_need_total as f64, stock_consumed_total as f64))
}

#[pyfunction]
fn produce_need(
    agent_id: usize,
    goods: usize,
    efficiency: PyReadonlyArray2<'_, f32>,
    mut need: PyReadwriteArray2<'_, f32>,
    mut time_remaining: PyReadwriteArray1<'_, f32>,
    mut recent_production: PyReadwriteArray2<'_, f32>,
    mut produced_this_period: PyReadwriteArray2<'_, f32>,
    mut timeout: PyReadwriteArray1<'_, i32>,
) -> PyResult<f64> {
    let efficiency = efficiency.as_array();
    let mut need = need.as_array_mut();
    let mut time_remaining = time_remaining.as_array_mut();
    let mut recent_production = recent_production.as_array_mut();
    let mut produced_this_period = produced_this_period.as_array_mut();
    let mut timeout = timeout.as_array_mut();

    let mut required_time = 0.0_f32;
    for good_id in 0..goods {
        let pending = need[[agent_id, good_id]];
        if pending <= 0.0 {
            continue;
        }
        required_time += pending / efficiency[[agent_id, good_id]].max(EPSILON);
    }
    if required_time <= EPSILON {
        return Ok(0.0);
    }

    let available_time = time_remaining[agent_id].max(0.0);
    let scale = if required_time <= available_time + EPSILON {
        1.0
    } else if available_time > EPSILON {
        available_time / required_time
    } else {
        0.0
    };

    let mut produced_total = 0.0_f32;
    for good_id in 0..goods {
        let pending = need[[agent_id, good_id]];
        if pending <= 0.0 {
            continue;
        }
        let produced = pending * scale;
        recent_production[[agent_id, good_id]] += produced;
        produced_this_period[[agent_id, good_id]] += produced;
        need[[agent_id, good_id]] = pending - produced;
        produced_total += produced;
    }

    if scale >= 1.0 {
        time_remaining[agent_id] = (time_remaining[agent_id] - required_time).max(0.0);
    } else {
        time_remaining[agent_id] = 0.0;
        timeout[agent_id] += 1;
    }
    Ok(produced_total as f64)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn surplus_production(
    agent_id: usize,
    goods: usize,
    switch_time: f32,
    stock_limit_multiplier: f32,
    price_hike: f32,
    base_need: PyReadonlyArray2<'_, f32>,
    mut stock: PyReadwriteArray2<'_, f32>,
    stock_limit: PyReadonlyArray2<'_, f32>,
    talent_mask: PyReadonlyArray2<'_, f32>,
    purchase_times: PyReadonlyArray2<'_, i32>,
    efficiency: PyReadonlyArray2<'_, f32>,
    sales_price: PyReadonlyArray2<'_, f32>,
    mut time_remaining: PyReadwriteArray1<'_, f32>,
    mut recent_production: PyReadwriteArray2<'_, f32>,
    mut produced_this_period: PyReadwriteArray2<'_, f32>,
) -> PyResult<f64> {
    let base_need = base_need.as_array();
    let mut stock = stock.as_array_mut();
    let stock_limit = stock_limit.as_array();
    let talent_mask = talent_mask.as_array();
    let purchase_times = purchase_times.as_array();
    let efficiency = efficiency.as_array();
    let sales_price = sales_price.as_array();
    let mut time_remaining = time_remaining.as_array_mut();
    let mut recent_production = recent_production.as_array_mut();
    let mut produced_this_period = produced_this_period.as_array_mut();

    let base_need_floor = base_need[[agent_id, 0]];
    let mut produced_total = 0.0_f64;
    while time_remaining[agent_id] >= 1.0 {
        let mut selected_good: Option<usize> = None;
        let mut selected_limit = 0.0_f32;
        let mut best_index = 0.0_f32;
        for good_id in 0..goods {
            if talent_mask[[agent_id, good_id]] <= 0.0 {
                continue;
            }
            let production_limit = stock_limit[[agent_id, good_id]] - stock[[agent_id, good_id]];
            if production_limit <= 1.0 {
                continue;
            }
            let production_profitable = (purchase_times[[agent_id, good_id]] == 0
                && stock[[agent_id, good_id]] > (stock_limit_multiplier * base_need_floor))
                || ((1.0 / efficiency[[agent_id, good_id]].max(EPSILON))
                    <= (price_hike * sales_price[[agent_id, good_id]]));
            if !production_profitable {
                continue;
            }
            let production_index = efficiency[[agent_id, good_id]]
                - (1.0 / sales_price[[agent_id, good_id]].max(EPSILON));
            if production_index >= best_index {
                best_index = production_index;
                selected_good = Some(good_id);
                selected_limit = production_limit;
            }
        }

        let Some(selected_good) = selected_good else {
            break;
        };

        let max_production = efficiency[[agent_id, selected_good]] * time_remaining[agent_id];
        let produced = max_production.min(selected_limit);
        if produced <= 0.0 {
            break;
        }
        stock[[agent_id, selected_good]] += produced;
        produced_this_period[[agent_id, selected_good]] += produced;
        recent_production[[agent_id, selected_good]] += produced;
        produced_total += produced as f64;

        if max_production < selected_limit {
            time_remaining[agent_id] = 0.0;
        } else {
            time_remaining[agent_id] -=
                switch_time + (produced / efficiency[[agent_id, selected_good]].max(EPSILON));
        }
    }
    Ok(produced_total)
}

#[pyfunction]
fn leisure_production(
    agent_id: usize,
    goods: usize,
    mut stock: PyReadwriteArray2<'_, f32>,
    stock_limit: PyReadonlyArray2<'_, f32>,
    talent_mask: PyReadonlyArray2<'_, f32>,
    purchase_price: PyReadonlyArray2<'_, f32>,
    mut time_remaining: PyReadwriteArray1<'_, f32>,
    mut recent_production: PyReadwriteArray2<'_, f32>,
    mut produced_this_period: PyReadwriteArray2<'_, f32>,
) -> PyResult<f64> {
    let mut stock = stock.as_array_mut();
    let stock_limit = stock_limit.as_array();
    let talent_mask = talent_mask.as_array();
    let purchase_price = purchase_price.as_array();
    let mut time_remaining = time_remaining.as_array_mut();
    let mut recent_production = recent_production.as_array_mut();
    let mut produced_this_period = produced_this_period.as_array_mut();

    let mut produced_total = 0.0_f64;
    while time_remaining[agent_id] >= 1.0 {
        let mut selected_good: Option<usize> = None;
        let mut selected_limit = 0.0_f32;
        let mut best_index = 0.0_f32;
        for good_id in 0..goods {
            if talent_mask[[agent_id, good_id]] > 0.0 {
                continue;
            }
            let production_limit = stock_limit[[agent_id, good_id]] - stock[[agent_id, good_id]];
            if production_limit > 1.0 && purchase_price[[agent_id, good_id]] >= best_index {
                best_index = purchase_price[[agent_id, good_id]];
                selected_good = Some(good_id);
                selected_limit = production_limit;
            }
        }
        let Some(selected_good) = selected_good else {
            break;
        };

        let produced = time_remaining[agent_id].min(selected_limit);
        if produced <= 0.0 {
            break;
        }
        stock[[agent_id, selected_good]] += produced;
        produced_this_period[[agent_id, selected_good]] += produced;
        recent_production[[agent_id, selected_good]] += produced;
        produced_total += produced as f64;
        time_remaining[agent_id] -= produced;
    }
    Ok(produced_total as f64)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn prepare_leisure_round(
    agent_id: usize,
    goods: usize,
    period_length: f32,
    history: i32,
    leisure_time: f32,
    max_needs_increase: f32,
    max_leisure_extra_multiplier: f32,
    small_needs_increase: f32,
    basic_round_elastic: bool,
    market_elastic_need: PyReadonlyArray1<'_, f32>,
    time_remaining: PyReadonlyArray1<'_, f32>,
    needs_level: PyReadonlyArray1<'_, f32>,
    mut recent_needs_increment: PyReadwriteArray1<'_, f32>,
    mut need: PyReadwriteArray2<'_, f32>,
    mut stock: PyReadwriteArray2<'_, f32>,
) -> PyResult<(bool, f64, f64)> {
    let market_elastic_need = market_elastic_need.as_array();
    let time_remaining = time_remaining.as_array();
    let needs_level = needs_level.as_array();
    let mut recent_needs_increment = recent_needs_increment.as_array_mut();
    let mut need = need.as_array_mut();
    let mut stock = stock.as_array_mut();

    let remaining_time = time_remaining[agent_id] as f64;
    if remaining_time <= leisure_time as f64 {
        return Ok((false, 0.0, 0.0));
    }

    let utilized_time = ((period_length as f64) - remaining_time).max(1.0);
    let raw_increment = (period_length as f64) / utilized_time;
    let capped_increment =
        raw_increment.min((recent_needs_increment[agent_id] as f64) * (max_needs_increase as f64));
    let extra_multiplier = (capped_increment - 1.0)
        .max(0.0)
        .min(max_leisure_extra_multiplier as f64);
    if extra_multiplier <= 0.0 {
        return Ok((false, 0.0, 0.0));
    }

    recent_needs_increment[agent_id] = ((capped_increment
        + ((history as f64) * (recent_needs_increment[agent_id] as f64)))
        / ((history + 1) as f64)) as f32;

    let needs_level_value = needs_level[agent_id];
    let apply_elastic = basic_round_elastic && needs_level_value >= small_needs_increase;
    let extra_multiplier_f32 = extra_multiplier as f32;
    let mut extra_need_total = 0.0_f32;
    let mut stock_consumed_total = 0.0_f32;
    for good_id in 0..goods {
        let baseline_need = if apply_elastic {
            market_elastic_need[good_id] * needs_level_value
        } else {
            market_elastic_need[good_id]
        };
        let extra_need = baseline_need * extra_multiplier_f32;
        need[[agent_id, good_id]] += extra_need;
        extra_need_total += extra_need;

        let consumed = stock[[agent_id, good_id]].min(need[[agent_id, good_id]]);
        stock[[agent_id, good_id]] -= consumed;
        need[[agent_id, good_id]] -= consumed;
        stock_consumed_total += consumed;
    }

    if extra_need_total <= 0.0 {
        return Ok((false, 0.0, 0.0));
    }
    Ok((true, extra_need_total as f64, stock_consumed_total as f64))
}

const SURPLUS_DEAL: i32 = 1;
const CONSUMPTION_DEAL: i32 = 2;

#[derive(Clone, Copy)]
struct PlannedExchangeInternal {
    candidate: SearchCandidate,
    reason_code: i32,
    max_exchange: f64,
    switch_average: f64,
    need_transparency: f64,
    receiving_transparency: f64,
}

#[derive(Default)]
struct ExchangeStageTotals {
    proposed_count: i32,
    accepted_count: i32,
    accepted_volume: f64,
    inventory_trade_volume: f64,
}

#[allow(clippy::too_many_arguments)]
fn plan_exchange_stage_candidate(
    agent_id: usize,
    need_good: usize,
    goods: usize,
    initial_transparency: f32,
    initial_transparency_for_execution: f64,
    max_need: f64,
    min_trade_quantity: f64,
    trade_rounding_buffer: f64,
    elastic_need: ArrayView1<'_, f32>,
    base_need: ArrayView2<'_, f32>,
    stock: ArrayView2<'_, f32>,
    role: ArrayView2<'_, i32>,
    stock_limit: ArrayView2<'_, f32>,
    purchase_price: ArrayView2<'_, f32>,
    sales_price: ArrayView2<'_, f32>,
    needs_level: ArrayView1<'_, f32>,
    transparency: ArrayView3<'_, f32>,
    friend_ids: ArrayView1<'_, i32>,
    reciprocal_slots: ArrayView1<'_, i32>,
    candidate_offer_goods: ArrayView1<'_, i32>,
) -> Option<PlannedExchangeInternal> {
    let candidate = search_best_exchange_internal(
        goods,
        need_good,
        initial_transparency,
        elastic_need,
        candidate_offer_goods,
        friend_ids,
        reciprocal_slots,
        sales_price.row(agent_id),
        purchase_price.row(agent_id),
        role.row(agent_id),
        transparency.index_axis(Axis(0), agent_id),
        stock,
        role,
        stock_limit,
        purchase_price,
        sales_price,
        needs_level,
        transparency,
    )?;

    let fid = candidate.friend_id as usize;
    let offer_good = candidate.offer_good as usize;
    let need_transparency =
        transparency[[agent_id, candidate.friend_slot as usize, need_good]] as f64;
    let receiving_transparency = if candidate.reciprocal_slot >= 0 {
        transparency[[fid, candidate.reciprocal_slot as usize, offer_good]] as f64
    } else {
        initial_transparency_for_execution
    };
    let my_need_purchase_price = purchase_price[[agent_id, need_good]] as f64;
    let my_offer_sales_price = sales_price[[agent_id, offer_good]] as f64;
    let friend_need_sales_price = sales_price[[fid, need_good]] as f64;
    let friend_offer_purchase_price = purchase_price[[fid, offer_good]] as f64;

    let switch_average = ((friend_need_sales_price
        / (friend_offer_purchase_price * need_transparency).max(EPSILON as f64))
        + ((my_need_purchase_price * receiving_transparency)
            / my_offer_sales_price.max(EPSILON as f64)))
        / 2.0;

    let my_offer_need =
        effective_need_value(base_need, elastic_need, needs_level, agent_id, offer_good) as f64;
    let friend_need_scale =
        effective_need_value(base_need, elastic_need, needs_level, fid, need_good) as f64;
    let friend_offer_need =
        effective_need_value(base_need, elastic_need, needs_level, fid, offer_good) as f64;
    let mut max_exchange = (((stock[[agent_id, offer_good]] as f64) - my_offer_need)
        * receiving_transparency)
        / switch_average.max(EPSILON as f64);
    let reason_code = if max_exchange <= min_trade_quantity {
        PLAN_OFFER_SURPLUS_BELOW_MIN
    } else {
        max_exchange = max_exchange.min(max_need);
        let friend_supply =
            ((stock[[fid, need_good]] as f64) - friend_need_scale) * need_transparency;
        max_exchange = max_exchange.min(friend_supply);
        if max_exchange <= min_trade_quantity {
            PLAN_FRIEND_SUPPLY_BELOW_MIN
        } else if role[[fid, offer_good]] == ROLE_RETAILER {
            let stock_capacity = (stock_limit[[fid, offer_good]] - stock[[fid, offer_good]]) as f64;
            max_exchange = max_exchange.min(stock_capacity / switch_average.max(EPSILON as f64));
            if max_exchange <= min_trade_quantity {
                PLAN_PARTNER_CAPACITY_BELOW_MIN
            } else {
                max_exchange = (max_exchange - trade_rounding_buffer) as f32 as f64;
                if max_exchange < min_trade_quantity {
                    PLAN_ROUNDING_BUFFER_BELOW_MIN
                } else {
                    PLAN_OK
                }
            }
        } else {
            let immediate_need = friend_offer_need - (stock[[fid, offer_good]] as f64);
            max_exchange = max_exchange.min(immediate_need / switch_average.max(EPSILON as f64));
            if max_exchange <= min_trade_quantity {
                PLAN_PARTNER_NEED_BELOW_MIN
            } else {
                max_exchange = (max_exchange - trade_rounding_buffer) as f32 as f64;
                if max_exchange < min_trade_quantity {
                    PLAN_ROUNDING_BUFFER_BELOW_MIN
                } else {
                    PLAN_OK
                }
            }
        }
    };

    Some(PlannedExchangeInternal {
        candidate,
        reason_code,
        max_exchange,
        switch_average,
        need_transparency,
        receiving_transparency,
    })
}

#[allow(clippy::too_many_arguments)]
fn basket_stage_max_need<S: Stock>(
    agent_id: usize,
    need_good: usize,
    deal_type: i32,
    single_inflow: bool,
    history: i32,
    local_liquidity_stock_bias: f64,
    local_liquidity_min_sales: f64,
    aspirational_stock_target: f64,
    exchange_media_reserve_bias: f64,
    exchange_media_reserve_min_acceptance: f64,
    exchange_media_reserve_bootstrap_floor: f64,
    elastic_need: ArrayView1<'_, f32>,
    base_need: ArrayView2<'_, f32>,
    stock: ArrayView2<'_, S>,
    stock_limit: ArrayView2<'_, f32>,
    purchase_price: ArrayView2<'_, f32>,
    sales_price: ArrayView2<'_, f32>,
    needs_level: ArrayView1<'_, f32>,
    need: ArrayView2<'_, f32>,
    recent_sales: ArrayView2<'_, f32>,
    recent_purchases: ArrayView2<'_, f32>,
    recent_inventory_inflow: ArrayView2<'_, f32>,
    recent_production: ArrayView2<'_, f32>,
    friend_id: ArrayView2<'_, i32>,
    friend_sold: ArrayView3<'_, f32>,
    transparency: ArrayView3<'_, f32>,
) -> f64 {
    let current_need =
        effective_need_value(base_need, elastic_need, needs_level, agent_id, need_good) as f64;
    if deal_type == CONSUMPTION_DEAL {
        if (stock[[agent_id, need_good]].wide()) >= current_need {
            return 0.0;
        }
        let max_need = need[[agent_id, need_good]] as f64;
        if max_need < 1.0 {
            return 0.0;
        }
        return max_need;
    }

    let base_target_stock_limit = surplus_target_stock_limit(
        agent_id,
        need_good,
        history,
        local_liquidity_stock_bias,
        local_liquidity_min_sales,
        elastic_need,
        stock_limit,
        needs_level,
        recent_sales,
        recent_purchases,
        (!single_inflow).then_some(recent_inventory_inflow),
        recent_production,
        friend_id,
        friend_sold,
        transparency,
    );
    let exchange_media_reserve_target = exchange_media_reserve_target_stock_limit(
        agent_id,
        need_good,
        history,
        exchange_media_reserve_bias,
        exchange_media_reserve_min_acceptance,
        exchange_media_reserve_bootstrap_floor,
        base_need,
        needs_level,
        stock_limit,
        purchase_price,
        sales_price,
        recent_sales,
        recent_purchases,
        recent_inventory_inflow,
        recent_production,
        friend_id,
        friend_sold,
        transparency,
    );
    let aspirational_target = aspirational_stock_target_for_good(
        agent_id,
        need_good,
        aspirational_stock_target,
        elastic_need,
        base_need,
        stock_limit,
        needs_level,
    );
    let target_stock_limit = base_target_stock_limit
        .max(aspirational_target)
        .max(exchange_media_reserve_target);
    let legacy_surplus_signal = recent_sales[[agent_id, need_good]]
        > (recent_production[[agent_id, need_good]] - current_need as f32);
    let local_liquidity_signal =
        target_stock_limit > (stock_limit[[agent_id, need_good]] as f64) + (EPSILON as f64);
    let aspirational_stock_signal = aspirational_target > EPSILON as f64
        && (stock[[agent_id, need_good]].wide()) < aspirational_target - (EPSILON as f64);
    if !(legacy_surplus_signal || local_liquidity_signal || aspirational_stock_signal) {
        return 0.0;
    }
    if (stock[[agent_id, need_good]].wide()) >= target_stock_limit - current_need {
        return 0.0;
    }
    (target_stock_limit - (stock[[agent_id, need_good]].wide())).max(0.0)
}

fn aspirational_stock_target_for_good(
    agent_id: usize,
    good_id: usize,
    aspirational_stock_target: f64,
    elastic_need: ArrayView1<'_, f32>,
    base_need: ArrayView2<'_, f32>,
    stock_limit: ArrayView2<'_, f32>,
    needs_level: ArrayView1<'_, f32>,
) -> f64 {
    if aspirational_stock_target <= EPSILON as f64 {
        return 0.0;
    }
    let own_need_target =
        (effective_need_value(base_need, elastic_need, needs_level, agent_id, good_id) as f64)
            * aspirational_stock_target;
    own_need_target
        .min(stock_limit[[agent_id, good_id]] as f64)
        .max(0.0)
}

#[allow(clippy::too_many_arguments)]
fn surplus_target_stock_limit(
    agent_id: usize,
    good_id: usize,
    history: i32,
    local_liquidity_stock_bias: f64,
    local_liquidity_min_sales: f64,
    _elastic_need: ArrayView1<'_, f32>,
    stock_limit: ArrayView2<'_, f32>,
    _needs_level: ArrayView1<'_, f32>,
    recent_sales: ArrayView2<'_, f32>,
    recent_purchases: ArrayView2<'_, f32>,
    recent_inventory_inflow: Option<ArrayView2<'_, f32>>,
    recent_production: ArrayView2<'_, f32>,
    friend_id: ArrayView2<'_, i32>,
    friend_sold: ArrayView3<'_, f32>,
    transparency: ArrayView3<'_, f32>,
) -> f64 {
    let base_limit = stock_limit[[agent_id, good_id]] as f64;
    if local_liquidity_stock_bias <= EPSILON as f64 {
        return base_limit;
    }
    let (liquidity_score, observed_acceptance) = local_liquidity_score(
        agent_id,
        good_id,
        history,
        local_liquidity_min_sales,
        recent_sales,
        recent_purchases,
        recent_inventory_inflow,
        recent_production,
        friend_id,
        friend_sold,
        transparency,
    );
    if liquidity_score <= EPSILON as f64 {
        return base_limit;
    }
    let stock_scale = local_liquidity_stock_scale(
        agent_id,
        good_id,
        local_liquidity_min_sales,
        recent_sales,
        recent_purchases,
        recent_inventory_inflow,
        observed_acceptance,
    );
    if stock_scale <= EPSILON as f64 {
        return base_limit;
    }
    base_limit + (local_liquidity_stock_bias * stock_scale * liquidity_score)
}

#[allow(clippy::too_many_arguments)]
fn exchange_media_reserve_target_stock_limit(
    agent_id: usize,
    good_id: usize,
    history: i32,
    reserve_bias: f64,
    reserve_min_acceptance: f64,
    reserve_bootstrap_floor: f64,
    base_need: ArrayView2<'_, f32>,
    needs_level: ArrayView1<'_, f32>,
    stock_limit: ArrayView2<'_, f32>,
    purchase_price: ArrayView2<'_, f32>,
    sales_price: ArrayView2<'_, f32>,
    recent_sales: ArrayView2<'_, f32>,
    recent_purchases: ArrayView2<'_, f32>,
    recent_inventory_inflow: ArrayView2<'_, f32>,
    recent_production: ArrayView2<'_, f32>,
    friend_id: ArrayView2<'_, i32>,
    friend_sold: ArrayView3<'_, f32>,
    transparency: ArrayView3<'_, f32>,
) -> f64 {
    let base_limit = stock_limit[[agent_id, good_id]] as f64;
    if reserve_bias <= EPSILON as f64 {
        return base_limit;
    }
    if (purchase_price[[agent_id, good_id]] as f64)
        > (sales_price[[agent_id, good_id]] as f64) + (EPSILON as f64)
    {
        return base_limit;
    }
    let reserve_score = exchange_media_reserve_score(
        agent_id,
        good_id,
        history,
        reserve_min_acceptance,
        base_need,
        needs_level,
        recent_sales,
        recent_purchases,
        recent_inventory_inflow,
        recent_production,
        friend_id,
        friend_sold,
        transparency,
    );
    if reserve_score <= EPSILON as f64 {
        return base_limit;
    }
    let reserve_scale = exchange_media_reserve_stock_scale(
        agent_id,
        good_id,
        reserve_bootstrap_floor,
        base_need,
        needs_level,
        recent_sales,
        recent_purchases,
        recent_inventory_inflow,
        friend_id,
        friend_sold,
    );
    if reserve_scale <= EPSILON as f64 {
        return base_limit;
    }
    base_limit + (reserve_bias * reserve_scale * reserve_score)
}

fn exchange_media_reserve_stock_scale(
    agent_id: usize,
    good_id: usize,
    reserve_bootstrap_floor: f64,
    base_need: ArrayView2<'_, f32>,
    needs_level: ArrayView1<'_, f32>,
    recent_sales: ArrayView2<'_, f32>,
    recent_purchases: ArrayView2<'_, f32>,
    recent_inventory_inflow: ArrayView2<'_, f32>,
    friend_id: ArrayView2<'_, i32>,
    friend_sold: ArrayView3<'_, f32>,
) -> f64 {
    if agent_id >= friend_id.nrows()
        || good_id >= recent_sales.ncols()
        || agent_id >= base_need.nrows()
        || good_id >= base_need.ncols()
        || agent_id >= needs_level.len()
    {
        return 0.0;
    }
    let own_need_scale =
        ((base_need[[agent_id, good_id]] as f64) * (needs_level[agent_id] as f64)).max(0.5);
    let mut observed_acceptance = 0.0_f64;
    let mut known_count = 0usize;
    let mut accepting_count = 0usize;
    for friend_slot in 0..friend_id.ncols() {
        if friend_id[[agent_id, friend_slot]] < 0 {
            continue;
        }
        known_count += 1;
        let sold_count = friend_sold[[agent_id, friend_slot, good_id]] as f64;
        observed_acceptance += sold_count;
        if sold_count > 0.0 {
            accepting_count += 1;
        }
    }
    let acceptance_breadth = if known_count > 0 {
        accepting_count as f64 / known_count as f64
    } else {
        0.0
    };
    let own_turnover = (recent_sales[[agent_id, good_id]] as f64)
        .min(
            (recent_purchases[[agent_id, good_id]] + recent_inventory_inflow[[agent_id, good_id]])
                as f64,
        )
        .max(0.0);
    let mut own_exchange_budget = 0.0_f64;
    for other_good in 0..recent_purchases.ncols() {
        own_exchange_budget += (recent_purchases[[agent_id, other_good]]
            + recent_inventory_inflow[[agent_id, other_good]])
            as f64;
    }
    let budget_per_good = own_exchange_budget / (recent_purchases.ncols().max(1) as f64);
    let local_flow_per_partner =
        observed_acceptance.max(own_turnover) / (known_count.max(1) as f64);
    local_flow_per_partner
        .max(budget_per_good * acceptance_breadth)
        .max(own_need_scale * reserve_bootstrap_floor.max(0.0))
}

#[allow(clippy::too_many_arguments)]
fn exchange_media_reserve_score(
    agent_id: usize,
    good_id: usize,
    history: i32,
    reserve_min_acceptance: f64,
    base_need: ArrayView2<'_, f32>,
    needs_level: ArrayView1<'_, f32>,
    recent_sales: ArrayView2<'_, f32>,
    recent_purchases: ArrayView2<'_, f32>,
    recent_inventory_inflow: ArrayView2<'_, f32>,
    recent_production: ArrayView2<'_, f32>,
    friend_id: ArrayView2<'_, i32>,
    friend_sold: ArrayView3<'_, f32>,
    transparency: ArrayView3<'_, f32>,
) -> f64 {
    if agent_id >= friend_id.nrows()
        || good_id >= recent_sales.ncols()
        || agent_id >= base_need.nrows()
        || good_id >= base_need.ncols()
        || agent_id >= needs_level.len()
    {
        return 0.0;
    }
    let mut known_count = 0usize;
    let mut accepting_count = 0usize;
    let mut observed_acceptance = 0.0_f64;
    let mut transparency_sum = 0.0_f64;
    for friend_slot in 0..friend_id.ncols() {
        if friend_id[[agent_id, friend_slot]] < 0 {
            continue;
        }
        known_count += 1;
        let sold_count = friend_sold[[agent_id, friend_slot, good_id]] as f64;
        observed_acceptance += sold_count;
        if sold_count > 0.0 {
            accepting_count += 1;
            transparency_sum += transparency[[agent_id, friend_slot, good_id]] as f64;
        }
    }
    if known_count == 0 || accepting_count == 0 {
        return 0.0;
    }
    let own_need_scale =
        ((base_need[[agent_id, good_id]] as f64) * (needs_level[agent_id] as f64)).max(0.5);
    let local_need_window =
        (own_need_scale * known_count as f64 * history.max(1) as f64).max(EPSILON as f64);
    let need_normalized_acceptance = observed_acceptance / local_need_window;
    if need_normalized_acceptance < reserve_min_acceptance {
        return 0.0;
    }
    let acceptance_breadth = accepting_count as f64 / known_count as f64;
    if acceptance_breadth <= EPSILON as f64 {
        return 0.0;
    }
    let transparency_score = transparency_sum / accepting_count as f64;
    let own_sales = recent_sales[[agent_id, good_id]] as f64;
    let own_sources = (recent_purchases[[agent_id, good_id]]
        + recent_inventory_inflow[[agent_id, good_id]]
        + recent_production[[agent_id, good_id]]) as f64;
    let turnover_score = if own_sales > EPSILON as f64 || own_sources > EPSILON as f64 {
        own_sales.min(own_sources) / own_sales.max(own_sources).max(EPSILON as f64)
    } else {
        1.0
    };
    let volume_score =
        (need_normalized_acceptance / reserve_min_acceptance.max(EPSILON as f64)).clamp(0.0, 1.0);
    (transparency_score * acceptance_breadth.sqrt() * turnover_score.max(0.25) * volume_score)
        .clamp(0.0, 1.0)
}

fn local_liquidity_stock_scale(
    agent_id: usize,
    good_id: usize,
    local_liquidity_min_sales: f64,
    recent_sales: ArrayView2<'_, f32>,
    recent_purchases: ArrayView2<'_, f32>,
    recent_inventory_inflow: Option<ArrayView2<'_, f32>>,
    observed_acceptance: f64,
) -> f64 {
    let own_sales = recent_sales[[agent_id, good_id]] as f64;
    let own_sources = (recent_purchases[[agent_id, good_id]]
        + recent_inventory_inflow.map_or(0., |v| v[[agent_id, good_id]])) as f64;
    let observed_turnover = own_sales.min(own_sources).max(0.0);
    let bootstrap_floor = local_liquidity_min_sales.max(1.0);
    observed_turnover
        .max(observed_acceptance)
        .max(bootstrap_floor)
}

#[allow(clippy::too_many_arguments)]
fn local_liquidity_score(
    agent_id: usize,
    good_id: usize,
    history: i32,
    local_liquidity_min_sales: f64,
    recent_sales: ArrayView2<'_, f32>,
    recent_purchases: ArrayView2<'_, f32>,
    recent_inventory_inflow: Option<ArrayView2<'_, f32>>,
    recent_production: ArrayView2<'_, f32>,
    friend_id: ArrayView2<'_, i32>,
    friend_sold: ArrayView3<'_, f32>,
    transparency: ArrayView3<'_, f32>,
) -> (f64, f64) {
    if agent_id >= friend_id.nrows() || good_id >= recent_sales.ncols() {
        return (0.0, 0.0);
    }
    let mut known_count = 0usize;
    let mut accepting_count = 0usize;
    let mut observed_acceptance = 0.0_f64;
    let mut transparency_sum = 0.0_f64;

    for friend_slot in 0..friend_id.ncols() {
        if friend_id[[agent_id, friend_slot]] < 0 {
            continue;
        }
        known_count += 1;
        let sold_count = friend_sold[[agent_id, friend_slot, good_id]] as f64;
        observed_acceptance += sold_count;
        if sold_count > 0.0 {
            accepting_count += 1;
            transparency_sum += transparency[[agent_id, friend_slot, good_id]] as f64;
        }
    }
    if known_count == 0 || observed_acceptance < local_liquidity_min_sales {
        return (0.0, 0.0);
    }
    let acceptance_breadth = accepting_count as f64 / known_count as f64;
    if acceptance_breadth <= EPSILON as f64 {
        return (0.0, 0.0);
    }
    let transparency_score = if accepting_count > 0 {
        transparency_sum / accepting_count as f64
    } else {
        0.0
    };
    let own_sales = recent_sales[[agent_id, good_id]] as f64;
    let own_sources = (recent_purchases[[agent_id, good_id]]
        + recent_inventory_inflow.map_or(0., |v| v[[agent_id, good_id]])
        + recent_production[[agent_id, good_id]]) as f64;
    let turnover_score = if own_sales > EPSILON as f64 || own_sources > EPSILON as f64 {
        own_sales.min(own_sources) / own_sales.max(own_sources).max(EPSILON as f64)
    } else {
        1.0
    };
    let volume_scale = (local_liquidity_min_sales * history.max(1) as f64).max(1.0);
    let volume_score = (observed_acceptance / volume_scale).min(1.0);
    let score = (transparency_score * acceptance_breadth.sqrt() * turnover_score.max(0.25) * volume_score)
        .clamp(0.0, 1.0);
    (score, observed_acceptance)
}

#[allow(clippy::too_many_arguments)]
fn plan_specific_exchange_candidate<S: Stock>(
    agent_id: usize,
    need_good: usize,
    initial_transparency_for_execution: f64,
    terms: TradeTerms<'_>,
    max_need: f64,
    min_trade_quantity: f64,
    trade_rounding_buffer: f64,
    elastic_need: ArrayView1<'_, f32>,
    base_need: ArrayView2<'_, f32>,
    stock: ArrayView2<'_, S>,
    role: ArrayView2<'_, i32>,
    stock_limit: ArrayView2<'_, f32>,
    purchase_price: ArrayView2<'_, f32>,
    sales_price: ArrayView2<'_, f32>,
    needs_level: ArrayView1<'_, f32>,
    transparency: ArrayView3<'_, f32>,
    friend_ids: ArrayView2<'_, i32>,
    candidate: BasketCandidate,
) -> Option<PlannedExchangeInternal> {
    if need_good >= stock.ncols() || candidate.offer_good < 0 || candidate.friend_id < 0 {
        return None;
    }
    let offer_good = candidate.offer_good as usize;
    let friend_slot = candidate.friend_slot as usize;
    let fid = candidate.friend_id as usize;
    if offer_good >= stock.ncols()
        || offer_good == need_good
        || fid >= stock.nrows()
        || friend_slot >= friend_ids.ncols()
        || friend_ids[[agent_id, friend_slot]] != candidate.friend_id
    {
        return None;
    }

    let reciprocal_slot = find_friend_slot_scan_internal(friend_ids, fid, agent_id as i32);
    let need_transparency = terms.quote(
        transparency[[agent_id, friend_slot, need_good]],
        agent_id, fid,
        need_good,
    ) as f64;
    let receiving_transparency = if reciprocal_slot >= 0 {
        transparency[[fid, reciprocal_slot as usize, offer_good]] as f64
    } else {
        initial_transparency_for_execution
    };
    let receiving_transparency = terms.quote(
        receiving_transparency as f32,
        fid, agent_id,
        offer_good,
    ) as f64;
    let my_need_purchase_price = purchase_price[[agent_id, need_good]] as f64;
    let my_offer_sales_price = sales_price[[agent_id, offer_good]] as f64;
    let friend_need_sales_price = sales_price[[fid, need_good]] as f64;
    let friend_offer_purchase_price = purchase_price[[fid, offer_good]] as f64;

    let switch_average = ((friend_need_sales_price
        / (friend_offer_purchase_price * need_transparency).max(EPSILON as f64))
        + ((my_need_purchase_price * receiving_transparency)
            / my_offer_sales_price.max(EPSILON as f64)))
        / 2.0;

    let my_offer_need =
        effective_need_value(base_need, elastic_need, needs_level, agent_id, offer_good) as f64;
    let friend_need_scale =
        effective_need_value(base_need, elastic_need, needs_level, fid, need_good) as f64;
    let friend_offer_need =
        effective_need_value(base_need, elastic_need, needs_level, fid, offer_good) as f64;
    let mut max_exchange = (((stock[[agent_id, offer_good]].wide()) - my_offer_need)
        * receiving_transparency)
        / switch_average.max(EPSILON as f64);
    let reason_code = if max_exchange <= min_trade_quantity {
        PLAN_OFFER_SURPLUS_BELOW_MIN
    } else {
        max_exchange = max_exchange.min(max_need);
        let friend_supply =
            ((stock[[fid, need_good]].wide()) - friend_need_scale) * need_transparency;
        max_exchange = max_exchange.min(friend_supply);
        if max_exchange <= min_trade_quantity {
            PLAN_FRIEND_SUPPLY_BELOW_MIN
        } else if role[[fid, offer_good]] == ROLE_RETAILER {
            let stock_capacity = S::capacity(stock_limit[[fid, offer_good]], stock[[fid, offer_good]]);
            max_exchange = max_exchange.min(stock_capacity / switch_average.max(EPSILON as f64));
            if max_exchange <= min_trade_quantity {
                PLAN_PARTNER_CAPACITY_BELOW_MIN
            } else {
                max_exchange = (max_exchange - trade_rounding_buffer) as f32 as f64;
                if max_exchange < min_trade_quantity {
                    PLAN_ROUNDING_BUFFER_BELOW_MIN
                } else {
                    PLAN_OK
                }
            }
        } else {
            let immediate_need = friend_offer_need - (stock[[fid, offer_good]].wide());
            max_exchange = max_exchange.min(immediate_need / switch_average.max(EPSILON as f64));
            if max_exchange <= min_trade_quantity {
                PLAN_PARTNER_NEED_BELOW_MIN
            } else {
                max_exchange = (max_exchange - trade_rounding_buffer) as f32 as f64;
                if max_exchange < min_trade_quantity {
                    PLAN_ROUNDING_BUFFER_BELOW_MIN
                } else {
                    PLAN_OK
                }
            }
        }
    };

    Some(PlannedExchangeInternal {
        candidate: SearchCandidate {
            score: candidate.score,
            friend_slot: candidate.friend_slot,
            friend_id: candidate.friend_id,
            offer_good: candidate.offer_good,
            reciprocal_slot,
        },
        reason_code,
        max_exchange,
        switch_average,
        need_transparency,
        receiving_transparency,
    })
}

#[allow(clippy::too_many_arguments)]
fn plan_agent_basket_candidates_from_views(
    agent_id: usize,
    deal_type: i32,
    goods: usize,
    acquaintances: usize,
    initial_transparency: f32,
    history: i32,
    local_liquidity_stock_bias: f64,
    local_liquidity_min_sales: f64,
    aspirational_stock_target: f64,
    exchange_media_reserve_bias: f64,
    exchange_media_reserve_min_acceptance: f64,
    exchange_media_reserve_bootstrap_floor: f64,
    standardization_scores: &[f32],
    forbidden_offer_by_need: &[bool],
    elastic_need: ArrayView1<'_, f32>,
    base_need: ArrayView2<'_, f32>,
    stock: ArrayView2<'_, f32>,
    role: ArrayView2<'_, i32>,
    stock_limit: ArrayView2<'_, f32>,
    purchase_price: ArrayView2<'_, f32>,
    sales_price: ArrayView2<'_, f32>,
    needs_level: ArrayView1<'_, f32>,
    transparency: ArrayView3<'_, f32>,
    friend_id: ArrayView2<'_, i32>,
    need: ArrayView2<'_, f32>,
    recent_sales: ArrayView2<'_, f32>,
    recent_purchases: ArrayView2<'_, f32>,
    recent_inventory_inflow: ArrayView2<'_, f32>,
    recent_production: ArrayView2<'_, f32>,
    friend_sold: ArrayView3<'_, f32>,
    candidate_depth: usize,
    disable_offer_prefilter: bool,
) -> Vec<BasketCandidate> {
    if agent_id >= stock.nrows()
        || goods > stock.ncols()
        || forbidden_offer_by_need.len() < goods * goods
    {
        return Vec::new();
    }

    let friend_ids_row = friend_id.row(agent_id);
    if friend_ids_row.len() != acquaintances {
        return Vec::new();
    }

    let mut reciprocal_slots = vec![-1_i32; acquaintances];
    let mut has_known_partner = false;
    for friend_slot in 0..acquaintances {
        let fid = friend_ids_row[friend_slot];
        if fid >= 0 {
            has_known_partner = true;
            reciprocal_slots[friend_slot] =
                find_friend_slot_scan_internal(friend_id, fid as usize, agent_id as i32);
        }
    }
    if !has_known_partner {
        return Vec::new();
    }

    plan_agent_basket_candidates_from_cached_links(
        agent_id,
        deal_type,
        goods,
        acquaintances,
        initial_transparency,
        history,
        local_liquidity_stock_bias,
        local_liquidity_min_sales,
        aspirational_stock_target,
        exchange_media_reserve_bias,
        exchange_media_reserve_min_acceptance,
        exchange_media_reserve_bootstrap_floor,
        TradeTerms::plain(standardization_scores),
        forbidden_offer_by_need,
        elastic_need,
        base_need,
        stock,
        role,
        stock_limit,
        purchase_price,
        sales_price,
        needs_level,
        transparency,
        friend_ids_row,
        ArrayView1::from(&reciprocal_slots[..]),
        need,
        recent_sales,
        recent_purchases,
        recent_inventory_inflow,
        recent_production,
        friend_id,
        friend_sold,
        candidate_depth,
        disable_offer_prefilter,
    )
}

#[allow(clippy::too_many_arguments)]
fn plan_one_basket_candidate_from_cached_links<S: Stock>(
    agent_id: usize,
    need_good: usize,
    deal_type: i32,
    goods: usize,
    acquaintances: usize,
    initial_transparency: f32,
    history: i32,
    local_liquidity_stock_bias: f64,
    local_liquidity_min_sales: f64,
    aspirational_stock_target: f64,
    exchange_media_reserve_bias: f64,
    exchange_media_reserve_min_acceptance: f64,
    exchange_media_reserve_bootstrap_floor: f64,
    terms: TradeTerms<'_>,
    forbidden_offer_by_need: &[bool],
    available_offer_goods: &[usize],
    elastic_need: ArrayView1<'_, f32>,
    base_need: ArrayView2<'_, f32>,
    stock: ArrayView2<'_, S>,
    role: ArrayView2<'_, i32>,
    stock_limit: ArrayView2<'_, f32>,
    purchase_price: ArrayView2<'_, f32>,
    sales_price: ArrayView2<'_, f32>,
    needs_level: ArrayView1<'_, f32>,
    transparency: ArrayView3<'_, f32>,
    friend_ids_row: ArrayView1<'_, i32>,
    reciprocal_slots_view: ArrayView1<'_, i32>,
    need: ArrayView2<'_, f32>,
    recent_sales: ArrayView2<'_, f32>,
    recent_purchases: ArrayView2<'_, f32>,
    recent_inventory_inflow: ArrayView2<'_, f32>,
    recent_production: ArrayView2<'_, f32>,
    friend_id: ArrayView2<'_, i32>,
    friend_sold: ArrayView3<'_, f32>,
    my_stock: ArrayView1<'_, S>,
    my_sales_price: ArrayView1<'_, f32>,
    my_purchase_price: ArrayView1<'_, f32>,
    my_role: ArrayView1<'_, i32>,
    my_transparency: ArrayView2<'_, f32>,
    my_needs_level: f32,
    allow_inner_parallel: bool,
) -> Option<BasketCandidate> {
    if basket_stage_max_need(
        agent_id,
        need_good,
        deal_type,
        terms.single_inflow,
        history,
        local_liquidity_stock_bias,
        local_liquidity_min_sales,
        aspirational_stock_target,
        exchange_media_reserve_bias,
        exchange_media_reserve_min_acceptance,
        exchange_media_reserve_bootstrap_floor,
        elastic_need,
        base_need,
        stock,
        stock_limit,
        purchase_price,
        sales_price,
        needs_level,
        need,
        recent_sales,
        recent_purchases,
        recent_inventory_inflow,
        recent_production,
        friend_id,
        friend_sold,
        transparency,
    ) <= 0.0
    {
        return None;
    }

    let search_candidate = search_best_exchange_all_offer_goods_internal(
        goods,
        need_good,
        initial_transparency,
        terms,
        agent_id,
        forbidden_offer_by_need,
        available_offer_goods,
        friend_ids_row,
        reciprocal_slots_view,
        my_stock,
        my_sales_price,
        my_purchase_price,
        my_role,
        my_transparency,
        my_needs_level,
        base_need.row(agent_id),
        elastic_need,
        base_need,
        stock,
        role,
        stock_limit,
        purchase_price,
        sales_price,
        needs_level,
        transparency,
        allow_inner_parallel,
    )?;

    let order = basket_candidate_order(
        need_good,
        search_candidate.friend_slot as usize,
        search_candidate.offer_good as usize,
        goods,
        acquaintances,
    );
    Some(BasketCandidate {
        score: search_candidate.score,
        need_good: need_good as i32,
        friend_slot: search_candidate.friend_slot,
        friend_id: search_candidate.friend_id,
        offer_good: search_candidate.offer_good,
        order,
    })
}

#[allow(clippy::too_many_arguments)]
fn plan_need_basket_candidates_from_cached_links<S: Stock>(
    agent_id: usize,
    need_good: usize,
    deal_type: i32,
    goods: usize,
    acquaintances: usize,
    initial_transparency: f32,
    history: i32,
    local_liquidity_stock_bias: f64,
    local_liquidity_min_sales: f64,
    aspirational_stock_target: f64,
    exchange_media_reserve_bias: f64,
    exchange_media_reserve_min_acceptance: f64,
    exchange_media_reserve_bootstrap_floor: f64,
    terms: TradeTerms<'_>,
    forbidden_offer_by_need: &[bool],
    available_offer_goods: &[usize],
    elastic_need: ArrayView1<'_, f32>,
    base_need: ArrayView2<'_, f32>,
    stock: ArrayView2<'_, S>,
    role: ArrayView2<'_, i32>,
    stock_limit: ArrayView2<'_, f32>,
    purchase_price: ArrayView2<'_, f32>,
    sales_price: ArrayView2<'_, f32>,
    needs_level: ArrayView1<'_, f32>,
    transparency: ArrayView3<'_, f32>,
    friend_ids_row: ArrayView1<'_, i32>,
    reciprocal_slots_view: ArrayView1<'_, i32>,
    need: ArrayView2<'_, f32>,
    recent_sales: ArrayView2<'_, f32>,
    recent_purchases: ArrayView2<'_, f32>,
    recent_inventory_inflow: ArrayView2<'_, f32>,
    recent_production: ArrayView2<'_, f32>,
    friend_id: ArrayView2<'_, i32>,
    friend_sold: ArrayView3<'_, f32>,
    my_stock: ArrayView1<'_, S>,
    my_sales_price: ArrayView1<'_, f32>,
    my_purchase_price: ArrayView1<'_, f32>,
    my_role: ArrayView1<'_, i32>,
    my_transparency: ArrayView2<'_, f32>,
    my_needs_level: f32,
    candidate_depth: usize,
    allow_inner_parallel: bool,
) -> Vec<BasketCandidate> {
    if basket_stage_max_need(
        agent_id,
        need_good,
        deal_type,
        terms.single_inflow,
        history,
        local_liquidity_stock_bias,
        local_liquidity_min_sales,
        aspirational_stock_target,
        exchange_media_reserve_bias,
        exchange_media_reserve_min_acceptance,
        exchange_media_reserve_bootstrap_floor,
        elastic_need,
        base_need,
        stock,
        stock_limit,
        purchase_price,
        sales_price,
        needs_level,
        need,
        recent_sales,
        recent_purchases,
        recent_inventory_inflow,
        recent_production,
        friend_id,
        friend_sold,
        transparency,
    ) <= 0.0
    {
        return Vec::new();
    }

    let depth_limit = candidate_depth.max(1).min(goods.saturating_sub(1).max(1));
    let mut local_forbidden = forbidden_offer_by_need.to_vec();
    let mut candidates = Vec::with_capacity(depth_limit);
    for _ in 0..depth_limit {
        let Some(search_candidate) = search_best_exchange_all_offer_goods_internal(
            goods,
            need_good,
            initial_transparency,
            terms,
            agent_id,
            &local_forbidden,
            available_offer_goods,
            friend_ids_row,
            reciprocal_slots_view,
            my_stock,
            my_sales_price,
            my_purchase_price,
            my_role,
            my_transparency,
            my_needs_level,
            base_need.row(agent_id),
            elastic_need,
            base_need,
            stock,
            role,
            stock_limit,
            purchase_price,
            sales_price,
            needs_level,
            transparency,
            allow_inner_parallel,
        ) else {
            break;
        };
        if search_candidate.offer_good < 0 {
            break;
        }
        let offer_good = search_candidate.offer_good as usize;
        if offer_good >= goods {
            break;
        }
        let forbidden_index = (need_good * goods) + offer_good;
        if local_forbidden
            .get(forbidden_index)
            .copied()
            .unwrap_or(true)
        {
            break;
        }
        let order = basket_candidate_order(
            need_good,
            search_candidate.friend_slot as usize,
            offer_good,
            goods,
            acquaintances,
        );
        candidates.push(BasketCandidate {
            score: search_candidate.score,
            need_good: need_good as i32,
            friend_slot: search_candidate.friend_slot,
            friend_id: search_candidate.friend_id,
            offer_good: search_candidate.offer_good,
            order,
        });
        local_forbidden[forbidden_index] = true;
    }
    candidates
}

#[allow(clippy::too_many_arguments)]
fn build_static_basket_candidate_lists(
    agent_id: usize,
    goods: usize,
    acquaintances: usize,
    initial_transparency: f32,
    standardization_scores: &[f32],
    role: ArrayView2<'_, i32>,
    purchase_price: ArrayView2<'_, f32>,
    sales_price: ArrayView2<'_, f32>,
    transparency: ArrayView3<'_, f32>,
    friend_ids_row: ArrayView1<'_, i32>,
    reciprocal_slots_view: ArrayView1<'_, i32>,
) -> Vec<Vec<StaticBasketCandidate>> {
    build_static_basket_candidate_lists_with_precision(
        agent_id,
        goods,
        acquaintances,
        initial_transparency,
        TradeTerms::plain(standardization_scores),
        role,
        purchase_price,
        sales_price,
        transparency,
        friend_ids_row,
        reciprocal_slots_view,
        0,
        0,
    )
}

fn static_score_order(
    left: &StaticBasketCandidate,
    right: &StaticBasketCandidate,
    precision: u8,
) -> std::cmp::Ordering {
    if precision > 0 && !left.score.is_nan() && !right.score.is_nan() {
        let shift = 32 - precision;
        (right.score.to_bits() >> shift)
            .cmp(&(left.score.to_bits() >> shift))
            .then_with(|| left.order.cmp(&right.order))
    } else {
        right
            .score
            .partial_cmp(&left.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| left.order.cmp(&right.order))
    }
}

// Generated rows are already in original candidate-order. Stable byte passes
// preserve that tie break, including when a diagnostic drops low score bits.
fn sort_static_scores(candidates: &mut Vec<StaticBasketCandidate>, precision: u8) {
    if precision == 0 || candidates.iter().any(|entry| entry.score.is_nan()) {
        candidates.sort_by(|left, right| static_score_order(left, right, 0));
        return;
    }
    if candidates.len() < 2 {
        return;
    }
    let mut scratch = candidates.clone();
    for shift in (32 - precision..32).step_by(8) {
        let mut counts = [0usize; 256];
        for entry in candidates.iter() {
            counts[((!entry.score.to_bits() >> shift) & 255) as usize] += 1;
        }
        let mut total = 0;
        for count in &mut counts {
            let old = *count;
            *count = total;
            total += old;
        }
        for entry in candidates.iter() {
            let bucket = ((!entry.score.to_bits() >> shift) & 255) as usize;
            scratch[counts[bucket]] = *entry;
            counts[bucket] += 1;
        }
        std::mem::swap(candidates, &mut scratch);
    }
}

fn extend_ranked_prefix(
    row: &mut [StaticBasketCandidate],
    prefix: &mut usize,
    block_size: usize,
    precision: u8,
) {
    let end = prefix.saturating_add(block_size.max(1)).min(row.len());
    if end == *prefix {
        return;
    }
    let tail = &mut row[*prefix..];
    let count = end - *prefix;
    if count < tail.len() {
        tail.select_nth_unstable_by(count, |left, right| {
            static_score_order(left, right, precision)
        });
    }
    // Partitioning destroys original-order input, so use the explicit tie key.
    tail[..count].sort_unstable_by(|left, right| static_score_order(left, right, precision));
    *prefix = end;
}

#[allow(clippy::too_many_arguments)]
fn build_static_basket_candidate_lists_with_precision(
    agent_id: usize,
    goods: usize,
    acquaintances: usize,
    initial_transparency: f32,
    terms: TradeTerms<'_>,
    role: ArrayView2<'_, i32>,
    purchase_price: ArrayView2<'_, f32>,
    sales_price: ArrayView2<'_, f32>,
    transparency: ArrayView3<'_, f32>,
    friend_ids_row: ArrayView1<'_, i32>,
    reciprocal_slots_view: ArrayView1<'_, i32>,
    score_precision: u8,
    rank_block_size: usize,
) -> Vec<Vec<StaticBasketCandidate>> {
    let my_sales_price = sales_price.row(agent_id);
    let my_purchase_price = purchase_price.row(agent_id);
    let my_role = role.row(agent_id);
    let my_transparency = transparency.index_axis(Axis(0), agent_id);

    (0..goods)
        .into_par_iter()
        .map(|need_good| {
            let my_need_purchase_price = my_purchase_price[need_good];
            let my_need_is_producer = my_role[need_good] == ROLE_PRODUCER;
            let mut candidates = Vec::new();
            for friend_slot in 0..acquaintances {
                let friend_id = friend_ids_row[friend_slot];
                if friend_id < 0 {
                    continue;
                }
                let fid = friend_id as usize;
                let reciprocal_slot = reciprocal_slots_view[friend_slot];
                for offer_good in 0..goods {
                    if offer_good == need_good {
                        continue;
                    }
                    let receiving_transparency = if reciprocal_slot >= 0 {
                        transparency[[fid, reciprocal_slot as usize, offer_good]]
                    } else {
                        initial_transparency
                    };
                    let receiving_transparency = terms.quote(
                        receiving_transparency,
                        fid, agent_id,
                        offer_good,
                    );
                    let need_transparency = terms.quote(
                        my_transparency[[friend_slot, need_good]],
                        agent_id, fid,
                        need_good,
                    );
                    let friend_need_role = role[[fid, need_good]] as f32;
                    let friend_need_sales_price = sales_price[[fid, need_good]];

                    let mut score = (purchase_price[[fid, offer_good]]
                        / friend_need_sales_price.max(EPSILON))
                        * need_transparency;
                    score -= my_sales_price[offer_good]
                        / (my_need_purchase_price * receiving_transparency).max(EPSILON);
                    score *= my_role[offer_good] as f32;
                    score *= friend_need_role;
                    if my_need_is_producer {
                        score /= 2.0;
                    }
                    if score <= 0.0 {
                        continue;
                    }
                    candidates.push(StaticBasketCandidate {
                        score,
                        friend_slot: friend_slot as i32,
                        offer_good: offer_good as i32,
                        order: basket_candidate_order(
                            need_good,
                            friend_slot,
                            offer_good,
                            goods,
                            acquaintances,
                        ),
                    });
                }
            }
            if rank_block_size > 0 && !candidates.iter().any(|entry| entry.score.is_nan()) {
                extend_ranked_prefix(&mut candidates, &mut 0, rank_block_size, score_precision);
            } else {
                sort_static_scores(&mut candidates, score_precision);
            }
            candidates
        })
        .collect()
}

fn build_static_basket_candidate_indexes(
    static_candidate_lists: &[Vec<StaticBasketCandidate>],
    goods: usize,
    acquaintances: usize,
) -> (Vec<u128>, Vec<u128>) {
    if goods > 128 {
        let all_needs = u128::MAX;
        return (
            vec![all_needs; goods],
            vec![all_needs; goods.saturating_mul(acquaintances)],
        );
    }

    let mut offer_to_needs = vec![0_u128; goods];
    let mut offer_friend_to_needs = vec![0_u128; goods * acquaintances];

    for (need_good, candidates) in static_candidate_lists.iter().enumerate() {
        let need_mask = 1_u128 << need_good;
        for candidate in candidates {
            if candidate.offer_good < 0 || candidate.friend_slot < 0 {
                continue;
            }
            let offer_good = candidate.offer_good as usize;
            let friend_slot = candidate.friend_slot as usize;
            if offer_good >= goods || friend_slot >= acquaintances {
                continue;
            }

            offer_to_needs[offer_good] |= need_mask;
            offer_friend_to_needs[(offer_good * acquaintances) + friend_slot] |= need_mask;
        }
    }

    (offer_to_needs, offer_friend_to_needs)
}

#[derive(Clone)]
struct PreparedBasketScores {
    inputs: Vec<u32>,
    candidates: Vec<Vec<StaticBasketCandidate>>,
    score_precision: u8,
    sorted_prefix: Vec<usize>,
    dependency_indexes: Option<(Vec<u128>, Vec<u128>)>,
}

// Exact values, not a hash: stock, current needs and trade histories are not
// score inputs. They remain live inputs to feasibility checks and execution.
#[allow(clippy::too_many_arguments)]
fn basket_score_inputs(
    agent_id: usize,
    goods: usize,
    acquaintances: usize,
    initial_transparency: f32,
    terms: TradeTerms<'_>,
    role: ArrayView2<'_, i32>,
    purchase_price: ArrayView2<'_, f32>,
    sales_price: ArrayView2<'_, f32>,
    transparency: ArrayView3<'_, f32>,
    friend_id: ArrayView2<'_, i32>,
) -> (Vec<i32>, Vec<i32>, Vec<u32>) {
    let friends = friend_id.row(agent_id).to_vec();
    let reciprocal: Vec<i32> = friends
        .iter()
        .map(|&fid| {
            if fid < 0 {
                -1
            } else {
                find_friend_slot_scan_internal(friend_id, fid as usize, agent_id as i32)
            }
        })
        .collect();
    debug_assert_eq!(acquaintances, friends.len());
    let inputs = pack_quotes(
        agent_id, goods, initial_transparency, terms, role, purchase_price, sales_price,
        transparency,&friends,&reciprocal,
    );
    (friends, reciprocal, inputs)
}

#[allow(clippy::too_many_arguments)]
fn pack_quotes(
    agent_id: usize, goods: usize, initial_transparency: f32, terms: TradeTerms<'_>,
    role: ArrayView2<'_,i32>, purchase_price: ArrayView2<'_,f32>, sales_price: ArrayView2<'_,f32>,
    transparency: ArrayView3<'_,f32>, friends: &[i32], reciprocal: &[i32],
) -> Vec<u32> {
    let acquaintances = friends.len();
    let raw = terms.familiarity.is_none() && terms.standards.iter().all(|&x| x == 0.);
    let mut inputs = Vec::with_capacity(goods * (3 + 5 * acquaintances) + 2 * acquaintances);
    for good in 0..goods {
        inputs.extend([
            role[[agent_id, good]] as u32,
            purchase_price[[agent_id, good]].to_bits(),
            sales_price[[agent_id, good]].to_bits(),
        ]);
    }
    for slot in 0..acquaintances {
        let fid = friends[slot];
        inputs.push(fid as u32);
        if fid < 0 {
            inputs.resize(inputs.len() + 5 * goods, 0);
            continue;
        }
        if raw {
            let from = transparency.index_axis(Axis(0),agent_id).index_axis_move(Axis(0),slot);
            let back = (reciprocal[slot]>=0).then(|| transparency.index_axis(Axis(0),fid as usize)
                .index_axis_move(Axis(0),reciprocal[slot] as usize));
            let r = role.row(fid as usize);
            let bid = purchase_price.row(fid as usize);
            let ask = sales_price.row(fid as usize);
            for g in 0..goods {
                let other = back.as_ref().map_or(initial_transparency, |t| t[g]);
                inputs.extend([r[g] as u32,bid[g].to_bits(),ask[g].to_bits(),from[g].to_bits(),other.to_bits()]);
            }
            continue;
        }
        for good in 0..goods {
            inputs.extend([
                role[[fid as usize, good]] as u32,
                purchase_price[[fid as usize, good]].to_bits(),
                sales_price[[fid as usize, good]].to_bits(),
                terms.quote(
                    transparency[[agent_id, slot, good]],
                    agent_id, fid as usize,
                    good,
                )
                .to_bits(),
            ]);
            // A link index is not a score dependency. A missing receiving
            // link and a freshly registered link can have identical effective
            // transparency; only a change in the value requires a rebuild.
            let receiving = if reciprocal[slot] < 0 {
                initial_transparency
            } else {
                transparency[[fid as usize, reciprocal[slot] as usize, good]]
            };
            inputs.push(
                terms.quote(receiving, fid as usize, agent_id, good).to_bits(),
            );
        }
    }
    inputs
}

#[allow(clippy::too_many_arguments)]
fn prepare_basket_score_batch(
    py: Python<'_>,
    agents: &[usize],
    goods: usize,
    acquaintances: usize,
    initial_transparency: f32,
    terms: TradeTerms<'_>,
    role: ArrayView2<'_, i32>,
    purchase_price: ArrayView2<'_, f32>,
    sales_price: ArrayView2<'_, f32>,
    transparency: ArrayView3<'_, f32>,
    friend_id: ArrayView2<'_, i32>,
    provider: Option<&Bound<'_, PyAny>>,
    score_precision: u8,
    rank_block_size: usize,
    packed_scores: bool,
) -> PyResult<HashMap<usize, PreparedBasketScores>> {
    if provider.is_none() {
        return Ok(agents
            .par_iter()
            .map(|&agent| {
                let (friends, reciprocal, inputs) = basket_score_inputs(
                    agent,
                    goods,
                    acquaintances,
                    initial_transparency,
                    terms,
                    role,
                    purchase_price,
                    sales_price,
                    transparency,
                    friend_id,
                );
                let candidates = if packed_scores {
                    build_scores_from_observed_inputs(
                        goods,
                        acquaintances,
                        &inputs,
                        score_precision,
                        rank_block_size,
                    )
                } else {
                    build_static_basket_candidate_lists_with_precision(
                        agent,
                        goods,
                        acquaintances,
                        initial_transparency,
                        terms,
                        role,
                        purchase_price,
                        sales_price,
                        transparency,
                        ArrayView1::from(&friends[..]),
                        ArrayView1::from(&reciprocal[..]),
                        score_precision,
                        rank_block_size,
                    )
                };
                let sorted_prefix = initial_ranked_prefixes(&candidates, rank_block_size);
                (
                    agent,
                    PreparedBasketScores {
                        inputs,
                        candidates,
                        score_precision,
                        sorted_prefix,
                        dependency_indexes: None,
                    },
                )
            })
            .collect());
    }
    let channels = 3 + 5 * acquaintances;
    let mut packed = vec![0.0f32; agents.len() * channels * goods];
    let mut dependencies = Vec::with_capacity(agents.len());
    for (batch, &agent) in agents.iter().enumerate() {
        let (friends, reciprocal, inputs) = basket_score_inputs(
            agent,
            goods,
            acquaintances,
            initial_transparency,
            terms,
            role,
            purchase_price,
            sales_price,
            transparency,
            friend_id,
        );
        dependencies.push(inputs);
        let row = &mut packed[batch * channels * goods..(batch + 1) * channels * goods];
        for good in 0..goods {
            row[good] = purchase_price[[agent, good]];
            row[goods + good] = sales_price[[agent, good]];
            row[2 * goods + good] = role[[agent, good]] as f32;
        }
        for slot in 0..acquaintances {
            let fid = friends[slot];
            if fid < 0 {
                continue;
            }
            let fid = fid as usize;
            let channel = 3 + 5 * slot;
            for good in 0..goods {
                row[channel * goods + good] = purchase_price[[fid, good]];
                row[(channel + 1) * goods + good] = sales_price[[fid, good]];
                row[(channel + 2) * goods + good] = role[[fid, good]] as f32;
                row[(channel + 3) * goods + good] = terms.quote(
                    transparency[[agent, slot, good]],
                    agent, fid,
                    good,
                );
                let receiving = if reciprocal[slot] < 0 {
                    initial_transparency
                } else {
                    transparency[[fid, reciprocal[slot] as usize, good]]
                };
                row[(channel + 4) * goods + good] =
                    terms.quote(receiving, fid, agent, good);
            }
        }
    }
    // Only compact local quote/role/transparency data leaves Rust. No mutable
    // agent arrays or society-wide statistics are exposed to the scorer.
    let output = provider.unwrap().call1((
        packed.into_pyarray_bound(py),
        agents.len(),
        goods,
        acquaintances,
    ))?;
    let (offsets, keys): (PyReadonlyArray1<'_, u64>, PyReadonlyArray1<'_, u64>) =
        output.extract()?;
    let offsets = offsets
        .as_slice()
        .map_err(|_| PyValueError::new_err("score offsets must be contiguous"))?;
    let keys = keys
        .as_slice()
        .map_err(|_| PyValueError::new_err("score keys must be contiguous"))?;
    if offsets.len() != agents.len() * goods + 1
        || offsets[0] != 0
        || offsets.last().copied() != Some(keys.len() as u64)
        || offsets.windows(2).any(|pair| pair[0] > pair[1])
    {
        return Err(PyValueError::new_err("invalid score row offsets"));
    }
    let cells = acquaintances.saturating_mul(goods);
    let mut plans = HashMap::new();
    for (batch, (&agent, inputs)) in agents.iter().zip(dependencies).enumerate() {
        let mut candidates = Vec::with_capacity(goods);
        for need_good in 0..goods {
            let index = batch * goods + need_good;
            let row = &keys[offsets[index] as usize..offsets[index + 1] as usize];
            let mut seen = vec![false; cells];
            let mut decoded = Vec::with_capacity(row.len());
            if row.windows(2).any(|pair| pair[0] >= pair[1]) {
                return Err(PyValueError::new_err("score keys must be strictly ordered"));
            }
            for &key in row {
                let local = (key & 0xffffffff) as usize;
                let score = f32::from_bits(!((key >> 32) as u32));
                if local >= cells
                    || local % goods == need_good
                    || score <= 0.0
                    || score.is_nan()
                    || seen[local]
                {
                    return Err(PyValueError::new_err(
                        "invalid or duplicate score candidate",
                    ));
                }
                seen[local] = true;
                decoded.push(StaticBasketCandidate {
                    score,
                    friend_slot: (local / goods) as i32,
                    offer_good: (local % goods) as i32,
                    order: basket_candidate_order(
                        need_good,
                        local / goods,
                        local % goods,
                        goods,
                        acquaintances,
                    ),
                });
            }
            candidates.push(decoded);
        }
        let sorted_prefix = initial_ranked_prefixes(&candidates, 0);
        plans.insert(
            agent,
            PreparedBasketScores {
                inputs,
                candidates,
                score_precision: 0,
                sorted_prefix,
                dependency_indexes: None,
            },
        );
    }
    Ok(plans)
}

#[allow(clippy::too_many_arguments)]
fn repair_basket_score_plan(
    plan: &mut PreparedBasketScores,
    agent: usize,
    goods: usize,
    acquaintances: usize,
    initial_transparency: f32,
    terms: TradeTerms<'_>,
    friends: &[i32],
    reciprocal: &[i32],
    inputs: Vec<u32>,
    role: ArrayView2<'_, i32>,
    purchase_price: ArrayView2<'_, f32>,
    sales_price: ArrayView2<'_, f32>,
    transparency: ArrayView3<'_, f32>,
) -> Option<usize> {
    let prefix = 3 * goods;
    let stride = 1 + 5 * goods;
    if plan.inputs.len() != inputs.len()
        || inputs.len() != prefix + stride * acquaintances
        || plan.inputs[..prefix] != inputs[..prefix]
    {
        return None;
    }
    let changed: Vec<bool> = (0..acquaintances)
        .map(|slot| {
            let start = prefix + slot * stride;
            plan.inputs[start..start + stride] != inputs[start..start + stride]
        })
        .collect();
    let count = changed.iter().filter(|&&value| value).count();
    if count == 0 {
        return Some(0);
    }
    let changed_friends: Vec<i32> = friends
        .iter()
        .enumerate()
        .map(|(slot, &friend)| if changed[slot] { friend } else { -1 })
        .collect();
    // Recalculate all goods pairs for every changed friend, then merge with
    // unchanged ranked entries. No old contact's candidates survive a change.
    let replacements = build_static_basket_candidate_lists_with_precision(
        agent,
        goods,
        acquaintances,
        initial_transparency,
        terms,
        role,
        purchase_price,
        sales_price,
        transparency,
        ArrayView1::from(&changed_friends[..]),
        ArrayView1::from(reciprocal),
        plan.score_precision,
        0,
    );
    if plan
        .candidates
        .iter()
        .chain(replacements.iter())
        .flatten()
        .any(|candidate| candidate.score.is_nan())
    {
        return None;
    }
    // A rare quote/contact repair may touch a lazily ranked row. Complete its
    // ordering only after validating replacements, so failure is atomic.
    for (row, prefix) in plan.candidates.iter_mut().zip(&mut plan.sorted_prefix) {
        if *prefix < row.len() {
            row.sort_unstable_by(|left, right| {
                static_score_order(left, right, plan.score_precision)
            });
            *prefix = row.len();
        }
    }
    for (row, replacements) in plan.candidates.iter_mut().zip(replacements) {
        let capacity = row.len() + replacements.len();
        let mut old = std::mem::take(row)
            .into_iter()
            .filter(|candidate| !changed[candidate.friend_slot as usize])
            .peekable();
        let mut new = replacements.into_iter().peekable();
        let mut merged = Vec::with_capacity(capacity);
        while let (Some(left), Some(right)) = (old.peek(), new.peek()) {
            let order = static_score_order(left, right, plan.score_precision);
            if order != std::cmp::Ordering::Greater {
                merged.push(old.next().unwrap());
            } else {
                merged.push(new.next().unwrap());
            }
        }
        merged.extend(old);
        merged.extend(new);
        *row = merged;
    }
    plan.inputs = inputs;
    plan.sorted_prefix = initial_ranked_prefixes(&plan.candidates, 0);
    plan.dependency_indexes = None;
    Some(count)
}

fn initial_ranked_prefixes(rows: &[Vec<StaticBasketCandidate>], block_size: usize) -> Vec<usize> {
    rows.iter()
        .map(|row| {
            if block_size == 0 || row.iter().any(|entry| entry.score.is_nan()) {
                row.len()
            } else {
                block_size.min(row.len())
            }
        })
        .collect()
}

fn packed_plan(goods: usize, acquaintances: usize, inputs: Vec<u32>) -> PreparedBasketScores {
    let candidates = build_scores_from_observed_inputs(goods, acquaintances, &inputs, 32, 0);
    PreparedBasketScores {
        inputs,
        score_precision: 32,
        sorted_prefix: initial_ranked_prefixes(&candidates, 0),
        candidates,
        dependency_indexes: None,
    }
}

fn build_scores_from_observed_inputs(
    goods: usize,
    acquaintances: usize,
    inputs: &[u32],
    precision: u8,
    block_size: usize,
) -> Vec<Vec<StaticBasketCandidate>> {
    (0..goods)
        .into_par_iter()
        .map(|need| build_observed_row(need, goods, acquaintances, inputs, precision, block_size))
        .collect()
}

fn build_observed_row(
    need_good: usize,
    goods: usize,
    acquaintances: usize,
    inputs: &[u32],
    precision: u8,
    block_size: usize,
) -> Vec<StaticBasketCandidate> {
    let prefix = 3 * goods;
    let stride = 1 + 5 * goods;
    let own_buy = f32::from_bits(inputs[3 * need_good + 1]);
    let own_need_is_producer = inputs[3 * need_good] == ROLE_PRODUCER as u32;
    let mut candidates = Vec::new();
    for friend_slot in 0..acquaintances {
        let tile =
            &inputs[prefix + stride * friend_slot..prefix + stride * (friend_slot + 1)];
        if (tile[0] as i32) < 0 {
            continue;
        }
        let need_cell = 1 + 5 * need_good;
        let friend_role = (tile[need_cell] as i32) as f32;
        let friend_sell = f32::from_bits(tile[need_cell + 2]).max(EPSILON);
        let need_tce = f32::from_bits(tile[need_cell + 3]);
        for offer_good in 0..goods {
            if offer_good == need_good {
                continue;
            }
            let offer_cell = 1 + 5 * offer_good;
            let mut score = (f32::from_bits(tile[offer_cell + 1]) / friend_sell) * need_tce;
            score -= f32::from_bits(inputs[3 * offer_good + 2])
                / (own_buy * f32::from_bits(tile[offer_cell + 4])).max(EPSILON);
            score *= (inputs[3 * offer_good] as i32) as f32;
            score *= friend_role;
            if own_need_is_producer {
                score /= 2.0;
            }
            if score <= 0.0 {
                continue;
            }
            candidates.push(StaticBasketCandidate {
                score,
                friend_slot: friend_slot as i32,
                offer_good: offer_good as i32,
                order: basket_candidate_order(
                    need_good,
                    friend_slot,
                    offer_good,
                    goods,
                    acquaintances,
                ),
            });
        }
    }
    if block_size > 0 && !candidates.iter().any(|entry| entry.score.is_nan()) {
        extend_ranked_prefix(&mut candidates, &mut 0, block_size, precision);
    } else {
        sort_static_scores(&mut candidates, precision);
    }
    candidates
}

// An own bid is read only by its demand row. Roles, asks and every peer
// tile must still match. Rebuild the row, not just its former winner.
fn refresh_inventory_rows(
    plan: &mut PreparedBasketScores,
    inputs: &[u32],
    goods: usize,
    acquaintances: usize,
) -> Option<usize> {
    let prefix = 3 * goods;
    if plan.inputs.len() != inputs.len()
        || inputs.len() != prefix + (1 + 5 * goods) * acquaintances
        || plan.inputs[prefix..] != inputs[prefix..]
        || (0..goods).any(|g| plan.inputs[3*g] != inputs[3*g]
            || plan.inputs[3*g+2] != inputs[3*g+2])
    {
        return None;
    }
    let mut count = 0;
    for g in 0..goods {
        let j = 3*g + 1;
        if plan.inputs[j] == inputs[j] {
            continue;
        }
        let row = build_observed_row(g, goods, acquaintances, inputs, plan.score_precision, 0);
        plan.sorted_prefix[g] = row.len();
        plan.candidates[g] = row;
        plan.inputs[j] = inputs[j];
        count += 1;
    }
    if count > 0 {
        plan.dependency_indexes = None;
    }
    Some(count)
}

fn trace_session_density(log: &mut Vec<u64>, agent_id: usize, deal_type: i32,
                         scores: &[Vec<StaticBasketCandidate>], own_available: &[bool],
                         supply_available: &[bool], accept_available: &[bool], was_prepared: bool) {
    let goods = own_available.len();
    let acquaintances = supply_available.len() / goods;
    let mut live = 0usize;
    let mut pay = 0usize;
    let mut offered = 0usize;
    let mut offers = 0usize;
    for slot in 0..acquaintances {
        let cells = slot*goods..(slot+1)*goods;
        let mut available = 0;
        let mut accepted = 0;
        let mut same = 0;
        for (g,i) in cells.enumerate() {
            let can_pay = own_available[g] && accept_available[i];
            accepted += can_pay as usize;
            available += supply_available[i] as usize;
            same += (can_pay && supply_available[i]) as usize;
        }
        live += accepted * available - same;
        pay += accepted;
        offered += available;
    }
    let mut positive_live = 0;
    for (need,row) in scores.iter().enumerate() {
        offers += row.len();
        for entry in row {
            let slot = entry.friend_slot as usize;
            let payment = entry.offer_good as usize;
            positive_live += (own_available[payment] && supply_available[slot*goods+need]
                && accept_available[slot*goods+payment]) as usize;
        }
    }
    log.extend([agent_id as u64, deal_type as u64, offers as u64, offered as u64,
                pay as u64, live as u64, positive_live as u64, was_prepared as u64]);
}

fn mark_dirty_need_mask(
    mask: u128,
    goods: usize,
    dirty_needs: &mut [bool],
    static_candidate_cursors: &mut [usize],
) {
    if mask == 0 {
        return;
    }
    let limit = goods
        .min(dirty_needs.len())
        .min(static_candidate_cursors.len());
    if goods > 128 && mask == u128::MAX {
        for need_good in 0..limit {
            dirty_needs[need_good] = true;
            static_candidate_cursors[need_good] = 0;
        }
        return;
    }
    for need_good in 0..limit.min(128) {
        if ((mask >> need_good) & 1) != 0 {
            dirty_needs[need_good] = true;
            static_candidate_cursors[need_good] = 0;
        }
    }
}

fn clear_cached_need_mask(
    mask: u128,
    goods: usize,
    cached_candidates: &mut [Option<BasketCandidate>],
) {
    if mask == 0 {
        return;
    }
    let limit = goods.min(cached_candidates.len());
    if goods > 128 && mask == u128::MAX {
        for candidate in cached_candidates.iter_mut().take(limit) {
            *candidate = None;
        }
        return;
    }
    for need_good in 0..limit.min(128) {
        if ((mask >> need_good) & 1) != 0 {
            cached_candidates[need_good] = None;
        }
    }
}

fn forbid_offer_good_for_all_needs(
    forbidden_offer_by_need: &mut [bool],
    goods: usize,
    offer_good: usize,
) -> bool {
    if offer_good >= goods || forbidden_offer_by_need.len() < goods * goods {
        return false;
    }

    let mut changed = false;
    for need_good in 0..goods {
        if need_good == offer_good {
            continue;
        }
        let index = (need_good * goods) + offer_good;
        if !forbidden_offer_by_need[index] {
            forbidden_offer_by_need[index] = true;
            changed = true;
        }
    }
    changed
}

fn offer_good_exhausted_for_agent<S: Stock>(
    agent_id: usize,
    offer_good: usize,
    elastic_need: ArrayView1<'_, f32>,
    base_need: ArrayView2<'_, f32>,
    stock: ArrayView2<'_, S>,
    needs_level: ArrayView1<'_, f32>,
) -> bool {
    if agent_id >= stock.nrows() || offer_good >= stock.ncols() || offer_good >= elastic_need.len()
    {
        return true;
    }
    stock[[agent_id, offer_good]].wide()
        <= (effective_need_value(base_need, elastic_need, needs_level, agent_id, offer_good) + 1.0) as f64
}

#[allow(clippy::too_many_arguments)]
fn build_session_availability_cache<S: Stock>(
    agent_id: usize,
    goods: usize,
    acquaintances: usize,
    agent_friend_ids: &[i32],
    elastic_need: ArrayView1<'_, f32>,
    base_need: ArrayView2<'_, f32>,
    stock: ArrayView2<'_, S>,
    role: ArrayView2<'_, i32>,
    stock_limit: ArrayView2<'_, f32>,
    needs_level: ArrayView1<'_, f32>,
) -> (Vec<bool>, Vec<bool>, Vec<bool>) {
    let mut own_offer_available = vec![false; goods];
    let mut friend_supply_available = vec![false; acquaintances.saturating_mul(goods)];
    let mut friend_accept_available = vec![false; acquaintances.saturating_mul(goods)];
    if agent_id >= stock.nrows() {
        return (
            own_offer_available,
            friend_supply_available,
            friend_accept_available,
        );
    }

    for good_id in 0..goods {
        own_offer_available[good_id] = stock[[agent_id, good_id]].wide()
            > (effective_need_value(base_need, elastic_need, needs_level, agent_id, good_id) + 1.0) as f64;
    }

    for friend_slot in 0..acquaintances {
        let Some(friend_id) = agent_friend_ids.get(friend_slot).copied() else {
            continue;
        };
        if friend_id < 0 {
            continue;
        }
        let friend_idx = friend_id as usize;
        if friend_idx >= stock.nrows() {
            continue;
        }
        let base_index = friend_slot * goods;
        for good_id in 0..goods {
            friend_supply_available[base_index + good_id] = stock[[friend_idx, good_id]].wide()
                > (effective_need_value(base_need, elastic_need, needs_level, friend_idx, good_id)
                    + 1.0) as f64;
            let gift_max_level = if role[[friend_idx, good_id]] == ROLE_RETAILER {
                stock_limit[[friend_idx, good_id]] - 1.0
            } else {
                effective_need_value(base_need, elastic_need, needs_level, friend_idx, good_id)
                    - 1.0
            };
            friend_accept_available[base_index + good_id] =
                stock[[friend_idx, good_id]].wide() < gift_max_level as f64;
        }
    }

    (
        own_offer_available,
        friend_supply_available,
        friend_accept_available,
    )
}

#[allow(clippy::too_many_arguments)]
fn refresh_session_availability_good<S: Stock>(
    own_offer_available: &mut [bool],
    friend_supply_available: &mut [bool],
    friend_accept_available: &mut [bool],
    agent_id: usize,
    friend_slot: usize,
    friend_idx: usize,
    good_id: usize,
    goods: usize,
    elastic_need: ArrayView1<'_, f32>,
    base_need: ArrayView2<'_, f32>,
    stock: ArrayView2<'_, S>,
    role: ArrayView2<'_, i32>,
    stock_limit: ArrayView2<'_, f32>,
    needs_level: ArrayView1<'_, f32>,
) {
    if good_id >= goods || agent_id >= stock.nrows() || friend_idx >= stock.nrows() {
        return;
    }
    own_offer_available[good_id] = stock[[agent_id, good_id]].wide()
        > (effective_need_value(base_need, elastic_need, needs_level, agent_id, good_id) + 1.0) as f64;

    if friend_slot < friend_supply_available.len().saturating_div(goods.max(1)) {
        let index = (friend_slot * goods) + good_id;
        if index < friend_supply_available.len() && index < friend_accept_available.len() {
            friend_supply_available[index] = stock[[friend_idx, good_id]].wide()
                > (effective_need_value(base_need, elastic_need, needs_level, friend_idx, good_id)
                    + 1.0) as f64;
            let gift_max_level = if role[[friend_idx, good_id]] == ROLE_RETAILER {
                stock_limit[[friend_idx, good_id]] - 1.0
            } else {
                effective_need_value(base_need, elastic_need, needs_level, friend_idx, good_id)
                    - 1.0
            };
            friend_accept_available[index] = stock[[friend_idx, good_id]].wide() < gift_max_level as f64;
        }
    }
}

fn collect_available_offer_goods<S: Stock>(
    agent_id: usize,
    goods: usize,
    elastic_need: ArrayView1<'_, f32>,
    base_need: ArrayView2<'_, f32>,
    stock: ArrayView2<'_, S>,
    needs_level: ArrayView1<'_, f32>,
    disable_offer_prefilter: bool,
) -> Vec<usize> {
    if agent_id >= stock.nrows() {
        return Vec::new();
    }
    if disable_offer_prefilter {
        return (0..goods)
            .filter(|offer_good| *offer_good < stock.ncols() && *offer_good < elastic_need.len())
            .collect();
    }
    (0..goods)
        .filter(|offer_good| {
            *offer_good < stock.ncols()
                && *offer_good < elastic_need.len()
                && stock[[agent_id, *offer_good]].wide()
                    > (effective_need_value(
                        base_need,
                        elastic_need,
                        needs_level,
                        agent_id,
                        *offer_good,
                    ) + 1.0) as f64
        })
        .collect()
}

// Both parties remember only their own net proceeds per unit given up, and
// their remaining stock immediately AFTER the exchange, not before it.
struct SaleReceipt {
    proceeds_per_unit: f64,
    remaining: f64,
}

impl SaleReceipt {
    fn repurchase_limit(&self, cost_per_unit: f64, held: f64) -> f64 {
        if cost_per_unit < self.proceeds_per_unit * (1.0 - 1e-12) {
            return f64::INFINITY;
        }
        // A later net outflow to another use can justify replacing that much.
        // A larger target inferred from our own last sale cannot.
        (self.remaining - held).max(0.0)
    }
}

// Within a surplus turn the actor and their peer slots are fixed. Index the
// receipts by the REVERSE quote, so ordinary offers need only one lookup.
#[derive(Default)]
struct TradeMemory {
    receipts: HashMap<(usize, usize, usize), (SaleReceipt, SaleReceipt)>,
}

impl TradeMemory {
    fn record(&mut self, slot: usize, received: usize, paid: usize,
              actor: SaleReceipt, peer: SaleReceipt) {
        // Keep the opposite receipt too: splitting a repurchase across
        // multiple fills must not let it exceed the replacement need.
        self.receipts.insert((slot, paid, received), (actor, peer));
    }

    fn check(&self, plan: &mut PlannedExchangeInternal, need: usize, offer: usize,
             actor_held: f64, peer_held: f64, minimum: f64) {
        let key = (plan.candidate.friend_slot as usize, need, offer);
        let Some((actor, peer)) = self.receipts.get(&key) else { return };
        let rate = plan.switch_average;
        let actor_cost = rate / plan.receiving_transparency.max(EPSILON as f64);
        let peer_cost = 1.0 / (plan.need_transparency.max(EPSILON as f64) * rate);
        let actor_limit = actor.repurchase_limit(actor_cost, actor_held);
        // The peer receives q * rate, the actor receives q.
        let peer_limit = peer.repurchase_limit(peer_cost, peer_held) / rate;
        let limit = actor_limit.min(peer_limit);
        if limit < minimum || limit <= 0.0 {
            plan.reason_code = if actor_limit <= peer_limit {
                PLAN_ACTOR_REPURCHASE
            } else {
                PLAN_PEER_REPURCHASE
            };
        } else {
            plan.max_exchange = plan.max_exchange.min(limit);
        }
    }
}

// Keep a direction per peer while trading the same pair. A third good
// creates a new use for one side; merely switching peers does not.
struct RoundTripGuard {
    by_paid: Vec<Vec<(usize, usize)>>,
    paired: Vec<Option<usize>>,
}

impl RoundTripGuard {
    fn new(goods: usize) -> Self {
        Self { by_paid: vec![Vec::new(); goods], paired: vec![None; goods] }
    }

    fn record(&mut self, slot: usize, received: usize, paid: usize,
              dirty: &mut [bool], cursors: &mut [usize]) {
        if self.paired[paid] != Some(received) {
            for good in [received, paid] {
                if let Some(other) = self.paired[good].take() {
                    self.paired[other] = None;
                    for row in [good, other] {
                        self.by_paid[row].clear();
                        dirty[row] = true;
                        cursors[row] = 0;
                    }
                }
            }
            self.paired[paid] = Some(received);
            self.paired[received] = Some(paid);
        }
        if !self.by_paid[paid].contains(&(slot, received)) {
            self.by_paid[paid].push((slot, received));
            dirty[paid] = true;
            cursors[paid] = 0;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn first_valid_static_basket_candidate(
    gates: Option<&mut basket_gates::Gates>,
    need_good: usize,
    goods: usize,
    start_index: usize,
    forbidden_offer_row: &[bool],
    excluded_reverse: &[(usize, usize)],
    unbookable: &[(usize, usize, usize)],
    static_candidates: &mut [StaticBasketCandidate],
    sorted_prefix: &mut usize,
    rank_block_size: usize,
    score_precision: u8,
    agent_friend_ids: &[i32],
    own_offer_available: &[bool],
    friend_supply_available: &[bool],
    friend_accept_available: &[bool],
) -> Option<(BasketCandidate, usize)> {
    if forbidden_offer_row.len() < goods
        || own_offer_available.len() < goods
        || friend_supply_available.len() < agent_friend_ids.len().saturating_mul(goods)
        || friend_accept_available.len() < agent_friend_ids.len().saturating_mul(goods)
    {
        return None;
    }
    if let Some(gates) = gates {
        debug_assert_eq!(*sorted_prefix, static_candidates.len());
        return gates.first(need_good, start_index, forbidden_offer_row, excluded_reverse,
            unbookable, static_candidates, agent_friend_ids, own_offer_available,
            friend_supply_available, friend_accept_available);
    }
    let mut next = start_index;
    loop {
        for (candidate_index, candidate) in static_candidates[..*sorted_prefix]
            .iter()
            .enumerate()
            .skip(next)
        {
            let offer_good = candidate.offer_good as usize;
            let friend_slot = candidate.friend_slot as usize;
            if forbidden_offer_row[offer_good] || excluded_reverse.contains(&(friend_slot, offer_good)) {
                continue;
            }
            if unbookable.contains(&(need_good, friend_slot, offer_good)) {
                continue;
            }
            if !own_offer_available[offer_good] {
                continue;
            }
            let friend_base = friend_slot * goods;
            if !friend_supply_available[friend_base + need_good]
                || !friend_accept_available[friend_base + offer_good]
            {
                continue;
            }
            return Some((
                candidate.with_need_good(need_good, agent_friend_ids[friend_slot]),
                candidate_index,
            ));
        }
        if *sorted_prefix >= static_candidates.len() {
            return None;
        }
        next = next.max(*sorted_prefix);
        extend_ranked_prefix(
            static_candidates,
            sorted_prefix,
            rank_block_size.max(*sorted_prefix),
            score_precision,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn plan_agent_basket_candidates_from_cached_links<S: Stock>(
    agent_id: usize,
    deal_type: i32,
    goods: usize,
    acquaintances: usize,
    initial_transparency: f32,
    history: i32,
    local_liquidity_stock_bias: f64,
    local_liquidity_min_sales: f64,
    aspirational_stock_target: f64,
    exchange_media_reserve_bias: f64,
    exchange_media_reserve_min_acceptance: f64,
    exchange_media_reserve_bootstrap_floor: f64,
    terms: TradeTerms<'_>,
    forbidden_offer_by_need: &[bool],
    elastic_need: ArrayView1<'_, f32>,
    base_need: ArrayView2<'_, f32>,
    stock: ArrayView2<'_, S>,
    role: ArrayView2<'_, i32>,
    stock_limit: ArrayView2<'_, f32>,
    purchase_price: ArrayView2<'_, f32>,
    sales_price: ArrayView2<'_, f32>,
    needs_level: ArrayView1<'_, f32>,
    transparency: ArrayView3<'_, f32>,
    friend_ids_row: ArrayView1<'_, i32>,
    reciprocal_slots_view: ArrayView1<'_, i32>,
    need: ArrayView2<'_, f32>,
    recent_sales: ArrayView2<'_, f32>,
    recent_purchases: ArrayView2<'_, f32>,
    recent_inventory_inflow: ArrayView2<'_, f32>,
    recent_production: ArrayView2<'_, f32>,
    friend_id: ArrayView2<'_, i32>,
    friend_sold: ArrayView3<'_, f32>,
    candidate_depth: usize,
    disable_offer_prefilter: bool,
) -> Vec<BasketCandidate> {
    if agent_id >= stock.nrows()
        || goods > stock.ncols()
        || forbidden_offer_by_need.len() < goods * goods
        || friend_ids_row.len() != acquaintances
        || reciprocal_slots_view.len() != acquaintances
    {
        return Vec::new();
    }
    if !friend_ids_row.iter().any(|friend_id| *friend_id >= 0) {
        return Vec::new();
    }

    let my_stock = stock.row(agent_id);
    let my_sales_price = sales_price.row(agent_id);
    let my_purchase_price = purchase_price.row(agent_id);
    let my_role = role.row(agent_id);
    let my_transparency = transparency.index_axis(Axis(0), agent_id);
    let my_needs_level = needs_level[agent_id];
    let available_offer_goods = collect_available_offer_goods(
        agent_id,
        goods,
        elastic_need,
        base_need,
        stock,
        needs_level,
        disable_offer_prefilter,
    );
    if available_offer_goods.is_empty() {
        return Vec::new();
    }

    let basket_cell_count = goods.saturating_mul(goods).saturating_mul(acquaintances);
    let candidate_depth = candidate_depth.max(1);
    let mut candidates: Vec<BasketCandidate> = if candidate_depth > 1 {
        if basket_cell_count >= PARALLEL_BASKET_MIN_CELLS {
            (0..goods)
                .into_par_iter()
                .flat_map_iter(|need_good| {
                    plan_need_basket_candidates_from_cached_links(
                        agent_id,
                        need_good,
                        deal_type,
                        goods,
                        acquaintances,
                        initial_transparency,
                        history,
                        local_liquidity_stock_bias,
                        local_liquidity_min_sales,
                        aspirational_stock_target,
                        exchange_media_reserve_bias,
                        exchange_media_reserve_min_acceptance,
                        exchange_media_reserve_bootstrap_floor,
                        terms,
                        forbidden_offer_by_need,
                        &available_offer_goods,
                        elastic_need,
                        base_need,
                        stock,
                        role,
                        stock_limit,
                        purchase_price,
                        sales_price,
                        needs_level,
                        transparency,
                        friend_ids_row,
                        reciprocal_slots_view,
                        need,
                        recent_sales,
                        recent_purchases,
                        recent_inventory_inflow,
                        recent_production,
                        friend_id,
                        friend_sold,
                        my_stock,
                        my_sales_price,
                        my_purchase_price,
                        my_role,
                        my_transparency,
                        my_needs_level,
                        candidate_depth,
                        false,
                    )
                })
                .collect()
        } else {
            (0..goods)
                .flat_map(|need_good| {
                    plan_need_basket_candidates_from_cached_links(
                        agent_id,
                        need_good,
                        deal_type,
                        goods,
                        acquaintances,
                        initial_transparency,
                        history,
                        local_liquidity_stock_bias,
                        local_liquidity_min_sales,
                        aspirational_stock_target,
                        exchange_media_reserve_bias,
                        exchange_media_reserve_min_acceptance,
                        exchange_media_reserve_bootstrap_floor,
                        terms,
                        forbidden_offer_by_need,
                        &available_offer_goods,
                        elastic_need,
                        base_need,
                        stock,
                        role,
                        stock_limit,
                        purchase_price,
                        sales_price,
                        needs_level,
                        transparency,
                        friend_ids_row,
                        reciprocal_slots_view,
                        need,
                        recent_sales,
                        recent_purchases,
                        recent_inventory_inflow,
                        recent_production,
                        friend_id,
                        friend_sold,
                        my_stock,
                        my_sales_price,
                        my_purchase_price,
                        my_role,
                        my_transparency,
                        my_needs_level,
                        candidate_depth,
                        true,
                    )
                })
                .collect()
        }
    } else if basket_cell_count >= PARALLEL_BASKET_MIN_CELLS {
        (0..goods)
            .into_par_iter()
            .filter_map(|need_good| {
                plan_one_basket_candidate_from_cached_links(
                    agent_id,
                    need_good,
                    deal_type,
                    goods,
                    acquaintances,
                    initial_transparency,
                    history,
                    local_liquidity_stock_bias,
                    local_liquidity_min_sales,
                    aspirational_stock_target,
                    exchange_media_reserve_bias,
                    exchange_media_reserve_min_acceptance,
                    exchange_media_reserve_bootstrap_floor,
                    terms,
                    forbidden_offer_by_need,
                    &available_offer_goods,
                    elastic_need,
                    base_need,
                    stock,
                    role,
                    stock_limit,
                    purchase_price,
                    sales_price,
                    needs_level,
                    transparency,
                    friend_ids_row,
                    reciprocal_slots_view,
                    need,
                    recent_sales,
                    recent_purchases,
                    recent_inventory_inflow,
                    recent_production,
                    friend_id,
                    friend_sold,
                    my_stock,
                    my_sales_price,
                    my_purchase_price,
                    my_role,
                    my_transparency,
                    my_needs_level,
                    false,
                )
            })
            .collect()
    } else {
        (0..goods)
            .filter_map(|need_good| {
                plan_one_basket_candidate_from_cached_links(
                    agent_id,
                    need_good,
                    deal_type,
                    goods,
                    acquaintances,
                    initial_transparency,
                    history,
                    local_liquidity_stock_bias,
                    local_liquidity_min_sales,
                    aspirational_stock_target,
                    exchange_media_reserve_bias,
                    exchange_media_reserve_min_acceptance,
                    exchange_media_reserve_bootstrap_floor,
                    terms,
                    forbidden_offer_by_need,
                    &available_offer_goods,
                    elastic_need,
                    base_need,
                    stock,
                    role,
                    stock_limit,
                    purchase_price,
                    sales_price,
                    needs_level,
                    transparency,
                    friend_ids_row,
                    reciprocal_slots_view,
                    need,
                    recent_sales,
                    recent_purchases,
                    recent_inventory_inflow,
                    recent_production,
                    friend_id,
                    friend_sold,
                    my_stock,
                    my_sales_price,
                    my_purchase_price,
                    my_role,
                    my_transparency,
                    my_needs_level,
                    true,
                )
            })
            .collect()
    };

    candidates.sort_by(|left, right| {
        right
            .score
            .partial_cmp(&left.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| left.order.cmp(&right.order))
    });
    candidates
}

fn find_friend_slot_scan_internal(
    friend_ids: ArrayView2<'_, i32>,
    agent_id: usize,
    friend_id: i32,
) -> i32 {
    for friend_slot in 0..friend_ids.ncols() {
        if friend_ids[[agent_id, friend_slot]] == friend_id {
            return friend_slot as i32;
        }
    }
    -1
}

#[allow(clippy::too_many_arguments)]
fn ensure_friend_link_array_only(
    agent_id: usize,
    friend_id: usize,
    acquaintances: usize,
    goods: usize,
    initial_transparency: f32,
    initial_transactions: f32,
    friend_ids: &mut ArrayViewMut2<'_, i32>,
    friend_activity: &mut ArrayViewMut2<'_, f32>,
    friend_purchased: &mut ArrayViewMut3<'_, f32>,
    friend_sold: &mut ArrayViewMut3<'_, f32>,
    transparency: &mut ArrayViewMut3<'_, f32>,
) -> i32 {
    for friend_slot in 0..acquaintances {
        if friend_ids[[friend_id, friend_slot]] == agent_id as i32 {
            return friend_slot as i32;
        }
    }

    let mut target_slot = None;
    for friend_slot in 0..acquaintances {
        if friend_ids[[friend_id, friend_slot]] < 0 {
            target_slot = Some(friend_slot);
            break;
        }
    }
    let target_slot = target_slot.unwrap_or_else(|| {
        let mut best_slot = 0usize;
        let mut best_activity = friend_activity[[friend_id, 0]];
        for friend_slot in 1..acquaintances {
            let activity = friend_activity[[friend_id, friend_slot]];
            if activity < best_activity {
                best_activity = activity;
                best_slot = friend_slot;
            }
        }
        best_slot
    });

    friend_ids[[friend_id, target_slot]] = agent_id as i32;
    friend_activity[[friend_id, target_slot]] = initial_transactions;
    for good_id in 0..goods {
        friend_purchased[[friend_id, target_slot, good_id]] = 0.0;
        friend_sold[[friend_id, target_slot, good_id]] = 0.0;
        transparency[[friend_id, target_slot, good_id]] = initial_transparency;
    }
    target_slot as i32
}

#[pyfunction]
fn run_exchange_stage(
    py: Python<'_>,
    runner: PyObject,
    agent_id: usize,
    deal_type: i32,
) -> PyResult<(i32, i32, f64, f64)> {
    let runner = runner.bind(py);
    let state = runner.getattr("state")?;
    let market = runner.getattr("market")?;
    let config = runner.getattr("config")?;

    let goods: usize = config.getattr("goods")?.extract()?;
    let acquaintances: usize = config.getattr("acquaintances")?.extract()?;
    let initial_transparency_for_execution: f64 =
        config.getattr("initial_transparency")?.extract()?;
    let initial_transparency = initial_transparency_for_execution as f32;
    let history: i32 = config.getattr("history")?.extract()?;
    let local_liquidity_stock_bias: f64 = config
        .getattr("experimental_local_liquidity_stock_bias")?
        .extract()?;
    let local_liquidity_min_sales: f64 = config
        .getattr("experimental_local_liquidity_min_sales")?
        .extract()?;
    let aspirational_stock_target: f64 = config
        .getattr("experimental_aspirational_stock_target")?
        .extract()?;
    let exchange_media_reserve_bias: f64 = config
        .getattr("experimental_exchange_media_reserve_bias")?
        .extract()?;
    let exchange_media_reserve_min_acceptance: f64 = config
        .getattr("experimental_exchange_media_reserve_min_acceptance")?
        .extract()?;
    let exchange_media_reserve_bootstrap_floor: f64 = config
        .getattr("experimental_exchange_media_reserve_bootstrap_floor")?
        .extract()?;
    let min_trade_quantity: f64 = config.getattr("min_trade_quantity")?.extract()?;
    let trade_rounding_buffer: f64 = config.getattr("trade_rounding_buffer")?.extract()?;
    let max_attempts = goods * acquaintances;
    let initial_transactions = 2.0_f32;

    if deal_type != CONSUMPTION_DEAL && deal_type != SURPLUS_DEAL {
        return Err(PyValueError::new_err(
            "deal_type must be 1 (surplus) or 2 (consumption)",
        ));
    }

    let mut totals = ExchangeStageTotals::default();
    let mut changed_agents: HashSet<usize> = HashSet::new();

    {
        let market_elastic_need: PyReadonlyArray1<'_, f32> =
            market.getattr("elastic_need")?.extract()?;
        let base_need: PyReadonlyArray2<'_, f32> = state.getattr("base_need")?.extract()?;
        let mut market_periodic_tce_cost: PyReadwriteArray1<'_, f32> =
            market.getattr("periodic_tce_cost")?.extract()?;
        let mut stock: PyReadwriteArray2<'_, f32> = state.getattr("stock")?.extract()?;
        let role: PyReadonlyArray2<'_, i32> = state.getattr("role")?.extract()?;
        let stock_limit: PyReadonlyArray2<'_, f32> = state.getattr("stock_limit")?.extract()?;
        let purchase_price: PyReadonlyArray2<'_, f32> =
            state.getattr("purchase_price")?.extract()?;
        let sales_price: PyReadonlyArray2<'_, f32> = state.getattr("sales_price")?.extract()?;
        let needs_level: PyReadonlyArray1<'_, f32> = state.getattr("needs_level")?.extract()?;
        let mut transparency: PyReadwriteArray3<'_, f32> =
            state.getattr("transparency")?.extract()?;
        let mut friend_id: PyReadwriteArray2<'_, i32> = state.getattr("friend_id")?.extract()?;
        let mut need: PyReadwriteArray2<'_, f32> = state.getattr("need")?.extract()?;
        let recent_production: PyReadonlyArray2<'_, f32> =
            state.getattr("recent_production")?.extract()?;
        let mut recent_sales: PyReadwriteArray2<'_, f32> =
            state.getattr("recent_sales")?.extract()?;
        let mut recent_purchases: PyReadwriteArray2<'_, f32> =
            state.getattr("recent_purchases")?.extract()?;
        let mut sold_this_period: PyReadwriteArray2<'_, f32> =
            state.getattr("sold_this_period")?.extract()?;
        let mut purchased_this_period: PyReadwriteArray2<'_, f32> =
            state.getattr("purchased_this_period")?.extract()?;
        let mut recent_inventory_inflow: PyReadwriteArray2<'_, f32> =
            state.getattr("recent_inventory_inflow")?.extract()?;
        let mut recent_purchase_value: PyReadwriteArray2<'_, f32> =
            state.getattr("recent_purchase_value")?.extract()?;
        let mut recent_sales_value: PyReadwriteArray2<'_, f32> =
            state.getattr("recent_sales_value")?.extract()?;
        let mut recent_inventory_inflow_value: PyReadwriteArray2<'_, f32> =
            state.getattr("recent_inventory_inflow_value")?.extract()?;
        let mut purchase_times: PyReadwriteArray2<'_, i32> =
            state.getattr("purchase_times")?.extract()?;
        let mut sales_times: PyReadwriteArray2<'_, i32> =
            state.getattr("sales_times")?.extract()?;
        let mut sum_period_purchase_value: PyReadwriteArray2<'_, f32> =
            state.getattr("sum_period_purchase_value")?.extract()?;
        let mut sum_period_sales_value: PyReadwriteArray2<'_, f32> =
            state.getattr("sum_period_sales_value")?.extract()?;
        let mut friend_activity: PyReadwriteArray2<'_, f32> =
            state.getattr("friend_activity")?.extract()?;
        let mut friend_purchased: PyReadwriteArray3<'_, f32> =
            state.getattr("friend_purchased")?.extract()?;
        let mut friend_sold: PyReadwriteArray3<'_, f32> =
            state.getattr("friend_sold")?.extract()?;
        let trade = state.getattr("trade")?;
        let mut proposal_friend_slot: PyReadwriteArray1<'_, i32> =
            trade.getattr("proposal_friend_slot")?.extract()?;
        let mut proposal_target_agent: PyReadwriteArray1<'_, i32> =
            trade.getattr("proposal_target_agent")?.extract()?;
        let mut proposal_need_good: PyReadwriteArray1<'_, i32> =
            trade.getattr("proposal_need_good")?.extract()?;
        let mut proposal_offer_good: PyReadwriteArray1<'_, i32> =
            trade.getattr("proposal_offer_good")?.extract()?;
        let mut proposal_quantity: PyReadwriteArray1<'_, f32> =
            trade.getattr("proposal_quantity")?.extract()?;
        let mut proposal_score: PyReadwriteArray1<'_, f32> =
            trade.getattr("proposal_score")?.extract()?;
        let mut accepted_mask: PyReadwriteArray1<'_, bool> =
            trade.getattr("accepted_mask")?.extract()?;
        let mut accepted_quantity: PyReadwriteArray1<'_, f32> =
            trade.getattr("accepted_quantity")?.extract()?;

        let mut market_periodic_tce_cost = market_periodic_tce_cost.as_array_mut();
        let mut stock = stock.as_array_mut();
        let role = role.as_array();
        let stock_limit = stock_limit.as_array();
        let purchase_price = purchase_price.as_array();
        let sales_price = sales_price.as_array();
        let needs_level = needs_level.as_array();
        let mut transparency = transparency.as_array_mut();
        let mut friend_id = friend_id.as_array_mut();
        let mut need = need.as_array_mut();
        let recent_production = recent_production.as_array();
        let mut recent_sales = recent_sales.as_array_mut();
        let mut recent_purchases = recent_purchases.as_array_mut();
        let mut sold_this_period = sold_this_period.as_array_mut();
        let mut purchased_this_period = purchased_this_period.as_array_mut();
        let mut recent_inventory_inflow = recent_inventory_inflow.as_array_mut();
        let mut recent_purchase_value = recent_purchase_value.as_array_mut();
        let mut recent_sales_value = recent_sales_value.as_array_mut();
        let mut recent_inventory_inflow_value = recent_inventory_inflow_value.as_array_mut();
        let mut purchase_times = purchase_times.as_array_mut();
        let mut sales_times = sales_times.as_array_mut();
        let mut sum_period_purchase_value = sum_period_purchase_value.as_array_mut();
        let mut sum_period_sales_value = sum_period_sales_value.as_array_mut();
        let mut friend_activity = friend_activity.as_array_mut();
        let mut friend_purchased = friend_purchased.as_array_mut();
        let mut friend_sold = friend_sold.as_array_mut();
        let mut proposal_friend_slot = proposal_friend_slot.as_array_mut();
        let mut proposal_target_agent = proposal_target_agent.as_array_mut();
        let mut proposal_need_good = proposal_need_good.as_array_mut();
        let mut proposal_offer_good = proposal_offer_good.as_array_mut();
        let mut proposal_quantity = proposal_quantity.as_array_mut();
        let mut proposal_score = proposal_score.as_array_mut();
        let mut accepted_mask = accepted_mask.as_array_mut();
        let mut accepted_quantity = accepted_quantity.as_array_mut();
        let elastic_need = market_elastic_need.as_array();
        let base_need = base_need.as_array();

        let agent_friend_ids: Vec<i32> = (0..acquaintances)
            .map(|friend_slot| friend_id[[agent_id, friend_slot]])
            .collect();
        let mut reciprocal_slots = vec![-1_i32; acquaintances];
        let mut has_known_partner = false;
        for friend_slot in 0..acquaintances {
            let fid = agent_friend_ids[friend_slot];
            if fid >= 0 {
                has_known_partner = true;
                reciprocal_slots[friend_slot] =
                    find_friend_slot_scan_internal(friend_id.view(), fid as usize, agent_id as i32);
            }
        }
        if !has_known_partner {
            return Ok((0, 0, 0.0, 0.0));
        }

        let mut forbidden_gifts = vec![false; goods];
        let mut base_offer_goods: Vec<i32> = Vec::with_capacity(goods);
        let mut candidate_offer_goods: Vec<i32> = Vec::with_capacity(goods);

        for need_good in 0..goods {
            let target_stock_limit = if deal_type == SURPLUS_DEAL {
                let base_target_stock_limit = surplus_target_stock_limit(
                    agent_id,
                    need_good,
                    history,
                    local_liquidity_stock_bias,
                    local_liquidity_min_sales,
                    elastic_need,
                    stock_limit,
                    needs_level,
                    recent_sales.view(),
                    recent_purchases.view(),
                    Some(recent_inventory_inflow.view()),
                    recent_production,
                    friend_id.view(),
                    friend_sold.view(),
                    transparency.view(),
                );
                let aspirational_target = aspirational_stock_target_for_good(
                    agent_id,
                    need_good,
                    aspirational_stock_target,
                    elastic_need,
                    base_need,
                    stock_limit,
                    needs_level,
                );
                let exchange_media_reserve_target = exchange_media_reserve_target_stock_limit(
                    agent_id,
                    need_good,
                    history,
                    exchange_media_reserve_bias,
                    exchange_media_reserve_min_acceptance,
                    exchange_media_reserve_bootstrap_floor,
                    base_need,
                    needs_level,
                    stock_limit,
                    purchase_price,
                    sales_price,
                    recent_sales.view(),
                    recent_purchases.view(),
                    recent_inventory_inflow.view(),
                    recent_production,
                    friend_id.view(),
                    friend_sold.view(),
                    transparency.view(),
                );
                base_target_stock_limit
                    .max(aspirational_target)
                    .max(exchange_media_reserve_target)
            } else {
                stock_limit[[agent_id, need_good]] as f64
            };
            let current_need =
                effective_need_value(base_need, elastic_need, needs_level, agent_id, need_good);
            if deal_type == CONSUMPTION_DEAL {
                if stock[[agent_id, need_good]] >= current_need {
                    continue;
                }
            } else {
                let legacy_surplus_signal = recent_sales[[agent_id, need_good]]
                    > (recent_production[[agent_id, need_good]] - current_need);
                let local_liquidity_signal = target_stock_limit
                    > (stock_limit[[agent_id, need_good]] as f64) + (EPSILON as f64);
                let aspirational_target = aspirational_stock_target_for_good(
                    agent_id,
                    need_good,
                    aspirational_stock_target,
                    elastic_need,
                    base_need,
                    stock_limit,
                    needs_level,
                );
                let aspirational_stock_signal = aspirational_target > EPSILON as f64
                    && (stock[[agent_id, need_good]] as f64)
                        < aspirational_target - (EPSILON as f64);
                if !(legacy_surplus_signal || local_liquidity_signal || aspirational_stock_signal)
                    || (stock[[agent_id, need_good]] as f64)
                        >= target_stock_limit - (current_need as f64)
                {
                    continue;
                }
            }

            forbidden_gifts.fill(false);
            base_offer_goods.clear();
            for offer_good in 0..goods {
                if stock[[agent_id, offer_good]]
                    <= (effective_need_value(
                        base_need,
                        elastic_need,
                        needs_level,
                        agent_id,
                        offer_good,
                    ) + 1.0)
                {
                    continue;
                }
                base_offer_goods.push(offer_good as i32);
            }
            let mut attempts = 0usize;
            while attempts < max_attempts {
                let max_need = if deal_type == CONSUMPTION_DEAL {
                    let remaining_need = need[[agent_id, need_good]] as f64;
                    if remaining_need < 1.0 {
                        break;
                    }
                    remaining_need
                } else {
                    if (stock[[agent_id, need_good]] as f64) >= target_stock_limit {
                        break;
                    }
                    (target_stock_limit - (stock[[agent_id, need_good]] as f64)).max(0.0)
                };

                candidate_offer_goods.clear();
                for offer_good_raw in &base_offer_goods {
                    let offer_good = *offer_good_raw as usize;
                    if offer_good == need_good || forbidden_gifts[offer_good] {
                        continue;
                    }
                    candidate_offer_goods.push(*offer_good_raw);
                }
                if candidate_offer_goods.is_empty() {
                    break;
                }

                let plan = plan_exchange_stage_candidate(
                    agent_id,
                    need_good,
                    goods,
                    initial_transparency,
                    initial_transparency_for_execution,
                    max_need,
                    min_trade_quantity,
                    trade_rounding_buffer,
                    elastic_need,
                    base_need,
                    stock.view(),
                    role,
                    stock_limit,
                    purchase_price,
                    sales_price,
                    needs_level,
                    transparency.view(),
                    ArrayView1::from(&agent_friend_ids[..]),
                    ArrayView1::from(&reciprocal_slots[..]),
                    ArrayView1::from(&candidate_offer_goods[..]),
                );
                let Some(plan) = plan else {
                    break;
                };

                totals.proposed_count += 1;
                if plan.reason_code != PLAN_OK {
                    if plan.candidate.offer_good >= 0 {
                        let offer_good = plan.candidate.offer_good as usize;
                        if offer_good < goods {
                            forbidden_gifts[offer_good] = true;
                        }
                    }
                    attempts += 1;
                    continue;
                }

                let friend_idx = plan.candidate.friend_id as usize;
                let offer_good = plan.candidate.offer_good as usize;
                let friend_slot = plan.candidate.friend_slot as usize;
                let reciprocal_slot = if plan.candidate.reciprocal_slot >= 0 {
                    plan.candidate.reciprocal_slot as usize
                } else {
                    let ensured_slot = ensure_friend_link_array_only(
                        agent_id,
                        friend_idx,
                        acquaintances,
                        goods,
                        initial_transparency,
                        initial_transactions,
                        &mut friend_id,
                        &mut friend_activity,
                        &mut friend_purchased,
                        &mut friend_sold,
                        &mut transparency,
                    ) as usize;
                    reciprocal_slots[friend_slot] = ensured_slot as i32;
                    changed_agents.insert(friend_idx);
                    ensured_slot
                };

                let max_exchange = plan.max_exchange;
                let remaining_need_after_trade = max_need - max_exchange;
                let my_gift_out = (max_exchange * plan.switch_average)
                    / plan.receiving_transparency.max(EPSILON as f64);
                let friend_need_out = max_exchange / plan.need_transparency.max(EPSILON as f64);
                let friend_gift_in = max_exchange * plan.switch_average;

                if deal_type == SURPLUS_DEAL {
                    stock[[agent_id, need_good]] += max_exchange as f32;
                    recent_inventory_inflow[[agent_id, need_good]] += max_exchange as f32;
                    totals.inventory_trade_volume += max_exchange;
                } else {
                    need[[agent_id, need_good]] -= max_exchange as f32;
                    if need[[agent_id, need_good]] < min_trade_quantity as f32 {
                        need[[agent_id, need_good]] = 0.0;
                    }
                }

                recent_sales[[agent_id, offer_good]] += friend_gift_in as f32;
                sold_this_period[[agent_id, offer_good]] += friend_gift_in as f32;
                recent_purchases[[agent_id, need_good]] += max_exchange as f32;
                purchased_this_period[[agent_id, need_good]] += max_exchange as f32;
                stock[[agent_id, offer_good]] -= my_gift_out as f32;
                if stock[[agent_id, offer_good]] < 0.0 {
                    stock[[agent_id, offer_good]] = 0.0;
                }

                stock[[friend_idx, need_good]] -= friend_need_out as f32;
                if stock[[friend_idx, need_good]] < 0.0 {
                    stock[[friend_idx, need_good]] = 0.0;
                }
                stock[[friend_idx, offer_good]] += friend_gift_in as f32;
                recent_inventory_inflow[[friend_idx, offer_good]] += friend_gift_in as f32;
                totals.inventory_trade_volume += friend_gift_in;

                add_assign_like_numpy_float32(
                    &mut market_periodic_tce_cost[need_good],
                    (friend_need_out - max_exchange).max(0.0),
                );
                add_assign_like_numpy_float32(
                    &mut market_periodic_tce_cost[offer_good],
                    (my_gift_out - friend_gift_in).max(0.0),
                );

                recent_sales[[friend_idx, need_good]] += friend_need_out as f32;
                sold_this_period[[friend_idx, need_good]] += friend_need_out as f32;
                recent_purchases[[friend_idx, offer_good]] += friend_gift_in as f32;
                purchased_this_period[[friend_idx, offer_good]] += friend_gift_in as f32;

                purchase_times[[agent_id, need_good]] += 1;
                sales_times[[agent_id, offer_good]] += 1;
                purchase_times[[friend_idx, offer_good]] += 1;
                sales_times[[friend_idx, need_good]] += 1;

                friend_activity[[agent_id, friend_slot]] += 1.0;
                friend_purchased[[agent_id, friend_slot, need_good]] += 1.0;
                friend_sold[[agent_id, friend_slot, offer_good]] += 1.0;
                friend_activity[[friend_idx, reciprocal_slot]] += 1.0;
                friend_purchased[[friend_idx, reciprocal_slot, offer_good]] += 1.0;
                friend_sold[[friend_idx, reciprocal_slot, need_good]] += 1.0;

                let my_need_purchase_price = purchase_price[[agent_id, need_good]];
                let my_offer_sales_price = sales_price[[agent_id, offer_good]];
                let friend_need_sales_price = sales_price[[friend_idx, need_good]];
                let friend_offer_purchase_price = purchase_price[[friend_idx, offer_good]];
                let exchange_value_to_me = exchange_value_to_me_like_numpy_float32(
                    my_need_purchase_price,
                    my_offer_sales_price,
                    plan.switch_average,
                    plan.receiving_transparency,
                );
                let exchange_value_to_friend = exchange_value_to_friend_like_numpy_float32(
                    friend_offer_purchase_price,
                    friend_need_sales_price,
                    plan.switch_average,
                    plan.need_transparency,
                );
                let my_value_correction = exchange_value_to_me.max(EPSILON as f64).sqrt();
                let friend_value_correction = exchange_value_to_friend.max(EPSILON as f64).sqrt();
                let my_purchase_unit_value =
                    div_like_numpy_float32(my_need_purchase_price, my_value_correction);
                let my_sales_unit_value =
                    mul_like_numpy_float32(my_offer_sales_price, my_value_correction);
                let friend_purchase_unit_value =
                    div_like_numpy_float32(friend_offer_purchase_price, friend_value_correction);
                let friend_sales_unit_value =
                    mul_like_numpy_float32(friend_need_sales_price, friend_value_correction);

                add_assign_like_numpy_float32(
                    &mut recent_purchase_value[[agent_id, need_good]],
                    max_exchange * my_purchase_unit_value,
                );
                add_assign_like_numpy_float32(
                    &mut recent_sales_value[[agent_id, offer_good]],
                    friend_gift_in * my_sales_unit_value,
                );
                add_assign_like_numpy_float32(
                    &mut recent_purchase_value[[friend_idx, offer_good]],
                    friend_gift_in * friend_purchase_unit_value,
                );
                add_assign_like_numpy_float32(
                    &mut recent_sales_value[[friend_idx, need_good]],
                    friend_need_out * friend_sales_unit_value,
                );
                if deal_type == SURPLUS_DEAL {
                    add_assign_like_numpy_float32(
                        &mut recent_inventory_inflow_value[[agent_id, need_good]],
                        max_exchange * my_purchase_unit_value,
                    );
                }
                add_assign_like_numpy_float32(
                    &mut recent_inventory_inflow_value[[friend_idx, offer_good]],
                    friend_gift_in * friend_purchase_unit_value,
                );

                if my_value_correction > 1.0 && friend_value_correction > 1.0 {
                    add_assign_like_numpy_float32(
                        &mut sum_period_purchase_value[[agent_id, need_good]],
                        my_purchase_unit_value,
                    );
                    add_assign_like_numpy_float32(
                        &mut sum_period_sales_value[[agent_id, offer_good]],
                        my_sales_unit_value,
                    );
                    add_assign_like_numpy_float32(
                        &mut sum_period_purchase_value[[friend_idx, offer_good]],
                        friend_purchase_unit_value,
                    );
                    add_assign_like_numpy_float32(
                        &mut sum_period_sales_value[[friend_idx, need_good]],
                        friend_sales_unit_value,
                    );
                }

                proposal_friend_slot[agent_id] = friend_slot as i32;
                proposal_target_agent[agent_id] = friend_idx as i32;
                proposal_need_good[agent_id] = need_good as i32;
                proposal_offer_good[agent_id] = offer_good as i32;
                proposal_quantity[agent_id] = max_exchange as f32;
                proposal_score[agent_id] = plan.candidate.score;
                accepted_mask[agent_id] = true;
                accepted_quantity[agent_id] = max_exchange as f32;

                totals.accepted_count += 1;
                totals.accepted_volume += max_exchange;

                let exhausted_gift =
                    remaining_need_after_trade >= 1.0 && stock[[agent_id, offer_good]] < 1.0;
                if exhausted_gift {
                    forbidden_gifts[offer_good] = true;
                }
                attempts += 1;
            }
        }
    }

    if !changed_agents.is_empty() {
        let mut changed_list: Vec<usize> = changed_agents.into_iter().collect();
        changed_list.sort_unstable();
        runner.call_method1("_sync_friend_slot_maps", (changed_list,))?;
    }

    Ok((
        totals.proposed_count,
        totals.accepted_count,
        totals.accepted_volume,
        totals.inventory_trade_volume,
    ))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn execute_planned_parallel_phenomenon_batch(
    py: Python<'_>,
    runner: PyObject,
    deal_type: i32,
    agent_ids: PyReadonlyArray1<'_, i32>,
    need_goods: PyReadonlyArray1<'_, i32>,
    max_needs: PyReadonlyArray1<'_, f64>,
    scores: PyReadonlyArray1<'_, f32>,
    friend_slots: PyReadonlyArray1<'_, i32>,
    friend_ids_input: PyReadonlyArray1<'_, i32>,
    offer_goods: PyReadonlyArray1<'_, i32>,
    reciprocal_slots_input: PyReadonlyArray1<'_, i32>,
    max_exchanges: PyReadonlyArray1<'_, f64>,
    switch_averages: PyReadonlyArray1<'_, f64>,
    need_transparencies: PyReadonlyArray1<'_, f64>,
    receiving_transparencies: PyReadonlyArray1<'_, f64>,
) -> PyResult<(i32, f64, f64, f64)> {
    if deal_type != CONSUMPTION_DEAL && deal_type != SURPLUS_DEAL {
        return Err(PyValueError::new_err(
            "deal_type must be 1 (surplus) or 2 (consumption)",
        ));
    }

    let runner = runner.bind(py);
    let state = runner.getattr("state")?;
    let market = runner.getattr("market")?;
    let config = runner.getattr("config")?;

    let goods: usize = config.getattr("goods")?.extract()?;
    let acquaintances: usize = config.getattr("acquaintances")?.extract()?;
    let initial_transparency: f32 = config.getattr("initial_transparency")?.extract()?;
    let min_trade_quantity: f64 = config.getattr("min_trade_quantity")?.extract()?;
    let initial_transactions = 2.0_f32;

    let agent_ids = agent_ids.as_array();
    let need_goods = need_goods.as_array();
    let max_needs = max_needs.as_array();
    let scores = scores.as_array();
    let friend_slots = friend_slots.as_array();
    let friend_ids_input = friend_ids_input.as_array();
    let offer_goods = offer_goods.as_array();
    let reciprocal_slots_input = reciprocal_slots_input.as_array();
    let max_exchanges = max_exchanges.as_array();
    let switch_averages = switch_averages.as_array();
    let need_transparencies = need_transparencies.as_array();
    let receiving_transparencies = receiving_transparencies.as_array();
    let count = agent_ids.len();
    if need_goods.len() != count
        || max_needs.len() != count
        || scores.len() != count
        || friend_slots.len() != count
        || friend_ids_input.len() != count
        || offer_goods.len() != count
        || reciprocal_slots_input.len() != count
        || max_exchanges.len() != count
        || switch_averages.len() != count
        || need_transparencies.len() != count
        || receiving_transparencies.len() != count
    {
        return Err(PyValueError::new_err(
            "all planned exchange arrays must have the same length",
        ));
    }

    let mut market_periodic_tce_cost: PyReadwriteArray1<'_, f32> =
        market.getattr("periodic_tce_cost")?.extract()?;
    let mut stock: PyReadwriteArray2<'_, f32> = state.getattr("stock")?.extract()?;
    let purchase_price: PyReadonlyArray2<'_, f32> = state.getattr("purchase_price")?.extract()?;
    let sales_price: PyReadonlyArray2<'_, f32> = state.getattr("sales_price")?.extract()?;
    let mut transparency: PyReadwriteArray3<'_, f32> = state.getattr("transparency")?.extract()?;
    let mut friend_id: PyReadwriteArray2<'_, i32> = state.getattr("friend_id")?.extract()?;
    let mut need: PyReadwriteArray2<'_, f32> = state.getattr("need")?.extract()?;
    let mut recent_sales: PyReadwriteArray2<'_, f32> = state.getattr("recent_sales")?.extract()?;
    let mut recent_purchases: PyReadwriteArray2<'_, f32> =
        state.getattr("recent_purchases")?.extract()?;
    let mut sold_this_period: PyReadwriteArray2<'_, f32> =
        state.getattr("sold_this_period")?.extract()?;
    let mut purchased_this_period: PyReadwriteArray2<'_, f32> =
        state.getattr("purchased_this_period")?.extract()?;
    let mut recent_inventory_inflow: PyReadwriteArray2<'_, f32> =
        state.getattr("recent_inventory_inflow")?.extract()?;
    let mut recent_purchase_value: PyReadwriteArray2<'_, f32> =
        state.getattr("recent_purchase_value")?.extract()?;
    let mut recent_sales_value: PyReadwriteArray2<'_, f32> =
        state.getattr("recent_sales_value")?.extract()?;
    let mut recent_inventory_inflow_value: PyReadwriteArray2<'_, f32> =
        state.getattr("recent_inventory_inflow_value")?.extract()?;
    let mut purchase_times: PyReadwriteArray2<'_, i32> =
        state.getattr("purchase_times")?.extract()?;
    let mut sales_times: PyReadwriteArray2<'_, i32> = state.getattr("sales_times")?.extract()?;
    let mut sum_period_purchase_value: PyReadwriteArray2<'_, f32> =
        state.getattr("sum_period_purchase_value")?.extract()?;
    let mut sum_period_sales_value: PyReadwriteArray2<'_, f32> =
        state.getattr("sum_period_sales_value")?.extract()?;
    let mut friend_activity: PyReadwriteArray2<'_, f32> =
        state.getattr("friend_activity")?.extract()?;
    let mut friend_purchased: PyReadwriteArray3<'_, f32> =
        state.getattr("friend_purchased")?.extract()?;
    let mut friend_sold: PyReadwriteArray3<'_, f32> = state.getattr("friend_sold")?.extract()?;
    let trade = state.getattr("trade")?;
    let mut proposal_friend_slot: PyReadwriteArray1<'_, i32> =
        trade.getattr("proposal_friend_slot")?.extract()?;
    let mut proposal_target_agent: PyReadwriteArray1<'_, i32> =
        trade.getattr("proposal_target_agent")?.extract()?;
    let mut proposal_need_good: PyReadwriteArray1<'_, i32> =
        trade.getattr("proposal_need_good")?.extract()?;
    let mut proposal_offer_good: PyReadwriteArray1<'_, i32> =
        trade.getattr("proposal_offer_good")?.extract()?;
    let mut proposal_quantity: PyReadwriteArray1<'_, f32> =
        trade.getattr("proposal_quantity")?.extract()?;
    let mut proposal_score: PyReadwriteArray1<'_, f32> =
        trade.getattr("proposal_score")?.extract()?;
    let mut accepted_mask: PyReadwriteArray1<'_, bool> =
        trade.getattr("accepted_mask")?.extract()?;
    let mut accepted_quantity: PyReadwriteArray1<'_, f32> =
        trade.getattr("accepted_quantity")?.extract()?;

    let mut market_periodic_tce_cost = market_periodic_tce_cost.as_array_mut();
    let mut stock = stock.as_array_mut();
    let purchase_price = purchase_price.as_array();
    let sales_price = sales_price.as_array();
    let mut transparency = transparency.as_array_mut();
    let mut friend_id = friend_id.as_array_mut();
    let mut need = need.as_array_mut();
    let mut recent_sales = recent_sales.as_array_mut();
    let mut recent_purchases = recent_purchases.as_array_mut();
    let mut sold_this_period = sold_this_period.as_array_mut();
    let mut purchased_this_period = purchased_this_period.as_array_mut();
    let mut recent_inventory_inflow = recent_inventory_inflow.as_array_mut();
    let mut recent_purchase_value = recent_purchase_value.as_array_mut();
    let mut recent_sales_value = recent_sales_value.as_array_mut();
    let mut recent_inventory_inflow_value = recent_inventory_inflow_value.as_array_mut();
    let mut purchase_times = purchase_times.as_array_mut();
    let mut sales_times = sales_times.as_array_mut();
    let mut sum_period_purchase_value = sum_period_purchase_value.as_array_mut();
    let mut sum_period_sales_value = sum_period_sales_value.as_array_mut();
    let mut friend_activity = friend_activity.as_array_mut();
    let mut friend_purchased = friend_purchased.as_array_mut();
    let mut friend_sold = friend_sold.as_array_mut();
    let mut proposal_friend_slot = proposal_friend_slot.as_array_mut();
    let mut proposal_target_agent = proposal_target_agent.as_array_mut();
    let mut proposal_need_good = proposal_need_good.as_array_mut();
    let mut proposal_offer_good = proposal_offer_good.as_array_mut();
    let mut proposal_quantity = proposal_quantity.as_array_mut();
    let mut proposal_score = proposal_score.as_array_mut();
    let mut accepted_mask = accepted_mask.as_array_mut();
    let mut accepted_quantity = accepted_quantity.as_array_mut();

    let mut changed_agents: HashSet<usize> = HashSet::new();
    let mut executed_count = 0_i32;
    let mut scheduled_quantity_total = 0.0_f64;
    let mut executed_quantity_total = 0.0_f64;
    let mut inventory_trade_volume = 0.0_f64;

    for index in 0..count {
        if agent_ids[index] < 0
            || need_goods[index] < 0
            || friend_slots[index] < 0
            || friend_ids_input[index] < 0
            || offer_goods[index] < 0
        {
            continue;
        }
        let agent_id = agent_ids[index] as usize;
        let need_good = need_goods[index] as usize;
        let friend_slot = friend_slots[index] as usize;
        let friend_idx = friend_ids_input[index] as usize;
        let offer_good = offer_goods[index] as usize;
        if agent_id >= stock.nrows()
            || friend_idx >= stock.nrows()
            || need_good >= goods
            || offer_good >= goods
            || friend_slot >= acquaintances
            || friend_id[[agent_id, friend_slot]] != friend_ids_input[index]
        {
            continue;
        }

        let max_exchange = max_exchanges[index];
        if max_exchange < min_trade_quantity {
            continue;
        }
        scheduled_quantity_total += max_exchange;
        let max_need = max_needs[index];
        let switch_average = switch_averages[index];
        let need_transparency = need_transparencies[index];
        let receiving_transparency = receiving_transparencies[index];
        let reciprocal_slot = if reciprocal_slots_input[index] >= 0 {
            reciprocal_slots_input[index] as usize
        } else {
            let ensured_slot = ensure_friend_link_array_only(
                agent_id,
                friend_idx,
                acquaintances,
                goods,
                initial_transparency,
                initial_transactions,
                &mut friend_id,
                &mut friend_activity,
                &mut friend_purchased,
                &mut friend_sold,
                &mut transparency,
            ) as usize;
            changed_agents.insert(friend_idx);
            ensured_slot
        };

        let my_gift_out =
            (max_exchange * switch_average) / receiving_transparency.max(EPSILON as f64);
        let friend_need_out = max_exchange / need_transparency.max(EPSILON as f64);
        let friend_gift_in = max_exchange * switch_average;

        if deal_type == SURPLUS_DEAL {
            stock[[agent_id, need_good]] += max_exchange as f32;
            recent_inventory_inflow[[agent_id, need_good]] += max_exchange as f32;
            inventory_trade_volume += max_exchange;
        } else {
            need[[agent_id, need_good]] -= max_exchange as f32;
            if need[[agent_id, need_good]] < min_trade_quantity as f32 {
                need[[agent_id, need_good]] = 0.0;
            }
        }

        recent_sales[[agent_id, offer_good]] += friend_gift_in as f32;
        sold_this_period[[agent_id, offer_good]] += friend_gift_in as f32;
        recent_purchases[[agent_id, need_good]] += max_exchange as f32;
        purchased_this_period[[agent_id, need_good]] += max_exchange as f32;
        stock[[agent_id, offer_good]] -= my_gift_out as f32;
        if stock[[agent_id, offer_good]] < 0.0 {
            stock[[agent_id, offer_good]] = 0.0;
        }

        stock[[friend_idx, need_good]] -= friend_need_out as f32;
        if stock[[friend_idx, need_good]] < 0.0 {
            stock[[friend_idx, need_good]] = 0.0;
        }
        stock[[friend_idx, offer_good]] += friend_gift_in as f32;
        recent_inventory_inflow[[friend_idx, offer_good]] += friend_gift_in as f32;
        inventory_trade_volume += friend_gift_in;

        add_assign_like_numpy_float32(
            &mut market_periodic_tce_cost[need_good],
            (friend_need_out - max_exchange).max(0.0),
        );
        add_assign_like_numpy_float32(
            &mut market_periodic_tce_cost[offer_good],
            (my_gift_out - friend_gift_in).max(0.0),
        );

        recent_sales[[friend_idx, need_good]] += friend_need_out as f32;
        sold_this_period[[friend_idx, need_good]] += friend_need_out as f32;
        recent_purchases[[friend_idx, offer_good]] += friend_gift_in as f32;
        purchased_this_period[[friend_idx, offer_good]] += friend_gift_in as f32;

        purchase_times[[agent_id, need_good]] += 1;
        sales_times[[agent_id, offer_good]] += 1;
        purchase_times[[friend_idx, offer_good]] += 1;
        sales_times[[friend_idx, need_good]] += 1;

        friend_activity[[agent_id, friend_slot]] += 1.0;
        friend_purchased[[agent_id, friend_slot, need_good]] += 1.0;
        friend_sold[[agent_id, friend_slot, offer_good]] += 1.0;
        friend_activity[[friend_idx, reciprocal_slot]] += 1.0;
        friend_purchased[[friend_idx, reciprocal_slot, offer_good]] += 1.0;
        friend_sold[[friend_idx, reciprocal_slot, need_good]] += 1.0;

        let my_need_purchase_price = purchase_price[[agent_id, need_good]];
        let my_offer_sales_price = sales_price[[agent_id, offer_good]];
        let friend_need_sales_price = sales_price[[friend_idx, need_good]];
        let friend_offer_purchase_price = purchase_price[[friend_idx, offer_good]];
        let exchange_value_to_me = exchange_value_to_me_like_numpy_float32(
            my_need_purchase_price,
            my_offer_sales_price,
            switch_average,
            receiving_transparency,
        );
        let exchange_value_to_friend = exchange_value_to_friend_like_numpy_float32(
            friend_offer_purchase_price,
            friend_need_sales_price,
            switch_average,
            need_transparency,
        );
        let my_value_correction = exchange_value_to_me.max(EPSILON as f64).sqrt();
        let friend_value_correction = exchange_value_to_friend.max(EPSILON as f64).sqrt();
        let my_purchase_unit_value =
            div_like_numpy_float32(my_need_purchase_price, my_value_correction);
        let my_sales_unit_value = mul_like_numpy_float32(my_offer_sales_price, my_value_correction);
        let friend_purchase_unit_value =
            div_like_numpy_float32(friend_offer_purchase_price, friend_value_correction);
        let friend_sales_unit_value =
            mul_like_numpy_float32(friend_need_sales_price, friend_value_correction);

        add_assign_like_numpy_float32(
            &mut recent_purchase_value[[agent_id, need_good]],
            max_exchange * my_purchase_unit_value,
        );
        add_assign_like_numpy_float32(
            &mut recent_sales_value[[agent_id, offer_good]],
            friend_gift_in * my_sales_unit_value,
        );
        add_assign_like_numpy_float32(
            &mut recent_purchase_value[[friend_idx, offer_good]],
            friend_gift_in * friend_purchase_unit_value,
        );
        add_assign_like_numpy_float32(
            &mut recent_sales_value[[friend_idx, need_good]],
            friend_need_out * friend_sales_unit_value,
        );
        if deal_type == SURPLUS_DEAL {
            add_assign_like_numpy_float32(
                &mut recent_inventory_inflow_value[[agent_id, need_good]],
                max_exchange * my_purchase_unit_value,
            );
        }
        add_assign_like_numpy_float32(
            &mut recent_inventory_inflow_value[[friend_idx, offer_good]],
            friend_gift_in * friend_purchase_unit_value,
        );

        if my_value_correction > 1.0 && friend_value_correction > 1.0 {
            add_assign_like_numpy_float32(
                &mut sum_period_purchase_value[[agent_id, need_good]],
                my_purchase_unit_value,
            );
            add_assign_like_numpy_float32(
                &mut sum_period_sales_value[[agent_id, offer_good]],
                my_sales_unit_value,
            );
            add_assign_like_numpy_float32(
                &mut sum_period_purchase_value[[friend_idx, offer_good]],
                friend_purchase_unit_value,
            );
            add_assign_like_numpy_float32(
                &mut sum_period_sales_value[[friend_idx, need_good]],
                friend_sales_unit_value,
            );
        }

        proposal_friend_slot[agent_id] = friend_slot as i32;
        proposal_target_agent[agent_id] = friend_idx as i32;
        proposal_need_good[agent_id] = need_good as i32;
        proposal_offer_good[agent_id] = offer_good as i32;
        proposal_quantity[agent_id] = max_exchange as f32;
        proposal_score[agent_id] = scores[index];
        accepted_mask[agent_id] = true;
        accepted_quantity[agent_id] = max_exchange as f32;

        let _remaining_need_after_trade = max_need - max_exchange;
        executed_count += 1;
        executed_quantity_total += max_exchange;
    }

    if !changed_agents.is_empty() {
        let mut changed_list: Vec<usize> = changed_agents.into_iter().collect();
        changed_list.sort_unstable();
        runner.call_method1("_sync_friend_slot_maps", (changed_list,))?;
    }

    Ok((
        executed_count,
        scheduled_quantity_total,
        executed_quantity_total,
        inventory_trade_volume,
    ))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn run_parallel_phenomenon_agent_tail(
    py: Python<'_>,
    runner: PyObject,
    agent_id: usize,
    deal_type: i32,
    attempts_remaining: usize,
) -> PyResult<(i32, f64, f64, f64, i32)> {
    if deal_type != CONSUMPTION_DEAL && deal_type != SURPLUS_DEAL {
        return Err(PyValueError::new_err(
            "deal_type must be 1 (surplus) or 2 (consumption)",
        ));
    }
    if attempts_remaining == 0 {
        return Ok((0, 0.0, 0.0, 0.0, 0));
    }

    let runner = runner.bind(py);
    let state = runner.getattr("state")?;
    let market = runner.getattr("market")?;
    let config = runner.getattr("config")?;

    let goods: usize = config.getattr("goods")?.extract()?;
    let acquaintances: usize = config.getattr("acquaintances")?.extract()?;
    let initial_transparency_for_execution: f64 =
        config.getattr("initial_transparency")?.extract()?;
    let initial_transparency = initial_transparency_for_execution as f32;
    let history: i32 = config.getattr("history")?.extract()?;
    let local_liquidity_stock_bias: f64 = config
        .getattr("experimental_local_liquidity_stock_bias")?
        .extract()?;
    let local_liquidity_min_sales: f64 = config
        .getattr("experimental_local_liquidity_min_sales")?
        .extract()?;
    let aspirational_stock_target: f64 = config
        .getattr("experimental_aspirational_stock_target")?
        .extract()?;
    let exchange_media_reserve_bias: f64 = config
        .getattr("experimental_exchange_media_reserve_bias")?
        .extract()?;
    let exchange_media_reserve_min_acceptance: f64 = config
        .getattr("experimental_exchange_media_reserve_min_acceptance")?
        .extract()?;
    let exchange_media_reserve_bootstrap_floor: f64 = config
        .getattr("experimental_exchange_media_reserve_bootstrap_floor")?
        .extract()?;
    let min_trade_quantity: f64 = config.getattr("min_trade_quantity")?.extract()?;
    let trade_rounding_buffer: f64 = config.getattr("trade_rounding_buffer")?.extract()?;
    let initial_transactions = 2.0_f32;

    let market_elastic_need: PyReadonlyArray1<'_, f32> =
        market.getattr("elastic_need")?.extract()?;
    let base_need: PyReadonlyArray2<'_, f32> = state.getattr("base_need")?.extract()?;
    let mut market_periodic_tce_cost: PyReadwriteArray1<'_, f32> =
        market.getattr("periodic_tce_cost")?.extract()?;
    let mut stock: PyReadwriteArray2<'_, f32> = state.getattr("stock")?.extract()?;
    let role: PyReadonlyArray2<'_, i32> = state.getattr("role")?.extract()?;
    let stock_limit: PyReadonlyArray2<'_, f32> = state.getattr("stock_limit")?.extract()?;
    let purchase_price: PyReadonlyArray2<'_, f32> = state.getattr("purchase_price")?.extract()?;
    let sales_price: PyReadonlyArray2<'_, f32> = state.getattr("sales_price")?.extract()?;
    let needs_level: PyReadonlyArray1<'_, f32> = state.getattr("needs_level")?.extract()?;
    let mut transparency: PyReadwriteArray3<'_, f32> = state.getattr("transparency")?.extract()?;
    let mut friend_id: PyReadwriteArray2<'_, i32> = state.getattr("friend_id")?.extract()?;
    let mut need: PyReadwriteArray2<'_, f32> = state.getattr("need")?.extract()?;
    let recent_production: PyReadonlyArray2<'_, f32> =
        state.getattr("recent_production")?.extract()?;
    let mut recent_sales: PyReadwriteArray2<'_, f32> = state.getattr("recent_sales")?.extract()?;
    let mut recent_purchases: PyReadwriteArray2<'_, f32> =
        state.getattr("recent_purchases")?.extract()?;
    let mut sold_this_period: PyReadwriteArray2<'_, f32> =
        state.getattr("sold_this_period")?.extract()?;
    let mut purchased_this_period: PyReadwriteArray2<'_, f32> =
        state.getattr("purchased_this_period")?.extract()?;
    let mut recent_inventory_inflow: PyReadwriteArray2<'_, f32> =
        state.getattr("recent_inventory_inflow")?.extract()?;
    let mut recent_purchase_value: PyReadwriteArray2<'_, f32> =
        state.getattr("recent_purchase_value")?.extract()?;
    let mut recent_sales_value: PyReadwriteArray2<'_, f32> =
        state.getattr("recent_sales_value")?.extract()?;
    let mut recent_inventory_inflow_value: PyReadwriteArray2<'_, f32> =
        state.getattr("recent_inventory_inflow_value")?.extract()?;
    let mut purchase_times: PyReadwriteArray2<'_, i32> =
        state.getattr("purchase_times")?.extract()?;
    let mut sales_times: PyReadwriteArray2<'_, i32> = state.getattr("sales_times")?.extract()?;
    let mut sum_period_purchase_value: PyReadwriteArray2<'_, f32> =
        state.getattr("sum_period_purchase_value")?.extract()?;
    let mut sum_period_sales_value: PyReadwriteArray2<'_, f32> =
        state.getattr("sum_period_sales_value")?.extract()?;
    let mut friend_activity: PyReadwriteArray2<'_, f32> =
        state.getattr("friend_activity")?.extract()?;
    let mut friend_purchased: PyReadwriteArray3<'_, f32> =
        state.getattr("friend_purchased")?.extract()?;
    let mut friend_sold: PyReadwriteArray3<'_, f32> = state.getattr("friend_sold")?.extract()?;
    let trade = state.getattr("trade")?;
    let mut proposal_friend_slot: PyReadwriteArray1<'_, i32> =
        trade.getattr("proposal_friend_slot")?.extract()?;
    let mut proposal_target_agent: PyReadwriteArray1<'_, i32> =
        trade.getattr("proposal_target_agent")?.extract()?;
    let mut proposal_need_good: PyReadwriteArray1<'_, i32> =
        trade.getattr("proposal_need_good")?.extract()?;
    let mut proposal_offer_good: PyReadwriteArray1<'_, i32> =
        trade.getattr("proposal_offer_good")?.extract()?;
    let mut proposal_quantity: PyReadwriteArray1<'_, f32> =
        trade.getattr("proposal_quantity")?.extract()?;
    let mut proposal_score: PyReadwriteArray1<'_, f32> =
        trade.getattr("proposal_score")?.extract()?;
    let mut accepted_mask: PyReadwriteArray1<'_, bool> =
        trade.getattr("accepted_mask")?.extract()?;
    let mut accepted_quantity: PyReadwriteArray1<'_, f32> =
        trade.getattr("accepted_quantity")?.extract()?;

    let elastic_need = market_elastic_need.as_array();
    let base_need = base_need.as_array();
    let mut market_periodic_tce_cost = market_periodic_tce_cost.as_array_mut();
    let mut stock = stock.as_array_mut();
    let role = role.as_array();
    let stock_limit = stock_limit.as_array();
    let purchase_price = purchase_price.as_array();
    let sales_price = sales_price.as_array();
    let needs_level = needs_level.as_array();
    let mut transparency = transparency.as_array_mut();
    let mut friend_id = friend_id.as_array_mut();
    let mut need = need.as_array_mut();
    let recent_production = recent_production.as_array();
    let mut recent_sales = recent_sales.as_array_mut();
    let mut recent_purchases = recent_purchases.as_array_mut();
    let mut sold_this_period = sold_this_period.as_array_mut();
    let mut purchased_this_period = purchased_this_period.as_array_mut();
    let mut recent_inventory_inflow = recent_inventory_inflow.as_array_mut();
    let mut recent_purchase_value = recent_purchase_value.as_array_mut();
    let mut recent_sales_value = recent_sales_value.as_array_mut();
    let mut recent_inventory_inflow_value = recent_inventory_inflow_value.as_array_mut();
    let mut purchase_times = purchase_times.as_array_mut();
    let mut sales_times = sales_times.as_array_mut();
    let mut sum_period_purchase_value = sum_period_purchase_value.as_array_mut();
    let mut sum_period_sales_value = sum_period_sales_value.as_array_mut();
    let mut friend_activity = friend_activity.as_array_mut();
    let mut friend_purchased = friend_purchased.as_array_mut();
    let mut friend_sold = friend_sold.as_array_mut();
    let mut proposal_friend_slot = proposal_friend_slot.as_array_mut();
    let mut proposal_target_agent = proposal_target_agent.as_array_mut();
    let mut proposal_need_good = proposal_need_good.as_array_mut();
    let mut proposal_offer_good = proposal_offer_good.as_array_mut();
    let mut proposal_quantity = proposal_quantity.as_array_mut();
    let mut proposal_score = proposal_score.as_array_mut();
    let mut accepted_mask = accepted_mask.as_array_mut();
    let mut accepted_quantity = accepted_quantity.as_array_mut();

    if agent_id >= stock.nrows() {
        return Ok((0, 0.0, 0.0, 0.0, 0));
    }

    let blocked_partner_mask = vec![false; stock.nrows()];
    let mut changed_agents: HashSet<usize> = HashSet::new();
    let mut executed_count = 0_i32;
    let mut scheduled_quantity_total = 0.0_f64;
    let mut executed_quantity_total = 0.0_f64;
    let mut inventory_trade_volume = 0.0_f64;
    let mut attempts_used = 0_i32;

    for _ in 0..attempts_remaining {
        let candidates = plan_agent_parallel_phenomenon_candidates(
            0,
            agent_id,
            deal_type,
            goods,
            acquaintances,
            initial_transparency,
            initial_transparency_for_execution,
            history,
            local_liquidity_stock_bias,
            local_liquidity_min_sales,
            aspirational_stock_target,
            exchange_media_reserve_bias,
            exchange_media_reserve_min_acceptance,
            exchange_media_reserve_bootstrap_floor,
            min_trade_quantity,
            trade_rounding_buffer,
            &blocked_partner_mask,
            elastic_need,
            base_need,
            stock.view(),
            role,
            stock_limit,
            purchase_price,
            sales_price,
            needs_level,
            transparency.view(),
            friend_id.view(),
            need.view(),
            recent_sales.view(),
            recent_purchases.view(),
            recent_inventory_inflow.view(),
            recent_production,
            friend_sold.view(),
            true,
        );
        let Some(candidate) = candidates.first().copied() else {
            break;
        };
        if candidate.need_good < 0 || candidate.offer_good < 0 || candidate.friend_id < 0 {
            break;
        }
        let need_good = candidate.need_good as usize;
        let offer_good = candidate.offer_good as usize;
        let friend_idx = candidate.friend_id as usize;
        let friend_slot = candidate.friend_slot as usize;
        if need_good >= goods
            || offer_good >= goods
            || friend_idx >= stock.nrows()
            || friend_slot >= acquaintances
        {
            break;
        }

        attempts_used += 1;
        let max_exchange = candidate.max_exchange;
        scheduled_quantity_total += max_exchange;
        let reciprocal_slot = if candidate.reciprocal_slot >= 0 {
            candidate.reciprocal_slot as usize
        } else {
            let ensured_slot = ensure_friend_link_array_only(
                agent_id,
                friend_idx,
                acquaintances,
                goods,
                initial_transparency,
                initial_transactions,
                &mut friend_id,
                &mut friend_activity,
                &mut friend_purchased,
                &mut friend_sold,
                &mut transparency,
            ) as usize;
            changed_agents.insert(friend_idx);
            ensured_slot
        };

        let my_gift_out = (max_exchange * candidate.switch_average)
            / candidate.receiving_transparency.max(EPSILON as f64);
        let friend_need_out = max_exchange / candidate.need_transparency.max(EPSILON as f64);
        let friend_gift_in = max_exchange * candidate.switch_average;

        if deal_type == SURPLUS_DEAL {
            stock[[agent_id, need_good]] += max_exchange as f32;
            recent_inventory_inflow[[agent_id, need_good]] += max_exchange as f32;
            inventory_trade_volume += max_exchange;
        } else {
            need[[agent_id, need_good]] -= max_exchange as f32;
            if need[[agent_id, need_good]] < min_trade_quantity as f32 {
                need[[agent_id, need_good]] = 0.0;
            }
        }

        recent_sales[[agent_id, offer_good]] += friend_gift_in as f32;
        sold_this_period[[agent_id, offer_good]] += friend_gift_in as f32;
        recent_purchases[[agent_id, need_good]] += max_exchange as f32;
        purchased_this_period[[agent_id, need_good]] += max_exchange as f32;
        stock[[agent_id, offer_good]] -= my_gift_out as f32;
        if stock[[agent_id, offer_good]] < 0.0 {
            stock[[agent_id, offer_good]] = 0.0;
        }

        stock[[friend_idx, need_good]] -= friend_need_out as f32;
        if stock[[friend_idx, need_good]] < 0.0 {
            stock[[friend_idx, need_good]] = 0.0;
        }
        stock[[friend_idx, offer_good]] += friend_gift_in as f32;
        recent_inventory_inflow[[friend_idx, offer_good]] += friend_gift_in as f32;
        inventory_trade_volume += friend_gift_in;

        add_assign_like_numpy_float32(
            &mut market_periodic_tce_cost[need_good],
            (friend_need_out - max_exchange).max(0.0),
        );
        add_assign_like_numpy_float32(
            &mut market_periodic_tce_cost[offer_good],
            (my_gift_out - friend_gift_in).max(0.0),
        );

        recent_sales[[friend_idx, need_good]] += friend_need_out as f32;
        sold_this_period[[friend_idx, need_good]] += friend_need_out as f32;
        recent_purchases[[friend_idx, offer_good]] += friend_gift_in as f32;
        purchased_this_period[[friend_idx, offer_good]] += friend_gift_in as f32;

        purchase_times[[agent_id, need_good]] += 1;
        sales_times[[agent_id, offer_good]] += 1;
        purchase_times[[friend_idx, offer_good]] += 1;
        sales_times[[friend_idx, need_good]] += 1;

        friend_activity[[agent_id, friend_slot]] += 1.0;
        friend_purchased[[agent_id, friend_slot, need_good]] += 1.0;
        friend_sold[[agent_id, friend_slot, offer_good]] += 1.0;
        friend_activity[[friend_idx, reciprocal_slot]] += 1.0;
        friend_purchased[[friend_idx, reciprocal_slot, offer_good]] += 1.0;
        friend_sold[[friend_idx, reciprocal_slot, need_good]] += 1.0;

        let my_need_purchase_price = purchase_price[[agent_id, need_good]];
        let my_offer_sales_price = sales_price[[agent_id, offer_good]];
        let friend_need_sales_price = sales_price[[friend_idx, need_good]];
        let friend_offer_purchase_price = purchase_price[[friend_idx, offer_good]];
        let exchange_value_to_me = exchange_value_to_me_like_numpy_float32(
            my_need_purchase_price,
            my_offer_sales_price,
            candidate.switch_average,
            candidate.receiving_transparency,
        );
        let exchange_value_to_friend = exchange_value_to_friend_like_numpy_float32(
            friend_offer_purchase_price,
            friend_need_sales_price,
            candidate.switch_average,
            candidate.need_transparency,
        );
        let my_value_correction = exchange_value_to_me.max(EPSILON as f64).sqrt();
        let friend_value_correction = exchange_value_to_friend.max(EPSILON as f64).sqrt();
        let my_purchase_unit_value =
            div_like_numpy_float32(my_need_purchase_price, my_value_correction);
        let my_sales_unit_value = mul_like_numpy_float32(my_offer_sales_price, my_value_correction);
        let friend_purchase_unit_value =
            div_like_numpy_float32(friend_offer_purchase_price, friend_value_correction);
        let friend_sales_unit_value =
            mul_like_numpy_float32(friend_need_sales_price, friend_value_correction);

        add_assign_like_numpy_float32(
            &mut recent_purchase_value[[agent_id, need_good]],
            max_exchange * my_purchase_unit_value,
        );
        add_assign_like_numpy_float32(
            &mut recent_sales_value[[agent_id, offer_good]],
            friend_gift_in * my_sales_unit_value,
        );
        add_assign_like_numpy_float32(
            &mut recent_purchase_value[[friend_idx, offer_good]],
            friend_gift_in * friend_purchase_unit_value,
        );
        add_assign_like_numpy_float32(
            &mut recent_sales_value[[friend_idx, need_good]],
            friend_need_out * friend_sales_unit_value,
        );
        if deal_type == SURPLUS_DEAL {
            add_assign_like_numpy_float32(
                &mut recent_inventory_inflow_value[[agent_id, need_good]],
                max_exchange * my_purchase_unit_value,
            );
        }
        add_assign_like_numpy_float32(
            &mut recent_inventory_inflow_value[[friend_idx, offer_good]],
            friend_gift_in * friend_purchase_unit_value,
        );

        if my_value_correction > 1.0 && friend_value_correction > 1.0 {
            add_assign_like_numpy_float32(
                &mut sum_period_purchase_value[[agent_id, need_good]],
                my_purchase_unit_value,
            );
            add_assign_like_numpy_float32(
                &mut sum_period_sales_value[[agent_id, offer_good]],
                my_sales_unit_value,
            );
            add_assign_like_numpy_float32(
                &mut sum_period_purchase_value[[friend_idx, offer_good]],
                friend_purchase_unit_value,
            );
            add_assign_like_numpy_float32(
                &mut sum_period_sales_value[[friend_idx, need_good]],
                friend_sales_unit_value,
            );
        }

        proposal_friend_slot[agent_id] = friend_slot as i32;
        proposal_target_agent[agent_id] = friend_idx as i32;
        proposal_need_good[agent_id] = need_good as i32;
        proposal_offer_good[agent_id] = offer_good as i32;
        proposal_quantity[agent_id] = max_exchange as f32;
        proposal_score[agent_id] = candidate.score;
        accepted_mask[agent_id] = true;
        accepted_quantity[agent_id] = max_exchange as f32;

        executed_count += 1;
        executed_quantity_total += max_exchange;
    }

    if !changed_agents.is_empty() {
        let mut changed_list: Vec<usize> = changed_agents.into_iter().collect();
        changed_list.sort_unstable();
        runner.call_method1("_sync_friend_slot_maps", (changed_list,))?;
    }

    Ok((
        executed_count,
        scheduled_quantity_total,
        executed_quantity_total,
        inventory_trade_volume,
        attempts_used,
    ))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn run_parallel_phenomenon_stage(
    py: Python<'_>,
    runner: PyObject,
    deal_type: i32,
    proposer_ids: PyReadonlyArray1<'_, i32>,
    max_attempts: usize,
) -> PyResult<(i32, i32, i32, i32, f64, f64, f64, i32, i32)> {
    if deal_type != CONSUMPTION_DEAL && deal_type != SURPLUS_DEAL {
        return Err(PyValueError::new_err(
            "deal_type must be 1 (surplus) or 2 (consumption)",
        ));
    }
    let runner = runner.bind(py);
    let state = runner.getattr("state")?;
    let market = runner.getattr("market")?;
    let config = runner.getattr("config")?;

    let goods: usize = config.getattr("goods")?.extract()?;
    let acquaintances: usize = config.getattr("acquaintances")?.extract()?;
    let initial_transparency_for_execution: f64 =
        config.getattr("initial_transparency")?.extract()?;
    let initial_transparency = initial_transparency_for_execution as f32;
    let history: i32 = config.getattr("history")?.extract()?;
    let local_liquidity_stock_bias: f64 = config
        .getattr("experimental_local_liquidity_stock_bias")?
        .extract()?;
    let local_liquidity_min_sales: f64 = config
        .getattr("experimental_local_liquidity_min_sales")?
        .extract()?;
    let aspirational_stock_target: f64 = config
        .getattr("experimental_aspirational_stock_target")?
        .extract()?;
    let exchange_media_reserve_bias: f64 = config
        .getattr("experimental_exchange_media_reserve_bias")?
        .extract()?;
    let exchange_media_reserve_min_acceptance: f64 = config
        .getattr("experimental_exchange_media_reserve_min_acceptance")?
        .extract()?;
    let exchange_media_reserve_bootstrap_floor: f64 = config
        .getattr("experimental_exchange_media_reserve_bootstrap_floor")?
        .extract()?;
    let min_trade_quantity: f64 = config.getattr("min_trade_quantity")?.extract()?;
    let trade_rounding_buffer: f64 = config.getattr("trade_rounding_buffer")?.extract()?;
    let initial_transactions = 2.0_f32;

    let mut active_agent_ids: Vec<usize> = proposer_ids
        .as_array()
        .iter()
        .filter_map(|raw_agent_id| {
            if *raw_agent_id < 0 {
                None
            } else {
                Some(*raw_agent_id as usize)
            }
        })
        .collect();
    if active_agent_ids.is_empty() || max_attempts == 0 {
        return Ok((0, 0, 0, 0, 0.0, 0.0, 0.0, 0, 1));
    }

    let market_elastic_need: PyReadonlyArray1<'_, f32> =
        market.getattr("elastic_need")?.extract()?;
    let base_need: PyReadonlyArray2<'_, f32> = state.getattr("base_need")?.extract()?;
    let mut market_periodic_tce_cost: PyReadwriteArray1<'_, f32> =
        market.getattr("periodic_tce_cost")?.extract()?;
    let mut stock: PyReadwriteArray2<'_, f32> = state.getattr("stock")?.extract()?;
    let role: PyReadonlyArray2<'_, i32> = state.getattr("role")?.extract()?;
    let stock_limit: PyReadonlyArray2<'_, f32> = state.getattr("stock_limit")?.extract()?;
    let purchase_price: PyReadonlyArray2<'_, f32> = state.getattr("purchase_price")?.extract()?;
    let sales_price: PyReadonlyArray2<'_, f32> = state.getattr("sales_price")?.extract()?;
    let needs_level: PyReadonlyArray1<'_, f32> = state.getattr("needs_level")?.extract()?;
    let mut transparency: PyReadwriteArray3<'_, f32> = state.getattr("transparency")?.extract()?;
    let mut friend_id: PyReadwriteArray2<'_, i32> = state.getattr("friend_id")?.extract()?;
    let mut need: PyReadwriteArray2<'_, f32> = state.getattr("need")?.extract()?;
    let recent_production: PyReadonlyArray2<'_, f32> =
        state.getattr("recent_production")?.extract()?;
    let mut recent_sales: PyReadwriteArray2<'_, f32> = state.getattr("recent_sales")?.extract()?;
    let mut recent_purchases: PyReadwriteArray2<'_, f32> =
        state.getattr("recent_purchases")?.extract()?;
    let mut sold_this_period: PyReadwriteArray2<'_, f32> =
        state.getattr("sold_this_period")?.extract()?;
    let mut purchased_this_period: PyReadwriteArray2<'_, f32> =
        state.getattr("purchased_this_period")?.extract()?;
    let mut recent_inventory_inflow: PyReadwriteArray2<'_, f32> =
        state.getattr("recent_inventory_inflow")?.extract()?;
    let mut recent_purchase_value: PyReadwriteArray2<'_, f32> =
        state.getattr("recent_purchase_value")?.extract()?;
    let mut recent_sales_value: PyReadwriteArray2<'_, f32> =
        state.getattr("recent_sales_value")?.extract()?;
    let mut recent_inventory_inflow_value: PyReadwriteArray2<'_, f32> =
        state.getattr("recent_inventory_inflow_value")?.extract()?;
    let mut purchase_times: PyReadwriteArray2<'_, i32> =
        state.getattr("purchase_times")?.extract()?;
    let mut sales_times: PyReadwriteArray2<'_, i32> = state.getattr("sales_times")?.extract()?;
    let mut sum_period_purchase_value: PyReadwriteArray2<'_, f32> =
        state.getattr("sum_period_purchase_value")?.extract()?;
    let mut sum_period_sales_value: PyReadwriteArray2<'_, f32> =
        state.getattr("sum_period_sales_value")?.extract()?;
    let mut friend_activity: PyReadwriteArray2<'_, f32> =
        state.getattr("friend_activity")?.extract()?;
    let mut friend_purchased: PyReadwriteArray3<'_, f32> =
        state.getattr("friend_purchased")?.extract()?;
    let mut friend_sold: PyReadwriteArray3<'_, f32> = state.getattr("friend_sold")?.extract()?;
    let trade = state.getattr("trade")?;
    let mut proposal_friend_slot: PyReadwriteArray1<'_, i32> =
        trade.getattr("proposal_friend_slot")?.extract()?;
    let mut proposal_target_agent: PyReadwriteArray1<'_, i32> =
        trade.getattr("proposal_target_agent")?.extract()?;
    let mut proposal_need_good: PyReadwriteArray1<'_, i32> =
        trade.getattr("proposal_need_good")?.extract()?;
    let mut proposal_offer_good: PyReadwriteArray1<'_, i32> =
        trade.getattr("proposal_offer_good")?.extract()?;
    let mut proposal_quantity: PyReadwriteArray1<'_, f32> =
        trade.getattr("proposal_quantity")?.extract()?;
    let mut proposal_score: PyReadwriteArray1<'_, f32> =
        trade.getattr("proposal_score")?.extract()?;
    let mut accepted_mask: PyReadwriteArray1<'_, bool> =
        trade.getattr("accepted_mask")?.extract()?;
    let mut accepted_quantity: PyReadwriteArray1<'_, f32> =
        trade.getattr("accepted_quantity")?.extract()?;

    let elastic_need = market_elastic_need.as_array();
    let base_need = base_need.as_array();
    let mut market_periodic_tce_cost = market_periodic_tce_cost.as_array_mut();
    let mut stock = stock.as_array_mut();
    let role = role.as_array();
    let stock_limit = stock_limit.as_array();
    let purchase_price = purchase_price.as_array();
    let sales_price = sales_price.as_array();
    let needs_level = needs_level.as_array();
    let mut transparency = transparency.as_array_mut();
    let mut friend_id = friend_id.as_array_mut();
    let mut need = need.as_array_mut();
    let recent_production = recent_production.as_array();
    let mut recent_sales = recent_sales.as_array_mut();
    let mut recent_purchases = recent_purchases.as_array_mut();
    let mut sold_this_period = sold_this_period.as_array_mut();
    let mut purchased_this_period = purchased_this_period.as_array_mut();
    let mut recent_inventory_inflow = recent_inventory_inflow.as_array_mut();
    let mut recent_purchase_value = recent_purchase_value.as_array_mut();
    let mut recent_sales_value = recent_sales_value.as_array_mut();
    let mut recent_inventory_inflow_value = recent_inventory_inflow_value.as_array_mut();
    let mut purchase_times = purchase_times.as_array_mut();
    let mut sales_times = sales_times.as_array_mut();
    let mut sum_period_purchase_value = sum_period_purchase_value.as_array_mut();
    let mut sum_period_sales_value = sum_period_sales_value.as_array_mut();
    let mut friend_activity = friend_activity.as_array_mut();
    let mut friend_purchased = friend_purchased.as_array_mut();
    let mut friend_sold = friend_sold.as_array_mut();
    let mut proposal_friend_slot = proposal_friend_slot.as_array_mut();
    let mut proposal_target_agent = proposal_target_agent.as_array_mut();
    let mut proposal_need_good = proposal_need_good.as_array_mut();
    let mut proposal_offer_good = proposal_offer_good.as_array_mut();
    let mut proposal_quantity = proposal_quantity.as_array_mut();
    let mut proposal_score = proposal_score.as_array_mut();
    let mut accepted_mask = accepted_mask.as_array_mut();
    let mut accepted_quantity = accepted_quantity.as_array_mut();

    let population = stock.nrows();
    active_agent_ids.retain(|agent_id| *agent_id < population);
    let mut attempts_remaining = vec![0usize; population];
    for agent_id in &active_agent_ids {
        attempts_remaining[*agent_id] = max_attempts;
    }
    let mut changed_agents: HashSet<usize> = HashSet::new();
    let mut reciprocal_slots_cache = vec![-1_i32; population.saturating_mul(acquaintances)];
    for agent_id in 0..population {
        for friend_slot in 0..acquaintances {
            let friend_raw = friend_id[[agent_id, friend_slot]];
            if friend_raw >= 0 {
                reciprocal_slots_cache[(agent_id * acquaintances) + friend_slot] =
                    find_friend_slot_scan_internal(
                        friend_id.view(),
                        friend_raw as usize,
                        agent_id as i32,
                    );
            }
        }
    }
    let mut wave_count = 0_i32;
    let mut candidate_agents_total = 0_i32;
    let mut scheduled_exchanges_total = 0_i32;
    let mut dropped_exchanges_total = 0_i32;
    let mut scheduled_quantity_total = 0.0_f64;
    let mut executed_quantity_total = 0.0_f64;
    let mut inventory_trade_volume = 0.0_f64;
    let mut exhausted_agents_total = 0_i32;
    let mut stalled_waves_total = 0_i32;

    while !active_agent_ids.is_empty() {
        wave_count += 1;
        let mut candidates: Vec<ParallelPhenomenonCandidate> = active_agent_ids
            .par_iter()
            .enumerate()
            .flat_map_iter(|(proposer_order, agent_id)| {
                let reciprocal_start = agent_id.saturating_mul(acquaintances);
                let reciprocal_end = reciprocal_start.saturating_add(acquaintances);
                plan_agent_parallel_phenomenon_candidates_cached_links(
                    proposer_order,
                    *agent_id,
                    deal_type,
                    goods,
                    acquaintances,
                    initial_transparency,
                    initial_transparency_for_execution,
                    history,
                    local_liquidity_stock_bias,
                    local_liquidity_min_sales,
                    aspirational_stock_target,
                    exchange_media_reserve_bias,
                    exchange_media_reserve_min_acceptance,
                    exchange_media_reserve_bootstrap_floor,
                    min_trade_quantity,
                    trade_rounding_buffer,
                    elastic_need,
                    base_need,
                    stock.view(),
                    role,
                    stock_limit,
                    purchase_price,
                    sales_price,
                    needs_level,
                    transparency.view(),
                    friend_id.view(),
                    need.view(),
                    recent_sales.view(),
                    recent_purchases.view(),
                    recent_inventory_inflow.view(),
                    recent_production,
                    friend_sold.view(),
                    friend_id.row(*agent_id),
                    ArrayView1::from(&reciprocal_slots_cache[reciprocal_start..reciprocal_end]),
                    true,
                )
            })
            .collect();
        if candidates.is_empty() {
            stalled_waves_total += 1;
            break;
        }
        candidate_agents_total += candidates.len() as i32;
        let mut candidate_seen = vec![false; population];
        for candidate in &candidates {
            if candidate.agent_id >= 0 {
                let agent_idx = candidate.agent_id as usize;
                if agent_idx < population {
                    candidate_seen[agent_idx] = true;
                    attempts_remaining[agent_idx] = attempts_remaining[agent_idx].saturating_sub(1);
                }
            }
        }

        candidates.sort_by(|left, right| {
            right
                .score
                .partial_cmp(&left.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| left.order.cmp(&right.order))
        });
        let mut reserved_agents = vec![false; population];
        let mut scheduled: Vec<ParallelPhenomenonCandidate> = Vec::new();
        for candidate in candidates {
            if candidate.agent_id < 0 || candidate.friend_id < 0 {
                dropped_exchanges_total += 1;
                continue;
            }
            let proposer_id = candidate.agent_id as usize;
            let partner_id = candidate.friend_id as usize;
            if proposer_id >= population || partner_id >= population {
                dropped_exchanges_total += 1;
                continue;
            }
            if reserved_agents[proposer_id] || reserved_agents[partner_id] {
                dropped_exchanges_total += 1;
                continue;
            }
            reserved_agents[proposer_id] = true;
            reserved_agents[partner_id] = true;
            scheduled.push(candidate);
        }
        if scheduled.is_empty() {
            stalled_waves_total += 1;
            break;
        }

        for candidate in scheduled {
            let agent_id = candidate.agent_id as usize;
            let need_good = candidate.need_good as usize;
            let offer_good = candidate.offer_good as usize;
            let friend_idx = candidate.friend_id as usize;
            let friend_slot = candidate.friend_slot as usize;
            if need_good >= goods
                || offer_good >= goods
                || friend_idx >= population
                || friend_slot >= acquaintances
            {
                continue;
            }
            scheduled_exchanges_total += 1;
            scheduled_quantity_total += candidate.max_exchange;
            let reciprocal_slot = if candidate.reciprocal_slot >= 0 {
                candidate.reciprocal_slot as usize
            } else {
                let ensured_slot = ensure_friend_link_array_only(
                    agent_id,
                    friend_idx,
                    acquaintances,
                    goods,
                    initial_transparency,
                    initial_transactions,
                    &mut friend_id,
                    &mut friend_activity,
                    &mut friend_purchased,
                    &mut friend_sold,
                    &mut transparency,
                ) as usize;
                changed_agents.insert(friend_idx);
                reciprocal_slots_cache[(agent_id * acquaintances) + friend_slot] =
                    ensured_slot as i32;
                reciprocal_slots_cache[(friend_idx * acquaintances) + ensured_slot] =
                    friend_slot as i32;
                ensured_slot
            };
            let max_exchange = candidate.max_exchange;
            let my_gift_out = (max_exchange * candidate.switch_average)
                / candidate.receiving_transparency.max(EPSILON as f64);
            let friend_need_out = max_exchange / candidate.need_transparency.max(EPSILON as f64);
            let friend_gift_in = max_exchange * candidate.switch_average;

            if deal_type == SURPLUS_DEAL {
                stock[[agent_id, need_good]] += max_exchange as f32;
                recent_inventory_inflow[[agent_id, need_good]] += max_exchange as f32;
                inventory_trade_volume += max_exchange;
            } else {
                need[[agent_id, need_good]] -= max_exchange as f32;
                if need[[agent_id, need_good]] < min_trade_quantity as f32 {
                    need[[agent_id, need_good]] = 0.0;
                }
            }
            recent_sales[[agent_id, offer_good]] += friend_gift_in as f32;
            sold_this_period[[agent_id, offer_good]] += friend_gift_in as f32;
            recent_purchases[[agent_id, need_good]] += max_exchange as f32;
            purchased_this_period[[agent_id, need_good]] += max_exchange as f32;
            stock[[agent_id, offer_good]] -= my_gift_out as f32;
            if stock[[agent_id, offer_good]] < 0.0 {
                stock[[agent_id, offer_good]] = 0.0;
            }
            stock[[friend_idx, need_good]] -= friend_need_out as f32;
            if stock[[friend_idx, need_good]] < 0.0 {
                stock[[friend_idx, need_good]] = 0.0;
            }
            stock[[friend_idx, offer_good]] += friend_gift_in as f32;
            recent_inventory_inflow[[friend_idx, offer_good]] += friend_gift_in as f32;
            inventory_trade_volume += friend_gift_in;
            add_assign_like_numpy_float32(
                &mut market_periodic_tce_cost[need_good],
                (friend_need_out - max_exchange).max(0.0),
            );
            add_assign_like_numpy_float32(
                &mut market_periodic_tce_cost[offer_good],
                (my_gift_out - friend_gift_in).max(0.0),
            );
            recent_sales[[friend_idx, need_good]] += friend_need_out as f32;
            sold_this_period[[friend_idx, need_good]] += friend_need_out as f32;
            recent_purchases[[friend_idx, offer_good]] += friend_gift_in as f32;
            purchased_this_period[[friend_idx, offer_good]] += friend_gift_in as f32;
            purchase_times[[agent_id, need_good]] += 1;
            sales_times[[agent_id, offer_good]] += 1;
            purchase_times[[friend_idx, offer_good]] += 1;
            sales_times[[friend_idx, need_good]] += 1;
            friend_activity[[agent_id, friend_slot]] += 1.0;
            friend_purchased[[agent_id, friend_slot, need_good]] += 1.0;
            friend_sold[[agent_id, friend_slot, offer_good]] += 1.0;
            friend_activity[[friend_idx, reciprocal_slot]] += 1.0;
            friend_purchased[[friend_idx, reciprocal_slot, offer_good]] += 1.0;
            friend_sold[[friend_idx, reciprocal_slot, need_good]] += 1.0;

            let my_need_purchase_price = purchase_price[[agent_id, need_good]];
            let my_offer_sales_price = sales_price[[agent_id, offer_good]];
            let friend_need_sales_price = sales_price[[friend_idx, need_good]];
            let friend_offer_purchase_price = purchase_price[[friend_idx, offer_good]];
            let exchange_value_to_me = exchange_value_to_me_like_numpy_float32(
                my_need_purchase_price,
                my_offer_sales_price,
                candidate.switch_average,
                candidate.receiving_transparency,
            );
            let exchange_value_to_friend = exchange_value_to_friend_like_numpy_float32(
                friend_offer_purchase_price,
                friend_need_sales_price,
                candidate.switch_average,
                candidate.need_transparency,
            );
            let my_value_correction = exchange_value_to_me.max(EPSILON as f64).sqrt();
            let friend_value_correction = exchange_value_to_friend.max(EPSILON as f64).sqrt();
            let my_purchase_unit_value =
                div_like_numpy_float32(my_need_purchase_price, my_value_correction);
            let my_sales_unit_value =
                mul_like_numpy_float32(my_offer_sales_price, my_value_correction);
            let friend_purchase_unit_value =
                div_like_numpy_float32(friend_offer_purchase_price, friend_value_correction);
            let friend_sales_unit_value =
                mul_like_numpy_float32(friend_need_sales_price, friend_value_correction);
            add_assign_like_numpy_float32(
                &mut recent_purchase_value[[agent_id, need_good]],
                max_exchange * my_purchase_unit_value,
            );
            add_assign_like_numpy_float32(
                &mut recent_sales_value[[agent_id, offer_good]],
                friend_gift_in * my_sales_unit_value,
            );
            add_assign_like_numpy_float32(
                &mut recent_purchase_value[[friend_idx, offer_good]],
                friend_gift_in * friend_purchase_unit_value,
            );
            add_assign_like_numpy_float32(
                &mut recent_sales_value[[friend_idx, need_good]],
                friend_need_out * friend_sales_unit_value,
            );
            if deal_type == SURPLUS_DEAL {
                add_assign_like_numpy_float32(
                    &mut recent_inventory_inflow_value[[agent_id, need_good]],
                    max_exchange * my_purchase_unit_value,
                );
            }
            add_assign_like_numpy_float32(
                &mut recent_inventory_inflow_value[[friend_idx, offer_good]],
                friend_gift_in * friend_purchase_unit_value,
            );
            if my_value_correction > 1.0 && friend_value_correction > 1.0 {
                add_assign_like_numpy_float32(
                    &mut sum_period_purchase_value[[agent_id, need_good]],
                    my_purchase_unit_value,
                );
                add_assign_like_numpy_float32(
                    &mut sum_period_sales_value[[agent_id, offer_good]],
                    my_sales_unit_value,
                );
                add_assign_like_numpy_float32(
                    &mut sum_period_purchase_value[[friend_idx, offer_good]],
                    friend_purchase_unit_value,
                );
                add_assign_like_numpy_float32(
                    &mut sum_period_sales_value[[friend_idx, need_good]],
                    friend_sales_unit_value,
                );
            }
            proposal_friend_slot[agent_id] = friend_slot as i32;
            proposal_target_agent[agent_id] = friend_idx as i32;
            proposal_need_good[agent_id] = need_good as i32;
            proposal_offer_good[agent_id] = offer_good as i32;
            proposal_quantity[agent_id] = max_exchange as f32;
            proposal_score[agent_id] = candidate.score;
            accepted_mask[agent_id] = true;
            accepted_quantity[agent_id] = max_exchange as f32;
            executed_quantity_total += max_exchange;
        }

        let mut next_active_agent_ids: Vec<usize> = Vec::new();
        for agent_id in active_agent_ids {
            if candidate_seen[agent_id] && attempts_remaining[agent_id] > 0 {
                next_active_agent_ids.push(agent_id);
            } else if candidate_seen[agent_id] && attempts_remaining[agent_id] == 0 {
                exhausted_agents_total += 1;
            }
        }
        active_agent_ids = next_active_agent_ids;
    }

    if !changed_agents.is_empty() {
        let mut changed_list: Vec<usize> = changed_agents.into_iter().collect();
        changed_list.sort_unstable();
        runner.call_method1("_sync_friend_slot_maps", (changed_list,))?;
    }

    Ok((
        wave_count,
        candidate_agents_total,
        scheduled_exchanges_total,
        dropped_exchanges_total,
        scheduled_quantity_total,
        executed_quantity_total,
        inventory_trade_volume,
        exhausted_agents_total,
        stalled_waves_total,
    ))
}

// Reporting precision is independent of the physical stock and trade rules.
// Borrow once per call, not once per accepted transfer.
#[derive(FromPyObject)]
enum TceBuffer<'py> {
    Wide(PyReadwriteArray1<'py, f64>),
    Legacy(PyReadwriteArray1<'py, f32>),
}

enum TceLedger<'a> {
    Wide(ArrayViewMut1<'a, f64>),
    Legacy(ArrayViewMut1<'a, f32>),
}

impl TceBuffer<'_> {
    fn ledger(&mut self, config: &Bound<'_, PyAny>) -> PyResult<TceLedger<'_>> {
        let wide: bool = config.getattr("tce_f64")?.extract()?;
        match self {
            Self::Wide(a) if wide => Ok(TceLedger::Wide(a.as_array_mut())),
            Self::Legacy(a) if !wide => Ok(TceLedger::Legacy(a.as_array_mut())),
            _ => Err(PyValueError::new_err("TCE ledger dtype disagrees with tce_f64")),
        }
    }
}

impl TceLedger<'_> {
    fn add(&mut self, good: usize, loss: f64) {
        match self {
            Self::Wide(a) => a[good] += loss,
            Self::Legacy(a) => add_assign_like_numpy_float32(&mut a[good], loss),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_basket_session_internal<S: Stock>(
    agent_id: usize,
    deal_type: i32,
    goods: usize,
    acquaintances: usize,
    initial_transparency_for_execution: f64,
    initial_transparency: f32,
    history: i32,
    local_liquidity_stock_bias: f64,
    local_liquidity_min_sales: f64,
    aspirational_stock_target: f64,
    exchange_media_reserve_bias: f64,
    exchange_media_reserve_min_acceptance: f64,
    exchange_media_reserve_bootstrap_floor: f64,
    terms: TradeTerms<'_>,
    replan_after_each_trade: bool,
    disable_replan_cache: bool,
    disable_offer_prefilter: bool,
    pairwise_offer_exhaustion: bool,
    candidate_depth: usize,
    min_trade_quantity: f64,
    trade_rounding_buffer: f64,
    max_attempts: usize,
    initial_transactions: f32,
    elastic_need: ArrayView1<'_, f32>,
    base_need: ArrayView2<'_, f32>,
    market_periodic_tce_cost: &mut TceLedger<'_>,
    stock: &mut ArrayViewMut2<'_, S>,
    role: ArrayView2<'_, i32>,
    stock_limit: ArrayView2<'_, f32>,
    purchase_price: ArrayView2<'_, f32>,
    sales_price: ArrayView2<'_, f32>,
    needs_level: ArrayView1<'_, f32>,
    transparency: &mut ArrayViewMut3<'_, f32>,
    friend_id: &mut ArrayViewMut2<'_, i32>,
    need: &mut ArrayViewMut2<'_, f32>,
    recent_production: ArrayView2<'_, f32>,
    recent_sales: &mut ArrayViewMut2<'_, f32>,
    recent_purchases: &mut ArrayViewMut2<'_, f32>,
    sold_this_period: &mut ArrayViewMut2<'_, f32>,
    purchased_this_period: &mut ArrayViewMut2<'_, f32>,
    recent_inventory_inflow: &mut ArrayViewMut2<'_, f32>,
    recent_purchase_value: &mut ArrayViewMut2<'_, f32>,
    recent_sales_value: &mut ArrayViewMut2<'_, f32>,
    recent_inventory_inflow_value: &mut ArrayViewMut2<'_, f32>,
    purchase_times: &mut ArrayViewMut2<'_, i32>,
    sales_times: &mut ArrayViewMut2<'_, i32>,
    sum_period_purchase_value: &mut ArrayViewMut2<'_, f32>,
    sum_period_sales_value: &mut ArrayViewMut2<'_, f32>,
    friend_activity: &mut ArrayViewMut2<'_, f32>,
    friend_purchased: &mut ArrayViewMut3<'_, f32>,
    friend_sold: &mut ArrayViewMut3<'_, f32>,
    proposal_friend_slot: &mut ArrayViewMut1<'_, i32>,
    proposal_target_agent: &mut ArrayViewMut1<'_, i32>,
    proposal_need_good: &mut ArrayViewMut1<'_, i32>,
    proposal_offer_good: &mut ArrayViewMut1<'_, i32>,
    proposal_quantity: &mut ArrayViewMut1<'_, f32>,
    proposal_score: &mut ArrayViewMut1<'_, f32>,
    accepted_mask: &mut ArrayViewMut1<'_, bool>,
    accepted_quantity: &mut ArrayViewMut1<'_, f32>,
    changed_agents: &mut HashSet<usize>,
    totals: &mut ExchangeStageTotals,
    mut prepared_scores: Option<&mut PreparedBasketScores>,
    options: BasketSearchOptions,
    no_roundtrip: bool,
    trade_memory: bool,
    mut personal: Option<&mut personal_prices::Memory<'_>>,
    probe_stats: &mut SearchProbeStats,
    mut profile: Option<&mut BasketProfile>,
) -> bool {
    if agent_id >= stock.nrows() || goods == 0 || acquaintances == 0 {
        return false;
    }
    if let Some(profile) = profile.as_deref_mut() {
        profile.sessions += 1;
    }

    let proposed_before = totals.proposed_count;
    let mut need_target_cache = options.target_cache.then(|| BasketNeedCache::new(goods));
    macro_rules! max_need_for {
        ($good:expr) => {{
            let need_good = $good;
            if let Some(value) = need_target_cache
                .as_ref()
                .and_then(|cache| cache.values[need_good])
            {
                probe_stats.target_cache_hits += 1;
                value
            } else {
                probe_stats.target_cache_misses += 1;
                let value = basket_stage_max_need(
                    agent_id,
                    need_good,
                    deal_type,
                    terms.single_inflow,
                    history,
                    local_liquidity_stock_bias,
                    local_liquidity_min_sales,
                    aspirational_stock_target,
                    exchange_media_reserve_bias,
                    exchange_media_reserve_min_acceptance,
                    exchange_media_reserve_bootstrap_floor,
                    elastic_need,
                    base_need,
                    stock.view(),
                    stock_limit,
                    purchase_price,
                    sales_price,
                    needs_level,
                    need.view(),
                    recent_sales.view(),
                    recent_purchases.view(),
                    recent_inventory_inflow.view(),
                    recent_production,
                    friend_id.view(),
                    friend_sold.view(),
                    transparency.view(),
                );
                if let Some(cache) = need_target_cache.as_mut() {
                    cache.values[need_good] = Some(value);
                    cache.budget_sensitive[need_good] = deal_type == SURPLUS_DEAL
                        && exchange_media_reserve_bias > EPSILON as f64
                        && purchase_price[[agent_id, need_good]] as f64
                            <= sales_price[[agent_id, need_good]] as f64 + EPSILON as f64
                        && exchange_media_reserve_score(
                            agent_id,
                            need_good,
                            history,
                            exchange_media_reserve_min_acceptance,
                            base_need,
                            needs_level,
                            recent_sales.view(),
                            recent_purchases.view(),
                            recent_inventory_inflow.view(),
                            recent_production,
                            friend_id.view(),
                            friend_sold.view(),
                            transparency.view(),
                        ) > EPSILON as f64;
                }
                value
            }
        }};
    }

    let mut guard = (no_roundtrip && deal_type == SURPLUS_DEAL)
        .then(|| RoundTripGuard::new(goods));
    let mut memory = (trade_memory && deal_type == SURPLUS_DEAL)
        .then(TradeMemory::default);
    let mut unbookable = Vec::new();
    let mut forbidden_offer_by_need = vec![false; goods * goods];
    let agent_friend_ids: Vec<i32> = (0..acquaintances)
        .map(|friend_slot| friend_id[[agent_id, friend_slot]])
        .collect();
    let mut reciprocal_slots = vec![-1_i32; acquaintances];
    let mut has_known_partner = false;
    let reciprocal_scan_start = profile.as_ref().map(|_| Instant::now());
    for friend_slot in 0..acquaintances {
        let fid = agent_friend_ids[friend_slot];
        if fid >= 0 {
            has_known_partner = true;
            reciprocal_slots[friend_slot] =
                find_friend_slot_scan_internal(friend_id.view(), fid as usize, agent_id as i32);
        }
    }
    if let (Some(profile), Some(start)) = (profile.as_deref_mut(), reciprocal_scan_start) {
        profile.reciprocal_scan_ns += start.elapsed().as_nanos();
    }
    if !has_known_partner {
        return false;
    }
    if let Some(profile) = profile.as_deref_mut() {
        profile.active_sessions += 1;
    }

    let use_replan_cache = replan_after_each_trade && candidate_depth == 1 && !disable_replan_cache;
    let mut cached_candidates: Vec<Option<BasketCandidate>> = vec![None; goods];
    let mut dirty_needs: Vec<bool> = vec![true; goods];
    let mut static_candidate_cursors: Vec<usize> = vec![0; goods];
    let mut live = None;
    let mut gates = (!probe_stats.live && use_replan_cache && options.packed_scores && options.rank_block_size == 0
        && goods <= 128 && acquaintances <= 128)
        .then(|| basket_gates::Gates::new(goods, acquaintances));
    let mut static_candidate_lists: Option<Cow<'_, [Vec<StaticBasketCandidate>]>> = None;
    let mut sorted_prefix = vec![0; goods];
    let mut static_offer_to_needs: Option<Vec<u128>> = None;
    let mut static_offer_friend_to_needs: Option<Vec<u128>> = None;
    let mut own_offer_available: Option<Vec<bool>> = None;
    let mut friend_supply_available: Option<Vec<bool>> = None;
    let mut friend_accept_available: Option<Vec<bool>> = None;
    if use_replan_cache {
        if probe_stats.live {
            let started = profile.as_ref().map(|_| Instant::now());
            let saved = probe_stats.consumption.take().filter(|c| {
                deal_type == SURPLUS_DEAL && c.actor == agent_id
                    && c.contacts == agent_friend_ids && c.reciprocal == reciprocal_slots
            });
            // Own stock is consumed/produced before each session; every other
            // row was refreshed by its owner's close and each peer-side debit.
            let mut own = 0u128;
            for g in 0..goods {
                let need = effective_need_value(base_need,elastic_need,needs_level,agent_id,g);
                if stock[[agent_id,g]].wide() > (need+1.) as f64 { own |= 1 << g; }
            }
            let market = if let Some(mut c) = saved {
                c.market.restart(own,purchase_price.row(agent_id));
                probe_stats.restarts += 1;
                c.market
            } else {
                let pack_start = profile.as_ref().map(|_| Instant::now());
                let inputs = pack_quotes(
                    agent_id, goods, initial_transparency, terms, role,
                    purchase_price, sales_price, transparency.view(), &agent_friend_ids, &reciprocal_slots,
                );
                let index_start = profile.as_ref().map(|_| Instant::now());
                let m = live_basket::Market::from_contacts(
                    inputs,own,goods,&agent_friend_ids,&probe_stats.availability,
                );
                if let (Some(p),Some(t),Some(u)) = (profile.as_deref_mut(),pack_start,index_start) {
                    p.quote_pack_ns += u.duration_since(t).as_nanos();
                    p.market_index_ns += u.elapsed().as_nanos();
                }
                m
            };
            live = Some(market);
            if let (Some(p), Some(t)) = (profile.as_deref_mut(), started) {
                p.live_prepare_ns += t.elapsed().as_nanos();
            }
        } else if let Some(plan) = prepared_scores.as_deref_mut() {
            let scores = std::mem::take(&mut plan.candidates);
            sorted_prefix = std::mem::take(&mut plan.sorted_prefix);
            // The first search can use the same exhaustive ranking. Only
            // dynamic feasibility/need inputs are evaluated at publication.
            let (own_available, supply_available, accept_available) =
                build_session_availability_cache(
                    agent_id,
                    goods,
                    acquaintances,
                    &agent_friend_ids,
                    elastic_need,
                    base_need,
                    stock.view(),
                    role,
                    stock_limit,
                    needs_level,
                );
            if let Some(log) = probe_stats.session_counts.as_mut() {
                trace_session_density(log, agent_id, deal_type, &scores,
                    &own_available, &supply_available, &accept_available, true);
            }
            static_candidate_lists = Some(Cow::Owned(scores));
            own_offer_available = Some(own_available);
            friend_supply_available = Some(supply_available);
            friend_accept_available = Some(accept_available);
        } else if let Some(log) = probe_stats.session_counts.as_mut() {
            let (own, supply, accept) = build_session_availability_cache(
                agent_id, goods, acquaintances, &agent_friend_ids, elastic_need, base_need,
                stock.view(), role, stock_limit, needs_level,
            );
            let (_, _, inputs) = basket_score_inputs(
                agent_id, goods, acquaintances, initial_transparency, terms, role,
                purchase_price, sales_price, transparency.view(), friend_id.view(),
            );
            let rows = build_scores_from_observed_inputs(goods, acquaintances, &inputs, 32, 0);
            trace_session_density(log, agent_id, deal_type, &rows, &own, &supply, &accept, false);
        }
    }
    let mut attempts = 0usize;
    while attempts < max_attempts {
        let candidates = if let Some(market) = live.as_mut() {
            let started = profile.as_ref().map(|_| Instant::now());
            for x in market.finalists.changes() {
                let need = max_need_for!(x);
                let candidate = if need <= 0. {
                    None
                } else {
                    market.first(x, &agent_friend_ids, &forbidden_offer_by_need[x*goods..][..goods],
                                 &unbookable)
                };
                market.finalists.publish(x, cached_candidates[x], candidate);
                cached_candidates[x] = candidate;
            }
            let best = market.finalists.best(&cached_candidates);
            if let (Some(p), Some(t)) = (profile.as_deref_mut(), started) {
                let duration = t.elapsed().as_nanos();
                if attempts == 0 { p.opening_select_ns += duration; }
                p.live_select_ns += duration;
                p.live_select_calls += 1;
            }
            best.into_iter().collect()
        } else if use_replan_cache {
            let dirty_count = dirty_needs.iter().filter(|is_dirty| **is_dirty).count();
            // Reference activates dependency indexes after the first attempt.
            // Earlier activation changes which cached rows are invalidated by
            // the first trade, even with identical scores and live stock gates.
            if attempts > 0 && static_offer_to_needs.is_none() {
                if let Some(rows) = static_candidate_lists.as_ref() {
                    let started = profile.as_ref().map(|_| Instant::now());
                    let cached = prepared_scores
                        .as_deref_mut()
                        .and_then(|plan| plan.dependency_indexes.take());
                    let reused = cached.is_some();
                    let (offers, pairs) = cached.unwrap_or_else(|| {
                        build_static_basket_candidate_indexes(rows, goods, acquaintances)
                    });
                    static_offer_to_needs = Some(offers);
                    static_offer_friend_to_needs = Some(pairs);
                    if let (Some(profile), Some(started)) = (profile.as_deref_mut(), started) {
                        if reused {
                            profile.static_index_reuses += 1;
                        } else {
                            profile.static_index_builds += 1;
                        }
                        profile.static_index_ns += started.elapsed().as_nanos();
                    }
                }
            }
            if attempts > 0 && static_candidate_lists.is_none() {
                let static_build_start = profile.as_ref().map(|_| Instant::now());
                static_candidate_lists = Some(match prepared_scores.as_deref_mut() {
                    Some(plan) => Cow::Owned(std::mem::take(&mut plan.candidates)),
                    None => Cow::Owned(build_static_basket_candidate_lists_with_precision(
                        agent_id,
                        goods,
                        acquaintances,
                        initial_transparency,
                        terms,
                        role,
                        purchase_price,
                        sales_price,
                        transparency.view(),
                        ArrayView1::from(&agent_friend_ids[..]),
                        ArrayView1::from(&reciprocal_slots[..]),
                        options.score_precision,
                        options.rank_block_size,
                    )),
                });
                sorted_prefix = initial_ranked_prefixes(
                    static_candidate_lists.as_ref().unwrap(),
                    options.rank_block_size,
                );
                if let (Some(profile), Some(start)) = (profile.as_deref_mut(), static_build_start) {
                    profile.static_builds += 1;
                    profile.static_build_ns += start.elapsed().as_nanos();
                }
                let static_candidate_lists_ref = static_candidate_lists.as_ref().unwrap();
                let static_index_start = profile.as_ref().map(|_| Instant::now());
                let (offer_to_needs, offer_friend_to_needs) = build_static_basket_candidate_indexes(
                    static_candidate_lists_ref,
                    goods,
                    acquaintances,
                );
                if let (Some(profile), Some(start)) = (profile.as_deref_mut(), static_index_start) {
                    profile.static_index_builds += 1;
                    profile.static_index_ns += start.elapsed().as_nanos();
                }
                static_offer_to_needs = Some(offer_to_needs);
                static_offer_friend_to_needs = Some(offer_friend_to_needs);
                if own_offer_available.is_none() {
                    let (own_available, supply_available, accept_available) =
                        build_session_availability_cache(
                            agent_id,
                            goods,
                            acquaintances,
                            &agent_friend_ids,
                            elastic_need,
                            base_need,
                            stock.view(),
                            role,
                            stock_limit,
                            needs_level,
                        );
                    own_offer_available = Some(own_available);
                    friend_supply_available = Some(supply_available);
                    friend_accept_available = Some(accept_available);
                }
            }
            if let Some(static_candidate_lists_ref) = static_candidate_lists.as_mut() {
                let rows = static_candidate_lists_ref.to_mut();
                for need_good in 0..goods {
                    if !dirty_needs[need_good] {
                        continue;
                    }
                    let max_need_start = profile.as_ref().map(|_| Instant::now());
                    let max_need = max_need_for!(need_good);
                    if let (Some(profile), Some(start)) = (profile.as_deref_mut(), max_need_start) {
                        profile.max_need_calls += 1;
                        profile.max_need_ns += start.elapsed().as_nanos();
                    }
                    cached_candidates[need_good] = if max_need <= 0.0 {
                        None
                    } else {
                        let start_index = static_candidate_cursors[need_good];
                        let forbidden_row_start = need_good * goods;
                        let forbidden_offer_row = &forbidden_offer_by_need
                            [forbidden_row_start..forbidden_row_start + goods];
                        let first_valid_start = profile.as_ref().map(|_| Instant::now());
                        let result = first_valid_static_basket_candidate(
                            gates.as_mut(),
                            need_good,
                            goods,
                            start_index,
                            forbidden_offer_row,
                            guard.as_ref().map_or(&[], |g| g.by_paid[need_good].as_slice()),
                            &unbookable,
                            &mut rows[need_good],
                            &mut sorted_prefix[need_good],
                            options.rank_block_size,
                            options.score_precision,
                            &agent_friend_ids,
                            own_offer_available.as_deref().unwrap_or(&[]),
                            friend_supply_available.as_deref().unwrap_or(&[]),
                            friend_accept_available.as_deref().unwrap_or(&[]),
                        );
                        if let (Some(profile), Some(start)) =
                            (profile.as_deref_mut(), first_valid_start)
                        {
                            profile.first_valid_calls += 1;
                            profile.first_valid_ns += start.elapsed().as_nanos();
                        }
                        match result {
                            Some((candidate, candidate_index)) => {
                                static_candidate_cursors[need_good] = candidate_index;
                                Some(candidate)
                            }
                            None => {
                                static_candidate_cursors[need_good] = rows[need_good].len();
                                None
                            }
                        }
                    };
                    dirty_needs[need_good] = false;
                }
            } else if dirty_count > goods.saturating_div(4).max(1) {
                cached_candidates.fill(None);
                let full_plan_start = profile.as_ref().map(|_| Instant::now());
                let full_candidates = plan_agent_basket_candidates_from_cached_links(
                    agent_id,
                    deal_type,
                    goods,
                    acquaintances,
                    initial_transparency,
                    history,
                    local_liquidity_stock_bias,
                    local_liquidity_min_sales,
                    aspirational_stock_target,
                    exchange_media_reserve_bias,
                    exchange_media_reserve_min_acceptance,
                    exchange_media_reserve_bootstrap_floor,
                    terms,
                    &forbidden_offer_by_need,
                    elastic_need,
                    base_need,
                    stock.view(),
                    role,
                    stock_limit,
                    purchase_price,
                    sales_price,
                    needs_level,
                    transparency.view(),
                    ArrayView1::from(&agent_friend_ids[..]),
                    ArrayView1::from(&reciprocal_slots[..]),
                    need.view(),
                    recent_sales.view(),
                    recent_purchases.view(),
                    recent_inventory_inflow.view(),
                    recent_production,
                    friend_id.view(),
                    friend_sold.view(),
                    candidate_depth,
                    disable_offer_prefilter,
                );
                if let (Some(profile), Some(start)) = (profile.as_deref_mut(), full_plan_start) {
                    profile.full_plan_calls += 1;
                    profile.full_plan_ns += start.elapsed().as_nanos();
                }
                for candidate in full_candidates {
                    if candidate.need_good >= 0 {
                        let need_good = candidate.need_good as usize;
                        if need_good < goods {
                            cached_candidates[need_good] = Some(candidate);
                        }
                    }
                }
                dirty_needs.fill(false);
            } else {
                let static_build_start = profile.as_ref().map(|_| Instant::now());
                static_candidate_lists = Some(match prepared_scores.as_deref_mut() {
                    Some(plan) => Cow::Owned(std::mem::take(&mut plan.candidates)),
                    None => Cow::Owned(build_static_basket_candidate_lists_with_precision(
                        agent_id,
                        goods,
                        acquaintances,
                        initial_transparency,
                        terms,
                        role,
                        purchase_price,
                        sales_price,
                        transparency.view(),
                        ArrayView1::from(&agent_friend_ids[..]),
                        ArrayView1::from(&reciprocal_slots[..]),
                        options.score_precision,
                        options.rank_block_size,
                    )),
                });
                sorted_prefix = initial_ranked_prefixes(
                    static_candidate_lists.as_ref().unwrap(),
                    options.rank_block_size,
                );
                if let (Some(profile), Some(start)) = (profile.as_deref_mut(), static_build_start) {
                    profile.static_builds += 1;
                    profile.static_build_ns += start.elapsed().as_nanos();
                }
                let static_candidate_lists_ref = static_candidate_lists.as_mut().unwrap();
                let static_index_start = profile.as_ref().map(|_| Instant::now());
                let (offer_to_needs, offer_friend_to_needs) = build_static_basket_candidate_indexes(
                    static_candidate_lists_ref,
                    goods,
                    acquaintances,
                );
                if let (Some(profile), Some(start)) = (profile.as_deref_mut(), static_index_start) {
                    profile.static_index_builds += 1;
                    profile.static_index_ns += start.elapsed().as_nanos();
                }
                static_offer_to_needs = Some(offer_to_needs);
                static_offer_friend_to_needs = Some(offer_friend_to_needs);
                if own_offer_available.is_none() {
                    let (own_available, supply_available, accept_available) =
                        build_session_availability_cache(
                            agent_id,
                            goods,
                            acquaintances,
                            &agent_friend_ids,
                            elastic_need,
                            base_need,
                            stock.view(),
                            role,
                            stock_limit,
                            needs_level,
                        );
                    own_offer_available = Some(own_available);
                    friend_supply_available = Some(supply_available);
                    friend_accept_available = Some(accept_available);
                }
                let rows = static_candidate_lists_ref.to_mut();
                for need_good in 0..goods {
                    if !dirty_needs[need_good] {
                        continue;
                    }
                    let max_need_start = profile.as_ref().map(|_| Instant::now());
                    let max_need = max_need_for!(need_good);
                    if let (Some(profile), Some(start)) = (profile.as_deref_mut(), max_need_start) {
                        profile.max_need_calls += 1;
                        profile.max_need_ns += start.elapsed().as_nanos();
                    }
                    cached_candidates[need_good] = if max_need <= 0.0 {
                        None
                    } else {
                        let start_index = static_candidate_cursors[need_good];
                        let forbidden_row_start = need_good * goods;
                        let forbidden_offer_row = &forbidden_offer_by_need
                            [forbidden_row_start..forbidden_row_start + goods];
                        let first_valid_start = profile.as_ref().map(|_| Instant::now());
                        let result = first_valid_static_basket_candidate(
                            gates.as_mut(),
                            need_good,
                            goods,
                            start_index,
                            forbidden_offer_row,
                            guard.as_ref().map_or(&[], |g| g.by_paid[need_good].as_slice()),
                            &unbookable,
                            &mut rows[need_good],
                            &mut sorted_prefix[need_good],
                            options.rank_block_size,
                            options.score_precision,
                            &agent_friend_ids,
                            own_offer_available.as_deref().unwrap_or(&[]),
                            friend_supply_available.as_deref().unwrap_or(&[]),
                            friend_accept_available.as_deref().unwrap_or(&[]),
                        );
                        if let (Some(profile), Some(start)) =
                            (profile.as_deref_mut(), first_valid_start)
                        {
                            profile.first_valid_calls += 1;
                            profile.first_valid_ns += start.elapsed().as_nanos();
                        }
                        match result {
                            Some((candidate, candidate_index)) => {
                                static_candidate_cursors[need_good] = candidate_index;
                                Some(candidate)
                            }
                            None => {
                                static_candidate_cursors[need_good] = rows[need_good].len();
                                None
                            }
                        }
                    };
                    dirty_needs[need_good] = false;
                }
            }
            let mut best_candidate: Option<BasketCandidate> = None;
            for candidate in cached_candidates.iter().flatten().copied() {
                match best_candidate {
                    Some(best)
                        if best.score > candidate.score
                            || (best.score == candidate.score && best.order < candidate.order) => {}
                    _ => best_candidate = Some(candidate),
                }
            }
            best_candidate.into_iter().collect()
        } else {
            let full_plan_start = profile.as_ref().map(|_| Instant::now());
            let planned_candidates = plan_agent_basket_candidates_from_cached_links(
                agent_id,
                deal_type,
                goods,
                acquaintances,
                initial_transparency,
                history,
                local_liquidity_stock_bias,
                local_liquidity_min_sales,
                aspirational_stock_target,
                exchange_media_reserve_bias,
                exchange_media_reserve_min_acceptance,
                exchange_media_reserve_bootstrap_floor,
                terms,
                &forbidden_offer_by_need,
                elastic_need,
                base_need,
                stock.view(),
                role,
                stock_limit,
                purchase_price,
                sales_price,
                needs_level,
                transparency.view(),
                ArrayView1::from(&agent_friend_ids[..]),
                ArrayView1::from(&reciprocal_slots[..]),
                need.view(),
                recent_sales.view(),
                recent_purchases.view(),
                recent_inventory_inflow.view(),
                recent_production,
                friend_id.view(),
                friend_sold.view(),
                candidate_depth,
                disable_offer_prefilter,
            );
            if let (Some(profile), Some(start)) = (profile.as_deref_mut(), full_plan_start) {
                profile.full_plan_calls += 1;
                profile.full_plan_ns += start.elapsed().as_nanos();
            }
            planned_candidates
        };
        if candidates.is_empty() {
            break;
        }

        let mut processed_candidate = false;
        let mut executed_any = false;
        let mut changed_forbidden = false;
        for candidate in candidates {
            if attempts >= max_attempts {
                break;
            }
            if candidate.need_good < 0 || candidate.offer_good < 0 {
                continue;
            }
            let need_good = candidate.need_good as usize;
            let offer_good = candidate.offer_good as usize;
            if need_good >= goods || offer_good >= goods {
                continue;
            }
            let forbidden_index = (need_good * goods) + offer_good;
            if forbidden_offer_by_need[forbidden_index] {
                continue;
            }

            let max_need_start = profile.as_ref().map(|_| Instant::now());
            let max_need = max_need_for!(need_good);
            if let (Some(profile), Some(start)) = (profile.as_deref_mut(), max_need_start) {
                profile.max_need_calls += 1;
                profile.max_need_ns += start.elapsed().as_nanos();
            }
            if max_need <= 0.0 {
                if use_replan_cache && live.is_none() {
                    cached_candidates[need_good] = None;
                    dirty_needs[need_good] = true;
                    changed_forbidden = true;
                }
                continue;
            }

            processed_candidate = true;
            totals.proposed_count += 1;
            if let Some(profile) = profile.as_deref_mut() {
                profile.proposed += 1;
            }
            let specific_plan_start = profile.as_ref().map(|_| Instant::now());
            let mut plan = plan_specific_exchange_candidate(
                agent_id,
                need_good,
                initial_transparency_for_execution,
                terms,
                max_need,
                min_trade_quantity,
                trade_rounding_buffer,
                elastic_need,
                base_need,
                stock.view(),
                role,
                stock_limit,
                purchase_price,
                sales_price,
                needs_level,
                transparency.view(),
                friend_id.view(),
                candidate,
            );
            if let (Some(memory), Some(p)) = (&memory, plan.as_mut().filter(|p| p.reason_code == PLAN_OK)) {
                let peer = p.candidate.friend_id as usize;
                memory.check(p, need_good, offer_good, stock[[agent_id, need_good]].wide(),
                             stock[[peer, offer_good]].wide(), min_trade_quantity);
            }
            // Validate before creating a reciprocal link or crediting any
            // learning. Even f64 can swallow a small transfer at extreme scale.
            if S::WIDE {
                if let Some(p) = plan.as_mut().filter(|p| p.reason_code == PLAN_OK) {
                    let peer = p.candidate.friend_id as usize;
                    let q = p.max_exchange;
                    let gift = q * p.switch_average;
                    let debited = |balance: f64, amount: f64| {
                        let new = balance - amount;
                        new >= 0.0 && new < balance
                    };
                    let credited = |balance: f64, amount: f64| {
                        let new = balance + amount;
                        new.is_finite() && new > balance
                    };
                    if !debited(stock[[agent_id, offer_good]].wide(),
                                gift / p.receiving_transparency.max(EPSILON as f64))
                        || !debited(stock[[peer, need_good]].wide(),
                                    q / p.need_transparency.max(EPSILON as f64))
                        || !credited(stock[[peer, offer_good]].wide(), gift)
                        || (deal_type == SURPLUS_DEAL && !credited(stock[[agent_id, need_good]].wide(), q))
                    {
                        p.reason_code = PLAN_UNBOOKABLE;
                    }
                }
            }
            if probe_stats.trace.is_some() || probe_stats.attempts.is_some() {
                let (reason, quantity, ratio, incoming_tce, outgoing_tce) = match plan.as_ref() {
                    Some(plan) => (
                        plan.reason_code as f64,
                        plan.max_exchange,
                        plan.switch_average,
                        plan.need_transparency,
                        plan.receiving_transparency,
                    ),
                    None => (-1.0, 0.0, 0.0, 0.0, 0.0),
                };
                let decision = [
                    need_good as f64,
                    candidate.friend_slot as f64,
                    offer_good as f64,
                    reason,
                    candidate.score as f64,
                    max_need,
                    quantity,
                    ratio,
                    incoming_tce,
                    outgoing_tce,
                ];
                if let Some(trace) = probe_stats.trace.as_mut() {
                    trace.push(decision);
                }
                if let Some(log) = probe_stats.attempts.as_mut() {
                    log.extend([agent_id as f64, deal_type as f64, candidate.friend_id as f64]);
                    log.extend(decision);
                }
            }
            attempts += 1;
            if let (Some(profile), Some(start)) = (profile.as_deref_mut(), specific_plan_start) {
                profile.attempts += 1;
                profile.specific_plan_calls += 1;
                profile.specific_plan_ns += start.elapsed().as_nanos();
            }

            let Some(plan) = plan else {
                if !forbidden_offer_by_need[forbidden_index] {
                    forbidden_offer_by_need[forbidden_index] = true;
                    changed_forbidden = true;
                }
                if use_replan_cache && live.is_none() {
                    cached_candidates[need_good] = None;
                    dirty_needs[need_good] = true;
                }
                continue;
            };
            if matches!(plan.reason_code, PLAN_UNBOOKABLE | PLAN_ACTOR_REPURCHASE | PLAN_PEER_REPURCHASE) {
                // Skip only this offer from this peer, not the entire good.
                unbookable.push((need_good, candidate.friend_slot as usize, offer_good));
                changed_forbidden = true;
                if live.is_none() {
                    cached_candidates[need_good] = None;
                    dirty_needs[need_good] = true;
                }
                continue;
            }
            if plan.reason_code != PLAN_OK {
                if !forbidden_offer_by_need[forbidden_index] {
                    forbidden_offer_by_need[forbidden_index] = true;
                    changed_forbidden = true;
                }
                if use_replan_cache && live.is_none() {
                    cached_candidates[need_good] = None;
                    dirty_needs[need_good] = true;
                }
                continue;
            }

            // Only detached copies of consumption sessions carry an order probe.
            let (need_good, offer_good, plan, max_need) = if let Some(probe) = probe_stats.order.as_mut() {
                probe.choose(
                    need_good, offer_good, plan, max_need, initial_transparency_for_execution,
                    min_trade_quantity, trade_rounding_buffer, elastic_need, base_need,
                    needs_level, need.view(), stock.view(), role, stock_limit, purchase_price,
                    sales_price, transparency.view(), friend_id.view(), &forbidden_offer_by_need,
                    &unbookable,
                )
            } else {
                (need_good, offer_good, plan, max_need)
            };
            let forbidden_index = need_good * goods + offer_good;
            if let Some(log) = probe_stats.transfers.as_mut() {
                let b = plan.candidate.friend_id as usize;
                let incoming = transparency[[agent_id, plan.candidate.friend_slot as usize, need_good]];
                let outgoing = if plan.candidate.reciprocal_slot < 0 {
                    initial_transparency
                } else {
                    transparency[[b, plan.candidate.reciprocal_slot as usize, offer_good]]
                };
                log.extend([incoming as f64, outgoing as f64, plan.candidate.reciprocal_slot as f64]);
            }
            if let Some(audit) = probe_stats.quotes.as_mut() {
                if audit.reserve {
                    audit.reserve_options(
                        agent_id, need_good, offer_good, &plan, max_need,
                        initial_transparency_for_execution, terms, min_trade_quantity,
                        trade_rounding_buffer, elastic_need, base_need, needs_level, stock.view(),
                        stock_limit, role, sales_price, purchase_price, transparency.view(),
                        friend_id.view(), &forbidden_offer_by_need, &unbookable,
                    );
                }
                audit.trades.extend([
                    plan.candidate.reciprocal_slot as f64,
                    stock[[agent_id, offer_good]].wide(),
                    stock[[plan.candidate.friend_id as usize, need_good]].wide(),
                    effective_need_value(base_need, elastic_need, needs_level, agent_id, offer_good) as f64,
                    effective_need_value(base_need, elastic_need, needs_level, plan.candidate.friend_id as usize, need_good) as f64,
                ]);
            }
            if let Some(audit) = probe_stats.access.as_mut() {
                audit.observe(
                    agent_id, deal_type, need_good, offer_good, &plan, max_need,
                    initial_transparency_for_execution, terms.standards,
                    min_trade_quantity, trade_rounding_buffer, elastic_need, base_need,
                    stock.view(), role, stock_limit, purchase_price, sales_price, needs_level,
                    transparency.view(), friend_id.view(), &agent_friend_ids,
                    &forbidden_offer_by_need, &unbookable,
                );
            }
            // Read only the live per-good finalists. Never publish shadow plans
            // to the replan cache or credit them as offers, trades or learning.
            if let Some(audit) = probe_stats.choices.as_mut() {
                let idx = totals.accepted_count;
                let inventory = deal_type == SURPLUS_DEAL;
                audit.trades.extend([
                    agent_id as f64, plan.candidate.friend_id as f64, inventory as u8 as f64,
                    need_good as f64, offer_good as f64, plan.max_exchange,
                    plan.max_exchange * plan.switch_average,
                    plan.max_exchange / plan.need_transparency,
                    plan.max_exchange * plan.switch_average / plan.receiving_transparency,
                ]);
                if inventory && agent_id % audit.stride == audit.offset {
                    for alt in cached_candidates.iter().flatten().copied() {
                        let g = alt.need_good as usize;
                        let y = alt.offer_good as usize;
                        let peer = alt.friend_id as usize;
                        let target = |bias, sold| basket_stage_max_need(
                            agent_id, g, deal_type, terms.single_inflow, history, bias, local_liquidity_min_sales,
                            aspirational_stock_target, exchange_media_reserve_bias,
                            exchange_media_reserve_min_acceptance, exchange_media_reserve_bootstrap_floor,
                            elastic_need, base_need, stock.view(), stock_limit, purchase_price,
                            sales_price, needs_level, need.view(), recent_sales.view(),
                            recent_purchases.view(), recent_inventory_inflow.view(), recent_production,
                            friend_id.view(), sold, transparency.view(),
                        );
                        let evaluate = |limit| {
                            let p = plan_specific_exchange_candidate(
                                agent_id, g, initial_transparency_for_execution, terms,
                                limit, min_trade_quantity, trade_rounding_buffer, elastic_need, base_need,
                                stock.view(), role, stock_limit, purchase_price, sales_price, needs_level,
                                transparency.view(), friend_id.view(), alt,
                            )?;
                            if p.reason_code != PLAN_OK {
                                return None;
                            }
                            let q = p.max_exchange;
                            let gift = q * p.switch_average;
                            let debit = |x: f64, d: f64| x-d >= 0.0 && x-d < x;
                            let credit = |x: f64, d: f64| (x+d).is_finite() && x+d > x;
                            (debit(stock[[agent_id,y]].wide(), gift / p.receiving_transparency.max(EPSILON as f64))
                                && debit(stock[[peer,g]].wide(), q / p.need_transparency.max(EPSILON as f64))
                                && credit(stock[[peer,y]].wide(), gift)
                                && credit(stock[[agent_id,g]].wide(), q)).then_some(p)
                        };
                        let base = target(0., friend_sold.view());
                        let live = target(local_liquidity_stock_bias, friend_sold.view());
                        let without_payments = target(local_liquidity_stock_bias, audit.no_pay.view());
                        let p = evaluate(live);
                        let plain_q = if base == live {
                            p.map_or(0., |v| v.max_exchange)
                        } else {
                            evaluate(base).map_or(0., |v| v.max_exchange)
                        };
                        audit.rows.extend([
                            idx as f64, g as f64, y as f64, peer as f64, alt.score as f64,
                            stock[[agent_id,g]].wide(),
                            effective_need_value(base_need, elastic_need, needs_level, agent_id, g) as f64,
                            role[[agent_id,g]] as f64, purchase_price[[agent_id,g]] as f64,
                            sales_price[[agent_id,g]] as f64, sales_price[[agent_id,y]] as f64,
                            live, base, p.map_or(0., |v| v.max_exchange), plain_q,
                            p.map_or(0., |v| v.switch_average / v.receiving_transparency),
                            recent_sales[[agent_id,g]] as f64, recent_production[[agent_id,g]] as f64,
                            stock_limit[[agent_id,g]] as f64, without_payments,
                            evaluate(without_payments).map_or(0., |v| v.max_exchange),
                        ]);
                    }
                }
            }
            let execute_start = profile.as_ref().map(|_| Instant::now());
            let friend_idx = plan.candidate.friend_id as usize;
            let friend_slot = plan.candidate.friend_slot as usize;
            let reciprocal_slot = if plan.candidate.reciprocal_slot >= 0 {
                plan.candidate.reciprocal_slot as usize
            } else {
                let ensured_slot = ensure_friend_link_array_only(
                    agent_id,
                    friend_idx,
                    acquaintances,
                    goods,
                    initial_transparency,
                    initial_transactions,
                    friend_id,
                    friend_activity,
                    friend_purchased,
                    friend_sold,
                    transparency,
                ) as usize;
                reciprocal_slots[friend_slot] = ensured_slot as i32;
                changed_agents.insert(friend_idx);
                ensured_slot
            };

            let max_exchange = plan.max_exchange;
            let remaining_need_after_trade = max_need - max_exchange;
            if let Some(audit) = probe_stats.choices.as_mut() {
                if plan.candidate.reciprocal_slot < 0 {
                    for g in 0..goods {
                        audit.no_pay[[friend_idx, reciprocal_slot, g]] = 0.;
                    }
                }
                // Shadow only the count channel. Exclude own payments for
                // immediate consumption, not the other party's deliveries.
                if deal_type == SURPLUS_DEAL {
                    audit.no_pay[[agent_id, friend_slot, offer_good]] += 1.;
                }
                audit.no_pay[[friend_idx, reciprocal_slot, need_good]] += 1.;
            }
            let my_gift_out = (max_exchange * plan.switch_average)
                / plan.receiving_transparency.max(EPSILON as f64);
            let friend_need_out = max_exchange / plan.need_transparency.max(EPSILON as f64);
            let friend_gift_in = max_exchange * plan.switch_average;
            let my_need_stock_before = stock[[agent_id, need_good]].wide();
            let friend_need_stock_before = stock[[friend_idx, need_good]].wide();
            let friend_offer_stock_before = stock[[friend_idx, offer_good]].wide();
            if let Some(book) = personal.as_deref_mut() {
                book.record(agent_id, friend_idx, need_good, offer_good,
                            max_exchange, friend_need_out, friend_gift_in, my_gift_out,
                            deal_type == SURPLUS_DEAL, sales_price[[agent_id, offer_good]],
                            sales_price[[friend_idx, need_good]]);
            }

            if deal_type == SURPLUS_DEAL {
                stock[[agent_id, need_good]] += S::amount(max_exchange);
                recent_inventory_inflow[[agent_id, need_good]] += max_exchange as f32;
                totals.inventory_trade_volume += max_exchange;
            } else {
                let rule = personal.as_ref().map_or(consumption::Rule::Proportional, |m| m.consumption);
                let pending = &mut need[[agent_id, need_good]];
                *pending = rule.remaining(*pending, max_exchange as f32, min_trade_quantity as f32);
            }

            recent_sales[[agent_id, offer_good]] += friend_gift_in as f32;
            sold_this_period[[agent_id, offer_good]] += friend_gift_in as f32;
            recent_purchases[[agent_id, need_good]] += max_exchange as f32;
            purchased_this_period[[agent_id, need_good]] += max_exchange as f32;
            stock[[agent_id, offer_good]] -= S::amount(my_gift_out);
            if stock[[agent_id, offer_good]].wide() < 0.0 {
                stock[[agent_id, offer_good]] = S::from(0.0);
            }

            stock[[friend_idx, need_good]] -= S::amount(friend_need_out);
            if stock[[friend_idx, need_good]].wide() < 0.0 {
                stock[[friend_idx, need_good]] = S::from(0.0);
            }
            stock[[friend_idx, offer_good]] += S::amount(friend_gift_in);
            recent_inventory_inflow[[friend_idx, offer_good]] += friend_gift_in as f32;
            totals.inventory_trade_volume += friend_gift_in;

            market_periodic_tce_cost.add(need_good, (friend_need_out - max_exchange).max(0.0));
            market_periodic_tce_cost.add(offer_good, (my_gift_out - friend_gift_in).max(0.0));

            recent_sales[[friend_idx, need_good]] += friend_need_out as f32;
            sold_this_period[[friend_idx, need_good]] += friend_need_out as f32;
            recent_purchases[[friend_idx, offer_good]] += friend_gift_in as f32;
            purchased_this_period[[friend_idx, offer_good]] += friend_gift_in as f32;

            purchase_times[[agent_id, need_good]] += 1;
            sales_times[[agent_id, offer_good]] += 1;
            purchase_times[[friend_idx, offer_good]] += 1;
            sales_times[[friend_idx, need_good]] += 1;

            friend_activity[[agent_id, friend_slot]] += 1.0;
            friend_purchased[[agent_id, friend_slot, need_good]] += 1.0;
            friend_sold[[agent_id, friend_slot, offer_good]] += 1.0;
            friend_activity[[friend_idx, reciprocal_slot]] += 1.0;
            friend_purchased[[friend_idx, reciprocal_slot, offer_good]] += 1.0;
            friend_sold[[friend_idx, reciprocal_slot, need_good]] += 1.0;

            let my_need_purchase_price = purchase_price[[agent_id, need_good]];
            let my_offer_sales_price = sales_price[[agent_id, offer_good]];
            let friend_need_sales_price = sales_price[[friend_idx, need_good]];
            let friend_offer_purchase_price = purchase_price[[friend_idx, offer_good]];
            let exchange_value_to_me = exchange_value_to_me_like_numpy_float32(
                my_need_purchase_price,
                my_offer_sales_price,
                plan.switch_average,
                plan.receiving_transparency,
            );
            let exchange_value_to_friend = exchange_value_to_friend_like_numpy_float32(
                friend_offer_purchase_price,
                friend_need_sales_price,
                plan.switch_average,
                plan.need_transparency,
            );
            let my_value_correction = exchange_value_to_me.max(EPSILON as f64).sqrt();
            let friend_value_correction = exchange_value_to_friend.max(EPSILON as f64).sqrt();
            let my_purchase_unit_value =
                div_like_numpy_float32(my_need_purchase_price, my_value_correction);
            let my_sales_unit_value =
                mul_like_numpy_float32(my_offer_sales_price, my_value_correction);
            let friend_purchase_unit_value =
                div_like_numpy_float32(friend_offer_purchase_price, friend_value_correction);
            let friend_sales_unit_value =
                mul_like_numpy_float32(friend_need_sales_price, friend_value_correction);

            add_assign_like_numpy_float32(
                &mut recent_purchase_value[[agent_id, need_good]],
                max_exchange * my_purchase_unit_value,
            );
            add_assign_like_numpy_float32(
                &mut recent_sales_value[[agent_id, offer_good]],
                friend_gift_in * my_sales_unit_value,
            );
            add_assign_like_numpy_float32(
                &mut recent_purchase_value[[friend_idx, offer_good]],
                friend_gift_in * friend_purchase_unit_value,
            );
            add_assign_like_numpy_float32(
                &mut recent_sales_value[[friend_idx, need_good]],
                friend_need_out * friend_sales_unit_value,
            );
            if deal_type == SURPLUS_DEAL {
                add_assign_like_numpy_float32(
                    &mut recent_inventory_inflow_value[[agent_id, need_good]],
                    max_exchange * my_purchase_unit_value,
                );
            }
            add_assign_like_numpy_float32(
                &mut recent_inventory_inflow_value[[friend_idx, offer_good]],
                friend_gift_in * friend_purchase_unit_value,
            );

            // Counts already include this settlement. A gain rounded to 1
            // is not a zero-price observation for either participant.
            if personal.as_ref().is_some_and(|p| p.complete)
                || (my_value_correction > 1.0 && friend_value_correction > 1.0)
            {
                add_assign_like_numpy_float32(
                    &mut sum_period_purchase_value[[agent_id, need_good]],
                    my_purchase_unit_value,
                );
                add_assign_like_numpy_float32(
                    &mut sum_period_sales_value[[agent_id, offer_good]],
                    my_sales_unit_value,
                );
                add_assign_like_numpy_float32(
                    &mut sum_period_purchase_value[[friend_idx, offer_good]],
                    friend_purchase_unit_value,
                );
                add_assign_like_numpy_float32(
                    &mut sum_period_sales_value[[friend_idx, need_good]],
                    friend_sales_unit_value,
                );
            }

            proposal_friend_slot[agent_id] = friend_slot as i32;
            proposal_target_agent[agent_id] = friend_idx as i32;
            proposal_need_good[agent_id] = need_good as i32;
            proposal_offer_good[agent_id] = offer_good as i32;
            proposal_quantity[agent_id] = max_exchange as f32;
            proposal_score[agent_id] = plan.candidate.score;
            accepted_mask[agent_id] = true;
            accepted_quantity[agent_id] = max_exchange as f32;

            totals.accepted_count += 1;
            totals.accepted_volume += max_exchange;
            if let Some(profile) = profile.as_deref_mut() {
                profile.accepted += 1;
            }
            unbookable.retain(|&(n, _, o)| {
                if n == need_good || n == offer_good || o == need_good || o == offer_good {
                    dirty_needs[n] = true;
                    if let Some(m) = live.as_mut() { m.reset(n); }
                    static_candidate_cursors[n] = 0;
                    false
                } else {
                    true
                }
            });
            if let Some(guard) = guard.as_mut() {
                guard.record(friend_slot, need_good, offer_good, &mut dirty_needs,
                             &mut static_candidate_cursors);
            }
            if let Some(memory) = memory.as_mut() {
                memory.record(friend_slot, need_good, offer_good,
                    SaleReceipt {
                        proceeds_per_unit: max_exchange / my_gift_out,
                        remaining: stock[[agent_id, offer_good]].wide(),
                    },
                    SaleReceipt {
                        proceeds_per_unit: friend_gift_in / friend_need_out,
                        remaining: stock[[friend_idx, need_good]].wide(),
                    });
            }
            executed_any = true;

            if let Some(m) = live.as_mut() {
                for g in [offer_good, need_good] {
                    let my_need = effective_need_value(base_need,elastic_need,needs_level,agent_id,g);
                    let other_need = effective_need_value(base_need,elastic_need,needs_level,friend_idx,g);
                    let held = stock[[friend_idx,g]].wide();
                    let capacity = if role[[friend_idx,g]] == ROLE_RETAILER {
                        stock_limit[[friend_idx,g]]
                    } else { other_need };
                    let own = stock[[agent_id,g]].wide() > (my_need+1.) as f64;
                    let supply = held > (other_need+1.) as f64;
                    let accept = held < (capacity-1.) as f64;
                    probe_stats.availability[friend_idx].set(g,supply,accept);
                    m.update(g,friend_slot,own,supply,accept);
                }
            } else if let (Some(own_available), Some(supply_available), Some(accept_available)) = (
                own_offer_available.as_mut(),
                friend_supply_available.as_mut(),
                friend_accept_available.as_mut(),
            ) {
                refresh_session_availability_good(
                    own_available,
                    supply_available,
                    accept_available,
                    agent_id,
                    friend_slot,
                    friend_idx,
                    offer_good,
                    goods,
                    elastic_need,
                    base_need,
                    stock.view(),
                    role,
                    stock_limit,
                    needs_level,
                );
                refresh_session_availability_good(
                    own_available,
                    supply_available,
                    accept_available,
                    agent_id,
                    friend_slot,
                    friend_idx,
                    need_good,
                    goods,
                    elastic_need,
                    base_need,
                    stock.view(),
                    role,
                    stock_limit,
                    needs_level,
                );
                if let Some(gates) = gates.as_mut() {
                    for good in [offer_good, need_good] {
                        gates.refresh(good, friend_slot, own_available, supply_available, accept_available);
                    }
                }
            }

            if let Some(cache) = need_target_cache.as_mut() {
                if deal_type == SURPLUS_DEAL && exchange_media_reserve_bias > EPSILON as f64 {
                    cache.invalidate(need_good, offer_good);
                } else {
                    cache.values[need_good] = None;
                    cache.values[offer_good] = None;
                }
            }
            let exhausted_gift =
                remaining_need_after_trade >= 1.0 && stock[[agent_id, offer_good]].wide() < 1.0;
            let exhausted_offer_good = offer_good_exhausted_for_agent(
                agent_id,
                offer_good,
                elastic_need,
                base_need,
                stock.view(),
                needs_level,
            );
            if exhausted_offer_good && !pairwise_offer_exhaustion {
                if forbid_offer_good_for_all_needs(&mut forbidden_offer_by_need, goods, offer_good)
                {
                    changed_forbidden = true;
                    if use_replan_cache {
                        if let Some(offer_to_needs) = static_offer_to_needs.as_ref() {
                            let mask = offer_to_needs[offer_good];
                            mark_dirty_need_mask(
                                mask,
                                goods,
                                &mut dirty_needs,
                                &mut static_candidate_cursors,
                            );
                            clear_cached_need_mask(mask, goods, &mut cached_candidates);
                        } else {
                            dirty_needs.fill(true);
                            static_candidate_cursors.fill(0);
                            cached_candidates.fill(None);
                        }
                    }
                }
            } else if exhausted_gift && !forbidden_offer_by_need[forbidden_index] {
                forbidden_offer_by_need[forbidden_index] = true;
                changed_forbidden = true;
            }
            if let Some(market) = live.as_mut() {
                market.finalists.spent(offer_good);
            } else if use_replan_cache {
                let mut dirty_all = false;
                if deal_type == SURPLUS_DEAL {
                    let own_offer_threshold = effective_need_value(
                        base_need,
                        elastic_need,
                        needs_level,
                        agent_id,
                        need_good,
                    ) + 1.0;
                    if my_need_stock_before <= own_offer_threshold as f64
                        && stock[[agent_id, need_good]].wide() > own_offer_threshold as f64
                    {
                        if let Some(offer_to_needs) = static_offer_to_needs.as_ref() {
                            mark_dirty_need_mask(
                                offer_to_needs[need_good],
                                goods,
                                &mut dirty_needs,
                                &mut static_candidate_cursors,
                            );
                        } else {
                            dirty_all = true;
                        }
                    }
                }
                let friend_accept_threshold = if role[[friend_idx, need_good]] == ROLE_RETAILER {
                    stock_limit[[friend_idx, need_good]] - 1.0
                } else {
                    effective_need_value(
                        base_need,
                        elastic_need,
                        needs_level,
                        friend_idx,
                        need_good,
                    ) - 1.0
                };
                if friend_need_stock_before >= friend_accept_threshold as f64
                    && stock[[friend_idx, need_good]].wide() < friend_accept_threshold as f64
                {
                    if let Some(offer_friend_to_needs) = static_offer_friend_to_needs.as_ref() {
                        let index = (need_good * acquaintances) + friend_slot;
                        mark_dirty_need_mask(
                            offer_friend_to_needs[index],
                            goods,
                            &mut dirty_needs,
                            &mut static_candidate_cursors,
                        );
                    } else {
                        dirty_all = true;
                    }
                }
                if dirty_all {
                    dirty_needs.fill(true);
                    static_candidate_cursors.fill(0);
                } else {
                    dirty_needs[need_good] = true;
                    dirty_needs[offer_good] = true;
                    for cached in cached_candidates.iter().flatten().copied() {
                        let cached_need = cached.need_good as usize;
                        let cached_offer = cached.offer_good as usize;
                        let cached_friend_slot = cached.friend_slot as usize;
                        if cached_offer == offer_good
                            || (cached_friend_slot == friend_slot && cached_offer == offer_good)
                            || cached_need == need_good
                            || cached_need == offer_good
                        {
                            dirty_needs[cached_need] = true;
                        }
                    }
                }
                let friend_offer_supply_threshold = effective_need_value(
                    base_need,
                    elastic_need,
                    needs_level,
                    friend_idx,
                    offer_good,
                ) + 1.0;
                if friend_offer_supply_threshold.is_finite()
                    && friend_offer_stock_before <= friend_offer_supply_threshold as f64
                    && stock[[friend_idx, offer_good]].wide() > friend_offer_supply_threshold as f64
                {
                    dirty_needs[offer_good] = true;
                    static_candidate_cursors[offer_good] = 0;
                }
                cached_candidates[need_good] = None;
                cached_candidates[offer_good] = None;
            }
            if let (Some(profile), Some(start)) = (profile.as_deref_mut(), execute_start) {
                profile.execute_ns += start.elapsed().as_nanos();
            }
            if replan_after_each_trade {
                break;
            }
        }

        if replan_after_each_trade {
            if !processed_candidate || (!executed_any && !changed_forbidden) {
                break;
            }
        } else {
            break;
        }
    }

    if deal_type == CONSUMPTION_DEAL {
        if let Some(market) = live {
            probe_stats.consumption = Some(live_basket::Opening {
                actor: agent_id, market, contacts: agent_friend_ids, reciprocal: reciprocal_slots,
            });
        }
    }
    if let (Some(plan), Some(rows)) = (prepared_scores, static_candidate_lists) {
        plan.candidates = rows.into_owned();
        plan.sorted_prefix = sorted_prefix;
        if let (Some(offers), Some(pairs)) = (static_offer_to_needs, static_offer_friend_to_needs) {
            plan.dependency_indexes = Some((offers, pairs));
        }
    }
    totals.proposed_count > proposed_before
}

// Only the acting agent bids for discretionary inventory. Peers still use
// their own current reservation prices. Never overwrite the learned bids.
fn limit_inventory_bids(
    quotes: &mut ndarray::Array2<f32>,
    actor: usize,
    sales_price: ArrayView2<'_, f32>,
) {
    quotes.row_mut(actor).zip_mut_with(&sales_price.row(actor), |bid, &ask| {
        *bid = bid.min(ask);
    });
}

#[pyfunction]
#[pyo3(signature = (runner, deal_type, proposer_ids, max_attempts, trace=None))]
fn run_phenomenon_session_stage(
    py: Python<'_>,
    runner: PyObject,
    deal_type: i32,
    proposer_ids: PyReadonlyArray1<'_, i32>,
    max_attempts: usize,
    trace: Option<PyObject>,
) -> PyResult<(i32, i32, f64, f64, i32)> {
    let config = runner.bind(py).getattr("config")?;
    if config.getattr("experimental_stock_f64")?.extract::<bool>()? {
        session_stage_typed::<f64>(py, runner, deal_type, proposer_ids, max_attempts, trace)
    } else {
        session_stage_typed::<f32>(py, runner, deal_type, proposer_ids, max_attempts, trace)
    }
}

fn session_stage_typed<S: Stock>(
    py: Python<'_>,
    runner: PyObject,
    deal_type: i32,
    proposer_ids: PyReadonlyArray1<'_, i32>,
    max_attempts: usize,
    trace: Option<PyObject>,
) -> PyResult<(i32, i32, f64, f64, i32)> {
    if trace
        .as_ref()
        .is_some_and(|target| !target.bind(py).is_instance_of::<PyList>())
    {
        return Err(PyValueError::new_err("trace must be a list"));
    }
    if deal_type != CONSUMPTION_DEAL && deal_type != SURPLUS_DEAL {
        return Err(PyValueError::new_err(
            "deal_type must be 1 (surplus) or 2 (consumption)",
        ));
    }

    let runner = runner.bind(py);
    let state = runner.getattr("state")?;
    let market = runner.getattr("market")?;
    let config = runner.getattr("config")?;
    let mut personal = personal_prices::Memory::load(&config, &state)?;
    let single_inflow = config.getattr("experimental_liquidity_single_inflow")?.extract::<bool>()?;

    let goods: usize = config.getattr("goods")?.extract()?;
    let acquaintances: usize = config.getattr("acquaintances")?.extract()?;
    let initial_transparency_for_execution: f64 =
        config.getattr("initial_transparency")?.extract()?;
    let initial_transparency = initial_transparency_for_execution as f32;
    let history: i32 = config.getattr("history")?.extract()?;
    let local_liquidity_stock_bias: f64 = config
        .getattr("experimental_local_liquidity_stock_bias")?
        .extract()?;
    let local_liquidity_min_sales: f64 = config
        .getattr("experimental_local_liquidity_min_sales")?
        .extract()?;
    let aspirational_stock_target: f64 = config
        .getattr("experimental_aspirational_stock_target")?
        .extract()?;
    let exchange_media_reserve_bias: f64 = config
        .getattr("experimental_exchange_media_reserve_bias")?
        .extract()?;
    let exchange_media_reserve_min_acceptance: f64 = config
        .getattr("experimental_exchange_media_reserve_min_acceptance")?
        .extract()?;
    let exchange_media_reserve_bootstrap_floor: f64 = config
        .getattr("experimental_exchange_media_reserve_bootstrap_floor")?
        .extract()?;
    let session_replan_passes: usize = config
        .getattr("experimental_session_replan_passes")?
        .extract()?;
    let session_replan_after_trade: bool = config
        .getattr("experimental_session_replan_after_trade")?
        .extract()?;
    let session_disable_replan_cache: bool = config
        .getattr("experimental_session_disable_replan_cache")?
        .extract()?;
    let session_disable_offer_prefilter: bool = config
        .getattr("experimental_session_disable_offer_prefilter")?
        .extract()?;
    let session_pairwise_offer_exhaustion: bool = config
        .getattr("experimental_session_pairwise_offer_exhaustion")?
        .extract()?;
    let session_candidate_depth: usize = config
        .getattr("experimental_session_candidate_depth")?
        .extract()?;
    let standardization_scores = extract_standardization_scores(&config, goods)?;
    let min_trade_quantity: f64 = config.getattr("min_trade_quantity")?.extract()?;
    let trade_rounding_buffer: f64 = config.getattr("trade_rounding_buffer")?.extract()?;
    let initial_transactions = 2.0_f32;

    let market_elastic_need: PyReadonlyArray1<'_, f32> =
        market.getattr("elastic_need")?.extract()?;
    let base_need: PyReadonlyArray2<'_, f32> = state.getattr("base_need")?.extract()?;
    let mut tce: TceBuffer<'_> = market.getattr("periodic_tce_cost")?.extract()?;
    let no_roundtrip: bool = config.getattr("experimental_no_roundtrip")?.extract()?;
    let trade_memory: bool = config.getattr("experimental_trade_memory")?.extract()?;
    let inventory_bid_limit: bool = config.getattr("experimental_inventory_bid_limit")?.extract()?;
    let mut stock: PyReadwriteArray2<'_, S> = state.getattr("stock")?.extract()?;
    let role: PyReadonlyArray2<'_, i32> = state.getattr("role")?.extract()?;
    let stock_limit: PyReadonlyArray2<'_, f32> = state.getattr("stock_limit")?.extract()?;
    let purchase_price: PyReadonlyArray2<'_, f32> = state.getattr("purchase_price")?.extract()?;
    let sales_price: PyReadonlyArray2<'_, f32> = state.getattr("sales_price")?.extract()?;
    let needs_level: PyReadonlyArray1<'_, f32> = state.getattr("needs_level")?.extract()?;
    let mut transparency: PyReadwriteArray3<'_, f32> = state.getattr("transparency")?.extract()?;
    let mut friend_id: PyReadwriteArray2<'_, i32> = state.getattr("friend_id")?.extract()?;
    let mut need: PyReadwriteArray2<'_, f32> = state.getattr("need")?.extract()?;
    let recent_production: PyReadonlyArray2<'_, f32> =
        state.getattr("recent_production")?.extract()?;
    let mut recent_sales: PyReadwriteArray2<'_, f32> = state.getattr("recent_sales")?.extract()?;
    let mut recent_purchases: PyReadwriteArray2<'_, f32> =
        state.getattr("recent_purchases")?.extract()?;
    let mut sold_this_period: PyReadwriteArray2<'_, f32> =
        state.getattr("sold_this_period")?.extract()?;
    let mut purchased_this_period: PyReadwriteArray2<'_, f32> =
        state.getattr("purchased_this_period")?.extract()?;
    let mut recent_inventory_inflow: PyReadwriteArray2<'_, f32> =
        state.getattr("recent_inventory_inflow")?.extract()?;
    let mut recent_purchase_value: PyReadwriteArray2<'_, f32> =
        state.getattr("recent_purchase_value")?.extract()?;
    let mut recent_sales_value: PyReadwriteArray2<'_, f32> =
        state.getattr("recent_sales_value")?.extract()?;
    let mut recent_inventory_inflow_value: PyReadwriteArray2<'_, f32> =
        state.getattr("recent_inventory_inflow_value")?.extract()?;
    let mut purchase_times: PyReadwriteArray2<'_, i32> =
        state.getattr("purchase_times")?.extract()?;
    let mut sales_times: PyReadwriteArray2<'_, i32> = state.getattr("sales_times")?.extract()?;
    let mut sum_period_purchase_value: PyReadwriteArray2<'_, f32> =
        state.getattr("sum_period_purchase_value")?.extract()?;
    let mut sum_period_sales_value: PyReadwriteArray2<'_, f32> =
        state.getattr("sum_period_sales_value")?.extract()?;
    let mut friend_activity: PyReadwriteArray2<'_, f32> =
        state.getattr("friend_activity")?.extract()?;
    let mut friend_purchased: PyReadwriteArray3<'_, f32> =
        state.getattr("friend_purchased")?.extract()?;
    let mut friend_sold: PyReadwriteArray3<'_, f32> = state.getattr("friend_sold")?.extract()?;
    let trade = state.getattr("trade")?;
    let mut proposal_friend_slot: PyReadwriteArray1<'_, i32> =
        trade.getattr("proposal_friend_slot")?.extract()?;
    let mut proposal_target_agent: PyReadwriteArray1<'_, i32> =
        trade.getattr("proposal_target_agent")?.extract()?;
    let mut proposal_need_good: PyReadwriteArray1<'_, i32> =
        trade.getattr("proposal_need_good")?.extract()?;
    let mut proposal_offer_good: PyReadwriteArray1<'_, i32> =
        trade.getattr("proposal_offer_good")?.extract()?;
    let mut proposal_quantity: PyReadwriteArray1<'_, f32> =
        trade.getattr("proposal_quantity")?.extract()?;
    let mut proposal_score: PyReadwriteArray1<'_, f32> =
        trade.getattr("proposal_score")?.extract()?;
    let mut accepted_mask: PyReadwriteArray1<'_, bool> =
        trade.getattr("accepted_mask")?.extract()?;
    let mut accepted_quantity: PyReadwriteArray1<'_, f32> =
        trade.getattr("accepted_quantity")?.extract()?;

    let elastic_need = market_elastic_need.as_array();
    let base_need = base_need.as_array();
    let mut market_periodic_tce_cost = tce.ledger(&config)?;
    let mut stock = stock.as_array_mut();
    let role = role.as_array();
    let stock_limit = stock_limit.as_array();
    let purchase_price = purchase_price.as_array();
    let sales_price = sales_price.as_array();
    let needs_level = needs_level.as_array();
    let mut transparency = transparency.as_array_mut();
    let mut friend_id = friend_id.as_array_mut();
    let mut need = need.as_array_mut();
    let recent_production = recent_production.as_array();
    let mut recent_sales = recent_sales.as_array_mut();
    let mut recent_purchases = recent_purchases.as_array_mut();
    let mut sold_this_period = sold_this_period.as_array_mut();
    let mut purchased_this_period = purchased_this_period.as_array_mut();
    let mut recent_inventory_inflow = recent_inventory_inflow.as_array_mut();
    let mut recent_purchase_value = recent_purchase_value.as_array_mut();
    let mut recent_sales_value = recent_sales_value.as_array_mut();
    let mut recent_inventory_inflow_value = recent_inventory_inflow_value.as_array_mut();
    let mut purchase_times = purchase_times.as_array_mut();
    let mut sales_times = sales_times.as_array_mut();
    let mut sum_period_purchase_value = sum_period_purchase_value.as_array_mut();
    let mut sum_period_sales_value = sum_period_sales_value.as_array_mut();
    let mut friend_activity = friend_activity.as_array_mut();
    let mut friend_purchased = friend_purchased.as_array_mut();
    let mut friend_sold = friend_sold.as_array_mut();
    let mut proposal_friend_slot = proposal_friend_slot.as_array_mut();
    let mut proposal_target_agent = proposal_target_agent.as_array_mut();
    let mut proposal_need_good = proposal_need_good.as_array_mut();
    let mut proposal_offer_good = proposal_offer_good.as_array_mut();
    let mut proposal_quantity = proposal_quantity.as_array_mut();
    let mut proposal_score = proposal_score.as_array_mut();
    let mut accepted_mask = accepted_mask.as_array_mut();
    let mut accepted_quantity = accepted_quantity.as_array_mut();

    let mut totals = ExchangeStageTotals::default();
    let mut changed_agents: HashSet<usize> = HashSet::new();
    let mut active_session_agents = 0_i32;
    let mut probe_stats = SearchProbeStats {
        trace: trace.as_ref().map(|_| Vec::new()),
        ..SearchProbeStats::default()
    };
    let population = stock.nrows();
    let mut inventory_bids = (inventory_bid_limit && deal_type == SURPLUS_DEAL)
        .then(|| purchase_price.to_owned());
    for raw_agent_id in proposer_ids.as_array().iter() {
        if *raw_agent_id < 0 {
            continue;
        }
        let agent_id = *raw_agent_id as usize;
        if agent_id >= population {
            continue;
        }
        if let Some(quotes) = inventory_bids.as_mut() {
            limit_inventory_bids(quotes, agent_id, sales_price);
        }
        let mut agent_had_session = false;
        for _pass in 0..session_replan_passes.max(1) {
            let accepted_before = totals.accepted_count;
            if run_basket_session_internal(
                agent_id,
                deal_type,
                goods,
                acquaintances,
                initial_transparency_for_execution,
                initial_transparency,
                history,
                local_liquidity_stock_bias,
                local_liquidity_min_sales,
                aspirational_stock_target,
                exchange_media_reserve_bias,
                exchange_media_reserve_min_acceptance,
                exchange_media_reserve_bootstrap_floor,
                TradeTerms { single_inflow, ..TradeTerms::plain(&standardization_scores) },
                session_replan_after_trade,
                session_disable_replan_cache,
                session_disable_offer_prefilter,
                session_pairwise_offer_exhaustion,
                session_candidate_depth,
                min_trade_quantity,
                trade_rounding_buffer,
                max_attempts,
                initial_transactions,
                elastic_need,
                base_need,
                &mut market_periodic_tce_cost,
                &mut stock,
                role,
                stock_limit,
                inventory_bids.as_ref().map_or_else(|| purchase_price.view(), |b| b.view()),
                sales_price,
                needs_level,
                &mut transparency,
                &mut friend_id,
                &mut need,
                recent_production,
                &mut recent_sales,
                &mut recent_purchases,
                &mut sold_this_period,
                &mut purchased_this_period,
                &mut recent_inventory_inflow,
                &mut recent_purchase_value,
                &mut recent_sales_value,
                &mut recent_inventory_inflow_value,
                &mut purchase_times,
                &mut sales_times,
                &mut sum_period_purchase_value,
                &mut sum_period_sales_value,
                &mut friend_activity,
                &mut friend_purchased,
                &mut friend_sold,
                &mut proposal_friend_slot,
                &mut proposal_target_agent,
                &mut proposal_need_good,
                &mut proposal_offer_good,
                &mut proposal_quantity,
                &mut proposal_score,
                &mut accepted_mask,
                &mut accepted_quantity,
                &mut changed_agents,
                &mut totals,
                None,
                BasketSearchOptions::default(),
                no_roundtrip,
                trade_memory,
                personal.as_mut(),
                &mut probe_stats,
                None,
            ) {
                agent_had_session = true;
            }
            if totals.accepted_count == accepted_before {
                break;
            }
        }
        if let Some(quotes) = inventory_bids.as_mut() {
            quotes.row_mut(agent_id).assign(&purchase_price.row(agent_id));
        }
        if agent_had_session {
            active_session_agents += 1;
        }
    }

    if !changed_agents.is_empty() {
        let mut changed_list: Vec<usize> = changed_agents.into_iter().collect();
        changed_list.sort_unstable();
        runner.call_method1("_sync_friend_slot_maps", (changed_list,))?;
    }

    if let (Some(target), Some(events)) = (trace, probe_stats.trace) {
        for event in events {
            target.bind(py).call_method1("append", (event.to_vec(),))?;
        }
    }
    Ok((
        totals.proposed_count,
        totals.accepted_count,
        totals.accepted_volume,
        totals.inventory_trade_volume,
        active_session_agents,
    ))
}

#[pyfunction]
fn run_agent_basket_exchange_stage(
    py: Python<'_>,
    runner: PyObject,
    agent_id: usize,
    deal_type: i32,
) -> PyResult<(i32, i32, f64, f64)> {
    let runner = runner.bind(py);
    let state = runner.getattr("state")?;
    let market = runner.getattr("market")?;
    let config = runner.getattr("config")?;

    let goods: usize = config.getattr("goods")?.extract()?;
    let acquaintances: usize = config.getattr("acquaintances")?.extract()?;
    let initial_transparency_for_execution: f64 =
        config.getattr("initial_transparency")?.extract()?;
    let initial_transparency = initial_transparency_for_execution as f32;
    let history: i32 = config.getattr("history")?.extract()?;
    let local_liquidity_stock_bias: f64 = config
        .getattr("experimental_local_liquidity_stock_bias")?
        .extract()?;
    let local_liquidity_min_sales: f64 = config
        .getattr("experimental_local_liquidity_min_sales")?
        .extract()?;
    let aspirational_stock_target: f64 = config
        .getattr("experimental_aspirational_stock_target")?
        .extract()?;
    let exchange_media_reserve_bias: f64 = config
        .getattr("experimental_exchange_media_reserve_bias")?
        .extract()?;
    let exchange_media_reserve_min_acceptance: f64 = config
        .getattr("experimental_exchange_media_reserve_min_acceptance")?
        .extract()?;
    let exchange_media_reserve_bootstrap_floor: f64 = config
        .getattr("experimental_exchange_media_reserve_bootstrap_floor")?
        .extract()?;
    let session_candidate_depth: usize = config
        .getattr("experimental_session_candidate_depth")?
        .extract()?;
    let session_disable_offer_prefilter: bool = config
        .getattr("experimental_session_disable_offer_prefilter")?
        .extract()?;
    let session_pairwise_offer_exhaustion: bool = config
        .getattr("experimental_session_pairwise_offer_exhaustion")?
        .extract()?;
    let standardization_scores = extract_standardization_scores(&config, goods)?;
    let min_trade_quantity: f64 = config.getattr("min_trade_quantity")?.extract()?;
    let trade_rounding_buffer: f64 = config.getattr("trade_rounding_buffer")?.extract()?;
    let max_attempts = goods * acquaintances;
    let initial_transactions = 2.0_f32;

    if deal_type != CONSUMPTION_DEAL && deal_type != SURPLUS_DEAL {
        return Err(PyValueError::new_err(
            "deal_type must be 1 (surplus) or 2 (consumption)",
        ));
    }

    let mut totals = ExchangeStageTotals::default();
    let mut changed_agents: HashSet<usize> = HashSet::new();

    {
        let market_elastic_need: PyReadonlyArray1<'_, f32> =
            market.getattr("elastic_need")?.extract()?;
        let base_need: PyReadonlyArray2<'_, f32> = state.getattr("base_need")?.extract()?;
        let mut market_periodic_tce_cost: PyReadwriteArray1<'_, f32> =
            market.getattr("periodic_tce_cost")?.extract()?;
        let mut stock: PyReadwriteArray2<'_, f32> = state.getattr("stock")?.extract()?;
        let role: PyReadonlyArray2<'_, i32> = state.getattr("role")?.extract()?;
        let stock_limit: PyReadonlyArray2<'_, f32> = state.getattr("stock_limit")?.extract()?;
        let purchase_price: PyReadonlyArray2<'_, f32> =
            state.getattr("purchase_price")?.extract()?;
        let sales_price: PyReadonlyArray2<'_, f32> = state.getattr("sales_price")?.extract()?;
        let needs_level: PyReadonlyArray1<'_, f32> = state.getattr("needs_level")?.extract()?;
        let mut transparency: PyReadwriteArray3<'_, f32> =
            state.getattr("transparency")?.extract()?;
        let mut friend_id: PyReadwriteArray2<'_, i32> = state.getattr("friend_id")?.extract()?;
        let mut need: PyReadwriteArray2<'_, f32> = state.getattr("need")?.extract()?;
        let recent_production: PyReadonlyArray2<'_, f32> =
            state.getattr("recent_production")?.extract()?;
        let mut recent_sales: PyReadwriteArray2<'_, f32> =
            state.getattr("recent_sales")?.extract()?;
        let mut recent_purchases: PyReadwriteArray2<'_, f32> =
            state.getattr("recent_purchases")?.extract()?;
        let mut sold_this_period: PyReadwriteArray2<'_, f32> =
            state.getattr("sold_this_period")?.extract()?;
        let mut purchased_this_period: PyReadwriteArray2<'_, f32> =
            state.getattr("purchased_this_period")?.extract()?;
        let mut recent_inventory_inflow: PyReadwriteArray2<'_, f32> =
            state.getattr("recent_inventory_inflow")?.extract()?;
        let mut recent_purchase_value: PyReadwriteArray2<'_, f32> =
            state.getattr("recent_purchase_value")?.extract()?;
        let mut recent_sales_value: PyReadwriteArray2<'_, f32> =
            state.getattr("recent_sales_value")?.extract()?;
        let mut recent_inventory_inflow_value: PyReadwriteArray2<'_, f32> =
            state.getattr("recent_inventory_inflow_value")?.extract()?;
        let mut purchase_times: PyReadwriteArray2<'_, i32> =
            state.getattr("purchase_times")?.extract()?;
        let mut sales_times: PyReadwriteArray2<'_, i32> =
            state.getattr("sales_times")?.extract()?;
        let mut sum_period_purchase_value: PyReadwriteArray2<'_, f32> =
            state.getattr("sum_period_purchase_value")?.extract()?;
        let mut sum_period_sales_value: PyReadwriteArray2<'_, f32> =
            state.getattr("sum_period_sales_value")?.extract()?;
        let mut friend_activity: PyReadwriteArray2<'_, f32> =
            state.getattr("friend_activity")?.extract()?;
        let mut friend_purchased: PyReadwriteArray3<'_, f32> =
            state.getattr("friend_purchased")?.extract()?;
        let mut friend_sold: PyReadwriteArray3<'_, f32> =
            state.getattr("friend_sold")?.extract()?;
        let trade = state.getattr("trade")?;
        let mut proposal_friend_slot: PyReadwriteArray1<'_, i32> =
            trade.getattr("proposal_friend_slot")?.extract()?;
        let mut proposal_target_agent: PyReadwriteArray1<'_, i32> =
            trade.getattr("proposal_target_agent")?.extract()?;
        let mut proposal_need_good: PyReadwriteArray1<'_, i32> =
            trade.getattr("proposal_need_good")?.extract()?;
        let mut proposal_offer_good: PyReadwriteArray1<'_, i32> =
            trade.getattr("proposal_offer_good")?.extract()?;
        let mut proposal_quantity: PyReadwriteArray1<'_, f32> =
            trade.getattr("proposal_quantity")?.extract()?;
        let mut proposal_score: PyReadwriteArray1<'_, f32> =
            trade.getattr("proposal_score")?.extract()?;
        let mut accepted_mask: PyReadwriteArray1<'_, bool> =
            trade.getattr("accepted_mask")?.extract()?;
        let mut accepted_quantity: PyReadwriteArray1<'_, f32> =
            trade.getattr("accepted_quantity")?.extract()?;

        let mut market_periodic_tce_cost = market_periodic_tce_cost.as_array_mut();
        let mut stock = stock.as_array_mut();
        let role = role.as_array();
        let stock_limit = stock_limit.as_array();
        let purchase_price = purchase_price.as_array();
        let sales_price = sales_price.as_array();
        let needs_level = needs_level.as_array();
        let mut transparency = transparency.as_array_mut();
        let mut friend_id = friend_id.as_array_mut();
        let mut need = need.as_array_mut();
        let recent_production = recent_production.as_array();
        let mut recent_sales = recent_sales.as_array_mut();
        let mut recent_purchases = recent_purchases.as_array_mut();
        let mut sold_this_period = sold_this_period.as_array_mut();
        let mut purchased_this_period = purchased_this_period.as_array_mut();
        let mut recent_inventory_inflow = recent_inventory_inflow.as_array_mut();
        let mut recent_purchase_value = recent_purchase_value.as_array_mut();
        let mut recent_sales_value = recent_sales_value.as_array_mut();
        let mut recent_inventory_inflow_value = recent_inventory_inflow_value.as_array_mut();
        let mut purchase_times = purchase_times.as_array_mut();
        let mut sales_times = sales_times.as_array_mut();
        let mut sum_period_purchase_value = sum_period_purchase_value.as_array_mut();
        let mut sum_period_sales_value = sum_period_sales_value.as_array_mut();
        let mut friend_activity = friend_activity.as_array_mut();
        let mut friend_purchased = friend_purchased.as_array_mut();
        let mut friend_sold = friend_sold.as_array_mut();
        let mut proposal_friend_slot = proposal_friend_slot.as_array_mut();
        let mut proposal_target_agent = proposal_target_agent.as_array_mut();
        let mut proposal_need_good = proposal_need_good.as_array_mut();
        let mut proposal_offer_good = proposal_offer_good.as_array_mut();
        let mut proposal_quantity = proposal_quantity.as_array_mut();
        let mut proposal_score = proposal_score.as_array_mut();
        let mut accepted_mask = accepted_mask.as_array_mut();
        let mut accepted_quantity = accepted_quantity.as_array_mut();
        let elastic_need = market_elastic_need.as_array();
        let base_need = base_need.as_array();
        let mut forbidden_offer_by_need = vec![false; goods * goods];
        let agent_friend_ids: Vec<i32> = (0..acquaintances)
            .map(|friend_slot| friend_id[[agent_id, friend_slot]])
            .collect();
        let mut reciprocal_slots = vec![-1_i32; acquaintances];
        let mut has_known_partner = false;
        for friend_slot in 0..acquaintances {
            let fid = agent_friend_ids[friend_slot];
            if fid >= 0 {
                has_known_partner = true;
                reciprocal_slots[friend_slot] =
                    find_friend_slot_scan_internal(friend_id.view(), fid as usize, agent_id as i32);
            }
        }
        if !has_known_partner {
            return Ok((0, 0, 0.0, 0.0));
        }
        let mut attempts = 0usize;

        while attempts < max_attempts {
            let candidates = plan_agent_basket_candidates_from_cached_links(
                agent_id,
                deal_type,
                goods,
                acquaintances,
                initial_transparency,
                history,
                local_liquidity_stock_bias,
                local_liquidity_min_sales,
                aspirational_stock_target,
                exchange_media_reserve_bias,
                exchange_media_reserve_min_acceptance,
                exchange_media_reserve_bootstrap_floor,
                TradeTerms::plain(&standardization_scores),
                &forbidden_offer_by_need,
                elastic_need,
                base_need,
                stock.view(),
                role,
                stock_limit,
                purchase_price,
                sales_price,
                needs_level,
                transparency.view(),
                ArrayView1::from(&agent_friend_ids[..]),
                ArrayView1::from(&reciprocal_slots[..]),
                need.view(),
                recent_sales.view(),
                recent_purchases.view(),
                recent_inventory_inflow.view(),
                recent_production,
                friend_id.view(),
                friend_sold.view(),
                session_candidate_depth,
                session_disable_offer_prefilter,
            );
            if candidates.is_empty() {
                break;
            }

            let mut executed_any = false;
            let mut changed_forbidden = false;
            let mut processed_candidate = false;
            for candidate in candidates {
                if attempts >= max_attempts {
                    break;
                }
                if candidate.need_good < 0 || candidate.offer_good < 0 {
                    continue;
                }
                let need_good = candidate.need_good as usize;
                let offer_good = candidate.offer_good as usize;
                if need_good >= goods || offer_good >= goods {
                    continue;
                }
                let forbidden_index = (need_good * goods) + offer_good;
                if forbidden_offer_by_need[forbidden_index] {
                    continue;
                }

                let max_need = basket_stage_max_need(
                    agent_id,
                    need_good,
                    deal_type,
                    false,
                    history,
                    local_liquidity_stock_bias,
                    local_liquidity_min_sales,
                    aspirational_stock_target,
                    exchange_media_reserve_bias,
                    exchange_media_reserve_min_acceptance,
                    exchange_media_reserve_bootstrap_floor,
                    elastic_need,
                    base_need,
                    stock.view(),
                    stock_limit,
                    purchase_price,
                    sales_price,
                    needs_level,
                    need.view(),
                    recent_sales.view(),
                    recent_purchases.view(),
                    recent_inventory_inflow.view(),
                    recent_production,
                    friend_id.view(),
                    friend_sold.view(),
                    transparency.view(),
                );
                if max_need <= 0.0 {
                    continue;
                }

                processed_candidate = true;
                totals.proposed_count += 1;
                let plan = plan_specific_exchange_candidate(
                    agent_id,
                    need_good,
                    initial_transparency_for_execution,
                    TradeTerms::plain(&standardization_scores),
                    max_need,
                    min_trade_quantity,
                    trade_rounding_buffer,
                    elastic_need,
                    base_need,
                    stock.view(),
                    role,
                    stock_limit,
                    purchase_price,
                    sales_price,
                    needs_level,
                    transparency.view(),
                    friend_id.view(),
                    candidate,
                );
                attempts += 1;

                let Some(plan) = plan else {
                    if !forbidden_offer_by_need[forbidden_index] {
                        forbidden_offer_by_need[forbidden_index] = true;
                        changed_forbidden = true;
                    }
                    if session_candidate_depth <= 1 {
                        break;
                    }
                    continue;
                };
                if plan.reason_code != PLAN_OK {
                    if !forbidden_offer_by_need[forbidden_index] {
                        forbidden_offer_by_need[forbidden_index] = true;
                        changed_forbidden = true;
                    }
                    if session_candidate_depth <= 1 {
                        break;
                    }
                    continue;
                }

                let friend_idx = plan.candidate.friend_id as usize;
                let friend_slot = plan.candidate.friend_slot as usize;
                let reciprocal_slot = if plan.candidate.reciprocal_slot >= 0 {
                    plan.candidate.reciprocal_slot as usize
                } else {
                    let ensured_slot = ensure_friend_link_array_only(
                        agent_id,
                        friend_idx,
                        acquaintances,
                        goods,
                        initial_transparency,
                        initial_transactions,
                        &mut friend_id,
                        &mut friend_activity,
                        &mut friend_purchased,
                        &mut friend_sold,
                        &mut transparency,
                    ) as usize;
                    reciprocal_slots[friend_slot] = ensured_slot as i32;
                    changed_agents.insert(friend_idx);
                    ensured_slot
                };

                let max_exchange = plan.max_exchange;
                let remaining_need_after_trade = max_need - max_exchange;
                let my_gift_out = (max_exchange * plan.switch_average)
                    / plan.receiving_transparency.max(EPSILON as f64);
                let friend_need_out = max_exchange / plan.need_transparency.max(EPSILON as f64);
                let friend_gift_in = max_exchange * plan.switch_average;

                if deal_type == SURPLUS_DEAL {
                    stock[[agent_id, need_good]] += max_exchange as f32;
                    recent_inventory_inflow[[agent_id, need_good]] += max_exchange as f32;
                    totals.inventory_trade_volume += max_exchange;
                } else {
                    need[[agent_id, need_good]] -= max_exchange as f32;
                    if need[[agent_id, need_good]] < min_trade_quantity as f32 {
                        need[[agent_id, need_good]] = 0.0;
                    }
                }

                recent_sales[[agent_id, offer_good]] += friend_gift_in as f32;
                sold_this_period[[agent_id, offer_good]] += friend_gift_in as f32;
                recent_purchases[[agent_id, need_good]] += max_exchange as f32;
                purchased_this_period[[agent_id, need_good]] += max_exchange as f32;
                stock[[agent_id, offer_good]] -= my_gift_out as f32;
                if stock[[agent_id, offer_good]] < 0.0 {
                    stock[[agent_id, offer_good]] = 0.0;
                }

                stock[[friend_idx, need_good]] -= friend_need_out as f32;
                if stock[[friend_idx, need_good]] < 0.0 {
                    stock[[friend_idx, need_good]] = 0.0;
                }
                stock[[friend_idx, offer_good]] += friend_gift_in as f32;
                recent_inventory_inflow[[friend_idx, offer_good]] += friend_gift_in as f32;
                totals.inventory_trade_volume += friend_gift_in;

                add_assign_like_numpy_float32(
                    &mut market_periodic_tce_cost[need_good],
                    (friend_need_out - max_exchange).max(0.0),
                );
                add_assign_like_numpy_float32(
                    &mut market_periodic_tce_cost[offer_good],
                    (my_gift_out - friend_gift_in).max(0.0),
                );

                recent_sales[[friend_idx, need_good]] += friend_need_out as f32;
                sold_this_period[[friend_idx, need_good]] += friend_need_out as f32;
                recent_purchases[[friend_idx, offer_good]] += friend_gift_in as f32;
                purchased_this_period[[friend_idx, offer_good]] += friend_gift_in as f32;

                purchase_times[[agent_id, need_good]] += 1;
                sales_times[[agent_id, offer_good]] += 1;
                purchase_times[[friend_idx, offer_good]] += 1;
                sales_times[[friend_idx, need_good]] += 1;

                friend_activity[[agent_id, friend_slot]] += 1.0;
                friend_purchased[[agent_id, friend_slot, need_good]] += 1.0;
                friend_sold[[agent_id, friend_slot, offer_good]] += 1.0;
                friend_activity[[friend_idx, reciprocal_slot]] += 1.0;
                friend_purchased[[friend_idx, reciprocal_slot, offer_good]] += 1.0;
                friend_sold[[friend_idx, reciprocal_slot, need_good]] += 1.0;

                let my_need_purchase_price = purchase_price[[agent_id, need_good]];
                let my_offer_sales_price = sales_price[[agent_id, offer_good]];
                let friend_need_sales_price = sales_price[[friend_idx, need_good]];
                let friend_offer_purchase_price = purchase_price[[friend_idx, offer_good]];
                let exchange_value_to_me = exchange_value_to_me_like_numpy_float32(
                    my_need_purchase_price,
                    my_offer_sales_price,
                    plan.switch_average,
                    plan.receiving_transparency,
                );
                let exchange_value_to_friend = exchange_value_to_friend_like_numpy_float32(
                    friend_offer_purchase_price,
                    friend_need_sales_price,
                    plan.switch_average,
                    plan.need_transparency,
                );
                let my_value_correction = exchange_value_to_me.max(EPSILON as f64).sqrt();
                let friend_value_correction = exchange_value_to_friend.max(EPSILON as f64).sqrt();
                let my_purchase_unit_value =
                    div_like_numpy_float32(my_need_purchase_price, my_value_correction);
                let my_sales_unit_value =
                    mul_like_numpy_float32(my_offer_sales_price, my_value_correction);
                let friend_purchase_unit_value =
                    div_like_numpy_float32(friend_offer_purchase_price, friend_value_correction);
                let friend_sales_unit_value =
                    mul_like_numpy_float32(friend_need_sales_price, friend_value_correction);

                add_assign_like_numpy_float32(
                    &mut recent_purchase_value[[agent_id, need_good]],
                    max_exchange * my_purchase_unit_value,
                );
                add_assign_like_numpy_float32(
                    &mut recent_sales_value[[agent_id, offer_good]],
                    friend_gift_in * my_sales_unit_value,
                );
                add_assign_like_numpy_float32(
                    &mut recent_purchase_value[[friend_idx, offer_good]],
                    friend_gift_in * friend_purchase_unit_value,
                );
                add_assign_like_numpy_float32(
                    &mut recent_sales_value[[friend_idx, need_good]],
                    friend_need_out * friend_sales_unit_value,
                );
                if deal_type == SURPLUS_DEAL {
                    add_assign_like_numpy_float32(
                        &mut recent_inventory_inflow_value[[agent_id, need_good]],
                        max_exchange * my_purchase_unit_value,
                    );
                }
                add_assign_like_numpy_float32(
                    &mut recent_inventory_inflow_value[[friend_idx, offer_good]],
                    friend_gift_in * friend_purchase_unit_value,
                );

                if my_value_correction > 1.0 && friend_value_correction > 1.0 {
                    add_assign_like_numpy_float32(
                        &mut sum_period_purchase_value[[agent_id, need_good]],
                        my_purchase_unit_value,
                    );
                    add_assign_like_numpy_float32(
                        &mut sum_period_sales_value[[agent_id, offer_good]],
                        my_sales_unit_value,
                    );
                    add_assign_like_numpy_float32(
                        &mut sum_period_purchase_value[[friend_idx, offer_good]],
                        friend_purchase_unit_value,
                    );
                    add_assign_like_numpy_float32(
                        &mut sum_period_sales_value[[friend_idx, need_good]],
                        friend_sales_unit_value,
                    );
                }

                proposal_friend_slot[agent_id] = friend_slot as i32;
                proposal_target_agent[agent_id] = friend_idx as i32;
                proposal_need_good[agent_id] = need_good as i32;
                proposal_offer_good[agent_id] = offer_good as i32;
                proposal_quantity[agent_id] = max_exchange as f32;
                proposal_score[agent_id] = plan.candidate.score;
                accepted_mask[agent_id] = true;
                accepted_quantity[agent_id] = max_exchange as f32;

                totals.accepted_count += 1;
                totals.accepted_volume += max_exchange;
                executed_any = true;

                let exhausted_gift =
                    remaining_need_after_trade >= 1.0 && stock[[agent_id, offer_good]] < 1.0;
                if !session_pairwise_offer_exhaustion
                    && offer_good_exhausted_for_agent(
                        agent_id,
                        offer_good,
                        elastic_need,
                        base_need,
                        stock.view(),
                        needs_level,
                    )
                {
                    if forbid_offer_good_for_all_needs(
                        &mut forbidden_offer_by_need,
                        goods,
                        offer_good,
                    ) {
                        changed_forbidden = true;
                    }
                } else if exhausted_gift && !forbidden_offer_by_need[forbidden_index] {
                    forbidden_offer_by_need[forbidden_index] = true;
                    changed_forbidden = true;
                }

                // Planning may score the whole local basket, but committing a
                // trade changes inventory and partner capacity. Replan after
                // one decision so the basket path remains a search
                // optimization, not a simultaneous multi-trade institution.
                break;
            }

            if !processed_candidate || (!executed_any && !changed_forbidden) {
                break;
            }
        }
    }

    if !changed_agents.is_empty() {
        let mut changed_list: Vec<usize> = changed_agents.into_iter().collect();
        changed_list.sort_unstable();
        runner.call_method1("_sync_friend_slot_maps", (changed_list,))?;
    }

    Ok((
        totals.proposed_count,
        totals.accepted_count,
        totals.accepted_volume,
        totals.inventory_trade_volume,
    ))
}

#[derive(Clone, Copy, Default)]
struct BasketSearchOptions {
    target_cache: bool,
    score_precision: u8,
    rank_block_size: usize,
    packed_scores: bool,
}

#[derive(Default)]
struct SearchProbeStats {
    live: bool,
    consumption: Option<live_basket::Opening>,
    availability: Vec<availability::Gates>,
    restarts: usize,
    order: Option<basket_order::Probe>,
    transfers: Option<Vec<f64>>,
    quotes: Option<payment_access::Quotes>,
    target_cache_hits: u64,
    target_cache_misses: u64,
    trace: Option<Vec<[f64; 10]>>,
    attempts: Option<Vec<f64>>,
    session_counts: Option<Vec<u64>>,
    choices: Option<ChoiceAudit>,
    access: Option<payment_access::Access>,
}

struct ChoiceAudit {
    stride: usize,
    offset: usize,
    trades: Vec<f64>,
    rows: Vec<f64>,
    no_pay: ndarray::Array3<f32>,
}

struct BasketNeedCache {
    values: Vec<Option<f64>>,
    budget_sensitive: Vec<bool>,
}

impl BasketNeedCache {
    fn new(goods: usize) -> Self {
        Self {
            values: vec![None; goods],
            budget_sensitive: vec![false; goods],
        }
    }

    fn invalidate(&mut self, received: usize, offered: usize) {
        // Only these goods' stocks, needs, own turnover and dyadic observations
        // change. Active reserve sizing also reads the full acquisition budget.
        for (good, value) in self.values.iter_mut().enumerate() {
            if good == received || good == offered || self.budget_sensitive[good] {
                *value = None;
            }
        }
    }
}

fn run_full_native_agent_basket_cycle(
    engine: &Bound<'_, PyAny>,
    state: &Bound<'_, PyAny>,
    market: &Bound<'_, PyAny>,
    config: &Bound<'_, PyAny>,
    events: Option<&[(usize, u8)]>,
    score_lookahead: usize,
    score_exchange_batches: bool,
    score_provider: Option<&Bound<'_, PyAny>>,
    search_options: BasketSearchOptions,
) -> PyResult<()> {
    if config.getattr("experimental_stock_f64")?.extract::<bool>()? {
        basket_cycle_typed::<f64>(engine, state, market, config, events, score_lookahead,
            score_exchange_batches, score_provider, search_options)
    } else {
        basket_cycle_typed::<f32>(engine, state, market, config, events, score_lookahead,
            score_exchange_batches, score_provider, search_options)
    }
}

fn basket_cycle_typed<S: Stock>(
    engine: &Bound<'_, PyAny>,
    state: &Bound<'_, PyAny>,
    market: &Bound<'_, PyAny>,
    config: &Bound<'_, PyAny>,
    events: Option<&[(usize, u8)]>,
    score_lookahead: usize,
    score_exchange_batches: bool,
    score_provider: Option<&Bound<'_, PyAny>>,
    search_options: BasketSearchOptions,
) -> PyResult<()> {
    let population: usize = config.getattr("population")?.extract()?;
    let goods: usize = config.getattr("goods")?.extract()?;
    let acquaintances: usize = config.getattr("acquaintances")?.extract()?;
    let cycle: usize = engine.getattr("cycle")?.extract()?;
    let seed_raw: i64 = config.getattr("seed")?.extract()?;
    let seed = seed_raw.max(0) as u64;
    let period_length: f32 = config.getattr("cycle_time_budget")?.extract()?;
    let history: i32 = config.getattr("history")?.extract()?;
    let basic_round_elastic: bool = config.getattr("basic_round_elastic")?.extract()?;
    let stock_limit_multiplier: f32 = config.getattr("stock_limit_multiplier")?.extract()?;
    let max_needs_increase: f32 = config.getattr("max_needs_increase")?.extract()?;
    let max_needs_reduction: f32 = config.getattr("max_needs_reduction")?.extract()?;
    let small_needs_increase: f32 = config.getattr("small_needs_increase")?.extract()?;
    let lifestyle_promotion_threshold: f32 =
        config.getattr("lifestyle_promotion_threshold")?.extract()?;
    let small_needs_reduction: f32 = config.getattr("small_needs_reduction")?.extract()?;
    let switch_time: f32 = config.getattr("switch_time")?.extract()?;
    let initial_efficiency: f64 = config.getattr("initial_efficiency")?.extract()?;
    let gifted_efficiency_floor: f64 = config.getattr("gifted_efficiency_floor")?.extract()?;
    let initial_transparency_for_execution: f64 =
        config.getattr("initial_transparency")?.extract()?;
    let initial_transparency = initial_transparency_for_execution as f32;
    let activity_discount: f64 = config.getattr("activity_discount")?.extract()?;
    let spoilage_rate: f64 = config.getattr("spoilage_rate")?.extract()?;
    let storage_spoilage_rates = extract_config_f32_vector(
        config,
        "storage_spoilage_rates",
        goods,
        spoilage_rate as f32,
    )?;
    let storage_target_multipliers =
        extract_config_f32_vector(config, "storage_target_multipliers", goods, 1.0)?;
    let stock_spoil_threshold: f64 = config.getattr("stock_spoil_threshold")?.extract()?;
    let price_reduction: f64 = config.getattr("price_reduction")?.extract()?;
    let price_hike_f32: f32 = config.getattr("price_hike")?.extract()?;
    let price_hike = price_hike_f32 as f64;
    let price_leap: f64 = config.getattr("price_leap")?.extract()?;
    let min_trade_quantity: f64 = config.getattr("min_trade_quantity")?.extract()?;
    let trade_rounding_buffer: f64 = config.getattr("trade_rounding_buffer")?.extract()?;
    let max_stocklimit_decrease: f64 = config.getattr("max_stocklimit_decrease")?.extract()?;
    let max_stocklimit_increase: f64 = config.getattr("max_stocklimit_increase")?.extract()?;
    let max_efficiency_downgrade: f64 = config.getattr("max_efficiency_downgrade")?.extract()?;
    let max_efficiency_upgrade: f64 = config.getattr("max_efficiency_upgrade")?.extract()?;
    let local_liquidity_stock_bias: f64 = config
        .getattr("experimental_local_liquidity_stock_bias")?
        .extract()?;
    let local_liquidity_min_sales: f64 = config
        .getattr("experimental_local_liquidity_min_sales")?
        .extract()?;
    let aspirational_stock_target: f64 = config
        .getattr("experimental_aspirational_stock_target")?
        .extract()?;
    let exchange_media_reserve_bias: f64 = config
        .getattr("experimental_exchange_media_reserve_bias")?
        .extract()?;
    let exchange_media_reserve_min_acceptance: f64 = config
        .getattr("experimental_exchange_media_reserve_min_acceptance")?
        .extract()?;
    let exchange_media_reserve_bootstrap_floor: f64 = config
        .getattr("experimental_exchange_media_reserve_bootstrap_floor")?
        .extract()?;
    let session_candidate_depth: usize = config
        .getattr("experimental_session_candidate_depth")?
        .extract()?;
    // Keep the direct per-agent basket branch selectable: long phenomenon
    // runs use the config flag to decide whether a local basket is replayed
    // after every trade or only revalidated from the existing shopping list.
    let session_replan_after_trade: bool = config
        .getattr("experimental_session_replan_after_trade")?
        .extract()?;
    let session_disable_replan_cache: bool = config
        .getattr("experimental_session_disable_replan_cache")?
        .extract()?;
    let session_disable_offer_prefilter: bool = config
        .getattr("experimental_session_disable_offer_prefilter")?
        .extract()?;
    let session_pairwise_offer_exhaustion: bool = config
        .getattr("experimental_session_pairwise_offer_exhaustion")?
        .extract()?;
    let standardization_scores = extract_standardization_scores(config, goods)?;
    let transparency_learning_mode: String = config
        .getattr("experimental_transparency_learning_mode")?
        .extract()?;
    let transparency_recent_count = transparency_learning_mode == "recent-count";
    let endogenous_standardization_strength: f64 = config
        .getattr("experimental_endogenous_standardization_strength")?
        .extract()?;
    let endogenous_standardization_need_power: f64 = config
        .getattr("experimental_endogenous_standardization_need_power")?
        .extract()?;
    let use_value_price_floor_fraction: f64 = config
        .getattr("use_value_price_floor_fraction")?
        .extract()?;
    let legacy_price_floor: Option<f64> = config.getattr("legacy_price_floor")?.extract()?;
    let max_attempts = goods.saturating_mul(acquaintances);
    let initial_transactions = 2.0_f32;

    let market_elastic_need: PyReadonlyArray1<'_, f32> =
        market.getattr("elastic_need")?.extract()?;
    let mut tce: TceBuffer<'_> = market.getattr("periodic_tce_cost")?.extract()?;
    let mut market_periodic_spoilage: PyReadwriteArray1<'_, f32> =
        market.getattr("periodic_spoilage")?.extract()?;
    let base_need: PyReadonlyArray2<'_, f32> = state.getattr("base_need")?.extract()?;
    let mut need: PyReadwriteArray2<'_, f32> = state.getattr("need")?.extract()?;
    let no_roundtrip: bool = config.getattr("experimental_no_roundtrip")?.extract()?;
    let trade_memory: bool = config.getattr("experimental_trade_memory")?.extract()?;
    let inventory_bid_limit: bool = config.getattr("experimental_inventory_bid_limit")?.extract()?;
    let mut stock: PyReadwriteArray2<'_, S> = state.getattr("stock")?.extract()?;
    let mut stock_limit: PyReadwriteArray2<'_, f32> = state.getattr("stock_limit")?.extract()?;
    let mut previous_stock_limit: PyReadwriteArray2<'_, f32> =
        state.getattr("previous_stock_limit")?.extract()?;
    let mut efficiency: PyReadwriteArray2<'_, f32> = state.getattr("efficiency")?.extract()?;
    let mut learned_efficiency: PyReadwriteArray2<'_, f32> =
        state.getattr("learned_efficiency")?.extract()?;
    let mut purchase_price: PyReadwriteArray2<'_, f32> =
        state.getattr("purchase_price")?.extract()?;
    let mut sales_price: PyReadwriteArray2<'_, f32> = state.getattr("sales_price")?.extract()?;
    let mut purchase_times: PyReadwriteArray2<'_, i32> =
        state.getattr("purchase_times")?.extract()?;
    let mut sales_times: PyReadwriteArray2<'_, i32> = state.getattr("sales_times")?.extract()?;
    let mut sum_period_purchase_value: PyReadwriteArray2<'_, f32> =
        state.getattr("sum_period_purchase_value")?.extract()?;
    let mut sum_period_sales_value: PyReadwriteArray2<'_, f32> =
        state.getattr("sum_period_sales_value")?.extract()?;
    let mut recent_production: PyReadwriteArray2<'_, f32> =
        state.getattr("recent_production")?.extract()?;
    let mut recent_sales: PyReadwriteArray2<'_, f32> = state.getattr("recent_sales")?.extract()?;
    let mut recent_purchases: PyReadwriteArray2<'_, f32> =
        state.getattr("recent_purchases")?.extract()?;
    let mut recent_inventory_inflow: PyReadwriteArray2<'_, f32> =
        state.getattr("recent_inventory_inflow")?.extract()?;
    let mut recent_purchase_value: PyReadwriteArray2<'_, f32> =
        state.getattr("recent_purchase_value")?.extract()?;
    let mut recent_sales_value: PyReadwriteArray2<'_, f32> =
        state.getattr("recent_sales_value")?.extract()?;
    let mut recent_inventory_inflow_value: PyReadwriteArray2<'_, f32> =
        state.getattr("recent_inventory_inflow_value")?.extract()?;
    let mut produced_this_period: PyReadwriteArray2<'_, f32> =
        state.getattr("produced_this_period")?.extract()?;
    let mut produced_last_period: PyReadwriteArray2<'_, f32> =
        state.getattr("produced_last_period")?.extract()?;
    let mut sold_this_period: PyReadwriteArray2<'_, f32> =
        state.getattr("sold_this_period")?.extract()?;
    let mut sold_last_period: PyReadwriteArray2<'_, f32> =
        state.getattr("sold_last_period")?.extract()?;
    let mut purchased_this_period: PyReadwriteArray2<'_, f32> =
        state.getattr("purchased_this_period")?.extract()?;
    let mut purchased_last_period: PyReadwriteArray2<'_, f32> =
        state.getattr("purchased_last_period")?.extract()?;
    let mut spoilage: PyReadwriteArray2<'_, f32> = state.getattr("spoilage")?.extract()?;
    let mut periodic_spoilage: PyReadwriteArray1<'_, f32> =
        state.getattr("periodic_spoilage")?.extract()?;
    let talent_mask: PyReadonlyArray2<'_, f32> = state.getattr("talent_mask")?.extract()?;
    let mut role: PyReadwriteArray2<'_, i32> = state.getattr("role")?.extract()?;
    let mut time_remaining: PyReadwriteArray1<'_, f32> =
        state.getattr("time_remaining")?.extract()?;
    let mut timeout: PyReadwriteArray1<'_, i32> = state.getattr("timeout")?.extract()?;
    let mut period_failure: PyReadwriteArray1<'_, bool> =
        state.getattr("period_failure")?.extract()?;
    let mut period_time_debt: PyReadwriteArray1<'_, f32> =
        state.getattr("period_time_debt")?.extract()?;
    let mut needs_level: PyReadwriteArray1<'_, f32> = state.getattr("needs_level")?.extract()?;
    let mut recent_needs_increment: PyReadwriteArray1<'_, f32> =
        state.getattr("recent_needs_increment")?.extract()?;
    let mut transparency: PyReadwriteArray3<'_, f32> = state.getattr("transparency")?.extract()?;
    let mut friend_id: PyReadwriteArray2<'_, i32> = state.getattr("friend_id")?.extract()?;
    let mut friend_activity: PyReadwriteArray2<'_, f32> =
        state.getattr("friend_activity")?.extract()?;
    let mut friend_purchased: PyReadwriteArray3<'_, f32> =
        state.getattr("friend_purchased")?.extract()?;
    let mut friend_sold: PyReadwriteArray3<'_, f32> = state.getattr("friend_sold")?.extract()?;
    let mut reputation_product_experience: PyReadwriteArray2<'_, f32> =
        state.getattr("reputation_product_experience")?.extract()?;
    let mut reputation_seller_activity: PyReadwriteArray2<'_, f32> =
        state.getattr("reputation_seller_activity")?.extract()?;
    let mut reputation_seller_breadth: PyReadwriteArray2<'_, f32> =
        state.getattr("reputation_seller_breadth")?.extract()?;
    let trade = state.getattr("trade")?;
    let mut proposal_friend_slot: PyReadwriteArray1<'_, i32> =
        trade.getattr("proposal_friend_slot")?.extract()?;
    let mut proposal_target_agent: PyReadwriteArray1<'_, i32> =
        trade.getattr("proposal_target_agent")?.extract()?;
    let mut proposal_need_good: PyReadwriteArray1<'_, i32> =
        trade.getattr("proposal_need_good")?.extract()?;
    let mut proposal_offer_good: PyReadwriteArray1<'_, i32> =
        trade.getattr("proposal_offer_good")?.extract()?;
    let mut proposal_quantity: PyReadwriteArray1<'_, f32> =
        trade.getattr("proposal_quantity")?.extract()?;
    let mut proposal_score: PyReadwriteArray1<'_, f32> =
        trade.getattr("proposal_score")?.extract()?;
    let mut accepted_mask: PyReadwriteArray1<'_, bool> =
        trade.getattr("accepted_mask")?.extract()?;
    let mut accepted_quantity: PyReadwriteArray1<'_, f32> =
        trade.getattr("accepted_quantity")?.extract()?;

    let elastic_need = market_elastic_need.as_array();
    let mut market_periodic_tce_cost = tce.ledger(config)?;
    let mut market_periodic_spoilage = market_periodic_spoilage.as_array_mut();
    let base_need = base_need.as_array();
    let mut need = need.as_array_mut();
    let mut stock = stock.as_array_mut();
    let mut stock_limit = stock_limit.as_array_mut();
    let mut previous_stock_limit = previous_stock_limit.as_array_mut();
    let mut efficiency = efficiency.as_array_mut();
    let mut learned_efficiency = learned_efficiency.as_array_mut();
    let mut purchase_price = purchase_price.as_array_mut();
    let mut sales_price = sales_price.as_array_mut();
    let mut purchase_times = purchase_times.as_array_mut();
    let mut sales_times = sales_times.as_array_mut();
    let mut sum_period_purchase_value = sum_period_purchase_value.as_array_mut();
    let mut sum_period_sales_value = sum_period_sales_value.as_array_mut();
    let mut recent_production = recent_production.as_array_mut();
    let mut recent_sales = recent_sales.as_array_mut();
    let mut recent_purchases = recent_purchases.as_array_mut();
    let mut recent_inventory_inflow = recent_inventory_inflow.as_array_mut();
    let mut recent_purchase_value = recent_purchase_value.as_array_mut();
    let mut recent_sales_value = recent_sales_value.as_array_mut();
    let mut recent_inventory_inflow_value = recent_inventory_inflow_value.as_array_mut();
    let mut produced_this_period = produced_this_period.as_array_mut();
    let mut produced_last_period = produced_last_period.as_array_mut();
    let mut sold_this_period = sold_this_period.as_array_mut();
    let mut sold_last_period = sold_last_period.as_array_mut();
    let mut purchased_this_period = purchased_this_period.as_array_mut();
    let mut purchased_last_period = purchased_last_period.as_array_mut();
    let mut spoilage = spoilage.as_array_mut();
    let mut periodic_spoilage = periodic_spoilage.as_array_mut();
    let talent_mask = talent_mask.as_array();
    let mut role = role.as_array_mut();
    let mut time_remaining = time_remaining.as_array_mut();
    let mut timeout = timeout.as_array_mut();
    let mut period_failure = period_failure.as_array_mut();
    let mut period_time_debt = period_time_debt.as_array_mut();
    let mut needs_level = needs_level.as_array_mut();
    let mut recent_needs_increment = recent_needs_increment.as_array_mut();
    let mut transparency = transparency.as_array_mut();
    let mut friend_id = friend_id.as_array_mut();
    let mut friend_activity = friend_activity.as_array_mut();
    let mut friend_purchased = friend_purchased.as_array_mut();
    let mut friend_sold = friend_sold.as_array_mut();
    let mut reputation_product_experience = reputation_product_experience.as_array_mut();
    let mut reputation_seller_activity = reputation_seller_activity.as_array_mut();
    let mut reputation_seller_breadth = reputation_seller_breadth.as_array_mut();
    let mut proposal_friend_slot = proposal_friend_slot.as_array_mut();
    let mut proposal_target_agent = proposal_target_agent.as_array_mut();
    let mut proposal_need_good = proposal_need_good.as_array_mut();
    let mut proposal_offer_good = proposal_offer_good.as_array_mut();
    let mut proposal_quantity = proposal_quantity.as_array_mut();
    let mut proposal_score = proposal_score.as_array_mut();
    let mut accepted_mask = accepted_mask.as_array_mut();
    let mut accepted_quantity = accepted_quantity.as_array_mut();

    let mut totals = NativeStageTotals::default();
    let mut exchange_totals = ExchangeStageTotals::default();
    let mut changed_agents: HashSet<usize> = HashSet::new();
    let mut basket_profile = BasketProfile::from_env();
    let mut personal = personal_prices::Memory::load(config, state)?;
    let mut search_probe_stats = SearchProbeStats::default();
    if engine.hasattr("_trace_price_attempts")?
        && engine.getattr("_trace_price_attempts")?.extract::<bool>()?
    {
        if events.is_some() || engine.hasattr("_order_actors")? {
            return Err(PyValueError::new_err("Attempt trace requires a normal basket cycle"));
        }
        search_probe_stats.attempts = Some(Vec::new());
    }
    if engine.hasattr("_trace_price_density")?
        && engine.getattr("_trace_price_density")?.extract::<bool>()?
    {
        search_probe_stats.session_counts = Some(Vec::new());
    }
    // This probe is restricted to the serial inventory-bid experiment. The
    // five-cycle observations are fixed before the first offer of this cycle.
    let familiarity = if engine.hasattr("_receiver_relief")? {
        if events.is_some() || !engine.hasattr("_inventory_choice_stride")?
            || engine.hasattr("_payment_access")? || engine.hasattr("_quote_audit")?
            || standardization_scores.iter().any(|&v| v != 0.) || score_lookahead != 1
        {
            return Err(PyValueError::new_err("Receiver study requires the isolated optimized trade ledger"));
        }
        let relief: PyReadonlyArray2<'_, f32> = engine.getattr("_receiver_relief")?.extract()?;
        let known: PyReadonlyArray2<'_, bool> = engine.getattr("_receiver_known")?.extract()?;
        if relief.as_array().dim() != (population, goods)
            || known.as_array().dim() != (population, population)
            || relief.as_array().iter().any(|v| !(0.0..=0.5).contains(v))
        {
            return Err(PyValueError::new_err("Invalid receiver study history"));
        }
        Some((relief.as_array().to_owned(), known.as_array().to_owned()))
    } else {
        None
    };
    let terms = TradeTerms {
        standards: &standardization_scores,
        familiarity: familiarity.as_ref(),
        single_inflow: config.getattr("experimental_liquidity_single_inflow")?.extract()?,
    };
    if engine.hasattr("_transparency_log")? {
        search_probe_stats.transfers = Some(Vec::new());
    }
    if engine.hasattr("_quote_audit")? {
        if !engine.hasattr("_inventory_choice_stride")? || standardization_scores.iter().any(|&x| x != 0.) {
            return Err(PyValueError::new_err("Quote audit requires unstandardized choice replay"));
        }
        search_probe_stats.quotes = Some(payment_access::Quotes {
            before: engine.hasattr("_quote_before")?,
            reserve: engine.hasattr("_reserve_audit")?,
            ..Default::default()
        });
    }
    if engine.hasattr("_payment_access")? {
        if !S::WIDE || !inventory_bid_limit || !session_replan_after_trade
            || session_disable_replan_cache || session_candidate_depth != 1
            || no_roundtrip || trade_memory || events.is_some()
        {
            return Err(PyValueError::new_err("Payment access requires the full inventory-bid research path"));
        }
        search_probe_stats.access = Some(payment_access::Access::start(engine, population, goods)?);
    }
    if engine.hasattr("_inventory_choice_stride")? {
        let stride = engine.getattr("_inventory_choice_stride")?.extract::<usize>()?;
        if stride == 0 || !S::WIDE || !inventory_bid_limit || !session_replan_after_trade
            || !transparency_recent_count || exchange_media_reserve_bias != 0.
            || session_disable_replan_cache || session_candidate_depth != 1
            || no_roundtrip || trade_memory || events.is_some()
        {
            return Err(PyValueError::new_err("Choice audit requires the full inventory-bid research path"));
        }
        let no_pay = if engine.hasattr("_inventory_no_pay")? {
            let previous: PyReadonlyArray3<'_, f32> = engine.getattr("_inventory_no_pay")?.extract()?;
            if previous.as_array().dim() != friend_sold.dim() {
                return Err(PyValueError::new_err("Wrong shadow count shape"));
            }
            previous.as_array().to_owned()
        } else {
            friend_sold.to_owned()
        };
        search_probe_stats.choices = Some(ChoiceAudit {
            stride, offset: cycle % stride, trades: Vec::new(), rows: Vec::new(),
            no_pay,
        });
    }

    let order_actors = if engine.hasattr("_order_actors")? {
        if search_probe_stats.choices.is_none() || familiarity.is_some()
            || standardization_scores.iter().any(|&v| v != 0.) || score_lookahead == 0
        {
            return Err(PyValueError::new_err("Order study requires isolated inventory-bid replay"));
        }
        Some(engine.getattr("_order_actors")?.extract::<HashSet<usize>>()?)
    } else { None };
    let mut order_rows = Vec::new();
    let ordinary_turns = events.is_none();
    let default_events;
    let events = match events {
        Some(events) => events,
        None => {
            default_events = (0..population)
                .flat_map(|agent_id| (0..5u8).map(move |phase| (agent_id, phase)))
                .collect::<Vec<_>>();
            &default_events
        }
    };
    let mut score_plans: HashMap<usize, PreparedBasketScores> = HashMap::new();
    let mut inventory_bids = inventory_bid_limit.then(|| purchase_price.to_owned());
    let score_enabled = score_lookahead > 0
        && session_replan_after_trade
        && !session_disable_replan_cache
        && session_candidate_depth == 1;
    let mut scores_prepared = 0usize;
    let mut score_cache_peak = 0usize;
    let mut scores_reused = 0usize;
    let mut scores_invalidated = 0usize;
    let mut score_plans_repaired = 0usize;
    let mut score_friend_tiles_repaired = 0usize;
    // Never override a reference request, an event probe or an external score provider.
    let live_requested = match std::env::var("EM_PRICE_LIVE").as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        Err(std::env::VarError::NotPresent) => personal.is_some(),
        _ => return Err(PyValueError::new_err("EM_PRICE_LIVE must be 0 or 1")),
    };
    search_probe_stats.live = live_requested && score_enabled && ordinary_turns
        && search_options.packed_scores && search_options.rank_block_size == 0
        && search_options.score_precision == 32 && !score_exchange_batches && score_provider.is_none()
        && S::WIDE && inventory_bid_limit && session_pairwise_offer_exhaustion
        && !no_roundtrip && !trade_memory && exchange_media_reserve_bias == 0.
        && acquaintances <= 128 && goods <= 128 && order_actors.is_none()
        && search_probe_stats.session_counts.is_none() && familiarity.is_none();
    let mut signals = if search_probe_stats.live && goods >= 64 && endogenous_standardization_strength > 0.0 {
        signals::Signals::uniform(
            base_need, history, endogenous_standardization_need_power,
            reputation_product_experience.view(),reputation_seller_activity.view(),
            reputation_seller_breadth.view(),
        )
    } else {
        None
    };
    if search_probe_stats.live {
        search_probe_stats.availability = availability::initialize(
            base_need,elastic_need,needs_level.view(),stock.view(),stock_limit.view(),role.view(),
        );
    }
    let score_enabled = score_enabled && !search_probe_stats.live;
    let pipeline = ordinary_turns && score_enabled && score_lookahead == 1
        && search_options.packed_scores && search_options.rank_block_size == 0
        && search_options.score_precision == 32 && !score_exchange_batches
        && score_provider.is_none() && rayon::current_num_threads() > 1
        && rayon::current_thread_index().is_none();
    let mut next_plan: Option<std::sync::mpsc::Receiver<PreparedBasketScores>> = None;
    let mut expired = 0usize;
    let chunk_size = score_lookahead.saturating_mul(5).max(1);
    for (event_index, &(agent_id, phase)) in events.iter().enumerate() {
        let phase_started = basket_profile.as_ref().map(|_| Instant::now());
        let exchange_event = phase == 1 || phase == 3;
        let new_exchange_batch =
            exchange_event && (event_index == 0 || !matches!(events[event_index - 1].1, 1 | 3));
        if pipeline && phase == 1 {
            let started = basket_profile.as_ref().map(|_| Instant::now());
            let observe = |a| basket_score_inputs(
                a, goods, acquaintances, initial_transparency, terms, role.view(),
                purchase_price.view(), sales_price.view(), transparency.view(), friend_id.view(),
            ).2;
            let inputs = observe(agent_id);
            let plan = if let Some(rx) = next_plan.take() {
                let ready = rx.recv().map_err(|_| PyValueError::new_err("Price score worker interrupted"))?;
                if inputs == ready.inputs {
                    ready
                } else {
                    expired += 1;
                    packed_plan(goods, acquaintances, inputs)
                }
            } else {
                packed_plan(goods, acquaintances, inputs)
            };
            score_plans.insert(agent_id, plan);
            scores_prepared += 1;
            score_cache_peak = score_cache_peak.max(score_plans.len());
            if agent_id + 1 < population {
                // Spawn only on copied quotes. Live state, eligibility, and commits
                // stay on this thread. Discard if any input differs next turn.
                let ahead = observe(agent_id + 1);
                let (tx, rx) = std::sync::mpsc::sync_channel(1);
                next_plan = Some(rx);
                rayon::spawn(move || {
                    if let Ok(plan) = std::panic::catch_unwind(|| packed_plan(goods, acquaintances, ahead)) {
                        let _ = tx.send(plan);
                    }
                });
            }
            if let (Some(profile), Some(started)) = (basket_profile.as_mut(), started) {
                profile.score_prepare_ns += started.elapsed().as_nanos();
            }
        }
        if score_enabled && !pipeline
            && (if score_exchange_batches {
                new_exchange_batch
            } else {
                event_index % chunk_size == 0
            })
        {
            let end = if score_exchange_batches {
                events[event_index..]
                    .iter()
                    .position(|&(_, phase)| !matches!(phase, 1 | 3))
                    .map_or(events.len(), |offset| event_index + offset)
            } else {
                (event_index + chunk_size).min(events.len())
            };
            let upcoming: HashSet<usize> = events[event_index..end]
                .iter()
                .filter(|&&(_, phase)| phase == 1 || phase == 3)
                .map(|&(agent, _)| agent)
                .collect();
            let mut upcoming: Vec<usize> = upcoming.into_iter().collect();
            upcoming.sort_unstable();
            // Retain a bounded active-agent cache across B's exchange batches.
            // Production/contact events do not inherently invalidate quotes:
            // compare their actual score values before reusing a need plan in
            // the same agent's later surplus session. Phase 4 evicts the plan.
            let validate_started = basket_profile.as_ref().map(|_| Instant::now());
            let upcoming: Vec<usize> = upcoming
                .into_iter()
                .filter(|&agent| {
                    score_plans.get_mut(&agent).map_or(true, |plan| {
                        let (friends, reciprocal, inputs) = basket_score_inputs(
                            agent,
                            goods,
                            acquaintances,
                            initial_transparency,
                            terms,
                            role.view(),
                            purchase_price.view(),
                            sales_price.view(),
                            transparency.view(),
                            friend_id.view(),
                        );
                        if inputs == plan.inputs {
                            false
                        } else if let Some(tiles) = repair_basket_score_plan(
                            plan,
                            agent,
                            goods,
                            acquaintances,
                            initial_transparency,
                            terms,
                            &friends,
                            &reciprocal,
                            inputs,
                            role.view(),
                            purchase_price.view(),
                            sales_price.view(),
                            transparency.view(),
                        ) {
                            score_plans_repaired += 1;
                            score_friend_tiles_repaired += tiles;
                            false
                        } else {
                            true
                        }
                    })
                })
                .collect();
            if let (Some(profile), Some(started)) = (basket_profile.as_mut(), validate_started) {
                profile.score_validate_ns += started.elapsed().as_nanos();
            }
            if !upcoming.is_empty() {
                let prepare_started = basket_profile.as_ref().map(|_| Instant::now());
                let new_plans = prepare_basket_score_batch(
                    engine.py(),
                    &upcoming,
                    goods,
                    acquaintances,
                    initial_transparency,
                    terms,
                    role.view(),
                    purchase_price.view(),
                    sales_price.view(),
                    transparency.view(),
                    friend_id.view(),
                    score_provider,
                    search_options.score_precision,
                    search_options.rank_block_size,
                    search_options.packed_scores,
                )?;
                if let (Some(profile), Some(started)) = (basket_profile.as_mut(), prepare_started) {
                    profile.score_prepare_ns += started.elapsed().as_nanos();
                }
                scores_prepared += new_plans.len();
                score_plans.extend(new_plans);
                score_cache_peak = score_cache_peak.max(score_plans.len());
            }
        }
        let validate_started = basket_profile.as_ref().map(|_| Instant::now());
        // Validate cached consumption scores against the actual inventory
        // quote. A changed own bid invalidates the plan before any trade.
        let session_bids = if phase == 3 {
            if let Some(quotes) = inventory_bids.as_mut() {
                limit_inventory_bids(quotes, agent_id, sales_price.view());
            }
            inventory_bids.as_ref().map_or_else(|| purchase_price.view(), |b| b.view())
        } else {
            purchase_price.view()
        };
        let mut prepared_scores = if phase == 1 || phase == 3 {
            score_plans.get_mut(&agent_id).and_then(|plan| {
                if pipeline && phase == 1 {
                    scores_reused += 1;
                    return Some(plan);
                }
                let (friends, reciprocal, inputs) = basket_score_inputs(
                    agent_id,
                    goods,
                    acquaintances,
                    initial_transparency,
                    terms,
                    role.view(),
                    session_bids,
                    sales_price.view(),
                    transparency.view(),
                    friend_id.view(),
                );
                let current = inputs == plan.inputs;
                if !current && phase == 3 && inventory_bid_limit && goods >= 64
                    && search_options.packed_scores && search_options.rank_block_size == 0
                    && search_options.score_precision == 32 && score_provider.is_none()
                {
                    if let Some(rows) = refresh_inventory_rows(plan, &inputs, goods, acquaintances) {
                        if let Some(profile) = basket_profile.as_mut() {
                            profile.inventory_row_refreshes += rows;
                            profile.inventory_plan_refreshes += 1;
                        }
                        scores_reused += 1;
                        return Some(plan);
                    }
                }
                let repaired = if current {
                    None
                } else {
                    repair_basket_score_plan(
                        plan,
                        agent_id,
                        goods,
                        acquaintances,
                        initial_transparency,
                        terms,
                        &friends,
                        &reciprocal,
                        inputs,
                        role.view(),
                        session_bids,
                        sales_price.view(),
                        transparency.view(),
                    )
                };
                if let Some(tiles) = repaired {
                    score_plans_repaired += 1;
                    score_friend_tiles_repaired += tiles;
                }
                if current || repaired.is_some() {
                    scores_reused += 1;
                    Some(plan)
                } else {
                    scores_invalidated += 1;
                    None
                }
            })
        } else {
            None
        };
        if let (Some(profile), Some(started)) = (basket_profile.as_mut(), validate_started) {
            profile.score_validate_ns += started.elapsed().as_nanos();
        }
        if phase == 0 {
            let (cycle_need_total, stock_consumed_total) = prepare_agent_for_consumption_internal(
                agent_id,
                goods,
                period_length,
                history,
                basic_round_elastic,
                stock_limit_multiplier,
                max_needs_increase,
                max_needs_reduction,
                small_needs_increase,
                lifestyle_promotion_threshold,
                small_needs_reduction,
                base_need,
                need.view_mut(),
                stock.view_mut(),
                purchase_price.view(),
                sales_price.view(),
                purchased_last_period.view(),
                recent_sales.view(),
                sold_this_period.view(),
                sold_last_period.view(),
                recent_purchases.view(),
                efficiency.view(),
                period_failure.view(),
                period_time_debt.view(),
                needs_level.view_mut(),
                recent_needs_increment.view_mut(),
                elastic_need,
                personal.as_mut(),
                (1.0 - activity_discount) as f32,
            );
            totals.cycle_need_total += cycle_need_total;
            totals.stock_consumption_total += stock_consumed_total;
            if let Some(audit) = search_probe_stats.access.as_mut() {
                audit.clamp(agent_id, stock.view());
                audit.exposure(agent_id, stock.view(), sales_price.view(), base_need,
                               elastic_need, needs_level.view());
            }
        }

        if phase == 1 {
            if order_actors.as_ref().is_some_and(|ids| ids.contains(&agent_id)) {
                basket_order::inspect(
                    &mut order_rows, agent_id, initial_transparency_for_execution,
                    min_trade_quantity, trade_rounding_buffer, max_attempts, initial_transactions,
                    elastic_need, base_need, stock.view(), role.view(), stock_limit.view(),
                    purchase_price.view(), sales_price.view(), needs_level.view(),
                    transparency.view(), friend_id.view(), need.view(), efficiency.view(),
                    time_remaining[agent_id], prepared_scores.as_deref(), search_options,
                    session_disable_offer_prefilter, session_pairwise_offer_exhaustion,
                )?;
            }
            if let Some(audit) = search_probe_stats.quotes.as_mut() {
                audit.opened.extend(stock.row(agent_id).iter().map(|s| s.wide()));
                if audit.before {
                    audit.scan(agent_id, min_trade_quantity, trade_rounding_buffer,
                               initial_transparency_for_execution, elastic_need, base_need,
                               needs_level.view(), need.view(), stock.view(), stock_limit.view(),
                               role.view(), sales_price.view(), purchase_price.view(),
                               transparency.view(), friend_id.view(), efficiency.view());
                }
            }
            run_basket_session_internal(
                agent_id,
                CONSUMPTION_DEAL,
                goods,
                acquaintances,
                initial_transparency_for_execution,
                initial_transparency,
                history,
                local_liquidity_stock_bias,
                local_liquidity_min_sales,
                aspirational_stock_target,
                exchange_media_reserve_bias,
                exchange_media_reserve_min_acceptance,
                exchange_media_reserve_bootstrap_floor,
                terms,
                session_replan_after_trade,
                session_disable_replan_cache,
                session_disable_offer_prefilter,
                session_pairwise_offer_exhaustion,
                session_candidate_depth,
                min_trade_quantity,
                trade_rounding_buffer,
                max_attempts,
                initial_transactions,
                elastic_need,
                base_need,
                &mut market_periodic_tce_cost,
                &mut stock,
                role.view(),
                stock_limit.view(),
                purchase_price.view(),
                sales_price.view(),
                needs_level.view(),
                &mut transparency,
                &mut friend_id,
                &mut need,
                recent_production.view(),
                &mut recent_sales,
                &mut recent_purchases,
                &mut sold_this_period,
                &mut purchased_this_period,
                &mut recent_inventory_inflow,
                &mut recent_purchase_value,
                &mut recent_sales_value,
                &mut recent_inventory_inflow_value,
                &mut purchase_times,
                &mut sales_times,
                &mut sum_period_purchase_value,
                &mut sum_period_sales_value,
                &mut friend_activity,
                &mut friend_purchased,
                &mut friend_sold,
                &mut proposal_friend_slot,
                &mut proposal_target_agent,
                &mut proposal_need_good,
                &mut proposal_offer_good,
                &mut proposal_quantity,
                &mut proposal_score,
                &mut accepted_mask,
                &mut accepted_quantity,
                &mut changed_agents,
                &mut exchange_totals,
                prepared_scores.as_deref_mut(),
                search_options,
                no_roundtrip,
                trade_memory,
                personal.as_mut(),
                &mut search_probe_stats,
                basket_profile
                    .as_mut()
                    .map(|profile| profile as &mut BasketProfile),
            );
        }

        if phase == 2 {
            if let Some(audit) = search_probe_stats.quotes.as_mut().filter(|q| !q.before) {
                audit.scan(agent_id, min_trade_quantity, trade_rounding_buffer,
                           initial_transparency_for_execution, elastic_need, base_need,
                           needs_level.view(), need.view(), stock.view(), stock_limit.view(),
                           role.view(), sales_price.view(), purchase_price.view(),
                           transparency.view(), friend_id.view(), efficiency.view());
            }
            if let Some(audit) = search_probe_stats.access.as_mut() {
                audit.slack(agent_id, time_remaining[agent_id], efficiency.view(), need.view());
            }
            let produced_need_total = produce_need_internal(
                agent_id,
                goods,
                efficiency.view(),
                need.view_mut(),
                time_remaining.view_mut(),
                recent_production.view_mut(),
                produced_this_period.view_mut(),
                timeout.view_mut(),
                personal.as_ref().is_some_and(|p| p.consumption == consumption::Rule::Baseline),
                base_need,
                elastic_need,
                if basic_round_elastic && needs_level[agent_id] >= small_needs_increase {
                    needs_level[agent_id]
                } else {
                    1.
                },
            );
            totals.production_total += produced_need_total;

            let mut pending_need = 0.0_f32;
            for good_id in 0..goods {
                pending_need += need[[agent_id, good_id]];
            }
            period_failure[agent_id] = time_remaining[agent_id] < 0.0 || pending_need > EPSILON;

            add_random_friend_internal(
                agent_id,
                population,
                acquaintances,
                goods,
                seed,
                cycle,
                initial_transparency,
                initial_transactions,
                &mut friend_id,
                &mut friend_activity,
                &mut friend_purchased,
                &mut friend_sold,
                &mut transparency,
                search_probe_stats.choices.as_mut(),
            );

            if period_time_debt[agent_id] < 0.0 {
                let half_debt = period_time_debt[agent_id] / 2.0;
                time_remaining[agent_id] += half_debt;
                period_time_debt[agent_id] = half_debt;
            }

            let produced_surplus_total = surplus_production_internal(
                agent_id,
                goods,
                switch_time,
                stock_limit_multiplier,
                price_hike_f32,
                base_need,
                stock.view_mut(),
                stock_limit.view(),
                talent_mask,
                purchase_times.view(),
                efficiency.view(),
                sales_price.view(),
                time_remaining.view_mut(),
                recent_production.view_mut(),
                produced_this_period.view_mut(),
            );
            totals.production_total += produced_surplus_total;
            totals.surplus_output_total += produced_surplus_total;
        }

        if phase == 3 {
            run_basket_session_internal(
                agent_id,
                SURPLUS_DEAL,
                goods,
                acquaintances,
                initial_transparency_for_execution,
                initial_transparency,
                history,
                local_liquidity_stock_bias,
                local_liquidity_min_sales,
                aspirational_stock_target,
                exchange_media_reserve_bias,
                exchange_media_reserve_min_acceptance,
                exchange_media_reserve_bootstrap_floor,
                terms,
                session_replan_after_trade,
                session_disable_replan_cache,
                session_disable_offer_prefilter,
                session_pairwise_offer_exhaustion,
                session_candidate_depth,
                min_trade_quantity,
                trade_rounding_buffer,
                max_attempts,
                initial_transactions,
                elastic_need,
                base_need,
                &mut market_periodic_tce_cost,
                &mut stock,
                role.view(),
                stock_limit.view(),
                session_bids,
                sales_price.view(),
                needs_level.view(),
                &mut transparency,
                &mut friend_id,
                &mut need,
                recent_production.view(),
                &mut recent_sales,
                &mut recent_purchases,
                &mut sold_this_period,
                &mut purchased_this_period,
                &mut recent_inventory_inflow,
                &mut recent_purchase_value,
                &mut recent_sales_value,
                &mut recent_inventory_inflow_value,
                &mut purchase_times,
                &mut sales_times,
                &mut sum_period_purchase_value,
                &mut sum_period_sales_value,
                &mut friend_activity,
                &mut friend_purchased,
                &mut friend_sold,
                &mut proposal_friend_slot,
                &mut proposal_target_agent,
                &mut proposal_need_good,
                &mut proposal_offer_good,
                &mut proposal_quantity,
                &mut proposal_score,
                &mut accepted_mask,
                &mut accepted_quantity,
                &mut changed_agents,
                &mut exchange_totals,
                prepared_scores.as_deref_mut(),
                search_options,
                no_roundtrip,
                trade_memory,
                personal.as_mut(),
                &mut search_probe_stats,
                basket_profile
                    .as_mut()
                    .map(|profile| profile as &mut BasketProfile),
            );
            if let Some(quotes) = inventory_bids.as_mut() {
                quotes.row_mut(agent_id).assign(&purchase_price.row(agent_id));
            }
        }

        if phase == 4 {
            score_plans.remove(&agent_id);
            period_time_debt[agent_id] += time_remaining[agent_id];
            if period_time_debt[agent_id] > 0.0 {
                period_time_debt[agent_id] = 0.0;
            }

            let produced_leisure_total = leisure_production_internal(
                agent_id,
                goods,
                stock.view_mut(),
                stock_limit.view(),
                talent_mask,
                purchase_price.view(),
                time_remaining.view_mut(),
                recent_production.view_mut(),
                produced_this_period.view_mut(),
            );
            totals.production_total += produced_leisure_total;
            totals.surplus_output_total += produced_leisure_total;

            end_agent_period_internal(
                agent_id,
                cycle,
                goods,
                acquaintances,
                history,
                initial_efficiency,
                gifted_efficiency_floor,
                initial_transparency_for_execution,
                stock_limit_multiplier as f64,
                activity_discount,
                spoilage_rate,
                &storage_spoilage_rates,
                &storage_target_multipliers,
                stock_spoil_threshold,
                price_reduction,
                price_hike,
                price_leap,
                min_trade_quantity,
                max_stocklimit_decrease,
                max_stocklimit_increase,
                max_efficiency_downgrade,
                max_efficiency_upgrade,
                base_need,
                stock.view_mut(),
                stock_limit.view_mut(),
                previous_stock_limit.view_mut(),
                efficiency.view_mut(),
                learned_efficiency.view_mut(),
                recent_production.view_mut(),
                recent_sales.view_mut(),
                recent_purchases.view_mut(),
                recent_inventory_inflow.view_mut(),
                recent_purchase_value.view_mut(),
                recent_sales_value.view_mut(),
                recent_inventory_inflow_value.view_mut(),
                produced_this_period.view_mut(),
                produced_last_period.view_mut(),
                sold_this_period.view_mut(),
                sold_last_period.view_mut(),
                purchased_this_period.view_mut(),
                purchased_last_period.view_mut(),
                purchase_times.view_mut(),
                sales_times.view_mut(),
                sum_period_purchase_value.view_mut(),
                sum_period_sales_value.view_mut(),
                spoilage.view_mut(),
                periodic_spoilage.view_mut(),
                talent_mask,
                role.view_mut(),
                purchase_price.view_mut(),
                sales_price.view_mut(),
                friend_activity.view_mut(),
                friend_purchased.view_mut(),
                friend_sold.view_mut(),
                friend_id.view(),
                reputation_product_experience.view_mut(),
                reputation_seller_activity.view_mut(),
                reputation_seller_breadth.view_mut(),
                transparency.view_mut(),
                needs_level.view(),
                elastic_need,
                market_periodic_spoilage.view_mut(),
                use_value_price_floor_fraction,
                legacy_price_floor,
                transparency_recent_count,
                endogenous_standardization_strength,
                endogenous_standardization_need_power,
                signals.as_mut(),
                personal.as_mut(),
            );
            if search_probe_stats.live {
                search_probe_stats.availability[agent_id] = availability::row(
                    agent_id,base_need,elastic_need,needs_level.view(),stock.view(),stock_limit.view(),role.view(),
                );
            }
            if let Some(audit) = search_probe_stats.choices.as_mut() {
                audit.no_pay.index_axis_mut(Axis(0), agent_id).mapv_inplace(|x| x * activity_discount as f32);
            }
            if let Some(audit) = search_probe_stats.quotes.as_mut() {
                audit.closed.extend(stock.row(agent_id).iter().map(|s| s.wide()));
            }
            if let Some(audit) = search_probe_stats.access.as_mut() {
                audit.clamp(agent_id, stock.view());
            }
            // End-of-turn price learning must be visible to subsequent actors.
            if let Some(quotes) = inventory_bids.as_mut() {
                quotes.row_mut(agent_id).assign(&purchase_price.row(agent_id));
            }
        }
        if let (Some(profile),Some(t)) = (basket_profile.as_mut(),phase_started) {
            if let Some(ns) = profile.phase_ns.get_mut(phase as usize) {
                *ns += t.elapsed().as_nanos();
            }
        }
    }

    add_engine_metric(engine, "_cycle_need_total", totals.cycle_need_total)?;
    add_engine_metric(engine, "_production_total", totals.production_total)?;
    add_engine_metric(engine, "_surplus_output_total", totals.surplus_output_total)?;
    add_engine_metric(
        engine,
        "_stock_consumption_total",
        totals.stock_consumption_total,
    )?;
    add_engine_metric(
        engine,
        "_leisure_extra_need_total",
        totals.leisure_extra_need_total,
    )?;
    add_trade_stage_metrics(
        engine,
        exchange_totals.proposed_count,
        exchange_totals.accepted_count,
        exchange_totals.accepted_volume,
        exchange_totals.inventory_trade_volume,
    )?;
    if order_actors.is_some() {
        engine.setattr("_order_rows", order_rows.into_pyarray_bound(engine.py()))?;
    }
    if let Some(log) = search_probe_stats.attempts {
        engine.setattr("_price_attempts", log.into_pyarray_bound(engine.py()))?;
    }
    if let Some(log) = search_probe_stats.session_counts {
        engine.setattr("_price_density", log.into_pyarray_bound(engine.py()))?;
    }
    if let Some(log) = search_probe_stats.transfers {
        engine.setattr("_transparency_log", log.into_pyarray_bound(engine.py()))?;
    }
    if let Some(audit) = search_probe_stats.quotes {
        audit.finish(engine)?;
    }
    if let Some(audit) = search_probe_stats.access {
        audit.finish(engine)?;
    }
    if let Some(audit) = search_probe_stats.choices {
        let py = engine.py();
        if audit.no_pay.iter().zip(friend_sold.iter()).any(|(&shadow, &actual)| shadow > actual) {
            return Err(PyValueError::new_err("Payment-free counts exceeded live counts"));
        }
        engine.setattr("_inventory_no_pay", audit.no_pay.into_pyarray_bound(py))?;
        engine.setattr("_inventory_choices", audit.rows.into_pyarray_bound(py))?;
        engine.setattr("_inventory_trades", audit.trades.into_pyarray_bound(py))?;
    }
    engine.setattr("_price_restarts", search_probe_stats.restarts)?;
    engine.setattr("_price_pipeline_stats", (pipeline, expired))?;
    engine.setattr("_price_live", search_probe_stats.live)?;
    if score_lookahead > 0 {
        engine.setattr(
            "_search_optimization_probe_stats",
            (
                search_probe_stats.target_cache_hits,
                search_probe_stats.target_cache_misses,
            ),
        )?;
        engine.setattr(
            "_static_score_probe_stats",
            (scores_prepared, scores_reused, scores_invalidated),
        )?;
        engine.setattr("_static_score_cache_probe_peak", score_cache_peak)?;
        engine.setattr(
            "_static_score_repair_probe_stats",
            (score_plans_repaired, score_friend_tiles_repaired),
        )?;
    }
    if let Some(profile) = basket_profile.as_ref() {
        profile.print(cycle, population, goods, acquaintances);
    }
    Ok(())
}

#[pyfunction]
#[pyo3(signature = (engine, events, score_lookahead=0, score_exchange_batches=false, score_provider=None, target_cache=false, score_precision=0, rank_block_size=0, packed_scores=false))]
fn run_basket_agent_events(
    py: Python<'_>,
    engine: PyObject,
    events: Vec<(usize, u8)>,
    score_lookahead: usize,
    score_exchange_batches: bool,
    score_provider: Option<PyObject>,
    target_cache: bool,
    score_precision: u8,
    rank_block_size: usize,
    packed_scores: bool,
) -> PyResult<()> {
    if !matches!(score_precision, 0 | 16 | 24 | 32)
        || ((score_precision > 0 || packed_scores) && score_provider.is_some())
    {
        return Err(PyValueError::new_err(
            "CPU score precision must be 0, 16, 24 or 32; not combined with a GPU provider",
        ));
    }
    let engine = engine.bind(py);
    let config = engine.getattr("config")?;
    let population: usize = config.getattr("population")?.extract()?;
    let basket: bool = config
        .getattr("experimental_agent_basket_planning")?
        .extract()?;
    let native_math: bool = config
        .getattr("experimental_native_stage_math")?
        .extract()?;
    let extra_round: bool = config.getattr("legacy_extra_demand_round")?.extract()?;
    if !basket || !native_math || extra_round {
        return Err(PyValueError::new_err(
            "event probes require native basket math without the legacy extra round",
        ));
    }
    if events
        .iter()
        .any(|&(agent, phase)| agent >= population || phase > 4)
    {
        return Err(PyValueError::new_err("invalid agent or event phase"));
    }
    let state = engine.getattr("state")?;
    let market = state.getattr("market")?;
    // This diagnostic entrypoint never resets/finalizes the society. The caller
    // owns the schedule and must execute each agent's phases 0..4 exactly once.
    run_full_native_agent_basket_cycle(
        engine,
        &state,
        &market,
        &config,
        Some(&events),
        score_lookahead,
        score_exchange_batches,
        score_provider.as_ref().map(|provider| provider.bind(py)),
        BasketSearchOptions {
            target_cache,
            score_precision,
            rank_block_size,
            packed_scores,
        },
    )
}

#[pyfunction]
#[pyo3(signature = (engine, agents, score_provider=None, packed_scores=false))]
fn probe_basket_score_rankings(
    py: Python<'_>,
    engine: PyObject,
    agents: Vec<usize>,
    score_provider: Option<PyObject>,
    packed_scores: bool,
) -> PyResult<PyObject> {
    let engine = engine.bind(py);
    let config = engine.getattr("config")?;
    let state = engine.getattr("state")?;
    let goods: usize = config.getattr("goods")?.extract()?;
    let acquaintances: usize = config.getattr("acquaintances")?.extract()?;
    let population: usize = config.getattr("population")?.extract()?;
    if goods == 0 || acquaintances == 0 || agents.iter().any(|&agent| agent >= population) {
        return Err(PyValueError::new_err(
            "invalid score probe dimensions or agent",
        ));
    }
    let initial: f32 = config.getattr("initial_transparency")?.extract()?;
    let standardization = extract_standardization_scores(&config, goods)?;
    let role: PyReadonlyArray2<'_, i32> = state.getattr("role")?.extract()?;
    let purchase: PyReadonlyArray2<'_, f32> = state.getattr("purchase_price")?.extract()?;
    let sales: PyReadonlyArray2<'_, f32> = state.getattr("sales_price")?.extract()?;
    let transparency: PyReadonlyArray3<'_, f32> = state.getattr("transparency")?.extract()?;
    let friends: PyReadonlyArray2<'_, i32> = state.getattr("friend_id")?.extract()?;
    let plans = prepare_basket_score_batch(
        py,
        &agents,
        goods,
        acquaintances,
        initial,
        TradeTerms::plain(&standardization),
        role.as_array(),
        purchase.as_array(),
        sales.as_array(),
        transparency.as_array(),
        friends.as_array(),
        score_provider.as_ref().map(|provider| provider.bind(py)),
        0,
        0,
        packed_scores,
    )?;
    let mut offsets = vec![0u64];
    let mut keys = Vec::new();
    for agent in agents {
        for row in &plans[&agent].candidates {
            keys.extend(row.iter().map(|candidate| {
                let local =
                    candidate.friend_slot as u64 * goods as u64 + candidate.offer_good as u64;
                ((!candidate.score.to_bits() as u64) << 32) | local
            }));
            offsets.push(keys.len() as u64);
        }
    }
    Ok((offsets.into_pyarray_bound(py), keys.into_pyarray_bound(py)).into_py(py))
}

#[pyfunction]
#[pyo3(signature = (engine, basket_search="reference"))]
fn run_exact_cycle(py: Python<'_>, engine: PyObject, basket_search: &str) -> PyResult<()> {
    let engine = engine.bind(py);
    if !matches!(basket_search, "auto" | "reference" | "optimized") {
        return Err(PyValueError::new_err(
            "basket_search must be auto, reference or optimized",
        ));
    }
    let engine_config = engine.getattr("config")?;
    let qualified = engine_config
        .getattr("experimental_agent_basket_planning")?
        .extract::<bool>()?
        && engine_config
            .getattr("experimental_native_stage_math")?
            .extract::<bool>()?
        && engine_config
            .getattr("experimental_session_replan_after_trade")?
            .extract::<bool>()?
        && !engine_config
            .getattr("experimental_session_disable_replan_cache")?
            .extract::<bool>()?
        && engine_config
            .getattr("experimental_session_candidate_depth")?
            .extract::<usize>()?
            == 1
        && !engine_config
            .getattr("legacy_extra_demand_round")?
            .extract::<bool>()?
        && !engine_config
            .getattr("experimental_hybrid_consumption_stage")?
            .extract::<bool>()?
        && !engine_config
            .getattr("experimental_hybrid_surplus_stage")?
            .extract::<bool>()?
        && !engine_config
            .getattr("experimental_parallel_phenomenon_exchange")?
            .extract::<bool>()?
        && !engine_config
            .getattr("experimental_session_clearing_phenomenon_exchange")?
            .extract::<bool>()?;
    if basket_search == "optimized" && !qualified {
        return Err(PyValueError::new_err("optimized basket cycle requires qualified depth-1 native after-trade replanning/cache without extra or retired rounds"));
    }
    let optimized = qualified && basket_search != "reference";
    engine.setattr("_native_basket_execution", py.None())?;
    let legacy_cycle = PyModule::import_bound(py, "emergent_money.legacy_cycle")?;
    let runner_type = legacy_cycle.getattr("LegacyCycleRunner")?;
    let runner = runner_type.call1((engine.clone(),))?;

    let uses_hybrid_exchange: bool = runner
        .call_method0("_uses_experimental_hybrid_exchange")?
        .extract()?;
    if uses_hybrid_exchange {
        runner.call_method0("run")?;
        return Ok(());
    }
    let uses_native_exchange_stage: bool = runner
        .call_method0("_uses_experimental_native_exchange_stage")?
        .extract()?;
    let uses_agent_basket_planning: bool = runner
        .call_method0("_uses_experimental_agent_basket_planning")?
        .extract()?;

    runner.call_method0("_reset_cycle_state")?;
    let config = runner.getattr("config")?;
    let state = runner.getattr("state")?;
    let market = runner.getattr("market")?;
    let uses_native_stage_math: bool = config
        .getattr("experimental_native_stage_math")?
        .extract()?;
    if uses_agent_basket_planning && uses_native_stage_math {
        run_full_native_agent_basket_cycle(
            engine,
            &state,
            &market,
            &config,
            None,
            usize::from(optimized),
            false,
            None,
            if optimized {
                BasketSearchOptions {
                    target_cache: true,
                    score_precision: 32,
                    rank_block_size: 0,
                    packed_scores: true,
                }
            } else {
                BasketSearchOptions::default()
            },
        )?;
        runner.call_method0("_finalize_cycle_after_agent_loop")?;
        let details = pyo3::types::PyDict::new_bound(py);
        details.set_item("requested", basket_search)?;
        details.set_item(
            "selected",
            if optimized { "optimized" } else { "reference" },
        )?;
        details.set_item("abi", 1)?;
        let live: bool = engine.getattr("_price_live")?.extract()?;
        details.set_item("score_lookahead", usize::from(optimized && !live))?;
        details.set_item("live", live)?;
        details.set_item("rayon_workers", rayon::current_num_threads())?;
        engine.setattr("_native_basket_execution", details)?;
        return Ok(());
    }
    let population: usize = config.getattr("population")?.extract()?;
    let goods: usize = config.getattr("goods")?.extract()?;
    let period_length: f32 = config.getattr("cycle_time_budget")?.extract()?;
    let history: i32 = config.getattr("history")?.extract()?;
    let basic_round_elastic: bool = config.getattr("basic_round_elastic")?.extract()?;
    let stock_limit_multiplier: f32 = config.getattr("stock_limit_multiplier")?.extract()?;
    let max_needs_increase: f32 = config.getattr("max_needs_increase")?.extract()?;
    let max_needs_reduction: f32 = config.getattr("max_needs_reduction")?.extract()?;
    let small_needs_increase: f32 = config.getattr("small_needs_increase")?.extract()?;
    let small_needs_reduction: f32 = config.getattr("small_needs_reduction")?.extract()?;
    let leisure_time: f32 = config.getattr("leisure_time")?.extract()?;
    let max_leisure_extra_multiplier: f32 =
        config.getattr("max_leisure_extra_multiplier")?.extract()?;

    let mut totals = NativeStageTotals::default();
    for agent_id in 0..population {
        run_agent_cycle_owned(
            py,
            engine,
            &runner,
            &state,
            &market,
            agent_id,
            goods,
            period_length,
            history,
            basic_round_elastic,
            stock_limit_multiplier,
            max_needs_increase,
            max_needs_reduction,
            small_needs_increase,
            small_needs_reduction,
            leisure_time,
            max_leisure_extra_multiplier,
            uses_native_exchange_stage,
            uses_agent_basket_planning,
            &mut totals,
        )?;
    }

    add_engine_metric(engine, "_cycle_need_total", totals.cycle_need_total)?;
    add_engine_metric(engine, "_production_total", totals.production_total)?;
    add_engine_metric(engine, "_surplus_output_total", totals.surplus_output_total)?;
    add_engine_metric(
        engine,
        "_stock_consumption_total",
        totals.stock_consumption_total,
    )?;
    add_engine_metric(
        engine,
        "_leisure_extra_need_total",
        totals.leisure_extra_need_total,
    )?;
    runner.call_method0("_finalize_cycle_after_agent_loop")?;
    Ok(())
}

// Read-only, one-actor workspace for bounded device-resident search experiments.
// Availability is only a necessary filter: final quantities/commit stay live.
#[pyfunction]
#[pyo3(signature = (engine, agent, include_rankings=false))]
fn probe_basket_workspace(
    py: Python<'_>,
    engine: PyObject,
    agent: usize,
    include_rankings: bool,
) -> PyResult<PyObject> {
    let engine = engine.bind(py);
    let config = engine.getattr("config")?;
    let state = engine.getattr("state")?;
    let market = state.getattr("market")?;
    let goods: usize = config.getattr("goods")?.extract()?;
    let acquaintances: usize = config.getattr("acquaintances")?.extract()?;
    let population: usize = config.getattr("population")?.extract()?;
    if agent >= population || goods == 0 || acquaintances == 0 {
        return Err(PyValueError::new_err(
            "invalid workspace agent or dimensions",
        ));
    }
    let initial: f32 = config.getattr("initial_transparency")?.extract()?;
    let standardization = extract_standardization_scores(&config, goods)?;
    let role: PyReadonlyArray2<'_, i32> = state.getattr("role")?.extract()?;
    let purchase: PyReadonlyArray2<'_, f32> = state.getattr("purchase_price")?.extract()?;
    let sales: PyReadonlyArray2<'_, f32> = state.getattr("sales_price")?.extract()?;
    let transparency: PyReadonlyArray3<'_, f32> = state.getattr("transparency")?.extract()?;
    let friends: PyReadonlyArray2<'_, i32> = state.getattr("friend_id")?.extract()?;
    let stock: PyReadonlyArray2<'_, f32> = state.getattr("stock")?.extract()?;
    let base: PyReadonlyArray2<'_, f32> = state.getattr("base_need")?.extract()?;
    let limits: PyReadonlyArray2<'_, f32> = state.getattr("stock_limit")?.extract()?;
    let levels: PyReadonlyArray1<'_, f32> = state.getattr("needs_level")?.extract()?;
    let elastic: PyReadonlyArray1<'_, f32> = market.getattr("elastic_need")?.extract()?;
    let (ids, _, inputs) = basket_score_inputs(
        agent,
        goods,
        acquaintances,
        initial,
        TradeTerms::plain(&standardization),
        role.as_array(),
        purchase.as_array(),
        sales.as_array(),
        transparency.as_array(),
        friends.as_array(),
    );
    let mut packed = vec![0.0f32; (3 + 5 * acquaintances) * goods];
    for good in 0..goods {
        packed[good] = f32::from_bits(inputs[3 * good + 1]);
        packed[goods + good] = f32::from_bits(inputs[3 * good + 2]);
        packed[2 * goods + good] = inputs[3 * good] as i32 as f32;
    }
    for slot in 0..acquaintances {
        let base = 3 * goods + slot * (1 + 5 * goods);
        if (inputs[base] as i32) < 0 {
            continue;
        }
        for good in 0..goods {
            let index = base + 1 + 5 * good;
            let channel = 3 + 5 * slot;
            packed[channel * goods + good] = f32::from_bits(inputs[index + 1]);
            packed[(channel + 1) * goods + good] = f32::from_bits(inputs[index + 2]);
            packed[(channel + 2) * goods + good] = inputs[index] as i32 as f32;
            packed[(channel + 3) * goods + good] = f32::from_bits(inputs[index + 3]);
            packed[(channel + 4) * goods + good] = f32::from_bits(inputs[index + 4]);
        }
    }
    let (own, supply, accept) = build_session_availability_cache(
        agent,
        goods,
        acquaintances,
        &ids,
        elastic.as_array(),
        base.as_array(),
        stock.as_array(),
        role.as_array(),
        limits.as_array(),
        levels.as_array(),
    );
    let result = pyo3::types::PyDict::new_bound(py);
    result.set_item("goods", goods)?;
    result.set_item("friends", acquaintances)?;
    result.set_item("packed", packed.into_pyarray_bound(py))?;
    result.set_item("own", own.into_pyarray_bound(py))?;
    result.set_item("supply", supply.into_pyarray_bound(py))?;
    result.set_item("accept", accept.into_pyarray_bound(py))?;
    if include_rankings {
        let rows = build_scores_from_observed_inputs(goods, acquaintances, &inputs, 32, 0);
        let mut offsets = vec![0u64];
        let mut keys = Vec::new();
        for row in rows {
            keys.extend(row.iter().map(|candidate| {
                let local =
                    candidate.friend_slot as u64 * goods as u64 + candidate.offer_good as u64;
                ((!candidate.score.to_bits() as u64) << 32) | local
            }));
            offsets.push(keys.len() as u64);
        }
        result.set_item("offsets", offsets.into_pyarray_bound(py))?;
        result.set_item("keys", keys.into_pyarray_bound(py))?;
    }
    Ok(result.into_py(py))
}

#[pymodule]
fn _legacy_native_search(_py: Python<'_>, module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("BASKET_SEARCH_ABI", 1)?;
    module.add("BASKET_STOCK_ABI", 1)?;
    module.add("BASKET_TCE_ABI", 1)?;
    module.add("BASKET_TRADE_MEMORY_ABI", 1)?;
    module.add("BASKET_INVENTORY_BID_ABI", 1)?;
    module.add("PERSONAL_PRICES_ABI", 1)?;
    module.add("RETAIL_WINDOW_ABI", 1)?;
    module.add("RETAIL_FLOOR_ABI", 1)?;
    module.add("RETAIL_SCARCITY_ABI", 1)?;
    module.add("SINGLE_INFLOW_ABI", 1)?;
    module.add("PRODUCER_DELIVERY_ABI", 1)?;
    module.add("COMPLETE_PRICE_ABI", 1)?;
    module.add("SURPLUS_RULE_ABI", 1)?;
    module.add("CONSUMPTION_RULE_ABI", 1)?;
    module.add("PROPOSAL_ABI", 1)?;
    module.add("BUFFER_ABI", 1)?;
    module.add("HOLD_BID_ABI", 1)?;
    module.add("RETAIL_STEP_ABI", 1)?;
    module.add("PRICE_OUTFLOW_ABI", 1)?;
    module.add_function(wrap_pyfunction!(planner::planner_greedy_bound, module)?)?;
    module.add_function(wrap_pyfunction!(find_best_exchange, module)?)?;
    module.add_function(wrap_pyfunction!(plan_best_exchange, module)?)?;
    module.add_function(wrap_pyfunction!(plan_exchange_basket, module)?)?;
    module.add_function(wrap_pyfunction!(
        plan_parallel_phenomenon_candidates,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(prepare_agent_for_consumption, module)?)?;
    module.add_function(wrap_pyfunction!(produce_need, module)?)?;
    module.add_function(wrap_pyfunction!(prepare_leisure_round, module)?)?;
    module.add_function(wrap_pyfunction!(run_exchange_stage, module)?)?;
    module.add_function(wrap_pyfunction!(
        execute_planned_parallel_phenomenon_batch,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        run_parallel_phenomenon_agent_tail,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(run_parallel_phenomenon_stage, module)?)?;
    module.add_function(wrap_pyfunction!(run_phenomenon_session_stage, module)?)?;
    module.add_function(wrap_pyfunction!(run_agent_basket_exchange_stage, module)?)?;
    module.add_function(wrap_pyfunction!(surplus_production, module)?)?;
    module.add_function(wrap_pyfunction!(leisure_production, module)?)?;
    module.add("RECEIVER_STUDY_ABI", 1)?;
    module.add_function(wrap_pyfunction!(end_agent_period, module)?)?;
    module.add_function(wrap_pyfunction!(run_exact_cycle, module)?)?;
    module.add_function(wrap_pyfunction!(run_basket_agent_events, module)?)?;
    module.add_function(wrap_pyfunction!(probe_basket_score_rankings, module)?)?;
    module.add_function(wrap_pyfunction!(probe_basket_workspace, module)?)?;
    Ok(())
}

#[cfg(test)]
mod score_repair_tests {
    use super::*;
    use ndarray::{Array2, Array3};

    #[test]
    fn receiver_can_open_a_quote_on_a_missing_link_without_writing_back() {
        let links = ndarray::arr2(&[[1], [-1]]);
        let role = Array2::from_elem((2, 2), ROLE_CONSUMER);
        let buy = ndarray::arr2(&[[1.0, 1.0], [1.0, 1.6]]);
        let sell = Array2::ones((2, 2));
        let raw = Array3::from_elem((2, 1, 2), 0.8);
        let mut history = (Array2::zeros((2, 2)), Array2::from_elem((2, 2), false));
        for stage in 0..3 {
            history.0[[1, 1]] = if stage == 0 { 0.0 } else { 0.4 };
            history.1[[1, 0]] = stage == 2;
            let terms = TradeTerms { familiarity: Some(&history), ..TradeTerms::plain(&[]) };
            let (friends, back, inputs) = basket_score_inputs(
                0, 2, 1, 0.7, terms, role.view(), buy.view(), sell.view(), raw.view(), links.view(),
            );
            let packed = build_scores_from_observed_inputs(2, 1, &inputs, 32, 0);
            let direct = build_static_basket_candidate_lists_with_precision(
                0, 2, 1, 0.7, terms, role.view(), buy.view(), sell.view(), raw.view(),
                ArrayView1::from(&friends[..]), ArrayView1::from(&back[..]), 32, 0,
            );
            assert_eq!(packed[0].len(), usize::from(stage == 1));
            assert_eq!(direct[0].len(), packed[0].len());
            if stage == 1 {
                assert_eq!(direct[0][0].score, packed[0][0].score);
                assert_eq!(packed[0][0].offer_good, 1);
            }
        }
        assert!(raw.iter().all(|&x| x == 0.8));
    }

    #[test]
    fn inventory_row_refresh_is_exact_and_rejects_changed_asks_or_peers() {
        let (goods, peers) = (100, 4);
        let mut inputs = Vec::new();
        for _ in 0..goods {
            inputs.extend([ROLE_CONSUMER as u32, 2f32.to_bits(), 1f32.to_bits()]);
        }
        for id in 0..peers {
            inputs.push(id as u32);
            for _ in 0..goods {
                inputs.extend([ROLE_RETAILER as u32, 1f32.to_bits(), 1f32.to_bits(),
                               0.9f32.to_bits(), 0.9f32.to_bits()]);
            }
        }
        let candidates = build_scores_from_observed_inputs(goods, peers, &inputs, 32, 0);
        let mut plan = PreparedBasketScores {
            inputs: inputs.clone(), score_precision: 32,
            sorted_prefix: initial_ranked_prefixes(&candidates, 0),
            dependency_indexes: Some(build_static_basket_candidate_indexes(&candidates, goods, peers)),
            candidates,
        };
        assert!(plan.candidates.iter().all(|row| row.len() == (goods-1)*peers));
        for g in [0, 63, 64, 99] {
            inputs[g*3+1] = 1f32.to_bits();
        }
        assert_eq!(refresh_inventory_rows(&mut plan, &inputs, goods, peers), Some(4));
        assert!(plan.dependency_indexes.is_none());
        let rows = build_scores_from_observed_inputs(goods, peers, &inputs, 32, 0);
        for (i, row) in rows.iter().enumerate() {
            assert_eq!(row.is_empty(), [0, 63, 64, 99].contains(&i));
            assert_eq!(plan.sorted_prefix[i], row.len());
            assert_eq!(plan.candidates[i].len(), row.len());
            for (a,b) in row.iter().zip(&plan.candidates[i]) {
                assert_eq!((a.order, a.score.to_bits()), (b.order, b.score.to_bits()));
            }
        }
        for offset in [0, 2, 3*goods, 3*goods+2, inputs.len()-1] {
            let mut other = inputs.clone();
            other[1] = 2f32.to_bits();
            other[offset] ^= 1;
            assert_eq!(refresh_inventory_rows(&mut plan, &other, goods, peers), None);
            assert_eq!(plan.inputs, inputs);
        }
    }

    #[test]
    fn radix_scores_preserve_all_candidates_and_original_ties() {
        let mut seed = 7u64;
        let original: Vec<StaticBasketCandidate> = (0..4096)
            .map(|order| {
                let bits = ((splitmix64_next(&mut seed) as u32) % 0x7f800000).max(1);
                StaticBasketCandidate {
                    score: f32::from_bits(bits),
                    friend_slot: 0,
                    offer_good: order as i32,
                    order,
                }
            })
            .collect();
        for precision in [16, 24, 32] {
            let mut expected = original.clone();
            expected.sort_by(|left, right| static_score_order(left, right, precision));
            let mut actual = original.clone();
            sort_static_scores(&mut actual, precision);
            assert_eq!(
                actual.iter().map(|entry| entry.order).collect::<Vec<_>>(),
                expected.iter().map(|entry| entry.order).collect::<Vec<_>>()
            );
            assert_eq!(actual.len(), original.len());
        }
        let mut expected = original.clone();
        sort_static_scores(&mut expected, 32);
        for block in [1, 16, 128, 4096] {
            let mut row = original.clone();
            let mut prefix = 0;
            while prefix < row.len() {
                extend_ranked_prefix(&mut row, &mut prefix, block, 32);
                assert_eq!(
                    row[..prefix]
                        .iter()
                        .map(|entry| entry.order)
                        .collect::<Vec<_>>(),
                    expected[..prefix]
                        .iter()
                        .map(|entry| entry.order)
                        .collect::<Vec<_>>()
                );
            }
        }
    }

    #[test]
    fn target_cache_invalidates_replenished_goods_and_budget_dependencies() {
        let mut cache = BasketNeedCache::new(6);
        cache.values.fill(Some(10.0));
        cache.budget_sensitive[4] = true;
        cache.invalidate(1, 3);
        assert_eq!(
            cache.values,
            vec![Some(10.0), None, Some(10.0), None, None, Some(10.0)]
        );
    }

    fn snapshot(
        role: &Array2<i32>,
        buy: &Array2<f32>,
        sell: &Array2<f32>,
        transparency: &Array3<f32>,
        links: &Array2<i32>,
        standards: &[f32],
    ) -> (Vec<i32>, Vec<i32>, PreparedBasketScores) {
        let goods = buy.ncols();
        let friends = links.ncols();
        let (ids, reciprocal, inputs) = basket_score_inputs(
            0,
            goods,
            friends,
            0.8,
            TradeTerms::plain(standards),
            role.view(),
            buy.view(),
            sell.view(),
            transparency.view(),
            links.view(),
        );
        let candidates = build_static_basket_candidate_lists(
            0,
            goods,
            friends,
            0.8,
            standards,
            role.view(),
            buy.view(),
            sell.view(),
            transparency.view(),
            ArrayView1::from(&ids[..]),
            ArrayView1::from(&reciprocal[..]),
        );
        let sorted_prefix = initial_ranked_prefixes(&candidates, 0);
        (
            ids,
            reciprocal,
            PreparedBasketScores {
                inputs,
                candidates,
                score_precision: 0,
                sorted_prefix,
                dependency_indexes: None,
            },
        )
    }

    fn ranked_bits(plan: &PreparedBasketScores) -> Vec<Vec<(u32, i32, i32, u32)>> {
        plan.candidates
            .iter()
            .map(|row| {
                row.iter()
                    .map(|candidate| {
                        (
                            candidate.score.to_bits(),
                            candidate.friend_slot,
                            candidate.offer_good,
                            candidate.order,
                        )
                    })
                    .collect()
            })
            .collect()
    }

    #[test]
    fn changed_friend_tiles_match_full_rebuild_including_contacts_and_ties() {
        for goods in [1, 6, 129] {
            let mut role = Array2::from_elem((6, goods), 11);
            let mut buy = Array2::from_elem((6, goods), 2.0);
            let mut sell = Array2::from_elem((6, goods), 1.0);
            let mut transparency = Array3::from_elem((6, 4, goods), 0.8);
            let mut links = Array2::from_elem((6, 4), -1);
            links.row_mut(0).assign(&ArrayView1::from(&[1, 2, 3, 4]));
            for peer in 1..6 {
                links[[peer, 0]] = 0;
            }
            let standards = vec![0.25; goods];
            let (_, _, mut plan) = snapshot(&role, &buy, &sell, &transparency, &links, &standards);
            for mutation in 0..9 {
                plan.dependency_indexes = Some((vec![1; goods], vec![2; goods]));
                match mutation {
                    0 => buy[[1, 0]] = 3.0,
                    1 => sell[[2, goods - 1]] = 0.7,
                    2 => role[[3, 0]] = 12,
                    3 => transparency[[0, 1, 0]] = 0.6,
                    4 => transparency[[4, 0, goods - 1]] = 0.4,
                    5 => links[[0, 0]] = 5,
                    6 => links[[0, 2]] = -1,
                    7 => links[[0, 2]] = 3,
                    _ => {}
                }
                let (ids, reciprocal, expected) =
                    snapshot(&role, &buy, &sell, &transparency, &links, &standards);
                let tiles = repair_basket_score_plan(
                    &mut plan,
                    0,
                    goods,
                    4,
                    0.8,
                    TradeTerms::plain(&standards),
                    &ids,
                    &reciprocal,
                    expected.inputs.clone(),
                    role.view(),
                    buy.view(),
                    sell.view(),
                    transparency.view(),
                );
                assert_eq!(tiles, Some(if mutation == 8 { 0 } else { 1 }));
                assert_eq!(plan.dependency_indexes.is_some(), mutation == 8);
                assert_eq!(plan.inputs, expected.inputs);
                assert_eq!(ranked_bits(&plan), ranked_bits(&expected));
            }
            buy[[0, 0]] = 3.0;
            let (ids, reciprocal, expected) =
                snapshot(&role, &buy, &sell, &transparency, &links, &standards);
            let before = ranked_bits(&plan);
            let inputs_before = plan.inputs.clone();
            assert_eq!(
                repair_basket_score_plan(
                    &mut plan,
                    0,
                    goods,
                    4,
                    0.8,
                    TradeTerms::plain(&standards),
                    &ids,
                    &reciprocal,
                    expected.inputs,
                    role.view(),
                    buy.view(),
                    sell.view(),
                    transparency.view(),
                ),
                None
            );
            assert_eq!(ranked_bits(&plan), before);
            assert_eq!(plan.inputs, inputs_before);
        }
    }
}

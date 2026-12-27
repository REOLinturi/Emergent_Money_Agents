//! Exact, session-local alternative for bounded product and contact counts.
//! Only calculate a price score when all physical gates can hold together.
//! No target, price or contact is read from a future economic turn.
use super::{basket_candidate_order, BasketCandidate, EPSILON, ROLE_PRODUCER};
use std::collections::BinaryHeap;

struct Bits(u128);
impl Iterator for Bits {
    type Item = usize;

    #[inline]
    fn next(&mut self) -> Option<usize> {
        if self.0 == 0 { return None; }
        let next = self.0.trailing_zeros() as usize;
        self.0 &= self.0 - 1;
        Some(next)
    }
}

struct Row {
    // Defer ordering the runners-up until the first leader is disqualified.
    // Once heapified, later insertions go straight into the heap.
    candidates: Vec<u64>,
    heap: Option<BinaryHeap<u64>>,
    leader: u64,
    filled: bool,
}

impl Row {
    // All admitted scores are positive: bit order is numeric order. Equal
    // scores prefer the original lowest slot and then the lowest good.
    #[inline]
    fn push(&mut self, slot: usize, offer: usize, score: f32) {
        if score > 0. {
            let code = ((slot << 8) | offer) as u32;
            let key = ((score.to_bits() as u64) << 32) | (!code as u64);
            if let Some(heap) = self.heap.as_mut() {
                heap.push(key);
            } else {
                self.leader = self.leader.max(key);
                self.candidates.push(key);
            }
        }
    }

    #[inline]
    fn peek(&self) -> Option<u64> {
        if let Some(heap) = &self.heap {
            heap.peek().copied()
        } else {
            (self.leader != 0).then_some(self.leader)
        }
    }

    fn expire(&mut self) {
        let heap = self.heap.get_or_insert_with(|| BinaryHeap::from(std::mem::take(&mut self.candidates)));
        heap.pop();
    }

    fn reset(&mut self) {
        if let Some(heap) = self.heap.take() {
            self.candidates = heap.into_vec();
        }
        self.candidates.clear();
        self.leader = 0;
        self.filled = false;
    }
}

// Maintain the reverse index only for winners, never for rejected offers.
// A closed gate can only displace a row if it invalidates its current best.
pub(super) struct Finalists {
    dirty: u128,
    active: u128,
    paying: Vec<u128>,
}

impl Finalists {
    fn new(n: usize) -> Self {
        Self { dirty: u128::MAX >> (128-n), active: 0, paying: vec![0;n] }
    }

    pub(super) fn invalidate(&mut self, g: usize) {
        self.dirty |= 1 << g;
    }

    pub(super) fn spent(&mut self, g: usize) {
        self.dirty |= self.paying[g] | (1 << g);
    }

    pub(super) fn changes(&mut self) -> impl Iterator<Item=usize> {
        Bits(std::mem::take(&mut self.dirty))
    }

    pub(super) fn publish(&mut self, g: usize, before: Option<BasketCandidate>, after: Option<BasketCandidate>) {
        let bit = 1u128 << g;
        if let Some(c) = before {
            self.paying[c.offer_good as usize] &= !bit;
            self.active &= !bit;
        }
        if let Some(c) = after {
            self.paying[c.offer_good as usize] |= bit;
            self.active |= bit;
        }
    }

    pub(super) fn best(&mut self, rows: &[Option<BasketCandidate>]) -> Option<BasketCandidate> {
        // Ascending need order is the first tie-break. Within a row the
        // priority queue already prefers the original slot, then the offer.
        let mut top = None;
        let mut score = 0.;
        for x in Bits(self.active) {
            let c = rows[x].unwrap();
            if c.score > score {
                top = Some(c);
                score = c.score;
            }
        }
        if let Some(c) = top {
            // Also refresh on any form of rejection.
            self.invalidate(c.need_good as usize);
        }
        top
    }
}

pub(super) struct Market {
    pub(super) finalists: Finalists,
    inputs: Vec<u32>,
    rows: Vec<Row>,
    own: u128,
    // Both orientations, updated for the two changed cells of a trade.
    supply_by_slot: Vec<u128>,
    sellers: Vec<u128>,
    accept: Vec<u128>,
    buyers: Vec<u128>,
}

pub(super) struct Opening {
    pub actor: usize,
    pub market: Market,

    pub contacts: Vec<i32>,
    pub reciprocal: Vec<i32>,
}

impl Market {
    pub(super) fn restart(&mut self, own: u128, bid: ndarray::ArrayView1<'_,f32>) {
        self.finalists = Finalists::new(self.rows.len());
        self.own = own;
        for (g,row) in self.rows.iter_mut().enumerate() {
            self.inputs[3*g+1] = bid[g].to_bits();
            row.reset();
        }
    }

    #[cfg(test)]
    pub(super) fn new(goods: usize, slots: usize, inputs: Vec<u32>,
                     own: &[bool], supply: &[bool], accept: &[bool]) -> Self {
        let mut m = Self::empty(goods,slots,inputs);
        for g in 0..goods {
            if own[g] { m.own |= 1 << g; }
        }
        let mut expected = Vec::new();
        for slot in 0..slots {
            let mut gate = super::availability::Gates::default();
            for g in 0..goods {
                gate.set(g,supply[slot*goods+g],accept[slot*goods+g]);
            }
            expected.push(gate);
        }
        let ids = (0..slots as i32).collect::<Vec<_>>();
        m.bind(&ids,&expected);
        m
    }

    pub(super) fn from_contacts(inputs: Vec<u32>, own: u128, goods: usize, contacts: &[i32],
                                statuses: &[super::availability::Gates]) -> Self {
        let mut m = Self::empty(goods,contacts.len(),inputs);
        m.own = own;
        m.bind(contacts,statuses);
        m
    }

    fn bind(&mut self, contacts: &[i32], statuses: &[super::availability::Gates]) {
        for (slot,&partner) in contacts.iter().enumerate() {
            if partner < 0 { continue; }
            let row = statuses[partner as usize];
            self.supply_by_slot[slot] = row.supply;
            self.accept[slot] = row.accept;
            let who = 1u128 << slot;
            for x in Bits(row.supply) { self.sellers[x] |= who; }
            for y in Bits(row.accept) { self.buyers[y] |= who; }
        }
    }

    fn empty(goods: usize, slots: usize, inputs: Vec<u32>) -> Self {
        assert!(goods<=128 && slots<=128);
        Self {
            finalists: Finalists::new(goods),
            inputs,
            rows: (0..goods).map(|_| Row { candidates: Vec::new(), heap: None, leader: 0, filled:false }).collect(),
            own: 0,
            supply_by_slot: vec![0;slots],
            sellers: vec![0;goods],
            accept: vec![0;slots],
            buyers: vec![0;goods],
        }
    }

    #[inline]
    fn add(&mut self, need: usize, slot: usize, offer: usize) {
        let n = self.rows.len();
        let tile = 3*n + slot*(1+5*n) + 1;
        let x = tile + 5*need;
        let y = tile + 5*offer;
        let f = |i: usize| f32::from_bits(self.inputs[i]);
        let mut score = (f(y+1) / f(x+2).max(EPSILON)) * f(x+3);
        score -= f(3*offer+2) / (f(3*need+1)*f(y+4)).max(EPSILON);
        score *= self.inputs[3*offer] as i32 as f32;
        score *= self.inputs[x] as i32 as f32;
        if self.inputs[3*need]==ROLE_PRODUCER as u32 { score /= 2.; }
        self.rows[need].push(slot,offer,score);
    }

    pub(super) fn reset(&mut self, need: usize) {
        self.finalists.invalidate(need);
        self.rows[need].reset();
    }

    pub(super) fn first(&mut self, need: usize, friends: &[i32], blocked: &[bool],
                        refused: &[(usize,usize,usize)]) -> Option<BasketCandidate> {
        if !self.rows[need].filled {
            let offers = self.own & !(1 << need);
            for slot in Bits(self.sellers[need]) {
                for offer in Bits(offers & self.accept[slot]) {
                    self.add(need,slot,offer);
                }
            }
            self.rows[need].filled = true;
        }
        while let Some(key) = self.rows[need].peek() {
            let code = !(key as u32) as usize;
            let (slot,offer) = (code >> 8,code & 255);
            if self.sellers[need] & (1 << slot) != 0
                && self.own & self.accept[slot] & (1 << offer) != 0
                && !blocked[offer] && !refused.contains(&(need,slot,offer)) {
                return Some(BasketCandidate {
                    need_good: need as i32, offer_good: offer as i32,
                    friend_slot: slot as i32, friend_id: friends[slot],
                    order: basket_candidate_order(need,slot,offer,self.rows.len(),friends.len()),
                    score: f32::from_bits((key >> 32) as u32),
                });
            }
            self.rows[need].expire();
        }
        None
    }

    // Closing a gate need not touch the entire heap. Expired entries are
    // validated on use. Only the three kinds of opening can add a winner.
    #[cfg(test)]
    fn refresh(&mut self, g: usize, slot: usize, own: &[bool], supply: &[bool],
                          accept: &[bool]) {
        let i = slot * self.rows.len() + g;
        self.update(g,slot,own[g],supply[i],accept[i]);
    }

    pub(super) fn update(&mut self, g: usize, slot: usize, available: bool, supply_now: bool, accept_now: bool) {
        let bit = 1u128 << g;
        let contact = 1u128 << slot;
        let old_own = self.own & bit != 0;
        let old_supply = self.sellers[g] & contact != 0;
        let old_accept = self.buyers[g] & contact != 0;
        if old_own != available { self.own ^= bit; }
        if old_supply != supply_now {
            self.sellers[g] ^= contact;
            self.supply_by_slot[slot] ^= bit;
        }
        if old_accept != accept_now {
            self.buyers[g] ^= contact;
            self.accept[slot] ^= bit;
        }
        if !old_supply && supply_now && self.rows[g].filled {
            self.finalists.invalidate(g);
            for y in Bits(self.own & self.accept[slot] & !bit) {
                self.add(g,slot,y);
            }
        }
        let new_buyers = if !old_own && available {
            self.buyers[g]
        } else if available && !old_accept && accept_now {
            contact
        } else {
            0
        };
        for s in Bits(new_buyers) {
            for x in Bits(self.supply_by_slot[s] & !bit) {
                if self.rows[x].filled {
                    self.finalists.invalidate(x);
                    self.add(x,s,g);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{build_scores_from_observed_inputs, splitmix64_next};

    #[test]
    fn winner_index_rechecks_shared_payment_and_tie_order() {
        let mut f = Finalists::new(128);
        assert_eq!(f.changes().count(),128);
        let mut rows = vec![None;128];
        let put = |f:&mut Finalists, rows:&mut [Option<BasketCandidate>], g:usize, y:i32| {
            let c = (y>=0).then_some(BasketCandidate {
                need_good:g as i32, offer_good:y, score:1., friend_slot:0, friend_id:1, order:g as u32,
            });
            f.publish(g,rows[g],c);
            rows[g] = c;
        };
        put(&mut f,&mut rows,127,7);
        put(&mut f,&mut rows,0,7);
        put(&mut f,&mut rows,48,127);
        assert_eq!(f.best(&rows).unwrap().need_good,0);
        f.spent(7);
        assert_eq!(f.changes().collect::<Vec<_>>(),[0,7,127]);
        put(&mut f,&mut rows,0,-1);
        put(&mut f,&mut rows,127,8);
        assert_eq!(f.best(&rows).unwrap().need_good,48);
        f.spent(7);
        assert_eq!(f.changes().collect::<Vec<_>>(),[7,48]);
        put(&mut f,&mut rows,0,7);
        assert_eq!(f.best(&rows).unwrap().need_good,0);
        f.spent(127);
        assert_eq!(f.changes().collect::<Vec<_>>(),[0,48,127]);
    }

    #[test]
    fn last_bit_and_equal_quotes_survive_restock_and_rejection() {
        let n = 128;
        let ids = (1..=128).collect::<Vec<i32>>();
        let mut inputs = [10, 1f32.to_bits(), 1f32.to_bits()].repeat(n);
        for &peer in &ids {
            inputs.push(peer as u32);
            inputs.extend([11, 2f32.to_bits(), 1f32.to_bits(), 1f32.to_bits(), 1f32.to_bits()].repeat(n));
        }
        let mut own = vec![false;n];
        let mut supply = vec![false;n*n];
        let mut accept = supply.clone();
        let mut m = Market::new(n,n,inputs,&own,&supply,&accept);
        let mut blocked = vec![false;n];
        let pick = |m:&mut Market, flags:&[bool], rejected:&[(usize,usize,usize)]| {
            m.first(0,&ids,flags,rejected).map(|c| (c.friend_slot,c.offer_good))
        };
        assert_eq!(pick(&mut m,&blocked,&[]),None);
        // All three gates have to open, in any order.
        for s in [127,1] {
            accept[s*n+127] = true;
            m.refresh(127,s,&own,&supply,&accept);
            supply[s*n] = true;
            m.refresh(0,s,&own,&supply,&accept);
        }
        assert_eq!(pick(&mut m,&blocked,&[]),None);
        own[127] = true;
        m.refresh(127,127,&own,&supply,&accept);
        assert_ne!(m.finalists.dirty & 1, 0);
        assert_eq!(pick(&mut m,&blocked,&[]),Some((1,127)));
        assert_eq!(pick(&mut m,&blocked,&[(0,1,127)]),Some((127,127)));
        m.reset(0);
        assert_eq!(pick(&mut m,&blocked,&[]),Some((1,127)));
        for close in 0..3 {
            for available in [false,true] {
                match close {
                    0 => own[127] = available,
                    1 => supply[n] = available,
                    _ => accept[n+127] = available,
                }
                m.finalists.dirty = 0;
                m.refresh(if close==1 {0} else {127},1,&own,&supply,&accept);
                if available {
                    assert_ne!(m.finalists.dirty & 1, 0);
                    assert_eq!(pick(&mut m,&blocked,&[]),Some((1,127)));
                } else {
                    let second = (close!=0).then_some((127,127));
                    assert_eq!(pick(&mut m,&blocked,&[]),second);
                }
            }
        }
        own[2] = true;
        accept[n+2] = true;
        m.refresh(2,1,&own,&supply,&accept);
        assert_eq!(pick(&mut m,&blocked,&[]),Some((1,2)));
        blocked[2] = true;
        assert_eq!(pick(&mut m,&blocked,&[]),Some((1,127)));
    }

    #[test]
    fn replan_chooses_full_basket_winner_after_every_change() {
        let mut seed = 0x7_1023_u64;
        let mut draw = |bound| splitmix64_next(&mut seed) as usize % bound;
        for (n, k) in [(2, 1), (12, 9), (33, 48), (100, 100), (128, 128)] {
            let ids = (1..=k as i32).collect::<Vec<_>>();
            let mut prices = Vec::new();
            for _ in 0..n {
                prices.extend([10 + draw(3) as u32, 1.5f32.to_bits(), 1f32.to_bits()]);
            }
            for &id in &ids {
                prices.push(id as u32);
                for _ in 0..n {
                    // Coarse prices deliberately produce many ties.
                    prices.extend([11, (0.25 * draw(8) as f32).to_bits(), 1f32.to_bits(),
                                   0.8f32.to_bits(), 0.9f32.to_bits()]);
                }
            }
            let full = build_scores_from_observed_inputs(n, k, &prices, 32, 0);
            let mut own: Vec<bool> = (0..n).map(|_| draw(2) == 1).collect();
            let mut supply: Vec<bool> = (0..n*k).map(|_| draw(4) == 0).collect();
            let mut accept: Vec<bool> = (0..n*k).map(|_| draw(3) == 0).collect();
            let mut market = Market::new(n, k, prices, &own, &supply, &accept);
            let mut cached = vec![None; n];
            let mut wanted = vec![true; n];
            let mut blocked = vec![vec![false; n]; n];
            let mut refused = Vec::new();
            for event in 0..1000 {
                for x in market.finalists.changes() {
                    let row = if wanted[x] {
                        market.first(x, &ids, &blocked[x], &refused)
                    } else {
                        None
                    };
                    market.finalists.publish(x, cached[x], row);
                    cached[x] = row;
                }
                let actual = market.finalists.best(&cached);
                let mut expected = None;
                for x in 0..n {
                    if !wanted[x] { continue; }
                    let best = full[x].iter().find(|c| {
                        let (s, y) = (c.friend_slot as usize, c.offer_good as usize);
                        own[y] && !blocked[x][y] && supply[s*n+x]
                            && accept[s*n+y] && !refused.contains(&(x, s, y))
                    });
                    assert_eq!(
                        cached[x].map(|c| c.order), best.map(|c| c.order),
                        "n={n}, k={k}, event={event}, x={x}"
                    );
                    if let Some(c) = best {
                        let key = (c.score.to_bits(), !c.order);
                        expected = Some(key.max(expected.unwrap_or(key)));
                    }
                }
                assert_eq!(
                    actual.map(|c| (c.score.to_bits(), !c.order)), expected,
                    "n={n}, k={k}, event={event}"
                );
                let (x, y, s) = match actual {
                    Some(c) => (c.need_good as usize, c.offer_good as usize, c.friend_slot as usize),
                    None => {
                        let x = draw(n);
                        (x, (x + 1) % n, draw(k))
                    }
                };
                if actual.is_some() && event % 9 == 0 {
                    refused.push((x, s, y));
                    continue;
                }
                // A failed offer becomes eligible again when its relevant cell changes.
                refused.retain(|&(need, _, payment)| {
                    if [x, y].contains(&need) || [x, y].contains(&payment) {
                        market.reset(need);
                        false
                    } else {
                        true
                    }
                });
                if event % 53 == 0 {
                    blocked[x][y] = true;
                    market.finalists.invalidate(x);
                }
                wanted[x] = draw(5) > 0;
                wanted[y] = draw(5) > 0;
                market.finalists.invalidate(x);
                // The buyer receives x, pays y. The partner's stock moves the other way.
                for g in [y, x] {
                    if draw(3) == 1 { own[g] = g == x; }
                    if draw(5) == 2 { supply[s*n+g] = g == y; }
                    if draw(4) == 0 { accept[s*n+g] = g == x; }
                    market.refresh(g, s, &own, &supply, &accept);
                }
                market.finalists.spent(y);
            }
        }
    }

    #[test]
    fn reopens_exactly_like_live_rank_scan() {
        let (n,k) = (100,100);
        let mut seed = 173u64;
        let mut rnd = |bound| splitmix64_next(&mut seed) as usize % bound;
        let mut inputs = Vec::<u32>::new();
        let ids = (1..=k as i32).collect::<Vec<_>>();
        for _ in 0..n {
            inputs.extend([10+rnd(3) as u32, 1.5f32.to_bits(),1f32.to_bits()]);
        }
        for &id in &ids {
            inputs.push(id as u32);
            for _ in 0..n {
                inputs.extend([10+rnd(3) as u32, (0.25*rnd(8) as f32).to_bits(),1f32.to_bits(),
                               0.8f32.to_bits(),0.9f32.to_bits()]);
            }
        }
        let full = build_scores_from_observed_inputs(n,k,&inputs,32,0);
        let mut own = vec![false;n];
        let mut supply = vec![false;k*n];
        let mut accept = supply.clone();
        let mut invalid = vec![false;n];
        let mut m = Market::new(n,k,inputs,&own,&supply,&accept);
        for i in 0..8000 {
            let (g,s) = (rnd(n),rnd(k));
            let cell = s*n+g;
            own[g] = rnd(6)==0;
            supply[cell] = rnd(4)==0;
            accept[cell] = rnd(3)==0;
            m.refresh(g,s,&own,&supply,&accept);
            if i%80==0 { invalid[rnd(n)] = true; }
            let x = if i%3==0 {g} else {rnd(n)};
            let refused = [(x,rnd(k),rnd(n))];
            let best = full[x].iter().find(|c| {
                let (s,y) = (c.friend_slot as usize,c.offer_good as usize);
                own[y] && supply[s*n+x] && accept[s*n+y] && !invalid[y]
                    && !refused.contains(&(x,s,y))
            });
            let expected = best.map(|c| (c.order, c.score.to_bits()));
            let actual = m.first(x,&ids,&invalid,&refused).map(|c| (c.order,c.score.to_bits()));
            assert_eq!(expected,actual,"event {i}, row {x}");
            if i%500==0 || full[x].iter().any(|c| (x,c.friend_slot as usize,c.offer_good as usize)==refused[0]) {
                m.reset(x);
            }
        }
    }
}

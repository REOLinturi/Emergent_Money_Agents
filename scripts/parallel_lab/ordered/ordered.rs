// The window owns private, provisional price computations only. The caller
// serializes decisions, quantities, debits and learning exactly as before.
use rayon::prelude::*;

const WIDTH: usize = 32;

#[derive(Default)]
pub(super) struct Window {
    // Stamp is one plus the last actor that wrote into another person's
    // observations. Zero means no writer so far in this step.
    pub(super) stamps: Vec<usize>,
    pub(super) local_changes: u128,
    pub(super) verify: bool,
    pub(super) tally: [u64; 10],
    first: usize,
    prepared: Vec<Option<Market>>,
}

impl Window {
    pub(super) fn new(population: usize) -> Self {
        Self {
            stamps: vec![0; population],
            verify: std::env::var_os("EM_ORDERED_VERIFY").is_some(),
            ..Default::default()
        }
    }

    pub(super) fn enabled(&self) -> bool {
        !self.stamps.is_empty()
    }

    pub(super) fn due(&self, actor: usize) -> bool {
        self.enabled() && actor % WIDTH == 0
    }

    pub(super) fn batch<F>(&mut self, actor: usize, population: usize, predict: F)
    where
        F: Fn(usize) -> Market + Send + Sync,
    {
        let stop = (actor + WIDTH).min(population);
        self.first = actor;
        let verify = self.verify;
        self.prepared = (actor..stop)
            .into_par_iter()
            .map(|a| {
                let mut m = predict(a);
                m.cpu_signs(verify);
                m.sign_open(u128::MAX >> (128 - m.rows.len()));
                Some(m)
            })
            .collect();
        self.tally[0] += 1;
        self.tally[1] += (stop - actor) as u64;
    }

    // Only the owner can publish fresh prices. The peer may also have
    // evicted the reverse link or have been replaced on the actor's side.
    pub(super) fn take_quotes(
        &mut self,
        actor: usize,
        friends: &[i32],
        back: &[i32],
        bids: ndarray::ArrayView1<'_, f32>,
        mut refresh: impl FnMut(usize, &mut Vec<u32>),
    ) -> Option<Vec<u32>> {
        let i = actor.checked_sub(self.first)?;
        let old = self.prepared.get_mut(i)?.as_mut()?;
        let n = old.rows.len();
        let stride = 1 + 5 * n;
        let mut data = std::mem::take(&mut old.inputs);
        for x in 0..n {
            data[3 * x + 1] = bids[x].to_bits();
        }
        let mut revised = false;
        for (s, &id) in friends.iter().enumerate() {
            let at = 3 * n + s * stride;
            if id != data[at] as i32
                || (id >= 0
                    && ((self.first..actor).contains(&(id as usize))
                        || old.reciprocal[s] != back[s]))
            {
                refresh(s, &mut data);
                // Entire old slot becomes a miss, including the runner-ups.
                old.clear_offer(s);
                if let Some(signs) = &mut old.signs {
                    signs.accepted[s] = 0;
                }
                old.accept[s] = 0;
                old.supply_by_slot[s] = 0;
                revised = true;
                self.tally[8] += 1;
            }
        }
        old.repriced = revised;
        self.tally[4] += revised as u64;
        Some(data)
    }
    pub(super) fn merge(&mut self, actor: usize, m: &mut Market, active: u128) {
        let old = actor
            .checked_sub(self.first)
            .and_then(|i| self.prepared.get_mut(i))
            .and_then(Option::take);
        let Some(mut old) = old else {
            return;
        };
        self.tally[3] += 1;
        if !old.inputs.is_empty() || !m.validated {
            // No consumption session with matching contacts. Leave the rows
            // empty: first() will enumerate the live offers on demand.
            self.tally[9] += 1;
            return;
        }
        m.signs = old.signs.take();
        self.tally[2] += m.signs.as_ref().map_or(0, |row| row.masks.len() as u64);
        m.merge_keys(&mut old, active, &mut self.tally);
    }
}

impl Market {
    // All keys depend only on immutable quotes. Check the intersection
    // of the old/new feasible sets. Enumerate the difference on the live inputs.
    fn merge_keys(&mut self, old: &mut Market, active: u128, tally: &mut [u64; 10]) {
        for x in Bits(active) {
            let r = &mut old.rows[x];
            tally[5] += r.candidates.len() as u64;
            if old.repriced {
                // Remove every key based on an outdated price/role/link. Gate
                // changes alone cannot change a score, so first() can validate
                // them on demand. New openings are always added below.
                let before = r.candidates.len();
                r.candidates
                    .retain(|&key| old.accept[(!(key as u32) >> 8) as usize] != 0);
                if before != r.candidates.len() {
                    r.leader = r.candidates.iter().copied().max().unwrap_or(0);
                }
            }
            tally[6] += r.candidates.len() as u64;
            std::mem::swap(r, &mut self.rows[x]);
        }
        for s in 0..self.accept.len() {
            let sold = self.supply_by_slot[s] & active;
            let new_payments = self.own & self.accept[s];
            let common = new_payments & old.own & old.accept[s];
            for (purchases, payments) in [
                (sold, new_payments & !common),
                (sold & !old.supply_by_slot[s], common),
            ] {
                if purchases == 0 || payments == 0 {
                    continue;
                }
                tally[7] += purchases.count_ones() as u64 * payments.count_ones() as u64
                    - (purchases & payments).count_ones() as u64;
                self.add_block(s, purchases, payments, false);
            }
        }
    }
}
impl Market {
    fn clear_offer(&mut self, s: usize) {
        let mask = !(1u128 << s);
        for x in Bits(self.supply_by_slot[s]) {
            self.sellers[x] &= mask;
        }
        for y in Bits(self.accept[s]) {
            self.buyers[y] &= mask;
        }
    }

    fn from_masks(
        inputs: Vec<u32>,
        own: u128,
        old: &mut Market,
        peers: &[i32],
        status: &[super::availability::Gates],
    ) -> Self {
        let n = old.rows.len();
        let mut m = Self::empty(n, peers.len(), inputs);
        std::mem::swap(&mut m.sellers, &mut old.sellers);
        std::mem::swap(&mut m.buyers, &mut old.buyers);
        m.own = own;
        for (s, &id) in peers.iter().enumerate() {
            let gate = if id < 0 {
                Default::default()
            } else {
                status[id as usize]
            };
            m.supply_by_slot[s] = gate.supply;
            m.accept[s] = gate.accept;
            let bit = 1u128 << s;
            for x in Bits(gate.supply ^ old.supply_by_slot[s]) {
                m.sellers[x] ^= bit;
            }
            for y in Bits(gate.accept ^ old.accept[s]) {
                m.buyers[y] ^= bit;
            }
        }
        m
    }
}

impl Window {
    pub(super) fn indexed_market(
        &mut self,
        actor: usize,
        inputs: Vec<u32>,
        own: u128,
        peers: &[i32],
        status: &[super::availability::Gates],
    ) -> Market {
        let old = self.prepared[actor - self.first]
            .as_mut()
            .expect("prepared quote");
        let m = Market::from_masks(inputs, own, old, peers, status);
        if self.verify {
            let d = Market::from_contacts(Vec::new(), own, m.rows.len(), peers, status);
            assert_eq!(m.sellers, d.sellers);
            assert_eq!(m.buyers, d.buyers);
            assert_eq!(m.accept, d.accept);
            assert_eq!(m.supply_by_slot, d.supply_by_slot);
        }
        m
    }

    pub(super) fn back(&self, actor: usize, s: usize, id: i32) -> Option<i32> {
        let old = self
            .prepared
            .get(actor.checked_sub(self.first)?)?
            .as_ref()?;
        let n = old.rows.len();
        let fid = old.inputs.get(3 * n + s * (1 + 5 * n)).copied()? as i32;
        (fid == id).then(|| old.reciprocal[s])
    }
}
impl Market {
    pub(super) fn set_personal(&mut self, evidence: super::Observations) {
        self.observed = Some(evidence);
    }

    pub(super) fn depends_on(&self, s: usize, y: usize) -> bool {
        self.own & self.accept[s] & (1 << y) == 0
    }
}

impl Window {
    // All reads are private and non-binding. Any earlier trade writing this
    // actor's counters, or a link reassignment, forces an ordinary rescan.
    pub(super) fn prepared_evidence(&mut self, a: usize) -> Option<super::Observations> {
        if !self.enabled() || self.stamps[a] > self.first {
            return None;
        }
        let m = self
            .prepared
            .get_mut(a.checked_sub(self.first)?)?
            .as_mut()?;
        let mut observed = m.observed.take()?;
        for g in Bits(self.local_changes) {
            observed.goods[g].dirty = true;
        }
        Some(observed)
    }
}

#[cfg(test)]
mod ordered_tests {
    use super::*;
    #[test]
    fn refresh_publication_replacement_and_back_link_only() {
        let n = 6;
        let old_ids = [2, 3, 7, 9, 11, 4, -1];
        let k = old_ids.len();
        let stride = 5 * n + 1;
        let mut old = fixtures::market(n, k);
        old.reciprocal = vec![3; k];
        for (s, &id) in old_ids.iter().enumerate() {
            old.inputs[3 * n + stride * s] = id as u32;
        }
        old.cpu_signs(true);
        let mut window = Window {
            first: 3,
            prepared: vec![None, None, Some(old)],
            ..Default::default()
        };
        let mut touched = Vec::new();
        let ids = [2, 3, 7, 13, 11, 4, -1];
        let back = [3, 3, 3, -1, 5, 3, -1];
        let bids = ndarray::Array1::<f32>::ones(n);
        let packet = window
            .take_quotes(5, &ids, &back, bids.view(), |s, data| {
                touched.push(s);
                data[3 * n + stride * s] = ids[s] as u32;
            })
            .unwrap();
        assert_eq!(touched, vec![1, 3, 4, 5]);
        for (s, &id) in ids.iter().enumerate() {
            assert_eq!(packet[3 * n + stride * s] as i32, id);
        }
        let m = window.prepared[2].as_ref().unwrap();
        assert!(m.inputs.is_empty());
        assert_eq!(m.accept[3], 0);
        assert_ne!(m.accept[2], 0);
    }

    #[test]
    fn patch_transpose_after_multiple_changes() {
        let n = 100;
        let k = 7;
        let mut old = fixtures::market(n, k);
        let peers = [1, -1, 0, 2, 1, -1, 1];
        let mut gates = [crate::availability::Gates::default(); 3];
        for i in 0..3 {
            for j in 0..n {
                gates[i].set(j, (i + j) % 3 == 0, (i + j) % 5 == 0);
            }
        }
        old.clear_offer(1);
        old.accept[1] = 0;
        old.supply_by_slot[1] = 0;
        let current = Market::from_masks(vec![], 17, &mut old, &peers, &gates);
        let fresh = Market::from_contacts(vec![], 17, n, &peers, &gates);
        assert_eq!(current.sellers, fresh.sellers);
        assert_eq!(current.buyers, fresh.buyers);
    }

    #[test]
    fn defer_gates_but_never_old_quotes() {
        for n in [7, 30, 65, 100, 128] {
            let k = 7;
            let ids = (0..k as i32).collect::<Vec<_>>();
            let mut live = fixtures::market(n, k);
            let mut reference = fixtures::market(n, k);
            let mut forecast = fixtures::market(n, k);
            let all = u128::MAX >> (128 - n);
            forecast.own ^= 0x5f & all;
            for s in 0..k {
                forecast.supply_by_slot[s] ^= (0x4bu128 << s) & all;
                forecast.accept[s] ^= (0x27u128 << s) & all;
            }
            // Replace a contact, with stale high bids which must never win.
            for g in 0..n {
                forecast.inputs[3 * n + 1 + 5 * g + 1] = 1.0e6f32.to_bits();
            }
            forecast.cpu_signs(true);
            forecast.sign_open(all);
            forecast.accept[0] = 0;
            forecast.supply_by_slot[0] = 0;
            forecast.repriced = true;
            live.merge_keys(&mut forecast, all, &mut [0; 10]);
            let mut blocked = vec![false; n];
            let mut refused = vec![];
            for z in 0..8 {
                for x in 0..n {
                    let a = live.first(x, &ids, &blocked, &refused);
                    let b = reference.first(x, &ids, &blocked, &refused);
                    let pack = |v: Option<BasketCandidate>| v.map(|c| (c.score.to_bits(), c.order));
                    assert_eq!(pack(a), pack(b));
                    if z % 3 == 1 {
                        if let Some(c) = b {
                            refused.push((x, c.friend_slot as usize, c.offer_good as usize));
                        }
                    }
                }
                blocked[z % n] = true;
                for m in [&mut live, &mut reference] {
                    m.update((z + 2) % n, z % k, z % 3 == 0, z % 2 == 1, z % 4 == 0);
                }
            }
        }
    }
}

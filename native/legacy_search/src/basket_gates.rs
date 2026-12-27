//! Session-local skip index over already ranked barter candidates.
//! Only a false live availability predicate may suspend a rank. The first
//! change that makes it true reopens the rank for normal validation.
use super::{BasketCandidate, StaticBasketCandidate};

const END: u32 = u32::MAX;

#[derive(Clone, Copy)]
struct Suspended {
    position: u32,
    next: u32,
}

pub(super) struct Gates {
    goods: usize,
    cells: usize,
    stride: usize,
    visible: Vec<u64>,
    head: Vec<u32>,
    pending: Vec<Suspended>,
    free: u32,
}

impl Gates {
    pub(super) fn new(goods: usize, friends: usize) -> Self {
        let cells = goods * friends;
        let stride = cells.div_ceil(64);
        Self {
            goods,
            cells,
            stride,
            visible: vec![!0; goods * stride],
            head: vec![END; goods + 2 * cells],
            pending: Vec::new(),
            free: END,
        }
    }

    #[inline]
    fn block(&mut self, gate: usize, position: usize) {
        self.visible[position / 64] &= !(1 << (position % 64));
        let item = Suspended { position: position as u32, next: self.head[gate] };
        if self.free == END {
            self.head[gate] = self.pending.len() as u32;
            self.pending.push(item);
        } else {
            let index = self.free as usize;
            self.free = self.pending[index].next;
            self.head[gate] = index as u32;
            self.pending[index] = item;
        }
    }

    fn release(&mut self, gate: usize) {
        let mut index = std::mem::replace(&mut self.head[gate], END);
        while index != END {
            let item = &mut self.pending[index as usize];
            let pos = item.position as usize;
            self.visible[pos / 64] |= 1 << (pos % 64);
            let next = item.next;
            item.next = self.free;
            self.free = index;
            index = next;
        }
    }

    pub(super) fn refresh(&mut self, good: usize, slot: usize, own: &[bool], supply: &[bool], accept: &[bool]) {
        let cell = slot * self.goods + good;
        if own[good] { self.release(good); }
        if supply[cell] { self.release(self.goods + cell); }
        if accept[cell] { self.release(self.goods + self.cells + cell); }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn first(
        &mut self, need: usize, start: usize, forbidden: &[bool], excluded: &[(usize, usize)],
        unbookable: &[(usize, usize, usize)], row: &[StaticBasketCandidate],
        friends: &[i32], own: &[bool], supply: &[bool], accept: &[bool],
    ) -> Option<(BasketCandidate, usize)> {
        let base = self.stride * need;
        let mut word = start / 64;
        let mut mask = !0u64 << (start % 64);
        while word * 64 < row.len() {
            let mut active = self.visible[base + word] & mask;
            while active != 0 {
                let rank = word * 64 + active.trailing_zeros() as usize;
                let candidate = *row.get(rank)?;
                let slot = candidate.friend_slot as usize;
                let offer = candidate.offer_good as usize;
                let cell = slot * self.goods;
                let gate = if !supply[cell + need] {
                    self.goods + cell + need
                } else if !accept[cell + offer] {
                    self.goods + self.cells + cell + offer
                } else if !own[offer] {
                    offer
                } else {
                    if !forbidden[offer] && !excluded.contains(&(slot, offer))
                        && !unbookable.contains(&(need, slot, offer)) {
                        return Some((candidate.with_need_good(need, friends[slot]), rank));
                    }
                    active &= active - 1;
                    continue;
                };
                self.block(gate, base * 64 + rank);
                active &= active - 1;
            }
            word += 1;
            mask = !0;
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reopen_best_offer_only_after_all_three_conditions_return() {
        let mut gates = Gates::new(4, 2);
        let row: Vec<_> = (0..2).map(|id| StaticBasketCandidate {
            score: 2. - id as f32, friend_slot: id, offer_good: 1 + id, order: id as u32,
        }).collect();
        let mut own = [true;4];
        let mut supply = [true;8];
        let mut accept = [true;8];
        let first = |cache: &mut Gates, own: &[bool], supply: &[bool], accept: &[bool]| {
            cache.first(0,0,&[false;4],&[],&[],&row,&[8,9],own,supply,accept).unwrap().1
        };
        assert_eq!(first(&mut gates,&own,&supply,&accept),0);
        own[1] = false;
        accept[1] = false;
        supply[0] = false;
        assert_eq!(first(&mut gates,&own,&supply,&accept),1);
        supply[0] = true;
        gates.refresh(0,0,&own,&supply,&accept);
        assert_eq!(first(&mut gates,&own,&supply,&accept),1);
        accept[1] = true;
        gates.refresh(1,0,&own,&supply,&accept);
        assert_eq!(first(&mut gates,&own,&supply,&accept),1);
        own[1] = true;
        gates.refresh(1,1,&own,&supply,&accept);
        assert_eq!(first(&mut gates,&own,&supply,&accept),0);
    }

    #[test]
    fn arbitrary_cursor_resets_match_live_exhaustive_search() {
        let (goods, friends) = (19,17);
        let ids: Vec<_> = (1..=friends as i32).collect();
        let row: Vec<_> = (0..goods*friends).map(|i| StaticBasketCandidate {
            score: 1., friend_slot: (i%friends) as i32, offer_good: (i%goods) as i32,
            order: i as u32,
        }).collect();
        let mut gates = Gates::new(goods, friends);
        let mut own = vec![false;goods];
        let mut supply = vec![false;goods*friends];
        let mut accept = supply.clone();
        let mut denied = own.clone();
        let mut state = 739u32;
        let mut random = |bound| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 8) as usize % bound
        };
        for i in 0..5000 {
            let (g,f) = (random(goods),random(friends));
            let cell = f*goods+g;
            own[g] = random(5) == 0;
            supply[cell] = random(4) == 0;
            accept[cell] = random(3) == 0;
            gates.refresh(g,f,&own,&supply,&accept);
            let need = random(goods);
            denied[random(goods)] = random(5)==0;
            let exclude = [(random(friends), random(goods))];
            let rejected = [(need, random(friends), random(goods))];
            let start = [0,63,64,127,128,row.len(),random(row.len())][i%7];
            let expected = row.iter().enumerate().skip(start).find_map(|(j,c)| {
                let (s,k) = (c.friend_slot as usize,c.offer_good as usize);
                (own[k] && supply[s*goods+need] && accept[s*goods+k] && !denied[k]
                    && !exclude.contains(&(s,k)) && !rejected.contains(&(need,s,k))).then_some(j)
            });
            let found = gates.first(need,start,&denied,&exclude,&rejected,&row,&ids,
                                    &own,&supply,&accept).map(|(_,j)| j);
            assert_eq!(expected, found);
        }
    }
}

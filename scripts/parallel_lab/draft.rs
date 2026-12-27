// Private trial only. A worker cannot publish a link, a decision, a fill,
// a belief or a price. It produces a conditional sequence of *attempts*.
// The main thread alone may commit, after checking the assumptions.
#[derive(Default)]
pub(super) struct Draft {
    pub(super) picks: [Vec<Entry>;2],
    pub(super) ever_own:u128,
    pub(super) offered:Vec<u128>,
    pub(super) received:Vec<u128>,
    pub(super) read: Vec<(usize, usize, f64)>,
}

#[derive(Clone,Copy)]
pub(super) struct Entry {
    pub(super) pick:BasketCandidate,
    pub(super) code:i32,
    pub(super) quantity:f64,
    pub(super) after:u8,
}

impl Market {
    pub(super) fn status(&self,s:usize,x:usize,y:usize)->u8 {
        let flags=|g|(self.supply_by_slot[s]>>g&1u128) as u8 | (((self.accept[s]>>g&1u128) as u8)<<1);
        flags(x)|(flags(y)<<2)
    }

    pub(super) fn project(&mut self, a:usize, contacts:&[i32],
            run: impl FnOnce(&mut Market,&mut Draft,&mut [f64],&mut [u128])->bool) {
        let n=self.rows.len();
        let k=contacts.len();
        // Physical inventory belongs to a person, not a contact slot.
        // Never specialize to an input with repeated or self contacts.
        let mut ids=[-1i32;128];
        let mut used=0;
        for &peer in contacts {
            if peer<0 { continue; }
            if peer==a as i32 || ids[..used].contains(&peer) {return;}
            ids[used]=peer;
            used+=1;
        }
        let mut d=Self::empty(n,k,std::mem::take(&mut self.inputs));
        d.sellers=self.sellers.clone();
        d.buyers=self.buyers.clone();
        d.accept=self.accept.clone();
        d.supply_by_slot=self.supply_by_slot.clone();
        d.set_linear();
        let saved=(0..n).map(|g|d.inputs[3*g+1]).collect::<Vec<_>>();
        let mut draft=Draft {offered:self.supply_by_slot.clone(),received:self.accept.clone(),..Draft::default()};
        let mut balances=vec![0.0;k*n];
        let mut seen=vec![0u128;k];
        let ok=run(&mut d,&mut draft,&mut balances,&mut seen);
        self.inputs=d.inputs;
        for g in 0..n { self.inputs[3*g+1]=saved[g]; }
        if ok { self.script=Some(draft); }
    }
}

impl Window {
    // Strict mode: at turn entry, the actor, each consulted quote, and every physical
    // quantity used in a fill or a refusal must match. A lost gate that was
    // never selected cannot displace a winner. New gates need a new search.
    pub(super) fn qualify<S:super::Stock>(&mut self, a:usize, live:&Market,
             peers:&[i32],stock:ndarray::ArrayView2<'_,S>) {
        self.replay=None;
        let old=self.prepared[a-self.first].as_mut().unwrap();
        let Some(script)=old.script.take() else {self.counts[0]+=1;return;};
        let attempted=(script.picks[0].len()+script.picks[1].len()) as u64;
        self.counts[1]+=attempted;
        if self.stamps[a]>self.epoch {self.counts[2]+=1;return;}
        if self.shopping {
            // Offers not on the original list need not be observed again.
            // Never spend a stale price, or a stale personal balance. The
            // direct quote and live capacity are checked for every attempt.
            self.changed=old.changed;
            self.counts[6]+=1;
            self.counts[7]+=attempted;
            self.replay=Some(script);
            return;
        }
        if old.repriced { self.counts[3]+=1;return; }
        if self.bound {
            for s in 0..peers.len() {
                let fresh_x=live.supply_by_slot[s]&!old.supply_by_slot[s];
                let fresh_y=live.accept[s]&!old.accept[s];
                if fresh_x|fresh_y==0 {continue;}
                let offers=script.offered[s]|fresh_x;
                let payments=script.ever_own&(script.received[s]|fresh_y);
                // A new physical opportunity must be considered against all
                // goods that could be held at any earlier or later choice,
                // under either bidding policy. Never rank by global demand.
                for y in Bits(payments) {
                    let xs=if fresh_y & (1<<y)!=0 {offers} else {fresh_x};
                    if live.could_win(s,xs,y) {self.counts[4]+=1;return;}
                }
            }
        } else if self.follow {
            if live.supply_by_slot!=old.supply_by_slot || live.accept!=old.accept {
                self.counts[4]+=1;
                return;
            }
        } else {
        for s in 0..peers.len() {
            if (live.supply_by_slot[s]&!old.supply_by_slot[s])|
                (live.accept[s]&!old.accept[s])!=0 {
                self.counts[4]+=1;
                return;
            }
        }
        for &(s,g,initial) in &script.read {
            if stock[[peers[s] as usize,g]].wide().to_bits()!=initial.to_bits(){
                self.counts[5]+=1;
                return;
            }
        }
        }
        self.counts[6]+=1;
        self.counts[7]+=attempted;
        self.replay=Some(script);
    }

    pub(super) fn trial(&mut self, inventory:bool)->Option<Vec<Entry>> {
        self.replay.as_mut().map(|d|std::mem::take(&mut d.picks[inventory as usize]))
    }
    pub(super) fn fallback(&mut self, inventory:bool, attempts:usize) {
        self.replay=None;
        self.counts[8+inventory as usize]+=1;
        self.counts[10]+=attempts as u64;
    }
}
impl Market {
    pub(super) fn costs(&self,s:usize,x:usize,y:usize)->(f64,f64) {
        let n=self.rows.len();
        let at=3*n+s*(1+5*n)+1;
        (f32::from_bits(self.inputs[at+3*n+x]) as f64,f32::from_bits(self.inputs[at+4*n+y]) as f64)
    }
    pub(super) fn fill_trial(&mut self,n:usize) {
        self.cpu_signs(false);
        self.sign_open(u128::MAX>>(128-n));
    }
}

impl Market {
    fn could_win(&self,s:usize,xs:u128,y:usize)->bool {
        let n=self.rows.len();
        let tile=3*n+s*(1+5*n)+1;
        let f=|i:usize|f32::from_bits(self.inputs[i]);
        for x in Bits(xs&!(1<<y)) {
            let income=f(tile+n+y)/f(tile+2*n+x).max(EPSILON)*f(tile+3*n+x);
            let factor=f(tile+4*n+y);
            let cost=f(3*y+2);
            let bid=f(3*x+1);
            for b in [bid,bid.min(f(3*x+2))] {
                if income-cost/(b*factor).max(EPSILON)>0. {return true;}
            }
        }
        false
    }

    pub(super) fn allowed(&self,c:BasketCandidate)->bool {
        let s=c.friend_slot as usize;
        self.own&self.accept[s]&(1<<c.offer_good)!=0 &&
            self.supply_by_slot[s]&(1<<c.need_good)!=0
    }

    pub(super) fn track(&self,s:usize,d:&mut Draft) {
        d.ever_own|=self.own;
        d.offered[s]|=self.supply_by_slot[s];
        d.received[s]|=self.accept[s];
    }
}

impl Market {
    pub(super) fn holds(&self,g:usize)->bool { self.own&(1<<g)!=0 }
    pub(super) fn spent_at(&mut self,g:usize,s:usize,cache:&[Option<BasketCandidate>]) {
        self.finalists.invalidate(g);
        if self.accept[s]&(1<<g)!=0 {return;}
        for x in Bits(self.finalists.paying[g]) {
            if cache[x].is_some_and(|c|c.friend_slot as usize==s) {
                self.finalists.invalidate(x);
            }
        }
    }
}

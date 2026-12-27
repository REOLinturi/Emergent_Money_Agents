// Diagnosis only. Never return decisions to the live simulation.
#[derive(Default)]
pub(super) struct Shadow {
    slots: Vec<Previous>,
    pub(super) enabled: bool,
    rows: [[u64;16];2],
    predicted: Option<Bounds>,
    along: Option<Track>,
    pub(super) all: bool,
    pub(super) active: u128,
    path: [[u64;13];2],
}

struct Track {
    m: Market, slot:usize, fixed:u128, tries:u64, error:usize,
}

struct Previous {
    inputs: Vec<u32>,
    supply: Vec<u128>,
    accept: Vec<u128>,
    cells: Vec<Cell>,
    changed: u128,
}

#[derive(Default,Clone,Copy)]
struct Cell {
    held: f64,
    need: f64,
    limit: f32,
}

struct Bounds {
    excess: Cell,
    payment: Cell,
    role: i32,
    ask: f64,
    bid: f64,
    incoming: f64,
    outgoing: f64,
}

impl Window {
    // At most W sets of immutable copies, no outstanding reference to the market.
    pub(super) fn observe<S:super::Stock>(&mut self, stock:ndarray::ArrayView2<'_,S>,
        limits:ndarray::ArrayView2<'_,f32>, need:impl Fn(usize,usize)->f64) {
        if !self.shadow.enabled { return; }
        self.shadow.slots=self.prepared.iter().map(|old| {
            let m=old.as_ref().unwrap();
            let n=m.rows.len();
            let mut cells=vec![Cell::default();m.accept.len()*n];
            for (s,c) in cells.chunks_exact_mut(n).enumerate() {
                let id=m.inputs[3*n+s*(1+5*n)] as i32;
                if id<0 {continue;}
                let p=id as usize;
                for g in 0..n {
                    c[g]=Cell{held:stock[[p,g]].wide(),need:need(p,g),limit:limits[[p,g]]};
                }
            }
            Previous{inputs:m.inputs.clone(),supply:m.supply_by_slot.clone(),
                accept:m.accept.clone(),cells,changed:0}
        }).collect();
    }
}

impl Shadow {
    pub(super) fn start(&mut self, valid:bool)->PyResult<()> {
        self.all=std::env::var_os("EM_LAB_PATH").is_some();
        self.enabled=std::env::var_os("EM_LAB_SHADOW").is_some();
        if self.enabled && !valid {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Diagnostic needs live, plain CPU quotes, no overlap or transposition"));
        }
        Ok(())
    }

    pub(super) fn touch(&mut self,i:usize,slot:usize) {
        self.slots[i].changed|=1<<slot;
    }

    // Fix the actor's current state and targets. Use the earlier peer terms
    // and gates except on replaced contacts and the actor's own prior trades.
    pub(super) fn inspect(&mut self,i:usize,inventory:bool,live:&Market, peers:&[i32],
            best:Option<BasketCandidate>, current:&[Option<BasketCandidate>]) {
        self.predicted=None;
        let r=&mut self.rows[inventory as usize];
        r[0]+=1;
        let old=&self.slots[i];
        let n=live.rows.len();
        let stride=1+5*n;
        let mut m=Market::empty(n,peers.len(),old.inputs.clone());
        m.own=live.own;
        m.inputs[..3*n].copy_from_slice(&live.inputs[..3*n]);
        let mut refreshed=old.changed;
        let mut stale=false;
        for (s,&id) in peers.iter().enumerate() {
            let t=3*n+s*stride;
            if id!=old.inputs[t] as i32 { refreshed|=1<<s; }
            let (supply,accept)=if refreshed&(1<<s)!=0 {
                r[1]+=1;
                m.inputs[t..t+stride].copy_from_slice(&live.inputs[t..t+stride]);
                (live.supply_by_slot[s],live.accept[s])
            } else {
                stale|=old.supply[s]!=live.supply_by_slot[s] || old.accept[s]!=live.accept[s]
                    || old.inputs[t..t+stride]!=live.inputs[t..t+stride];
                (old.supply[s],old.accept[s])
            };
            for x in Bits(supply){m.sellers[x]|=1<<s;}
            for y in Bits(accept){m.buyers[y]|=1<<s;}
            m.accept[s]=accept;
            m.supply_by_slot[s]=supply;
        }
        r[2]+=stale as u64;
        let key=|v:Option<BasketCandidate>|v.map(|c|(c.order,c.friend_id));
        let blocked=vec![false;n];
        let mut top=None;
        let mut high=0.;
        let mut row_change=false;
        for x in 0..n {
            if !live.rows[x].filled { continue; }
            let v=m.first(x,peers,&blocked,&[]);
            r[3]+=1;
            if key(v)!=key(current[x]) {row_change=true;r[4]+=1;}
            if let Some(c)=v {
                if c.score>high {top=Some(c);high=c.score;}
            }
        }
        r[5]+=row_change as u64;
        r[6]+=best.is_some() as u64;
        r[7]+=top.is_some() as u64;
        if self.all {
            self.along=Some(Track{m,slot:i,fixed:refreshed,tries:0,error:0});
        }
        if key(best)!=key(top) {
            r[8]+=1;
            r[9]+=best.is_none() as u64;
            r[10]+=top.is_none() as u64;
            return;
        }
        let Some(c)=best else {return;};
        let s=c.friend_slot as usize;
        if refreshed&(1<<s)!=0 { r[11]+=1;return; }
        let x=c.need_good as usize;
        let y=c.offer_good as usize;
        let t=3*n+s*stride+1;
        let cell=|g:usize,j:usize|f32::from_bits(old.inputs[t+5*g+j]) as f64;
        r[12]+=(c.score.to_bits()!=top.unwrap().score.to_bits()) as u64;
        self.predicted=Some(Bounds{
            excess:old.cells[s*n+x],payment:old.cells[s*n+y],
            role:old.inputs[t+5*y] as i32,ask:cell(x,2),bid:cell(y,1),
            incoming:cell(x,3),outgoing:cell(y,4),
        });
    }

    // Same quantity formula, before settlement/rounding-account safety guards.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn compare(&mut self,inventory:bool, live:&super::PlannedExchangeInternal,
          mine:f64,required:f64,bid:f64,ask:f64,target:f64,min:f64,buffer:f64) {
        let Some(p)=self.predicted.take() else { return; };
        let (reason,amount,rate)=super::lab_quantity(p.ask,p.bid,p.incoming,bid,p.outgoing,ask,
            required,p.excess.need,p.payment.need,mine,p.excess.held,p.payment.held,p.role,
            p.payment.limit,target,min,buffer);
        let r=&mut self.rows[inventory as usize];
        r[13]+=(rate.to_bits()!=live.switch_average.to_bits()) as u64;
        r[14]+=(reason!=live.reason_code) as u64;
        let cash=|why,qty:f64| if why==super::PLAN_OK {qty.to_bits()} else {0u64};
        r[15]+=(cash(reason,amount)!=cash(live.reason_code,live.max_exchange)) as u64;
    }

    pub(super) fn export(&self, engine:&Bound<'_,PyAny>)->PyResult<()> {
        if self.enabled {
            engine.setattr("_parallel_path",self.path.iter().flatten().copied().collect::<Vec<_>>())?;
            engine.setattr("_parallel_shadow",self.rows.iter().flatten().copied().collect::<Vec<_>>())?;
        }
        Ok(())
    }
}

impl Shadow {
    // At every comparison the two paths still have an identical past.
    // Once different, stop. No rollout conditioned on a divergent future.
    pub(super) fn pick(&mut self, live:Option<BasketCandidate>, peers:&[i32],
                      forbidden:&[bool],refused:&[(usize,usize,usize)]) {
        let Some(t)=self.along.as_mut().filter(|t|t.error==0) else {return;};
        let n=t.m.rows.len();
        let mut high=0.;
        let mut old=None;
        for g in Bits(self.active) {
            if let Some(v)=t.m.first(g,peers,&forbidden[g*n..][..n],refused) {
                if v.score>high {old=Some(v);high=v.score;}
            }
        }
        let key=|v:Option<BasketCandidate>|v.map(|c|(c.order,c.friend_id));
        if key(old)!=key(live) {
            t.error=1;
        } else if live.is_some_and(|c|c.score.to_bits()!=high.to_bits()) {
            t.error=2;
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn measure(&mut self, c:BasketCandidate, result:&super::PlannedExchangeInternal,
            mine:f64,wallet:f64,required:f64,target:f64,min:f64,buffer:f64,inventory:bool) {
        let Some(t)=self.along.as_mut().filter(|t|t.error==0) else {return;};
        let s=c.friend_slot as usize;
        if t.fixed & (1<<s)!=0 { t.tries+=1; return; }
        let n=t.m.rows.len();
        let x=c.need_good as usize;
        let y=c.offer_good as usize;
        let at=3*n+s*(1+5*n)+1;
        let word=|i:usize|f32::from_bits(t.m.inputs[i]) as f64;
        let a=at+5*x;
        let b=at+5*y;
        let old=&self.slots[t.slot];
        let supply=old.cells[s*n+x];
        let paid=old.cells[s*n+y];
        let incoming=word(a+3);
        let outgoing=word(b+4);
        let (mut reason,amount,rate)=super::lab_quantity(word(a+2),word(b+1),incoming,word(3*x+1),
            outgoing,word(3*y+2),required,supply.need,paid.need,mine,supply.held,paid.held,
            t.m.inputs[b] as i32,paid.limit,target,min,buffer);
        if reason==super::PLAN_OK {
            let gift=amount*rate;
            let debit=|v:f64,k:f64| v-k>=0.0 && v-k<v;
            let credit=|v:f64,k:f64|(v+k).is_finite() && v+k>v;
            if !debit(mine,gift/outgoing.max(EPSILON as f64)) ||
               !debit(supply.held,amount/incoming.max(EPSILON as f64)) ||
               !credit(paid.held,gift) || (inventory && !credit(wallet,amount)) {
                reason=super::PLAN_UNBOOKABLE;
            }
        }
        if reason!=result.reason_code {t.error=3;}
        else if rate.to_bits()!=result.switch_average.to_bits()
            || incoming.to_bits()!=result.need_transparency.to_bits()
            || outgoing.to_bits()!=result.receiving_transparency.to_bits() {t.error=4;}
        else if amount.to_bits()!=result.max_exchange.to_bits() { t.error=5; }
        else {t.tries+=1;}
    }

    pub(super) fn settlement(&mut self, live:&Market,s:usize,x:usize,y:usize,
                             out:f64,paid:f64) {
        let Some(t)=self.along.as_mut().filter(|t|t.error==0) else {return;};
        let n=t.m.rows.len();
        let fixed=t.fixed&(1<<s)!=0;
        for g in [y,x] {
            let bit=1u128<<g;
            let (supply,accept)=if fixed {
                (live.supply_by_slot[s]&bit!=0,live.accept[s]&bit!=0)
            } else {
                let v=&mut self.slots[t.slot].cells[s*n+g];
                if g==x {v.held=(v.held-out).max(0.);} else {v.held+=paid;}
                let role=t.m.inputs[3*n+s*(1+5*n)+1+5*g] as i32;
                let bound=if role==super::ROLE_RETAILER {v.limit} else {v.need as f32};
                (v.held>(v.need as f32+1.) as f64,v.held<(bound-1.) as f64)
            };
            t.m.update(g,s,live.own & bit!=0,supply,accept);
        }
    }

    pub(super) fn close(&mut self, inventory:bool, attempts:usize) {
        let Some(t)=self.along.take() else { return; };
        let row=&mut self.path[inventory as usize];
        row[t.error]+=1;
        row[6]+=attempts as u64;
        row[7]+=t.tries;
        if t.error==0 {
            assert_eq!(t.tries,attempts as u64);
            row[8]+=attempts as u64;
        } else {
            row[9+(t.tries>0) as usize+(t.tries>=10) as usize+(t.tries>=50) as usize]+=1;
        }
    }
}
impl Shadow {
    pub(super) fn reopen(&mut self,g:usize) {
        if let Some(t)=&mut self.along {t.m.reset(g);}
    }
}

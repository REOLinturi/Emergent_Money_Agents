//! A trade has one active owner and one currently passive counterparty.
//! A counter lives only while initialized for this adjacent group. Its stock
//! and reciprocal contact are authoritative until the immutable receipts
//! have been published. No task holds more than one mutex at any time.
use super::{ArrayView2, BasketCandidate, Stock};
use std::sync::{Mutex, MutexGuard, TryLockError};
use std::time::Instant;

#[derive(Default)]
pub(super) struct Counter {
    epoch: usize,
    ids: Vec<i32>,
    touched: u128,
    written:u128,
    activity: Vec<f32>,
    stock: Vec<f64>,
    last: usize,
}

#[derive(Default)]
pub(super) struct Stats {
    pub dispatch: usize,
    pub reads:Vec<(usize,i32,u128)>,
    pub locks: u64,
    pub contended: u64,
    pub waited_ns: u64,
    pub stale_stock: u64,
    pub stale_link: u64,
    pub shared: u64,
    pub revised: u64,
    pub checked: Vec<usize>,
}

pub(super) fn acquire<'a>(lock:&'a Mutex<Counter>, stat:&mut Stats) -> MutexGuard<'a,Counter> {
    stat.locks+=1;
    match lock.try_lock() {
        Ok(b)=>b,
        Err(TryLockError::WouldBlock)=>{
            stat.contended+=1;
            let now=Instant::now();
            let b=lock.lock().expect("counterparty");
            stat.waited_ns+=now.elapsed().as_nanos() as u64;
            b
        }
        Err(TryLockError::Poisoned(_))=>panic!("poisoned counterparty"),
    }
}

impl Counter {
    pub fn open<S:Stock>(&mut self, epoch:usize, peer:usize, actor:usize, stat:&mut Stats,
        stock:ArrayView2<'_,S>, contacts:ArrayView2<'_,i32>, activity:ArrayView2<'_,f32>) {
        if self.epoch!=epoch {
            self.epoch=epoch;
            self.touched=0;
            self.written=0;
            self.ids.clear();
            self.activity.clear();
            self.stock.clear();
            self.ids.extend(contacts.row(peer).iter().copied());
            self.activity.extend(activity.row(peer).iter().copied());
            self.stock.extend(stock.row(peer).iter().map(|q|q.wide()));
            stat.checked.push(peer);
        } else if self.last!=actor {
            stat.shared+=1;
        }
        self.last=actor;
    }
    pub fn has_original(&self,a:usize,old:i32)->bool {
        old>=0 && self.ids[old as usize]==a as i32 && self.touched&(1<<old)==0
    }
    pub fn invalid(&self,epoch:usize,a:usize,back:i32,goods:u128)->bool {
        self.epoch==epoch && ((self.written&goods)!=0 ||
            (back>=0 && !self.has_original(a,back)))
    }
    pub fn balance(&self,x:usize)->f64 {self.stock[x]}
    pub fn accept(&mut self,x:usize,y:usize,delivered:f64,received:f64) {
        self.written|=(1u128<<x)|(1u128<<y);
        self.stock[x]-=delivered;
        self.stock[y]+=received;
    }
    pub fn answer(&mut self,a:usize,back:i32)->usize {
        if back<0 {
            debug_assert!(!self.ids.contains(&(a as i32)));
            return super::relations::UNKNOWN;
        }
        let s=back as usize;
        assert_eq!(self.ids[s],a as i32);
        self.activity[s]+=1.;
        s
    }
    pub fn visit(&mut self,a:usize,initial:f32,trade:bool)->usize {
        let slot=self.ids.iter().position(|&id|id==a as i32).unwrap_or_else(||{
            let s=self.ids.iter().position(|&id|id<0).unwrap_or_else(||{
                let mut best=0;
                for i in 1..self.ids.len() {
                    if self.activity[i]<self.activity[best] {best=i;}
                }
                best
            });
            self.ids[s]=a as i32;
            self.touched |= 1<<s;
            self.activity[s]=initial;
            s
        });
        if trade {self.activity[slot]+=1.;}
        slot
    }
    pub fn check<S:Stock>(&self,p:usize,stock:ArrayView2<'_,S>,
                           ids:ArrayView2<'_,i32>,activity:ArrayView2<'_,f32>) {
        assert!(self.stock.iter().copied().eq(stock.row(p).iter().map(|q|q.wide())),"settlement {p}");
        assert!(self.ids.iter().eq(ids.row(p).iter()),"contact {p}");
        assert!(self.activity.iter().eq(activity.row(p).iter()),"activity {p}");
    }
}

#[derive(Copy,Clone)]
pub(super) enum Receipt {
    Introduce {peer:usize,slot:usize},
    Trade {pick:BasketCandidate,stage:i32,slot:usize,q:f64,rate:f64,incoming:f64,outgoing:f64},
}

// Only direct actor-actor dependencies rule out simultaneous turns. The
// scheduler also includes the two possible directed new contacts. It never
// passes another household's contacts or its ranking into an agent's decision.
pub(super) fn prefix(first:usize, width:usize, ids:ArrayView2<'_,i32>,seed:u64,cycle:usize)->Vec<i32> {
    let n=ids.nrows();
    let mut random=Vec::with_capacity(width);
    let mut reserved=0u128;
    for a in first..(first+width).min(n) {
        if reserved&(1<<(a-first))!=0 {break;}
        let extra=super::sample_new_friend_internal(a,n,ids.ncols(),seed,cycle,17,ids);
        let mut stop=false;
        for &peer in ids.row(a).iter().chain(std::iter::once(&extra)) {
            if peer<first as i32 || peer>=(first+width) as i32 {continue;}
            if peer<a as i32 {stop=true;break;}
            assert_ne!(peer,a as i32);
            reserved|=1<<(peer as usize-first);
        }
        if stop {break;}
        random.push(extra);
    }
    random
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;
    #[test]
    fn scarcity_and_reentry_are_dyadic() {
        let ids=array![[1,2],[0,2],[0,1]];
        let activity=array![[1.,2.],[1.,2.],[1.,1.]];
        let money=array![[10f64,0.],[8.,0.],[4.,0.]];
        let mut b=Counter::default();
        let mut stats=Stats::default();
        b.open(1,2,0,&mut stats,money.view(),ids.view(),activity.view());
        assert_eq!(b.visit(0,2.,true),0);
        b.accept(0,1,3.,2.);
        b.open(1,2,1,&mut stats,money.view(),ids.view(),activity.view());
        // A write invalidates only actual reads, in this group.
        assert!(!b.invalid(2,1,1,1));
        assert!(b.invalid(1,1,1,1));
        assert!(b.invalid(1,1,1,2));
        assert!(!b.invalid(1,1,1,4));
        assert_eq!(b.balance(0),1.);
        assert_eq!(b.balance(1),2.);
        assert_eq!(stats.shared,1);
        assert!(b.has_original(1,1));
        assert_eq!(b.visit(3,2.,false),1);
        assert!(!b.has_original(1,1));
        assert!(b.invalid(1,1,1,4));
        b.visit(1,2.,true);
        assert!(!b.has_original(1,1));
        b.open(2,2,0,&mut stats,money.view(),ids.view(),activity.view());
        assert_eq!(b.balance(0),4.);
        assert_eq!(stats.checked,vec![2,2]);
    }
    #[test]
    fn no_active_target_including_a_new_contact() {
        let ids=array![[3,4],[4,5],[5,0],[1,2],[1,2],[3,4]];
        for seed in 0..50 {
            for first in 0..6 {
                let peers=prefix(first,6,ids.view(),seed,7);
                assert!(!peers.is_empty());
                let active=first..first+peers.len();
                for a in active.clone() {
                    for &p in ids.row(a).iter().chain(std::iter::once(&peers[a-first])) {
                        assert!(!active.contains(&(p as usize)));
                    }
                }
            }
        }
    }
}

// Advance at most the next 64 unclosed owners in priority order. When
// testing a candidate use *all* earlier unclosed owners in the window,
// including those left waiting. Never inspect prices, stock or outcomes.
pub(super) struct Day {
    pub ids:Vec<usize>,
    pub rank:Vec<usize>,
}

impl Day {
    pub fn new(n:usize, seed:u64, period:usize, shuffle:bool)->Self {
        let mut ids:Vec<_>=(0..n).collect();
        if shuffle {
            draw_lots(&mut ids,seed^0x2def_f38c_6d13_0aa1,period,n);
        }
        let mut rank=vec![0;n];
        for (i,&id) in ids.iter().enumerate(){rank[id]=i;}
        Self{ids,rank}
    }
}

pub(super) fn ready(first:usize, width:usize, closed:&[bool],day:&Day,
                    ids:ArrayView2<'_,i32>,seed:u64,cycle:usize)->(Vec<usize>,Vec<i32>) {
    let n=ids.nrows();
    let mut random=Vec::with_capacity(width);
    let mut owners=Vec::with_capacity(width);
    let mut reserved=0u64;
    let end=(first+64).min(n);
    for pos in first..end {
        let a=day.ids[pos];
        if closed[a] {continue;}
        let extra=super::sample_new_friend_internal(a,n,ids.ncols(),seed,cycle,17,ids);
        let mut stop=reserved&(1u64<<(pos-first))!=0;
        for &peer in ids.row(a).iter().chain(std::iter::once(&extra)) {
            if peer<0 {continue;}
            let p=peer as usize;
            let position=day.rank[p];
            if position<first || position>=end {continue;}
            if position<pos && !closed[p] {stop=true;}
            assert_ne!(p,a);
            reserved|=1u64<<(position-first);
        }
        if stop {continue;}
        owners.push(a);
        random.push(extra);
        if owners.len()==width {break;}
    }
    assert_eq!(owners[0],day.ids[first]);
    (owners,random)
}

#[test]
fn ready_never_jumps_a_partner() {
    use ndarray::Array2;
    let n=157;
    let ids=Array2::from_shape_fn((n,7),|(a,b)|((a+1+b*23)%n) as i32);
    let mut done=vec![false;n];
    let mut first=0;
    while first<n {
        let day=Day::new(n,5,8,false);
        let (owners,fresh)=ready(first,12,&done,&day,ids.view(),5,8);
        for (&a,&extra) in owners.iter().zip(&fresh) {
            assert!(!done[a] && a-first<64);
            for &p in ids.row(a).iter().chain(std::iter::once(&extra)) {
                if p>=0 {
                    assert_eq!((p as usize)<a,done[p as usize]);
                    assert!(!owners.contains(&(p as usize)));
                }
            }
            for b in first..a {
                if done[b] {continue;}
                assert!(!ids.row(b).iter().any(|&p|p==a as i32));
                assert_ne!(super::sample_new_friend_internal(b,n,7,5,8,17,ids.view()),a as i32);
            }
        }
        for a in owners {done[a]=true;}
        while first<n && done[first] {first+=1;}
    }
}

pub(super) fn draw_lots(rows:&mut [usize],seed:u64,period:usize,first:usize) {
    // Separate stream for turn-taking. Roles, skills and price order do not
    // enter this permutation. Rejection sampling for non-power-of-two sizes.
    let mut stream=seed^0xadca_562c_1e9c_11da;
    stream=stream.wrapping_add((period as u64).wrapping_mul(0xd1b5_4a32_d192_ed03));
    stream^=(first as u64).wrapping_mul(0xa788_7a29_ded9_5f4b);
    for upper in (2..=rows.len()).rev() {
        let n=upper as u64;
        let cut=n.wrapping_neg()%n;
        let mut draw=super::splitmix64_next(&mut stream);
        while draw<cut {draw=super::splitmix64_next(&mut stream);}
        rows.swap(upper-1,(draw%n) as usize);
    }
}

#[test]
fn separate_draw_preserves_every_turn() {
    for width in [1,2,3,7,32,63,64] {
        let original:Vec<_>=(0..width).collect();
        let mut sample=vec![0;width];
        for i in 0..512 {
            let mut a=original.clone();
            let mut b=original.clone();
            draw_lots(&mut a,u64::MAX,i,usize::MAX);
            draw_lots(&mut b,u64::MAX,i,usize::MAX);
            assert_eq!(a,b);
            sample[a[0]]+=1;
            a.sort();
            assert_eq!(a,original);
        }
        assert!(sample.iter().all(|&x|x>0));
    }
}

#[test]
fn daily_schedule_preserves_ties_and_all_direct_dependencies() {
    use ndarray::Array2;
    let n=257;
    let ids=Array2::from_shape_fn((n,7),|(a,b)|((a+1+b*23)%n) as i32);
    for seed in 0..5 {
        let d=Day::new(n,seed,19,true);
        assert!(d.ids.iter().enumerate().any(|(i,&a)|a!=i));
        let mut done=vec![false;n];
        let mut first=0;
        while first<n {
            let (owners,fresh)=ready(first,16,&done,&d,ids.view(),seed,19);
            for (&a,&extra) in owners.iter().zip(&fresh) {
                let rank=d.rank[a];
                assert!(d.ids[rank]==a && !done[a] && rank-first<64);
                for &p in ids.row(a).iter().chain(std::iter::once(&extra)) {
                    if p>=0 {
                        assert_eq!(d.rank[p as usize]<rank,done[p as usize]);
                        assert!(!owners.contains(&(p as usize)));
                    }
                }
                for &b in &d.ids[first..rank] {
                    if done[b] {continue;}
                    assert!(!ids.row(b).iter().any(|&p|p==a as i32));
                    assert_ne!(super::sample_new_friend_internal(b,n,7,seed,19,17,ids.view()),a as i32);
                }
            }
            for a in owners {done[a]=true;}
            while first<n && done[d.ids[first]] {first+=1;}
        }
        assert!(done.iter().all(|x|*x));
    }
}

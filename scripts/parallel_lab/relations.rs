//! Separate outgoing address books from the right to answer a customer.
//! This is an experimental model change. No graph statistic is an input.
use super::*;

pub(super) const UNKNOWN: usize = usize::MAX;

#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) enum Rule { Reference, Visits, Own, Both }

impl Rule {
    pub fn from_env() -> PyResult<Self> {
        match std::env::var("EM_LAB_RELATIONS").as_deref() {
            Err(std::env::VarError::NotPresent)=>Ok(Self::Reference),
            Ok("visits")=>Ok(Self::Visits),
            Ok("own")=>Ok(Self::Own),
            Ok("both")=>Ok(Self::Both),
            _=>Err(PyValueError::new_err("Unknown address book treatment")),
        }
    }
}

pub(super) struct Preferences {
    rule: Rule,
    width: usize,
    score: Vec<f64>,
    callers: Vec<Vec<(i32,f64)>>,
    // inbound with no slot, known inbound, added random, added caller,
    // removed live tie, caller displacing an occupied slot, total caller candidates.
    total: [u64;7],
}

fn reconsider(ids:&[i32],score:&[f64],observed:&[(i32,f64)],random:i32,
              stream:&mut u64)->Option<(usize,i32,f64)> {
    // All slots participate. At most one is reinvested each day. Fill a
    // vacant slot first. Resolve ties without a permanent agent/slot priority.
    let slot=ids.iter().position(|&id|id<0).unwrap_or_else(|| {
        let mut pick=0;
        let mut count=1;
        for i in 1..ids.len(){
            if score[i]<score[pick] {pick=i;count=1;}
            else if score[i]==score[pick] {
                count+=1;
                if splitmix64_next(stream)%count==0 {pick=i;}
            }
        }
        pick
    });
    let threshold=if ids[slot]<0 {0.} else {score[slot]};
    let mut best=None;
    let mut best_value=threshold;
    let mut ties=0;
    for &(p,value) in observed {
        if value>best_value {
            best=Some(p);
            best_value=value;
            ties=1;
        } else if ties>0 && value==best_value {
            ties+=1;
            if splitmix64_next(stream)%ties==0 {best=Some(p);}
        }
    }
    if let Some(p)=best {Some((slot,p,best_value))}
    else if random>=0 {Some((slot,random,0.))}
    else {None}
}

impl Preferences {
    pub fn begin(rule:Rule,engine:&Bound<'_,PyAny>,n:usize,k:usize,
                 discount:f64,cycle:usize)->PyResult<Self> {
        let size=if rule==Rule::Reference {0} else {n*k};
        let score=if matches!(rule,Rule::Own|Rule::Both) && engine.hasattr("_desk_scores")? {
            let when:usize=engine.getattr("_desk_day")?.extract()?;
            let old_mode:String=engine.getattr("_desk_mode")?.extract()?;
            let old:PyReadonlyArray1<'_,f64>=engine.getattr("_desk_scores")?.extract()?;
            if old.as_slice()?.len()!=size || when+1!=cycle || old_mode!=format!("{rule:?}") {
                return Err(PyValueError::new_err("Discontinuous contact memory"));
            }
            old.as_slice()?.iter().map(|&x|x*discount).collect()
        } else {
            if size!=0 && !engine.hasattr("_allow_cold_book")? {
                return Err(PyValueError::new_err("Explicit start required for temporary address books"));
            }
            vec![0.;size]
        };
        Ok(Self{rule,width:k,score,callers:if rule==Rule::Both {vec![vec![];n]} else {vec![]},
                total:[0;7]})
    }

    pub fn traded(&mut self,a:usize,p:usize,slot:usize,reverse:usize,own:f64,other:f64) {
        if reverse==UNKNOWN {self.total[0]+=1;} else {self.total[1]+=1;}
        if self.rule==Rule::Visits {return;}
        self.score[a*self.width+slot]+=own;
        if self.rule!=Rule::Both {return;}
        if reverse!=UNKNOWN {self.score[p*self.width+reverse]+=other;return;}
        // Only a personally experienced, completed trade can put a
        // new customer into consideration. No incoming proposal list.
        let row=&mut self.callers[p];
        if let Some(pair)=row.iter_mut().find(|pair|pair.0==a as i32){
            pair.1+=other;
        } else {
            row.push((a as i32,other));
            self.total[6]+=1;
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn next_day(mut self,engine:&Bound<'_,PyAny>,seed:u64,cycle:usize,
                    initial:f32,activity:f32,visits:&mut ArrayViewMut2<'_,f32>,
                    ids:&mut ArrayViewMut2<'_,i32>,bought:&mut ArrayViewMut3<'_,f32>,
                    sold:&mut ArrayViewMut3<'_,f32>,tx:&mut ArrayViewMut3<'_,f32>)->PyResult<()> {
        engine.setattr("_desk_mode",format!("{:?}",self.rule))?;
        if self.rule==Rule::Reference {return Ok(());}
        let n=ids.nrows();
        let k=self.width;
        for a in 0..n {
            let random=sample_new_friend_internal(a,n,k,seed,cycle,17,ids.view());
            let mut rng=seed ^ (a as u64).wrapping_mul(0x9e3779b97f4a7c15) ^
                        (cycle as u64).wrapping_mul(0xdb4f0b9175ae2165);
            let row=&mut self.score[a*k..a*k+k];
            if self.rule==Rule::Visits {
                for (v,&count) in row.iter_mut().zip(visits.row(a)) {*v=count as f64;}
            }
            let candidates=if self.rule==Rule::Both {self.callers[a].as_slice()} else {&[]};
            let choice=reconsider(ids.row(a).as_slice().unwrap(),row,candidates,random,&mut rng);
            let Some((s,new,credit))=choice else {continue;};
            assert!(new>=0 && new as usize!=a && !ids.row(a).as_slice().unwrap().contains(&new));
            if credit>0. {
                self.total[3]+=1;
                if ids[[a,s]]>=0 {self.total[5]+=1;}
            } else {self.total[2]+=1;}
            if ids[[a,s]]>=0 && row[s]>0. {self.total[4]+=1;}
            row[s]=credit;
            ids[[a,s]]=new;
            visits[[a,s]]=activity;
            for g in 0..bought.shape()[2] {
                bought[[a,s,g]]=0.;
                sold[[a,s,g]]=0.;
                tx[[a,s,g]]=initial;
            }
        }
        if matches!(self.rule,Rule::Own|Rule::Both) {
            engine.setattr("_desk_scores",self.score.into_pyarray_bound(engine.py()))?;
            engine.setattr("_desk_day",cycle)?;
            if engine.hasattr("_allow_cold_book")? {engine.delattr("_allow_cold_book")?;}
        }
        engine.setattr("_desk_revisions",self.total.to_vec())?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_a_better_personally_served_customer_wins() {
        let mut rng=53;
        assert_eq!(reconsider(&[1,2],&[3.,8.],&[(3,2.),(4,3.)],5,&mut rng),Some((0,5,0.)));
        assert_eq!(reconsider(&[1,2],&[3.,8.],&[(3,4.),(4,3.)],5,&mut rng),Some((0,3,4.)));
        assert_eq!(reconsider(&[1,-1],&[3.,0.],&[(3,0.)],5,&mut rng),Some((1,5,0.)));
        assert_eq!(reconsider(&[1,2],&[3.,8.],&[],-1,&mut rng),None);
    }
    #[test]
    fn uninvited_visitors_cannot_write_into_their_hosts_contacts() {
        for rule in [Rule::Visits,Rule::Own,Rule::Both] {
            let mut p=Preferences{rule,width:2,score:vec![0.;6],callers:vec![vec![];3],total:[0;7]};
            p.traded(0,1,1,UNKNOWN,3.,7.);
            p.traded(0,1,1,UNKNOWN,2.,4.);
            p.traded(2,1,0,1,1.,1.);
            assert_eq!(p.score[1],if rule!=Rule::Visits {5.} else {0.});
            assert_eq!(p.score[2],0.);
            assert_eq!(p.score[3],if rule==Rule::Both {1.} else {0.});
            if rule==Rule::Both {assert_eq!(p.callers[1],vec![(0,11.)]);}
            else {assert!(p.callers[1].is_empty());}
        }
    }
}

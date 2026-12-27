//! Capture inventory session openings, never their decisions. Offline CUDA
//! reconstruction must bootstrap prices, choose and settle on its own.
use super::{effective_need_value,Stock,TradeTerms,ArrayView1,ArrayView2,ArrayView3};
use numpy::IntoPyArray;
use pyo3::{exceptions::PyValueError,prelude::*};

pub(super) struct Sample {
    population:usize, count:usize, n:usize,
    ids:Vec<i32>, open:Vec<f32>, stock:Vec<f64>,
}

impl Sample {
    pub fn capture(population:usize,n:usize,k:usize,terms:TradeTerms<'_>)->PyResult<Option<Self>> {
        let Ok(value)=std::env::var("EM_LAB_TURNS") else {return Ok(None);};
        let count:usize=value.parse().ok().filter(|v| (1..=1024).contains(v))
            .ok_or_else(||PyValueError::new_err("Use 1..1024 opening samples"))?;
        if n>128 || k>128 || terms.familiarity.is_some() || terms.standards.iter().any(|&v|v!=0.) {
            return Err(PyValueError::new_err("Need direct unmodified terms"));
        }
        let count=count.min(population);
        Ok(Some(Self {population,count,n, ids:Vec::with_capacity(count),
            open:Vec::with_capacity(count*(9*n+k*(1+8*n))),stock:Vec::with_capacity(count*(k+1)*n)}))
    }
    #[allow(clippy::too_many_arguments)]
    pub fn push<S:Stock>(&mut self,a:usize,contacts:&[i32],back:&[i32],stock:ArrayView2<'_,S>,
        role:ArrayView2<'_,i32>,limit:ArrayView2<'_,f32>,bid:ArrayView2<'_,f32>,ask:ArrayView2<'_,f32>,
        base:ArrayView2<'_,f32>,elastic:ArrayView1<'_,f32>,level:ArrayView1<'_,f32>,initial:f32,
        clarity:ArrayView3<'_,f32>,sold:ArrayView3<'_,f32>,sales:ArrayView2<'_,f32>,
        buys:ArrayView2<'_,f32>,inflow:ArrayView2<'_,f32>,production:ArrayView2<'_,f32>) {
        if self.ids.len()==self.count || a<self.ids.len()*self.population/self.count {return;}
        self.ids.push(a as i32);
        let n=self.n;
        for (i,p) in std::iter::once(a as i32).chain(contacts.iter().copied()).enumerate() {
            if i>0 {self.open.push(p as f32);}
            if p<0 {
                self.open.resize(self.open.len()+8*n,0.);
                self.stock.resize(self.stock.len()+n,0.);
                continue;
            }
            let p=p as usize;
            if i>0 {
                assert!(p!=a && !contacts[..i-1].contains(&(p as i32)));
            }
            self.stock.extend(stock.row(p).iter().map(|q|q.wide()));
            self.open.extend((0..n).map(|g|effective_need_value(base,elastic,level,p,g)));
            self.open.extend(bid.row(p).iter().copied());
            self.open.extend(ask.row(p).iter().copied());
            self.open.extend(role.row(p).iter().map(|&x|x as f32));
            self.open.extend(limit.row(p).iter().copied());
            if i==0 {
                self.open.extend(sales.row(p).iter().copied());
                self.open.extend(buys.row(p).iter().copied());
                self.open.extend(inflow.row(p).iter().copied());
                self.open.extend(production.row(p).iter().copied());
            } else {
                let s=i-1;
                self.open.extend((0..n).map(|g|clarity[[a,s,g]]));
                self.open.extend((0..n).map(|g|if back[s]<0 {initial}
                    else {clarity[[p,back[s] as usize,g]]}));
                self.open.extend((0..n).map(|g|sold[[a,s,g]]));
            }
        }
    }
    pub fn publish(self,engine:&Bound<'_,PyAny>)->PyResult<()> {
        if self.ids.len()!=self.count {return Err(PyValueError::new_err("Incomplete capture"));}
        let py=engine.py();
        engine.setattr("_desk_openings",(self.ids.into_pyarray_bound(py),
            self.open.into_pyarray_bound(py),self.stock.into_pyarray_bound(py)))
    }
}

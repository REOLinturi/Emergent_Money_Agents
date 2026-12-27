// Diagnostic read and write footprints along the true serial path. Invalidations
// are measured, not enforced: the diagnostic never steers economic decisions.
#[derive(Clone,Copy,Default)]
struct Last {
    write: usize,
    link: usize,
    gate: usize,
}

#[derive(Default)]
pub(super) struct Dependencies {
    stages: Vec<[u32;9]>,
    last: Vec<Last>,
    goods: usize,
    touched: Vec<usize>,
    gates: Vec<super::availability::Gates>,
    changes: Vec<(usize,usize,usize)>,
}

impl Dependencies {
    pub(super) fn start(&mut self, n:usize, g:usize, status:&[super::availability::Gates]) {
        if std::env::var_os("EM_LAB_DEPENDENCIES").is_none() { return; }
        self.stages.resize(n,[0;9]);
        self.last.resize(n,Last::default());
        self.goods = g;
        self.touched = vec![0;n*g];
        self.gates = status.to_vec();
    }

    // Timestamps are one-based; 0 means no earlier writer. Never let a
    // later write of the same turn shadow a preceding writer within the turn.
    pub(super) fn enter(&mut self,a:usize,contacts:ndarray::ArrayView1<'_,i32>) {
        if self.last.is_empty() {return;}
        let entry = &mut self.stages[a];
        entry[0] = self.last[a].write as u32;
        for &peer in contacts {
            if peer<0 { continue; }
            let p = peer as usize;
            let l = self.last[p];
            entry[1] = entry[1].max(l.write as u32);
            entry[2] = entry[2].max(if p<a {p as u32 + 1} else {0});
            entry[3] = entry[3].max(l.link as u32);
            entry[4] = entry[4].max(l.gate as u32);
        }
    }

    pub(super) fn attempt(&mut self,a:usize,p:usize,x:usize,y:usize) {
        if self.last.is_empty() {return;}
        let entry = &mut self.stages[a];
        entry[5] = entry[5].max(self.touched[p*self.goods+x] as u32)
            .max(self.touched[p*self.goods+y] as u32);
        entry[6] += 1;
    }

    pub(super) fn traded(&mut self,a:usize,p:usize,x:usize,y:usize,
                         gates:super::availability::Gates,new_link:bool) {
        if self.last.is_empty() {return;}
        self.stages[a][7] += 1;
        self.last[p].write = a+1;
        if new_link { self.last[p].link=a+1; }
        if self.gates[p]!=gates {
            self.last[p].gate = a+1;
            self.gates[p] = gates;
        }
        self.changes.push((p,x,y));
    }

    pub(super) fn random_link(&mut self, a:usize, peer:i32) {
        if !self.last.is_empty() && peer>=0 {
            self.last[peer as usize].write = a+1;
            self.last[peer as usize].link = a+1;
            self.stages[a][8] += 1;
        }
    }

    pub(super) fn close(&mut self,a:usize) {
        if self.last.is_empty() {return;}
        self.last[a].write=a+1;
        for (p,x,y) in self.changes.drain(..) {
            self.touched[p*self.goods+x]=a+1;
            self.touched[p*self.goods+y]=a+1;
        }
    }

    pub(super) fn export(self,engine:&pyo3::Bound<'_,pyo3::PyAny>) -> pyo3::PyResult<()> {
        use numpy::IntoPyArray;
        use pyo3::types::PyAnyMethods;
        if !self.last.is_empty() {
            let words: Vec<u32> = self.stages.into_iter().flatten().collect();
            engine.setattr("_parallel_deps",words.into_pyarray_bound(engine.py()))?;
        }
        Ok(())
    }
}

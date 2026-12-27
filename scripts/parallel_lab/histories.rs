//! Group only private history updates with no intervening users. No economic events
//! are moved across each other; even the random contact insertion is a barrier.
use super::*;

pub(super) struct Pending {
    pub(super) first: usize,
    limit: usize,
    evening: bool,
    serial: bool,
    frozen: bool,
    graphics: Option<PyObject>,
    scratch: Vec<f64>,
    pub(super) tally: [u64; 8],
}

impl Pending {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn configure(
        py: Python<'_>,
        mode: &str,
        compatible: bool,
        cache: Option<&super::signals::Signals>,
        n: usize,
        k: usize,
        initial: f64,
        history: i32,
        discount: f32,
        strength: f64,
    ) -> PyResult<Self> {
        let cache = cache.filter(|_| compatible).ok_or_else(|| {
            PyValueError::new_err(
                "Owner history requires ordered, contiguous, live recent-count observations",
            )
        })?;
        let evening = std::env::var_os("EM_LAB_EVENING").is_some();
        let serial = mode == "serial";
        let limit = std::env::var("EM_LAB_LIMIT")
            .unwrap_or_else(|_| if evening { "1024".into() } else { "32".into() })
            .parse::<usize>()
            .ok()
            .filter(|n| (1..=if evening { 2048 } else { 128 }).contains(n))
            .ok_or_else(|| PyValueError::new_err("Invalid delay bound"))?;
        let frozen = std::env::var_os("EM_LAB_NEWS").is_some();
        let graphics = match mode {
            "cpu" | "serial" => None,
            "cuda" | "owner" => Some(
                py.import_bound("scripts.parallel_lab.history")?
                    .call_method1(
                        "begin",
                        (
                            n,
                            k,
                            limit,
                            initial,
                            history.max(1) as f64,
                            discount,
                            strength,
                            cache.scale.clone().into_pyarray_bound(py),
                            cache.table.clone().into_pyarray_bound(py),
                            frozen,
                        ),
                    )?
                    .unbind(),
            ),
            _ => return Err(PyValueError::new_err("History requires cpu, cuda or owner")),
        };
        let mut tally = [0u64; 8];
        if graphics.is_some() {
            tally[6] = ((cache.table.len() + cache.scale.len()) * 8) as u64;
        }
        Ok(Self {
            first: 0,
            evening,
            serial,
            frozen,
            limit,
            graphics,
            scratch: vec![0.; n * limit],
            tally,
        })
    }

    pub(super) fn stop(&self, population: usize) -> usize {
        (self.first + self.limit).min(population)
    }

    pub(super) fn set_params(
        &mut self,
        py: Python<'_>,
        mut data: Vec<f64>,
        cache: &signals::Signals,
        rates: &[f32],
        targets: &[f32],
        fallback: f64,
    ) -> PyResult<()> {
        let n = cache.scale.len();
        data.extend_from_slice(&cache.scale);
        data.extend((0..n).map(|g| vector_value_or_default(rates, g, fallback).clamp(0., 1.)));
        data.extend((0..n).map(|g| vector_value_or_default(targets, g, 1.).max(0.)));
        self.tally[6] += (data.len() * 8) as u64;
        self.graphics
            .as_ref()
            .unwrap()
            .bind(py)
            .call_method1("learn", (data.into_pyarray_bound(py),))?;
        Ok(())
    }

    pub(super) fn update<'py>(
        &mut self,
        py: Python<'py>,
        end: usize,
        values: &[f64],
    ) -> PyResult<numpy::PyReadonlyArray1<'py, f64>> {
        let g = self.graphics.as_ref().unwrap().bind(py);
        let count = end - self.first;
        assert!(count > 0 && count <= self.limit);
        {
            let buffer = g.getattr("local")?;
            let mut array: numpy::PyReadwriteArray1<'_, f64> = buffer.extract()?;
            array.as_slice_mut()?[..values.len()].copy_from_slice(values);
        }
        let call = g.call_method1("compute", (count,))?;
        self.tally[6] += (values.len() * 8) as u64;
        self.tally[7] += (values.len() * 8) as u64;
        call.extract()
    }

    pub(super) fn before(
        &mut self,
        a: usize,
        contacts: ArrayView2<'_, i32>,
        window: bool,
        seed: u64,
        cycle: usize,
    ) -> bool {
        if self.first == a {
            return false;
        }
        if window || a - self.first >= self.limit {
            self.tally[3] += 1;
            return true;
        }
        if contacts
            .row(a)
            .iter()
            .any(|&p| p >= 0 && (self.first..a).contains(&(p as usize)))
        {
            self.tally[4] += 1;
            return true;
        }
        let p = super::sample_new_friend_internal(
            a,
            contacts.nrows(),
            contacts.ncols(),
            seed,
            cycle,
            17,
            contacts,
        );
        if p >= 0 && (self.first..a).contains(&(p as usize)) {
            self.tally[5] += 1;
            return true;
        }
        false
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn flush(
        &mut self,
        py: Python<'_>,
        end: usize,
        cache: &mut super::signals::Signals,
        initial: f64,
        history: i32,
        discount: f32,
        strength: f64,
        contacts: ArrayView2<'_, i32>,
        talent: ArrayView2<'_, f32>,
        mut activity: ArrayViewMut2<'_, f32>,
        mut bought: ArrayViewMut3<'_, f32>,
        mut sold: ArrayViewMut3<'_, f32>,
        mut quotes: ArrayViewMut3<'_, f32>,
        mut exp: ArrayViewMut2<'_, f32>,
        mut sales: ArrayViewMut2<'_, f32>,
        mut breadth: ArrayViewMut2<'_, f32>,
    ) -> PyResult<()> {
        let start = self.first;
        if start == end {
            return Ok(());
        }
        let count = end - start;
        assert!(count <= self.limit);
        self.tally[0] += 1;
        self.tally[1] += count as u64;
        self.tally[2] = self.tally[2].max(count as u64);
        let n = talent.ncols();
        let k = contacts.ncols();
        let ng = n * k;
        let obs = start * ng..end * ng;
        let peer = start * k..end * k;
        let cell = start * n..end * n;
        let ids = &contacts.as_slice().unwrap()[peer.clone()];
        let skill = &talent.as_slice().unwrap()[cell.clone()];
        let activity = &mut activity.as_slice_mut().unwrap()[peer];
        let bought = &mut bought.as_slice_mut().unwrap()[obs.clone()];
        let sold = &mut sold.as_slice_mut().unwrap()[obs.clone()];
        let quotes = &mut quotes.as_slice_mut().unwrap()[obs];
        let exp = &mut exp.as_slice_mut().unwrap()[cell.clone()];
        let sales = &mut sales.as_slice_mut().unwrap()[cell.clone()];
        let breadth = &mut breadth.as_slice_mut().unwrap()[cell.clone()];
        // Older members may have read younger members' pre-turn data. The
        // converse forces a flush unless learning happens after trading
        // and every reader explicitly uses the previous contact report.
        for (i, row) in ids.chunks_exact(k).enumerate() {
            assert!(row.iter().all(|&p| p < 0
                || (p as usize) < contacts.nrows() && (self.evening || !(start..start + i).contains(&(p as usize)))));
        }
        if let Some(job) = self.graphics.as_ref() {
            let job = job.bind(py);
            {
                let wire = job.getattr("inputs")?;
                let mut wire: numpy::PyReadwriteArray1<'_, f32> = wire.extract()?;
                let data = wire.as_slice_mut()?;
                let mut off = ids.len();
                // Id fits exactly in f32: -1 is the empty-slot marker.
                assert!(contacts.nrows() < 1 << 24);
                for (d, &id) in data.iter_mut().zip(ids) {
                    *d = id as f32;
                }
                for field in [skill, &*activity, &*bought, &*sold] {
                    data[off..off + field.len()].copy_from_slice(field);
                    off += field.len();
                }
                self.tally[6] += (off * 4) as u64;
            }
            let out = job.call_method1("run", (start, count))?;
            let wire: numpy::PyReadonlyArray1<'_, f32> = out.extract()?;
            let data = wire.as_slice()?;
            let mut off = 0;
            for field in [activity, bought, sold, quotes, exp, sales, breadth] {
                let size = field.len();
                field.copy_from_slice(&data[off..off + size]);
                off += size;
            }
            assert_eq!(off, data.len());
            self.tally[7] += (off * 4) as u64;
        } else {
            let table = &cache.table;
            let scale = &cache.scale;
            let rows = &mut self.scratch[..n * count];
            if self.serial {
                for i in 0..count {
                    let block = |m| i*m..(i+1)*m;
                    close(table, scale, &mut rows[block(n)], initial, history.max(1) as f64,
                        discount, strength, &ids[block(k)], &skill[block(n)], &mut activity[block(k)],
                        &mut bought[block(ng)], &mut sold[block(ng)], &mut quotes[block(ng)],
                        &mut exp[block(n)], &mut sales[block(n)], &mut breadth[block(n)]);
                }
            } else {
            let work = (
                activity.par_chunks_mut(k),
                bought.par_chunks_mut(ng),
                sold.par_chunks_mut(ng),
                quotes.par_chunks_mut(ng),
                exp.par_chunks_mut(n),
                sales.par_chunks_mut(n),
                breadth.par_chunks_mut(n),
                rows.par_chunks_mut(n),
            );
            work.into_par_iter()
                .enumerate()
                .for_each(|(i, (a, b, s, q, e, v, f, out))| {
                    close(
                        table,
                        scale,
                        out,
                        initial,
                        history.max(1) as f64,
                        discount,
                        strength,
                        &ids[i * k..(i + 1) * k],
                        &skill[i * n..(i + 1) * n],
                        a,
                        b,
                        s,
                        q,
                        e,
                        v,
                        f,
                    );
                });
            }
            if !self.frozen {
                cache.table[cell].copy_from_slice(rows);
            }
        }
        self.first = end;
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn close(
    table: &[f64],
    scale: &[f64],
    out: &mut [f64],
    initial: f64,
    product_scale: f64,
    discount: f32,
    strength: f64,
    contacts: &[i32],
    talent: &[f32],
    activity: &mut [f32],
    bought: &mut [f32],
    sold: &mut [f32],
    transparency: &mut [f32],
    experience: &mut [f32],
    sales: &mut [f32],
    breadth: &mut [f32],
) {
    let n = scale.len();
    experience.fill(0.);
    sales.fill(0.);
    breadth.fill(0.);
    let mut known = 0;
    for (slot, &id) in contacts.iter().enumerate() {
        let tx = activity[slot] as f64;
        let mut familiar = initial;
        if tx > 0. {
            familiar += ((1. - familiar) * 0.7) * (tx / (tx + n as f64));
        }
        activity[slot] *= discount;
        let start = n * slot;
        let purchases = &mut bought[start..start + n];
        let deliveries = &mut sold[start..start + n];
        let target = &mut transparency[start..start + n];
        let peer = if id >= 0 {
            known += 1;
            Some(&table[n * id as usize..][..n])
        } else {
            None
        };
        for g in 0..n {
            let count = (purchases[g] + deliveries[g]) as f64;
            let mut value = familiar
                + ((1. - familiar) * 0.7) * (count / (count + product_scale).max(EPSILON as f64));
            if let Some(row) = peer {
                value += ((1. - value) * strength) * row[g];
            }
            if talent[g] > 0. {
                value += (1. - value) * 0.5;
            }
            target[g] = value.min(1.) as f32;
        }
        if peer.is_some() {
            for g in 0..n {
                purchases[g] *= discount;
                deliveries[g] *= discount;
                experience[g] += purchases[g] + deliveries[g];
                sales[g] += deliveries[g];
                breadth[g] += (deliveries[g] > EPSILON) as u8 as f32;
            }
        } else {
            for g in 0..n {
                purchases[g] *= discount;
                deliveries[g] *= discount;
            }
        }
    }

    for g in 0..n {
        breadth[g] /= known.max(1) as f32;
        out[g] = endogenous_standardization_signal(
            experience[g] as f64,
            sales[g] as f64,
            breadth[g] as f64,
            scale[g],
        );
    }
}

// Take disjoint rows from the one authoritative column store. No copy of
// the population, no shared writer, and no need to hand a foreign owner's
// information to the job that closes this account.
pub(super) fn select<'a,T>(mut rows:&'a mut [T],stride:usize,owners:&[usize])->Vec<&'a mut [T]> {
    let mut previous=0;
    owners.iter().map(|&a| {
        assert!(a>=previous && stride>0);
        let tail=std::mem::take(&mut rows);
        let offset=(a-previous)*stride;
        let (used,next)=tail.split_at_mut(offset+stride);
        rows=next;
        previous=a+1;
        &mut used[offset..]
    }).collect()
}

#[allow(clippy::too_many_arguments)]
pub(super) fn finish_group(
    owners:&[usize], cache:&mut super::signals::Signals, initial:f64, history:i32, discount:f32, strength:f64,
    contacts:ArrayView2<'_,i32>, talent:ArrayView2<'_,f32>, mut activity:ArrayViewMut2<'_,f32>,
    mut bought:ArrayViewMut3<'_,f32>, mut sold:ArrayViewMut3<'_,f32>, mut quotes:ArrayViewMut3<'_,f32>,
    mut exp:ArrayViewMut2<'_,f32>, mut sales:ArrayViewMut2<'_,f32>, mut breadth:ArrayViewMut2<'_,f32>,
    scratch:&mut Vec<f64>,
) {
    let n=talent.ncols();
    let k=contacts.ncols();
    let slice=|a:usize| a*n..(a+1)*n;
    scratch.resize(n*owners.len(),0.);
    let table=&cache.table;
    let scale=&cache.scale;
    let slices=(
        owners.par_iter(),
        select(activity.as_slice_mut().unwrap(),k,owners).into_par_iter(),
        select(bought.as_slice_mut().unwrap(),k*n,owners).into_par_iter(),
        select(sold.as_slice_mut().unwrap(),k*n,owners).into_par_iter(),
        select(quotes.as_slice_mut().unwrap(),k*n,owners).into_par_iter(),
        select(exp.as_slice_mut().unwrap(),n,owners).into_par_iter(),
        select(sales.as_slice_mut().unwrap(),n,owners).into_par_iter(),
        select(breadth.as_slice_mut().unwrap(),n,owners).into_par_iter(),
        scratch.par_chunks_exact_mut(n),
    );
    // The scheduler has excluded direct relationships in both directions.
    // These simultaneous reports therefore cannot depend on one another.
    slices.into_par_iter().for_each(|(&a,act,buy,sell,quote,experience,income,reach,out)| {
        let c=contacts.row(a);
        debug_assert!(c.iter().all(|&p|p<0 || owners.binary_search(&(p as usize)).is_err()));
        close(table,scale,out,initial,history.max(1) as f64,discount,strength,
            c.as_slice().unwrap(),talent.row(a).as_slice().unwrap(),act,buy,sell,quote,experience,income,reach);
    });
    for (&a,row) in owners.iter().zip(scratch.chunks_exact(n)) {
        cache.table[slice(a)].copy_from_slice(row);
    }
}

#[cfg(test)]
mod partitions {
    use super::*;
    #[test]
    fn individual_accounts_do_not_alias() {
        let mut a=[2;40];
        {
            let pages=select(&mut a,4,&[0,2,6,9]);
            for (i,r) in pages.into_iter().enumerate(){r.fill(i+10);}
        }
        assert_eq!(a,[10,2,11,2,2,2,12,2,2,13].map(|v|[v;4]).concat()[..]);
    }
    #[test]
    #[should_panic]
    fn reject_repeated_owner() {let mut a=[2;6];select(&mut a,2,&[1,1]);}
}

//! Private per-agent accounting. The recipient stock, gate, role, prices,
//! activity and links are always live. Price/statistic *increments* owned
//! only by the recipient can instead be applied as a FIFO before it acts.
use super::*;

pub(super) struct Credit {
    pub x: u16,
    pub y: u16,
    pub out: f64,
    pub incoming: f64,
    pub sales: f64,
    pub buy: f64,
    pub include: bool,
}

#[derive(Default)]
pub(super) struct Ledger {
    cells: Vec<Cell>,
    n:usize,
    due: Vec<u64>,
    pub rows: Vec<Vec<Credit>>,
    pub parallel: bool,
    pub front: u64,
    pub back: u64,
}

pub(super) struct Page<'a> {
    pub recent_sales: &'a mut [f32],
    pub recent_purchases: &'a mut [f32],
    pub recent_inventory_inflow: &'a mut [f32],
    pub sold_this_period: &'a mut [f32],
    pub purchased_this_period: &'a mut [f32],
    pub purchase_times: &'a mut [i32],
    pub sales_times: &'a mut [i32],
    pub recent_purchase_value: &'a mut [f32],
    pub recent_sales_value: &'a mut [f32],
    pub recent_inventory_inflow_value: &'a mut [f32],
    pub sum_period_purchase_value: &'a mut [f32],
    pub sum_period_sales_value: &'a mut [f32],
}

impl Page<'_> {
    pub fn apply(self, entries:&mut Vec<Credit>) {
        for credit in entries.drain(..) {
            let x = credit.x as usize;
            let y = credit.y as usize;
            self.recent_sales[x] += credit.out as f32;
            self.sold_this_period[x] += credit.out as f32;
            self.recent_purchases[y] += credit.incoming as f32;
            self.purchased_this_period[y] += credit.incoming as f32;
            self.recent_inventory_inflow[y] += credit.incoming as f32;
            self.sales_times[x] += 1;
            self.purchase_times[y] += 1;
            let paid = credit.incoming * credit.buy;
            add_assign_like_numpy_float32(&mut self.recent_purchase_value[y],paid);
            add_assign_like_numpy_float32(&mut self.recent_inventory_inflow_value[y],paid);
            add_assign_like_numpy_float32(&mut self.recent_sales_value[x],credit.out*credit.sales);
            if credit.include {
                add_assign_like_numpy_float32(&mut self.sum_period_purchase_value[y],credit.buy);
                add_assign_like_numpy_float32(&mut self.sum_period_sales_value[x],credit.sales);
            }
        }
    }
}

impl Ledger {
    pub(super) fn configure(&mut self,population:usize,goods:usize,enabled:bool) -> PyResult<()> {
        self.parallel = match std::env::var("EM_LAB_LEDGER").as_deref() {
            Err(std::env::VarError::NotPresent)=>return Ok(()),
            Ok("packed") if enabled => {
                self.cells=vec![Cell::default();population*goods];
                self.n=goods;
                self.due=vec![0;population];
                return Ok(());
            }
            Ok("fifo")=>false,
            Ok("parallel")=>true,
            _=>return Err(PyValueError::new_err("Unknown ledger mode")),
        };
        if !enabled {return Err(PyValueError::new_err("Ledger experiment requires ordinary live turns"));}
        self.rows = (0..population).map(|_|Vec::with_capacity(64)).collect();
        Ok(())
    }
}
impl Ledger {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn finish(&mut self, g:usize,
        recent_sales: &mut ArrayViewMut2<'_, f32>,
        recent_purchases: &mut ArrayViewMut2<'_, f32>,
        recent_inventory_inflow: &mut ArrayViewMut2<'_, f32>,
        sold_this_period: &mut ArrayViewMut2<'_, f32>,
        purchased_this_period: &mut ArrayViewMut2<'_, f32>,
        purchase_times: &mut ArrayViewMut2<'_, i32>,
        sales_times: &mut ArrayViewMut2<'_, i32>,
        recent_purchase_value: &mut ArrayViewMut2<'_, f32>,
        recent_sales_value: &mut ArrayViewMut2<'_, f32>,
        recent_inventory_inflow_value: &mut ArrayViewMut2<'_, f32>,
        sum_period_purchase_value: &mut ArrayViewMut2<'_, f32>,
        sum_period_sales_value: &mut ArrayViewMut2<'_, f32>,
    ) {
        let count = self.rows.len();
        if count==0 {return;}
        self.back = self.rows.iter().map(|v| v.len() as u64).sum();
        if self.parallel {
            self.rows.par_iter_mut()
            .zip(recent_sales.as_slice_mut().expect("standard order").par_chunks_mut(g))
            .zip(recent_purchases.as_slice_mut().expect("standard order").par_chunks_mut(g))
            .zip(recent_inventory_inflow.as_slice_mut().expect("standard order").par_chunks_mut(g))
            .zip(sold_this_period.as_slice_mut().expect("standard order").par_chunks_mut(g))
            .zip(purchased_this_period.as_slice_mut().expect("standard order").par_chunks_mut(g))
            .zip(purchase_times.as_slice_mut().expect("standard order").par_chunks_mut(g))
            .zip(sales_times.as_slice_mut().expect("standard order").par_chunks_mut(g))
            .zip(recent_purchase_value.as_slice_mut().expect("standard order").par_chunks_mut(g))
            .zip(recent_sales_value.as_slice_mut().expect("standard order").par_chunks_mut(g))
            .zip(recent_inventory_inflow_value.as_slice_mut().expect("standard order").par_chunks_mut(g))
            .zip(sum_period_purchase_value.as_slice_mut().expect("standard order").par_chunks_mut(g))
            .zip(sum_period_sales_value.as_slice_mut().expect("standard order").par_chunks_mut(g))
            .for_each(|((((((((((((entries,recent_sales),recent_purchases),recent_inventory_inflow),sold_this_period),purchased_this_period),purchase_times),sales_times),recent_purchase_value),recent_sales_value),recent_inventory_inflow_value),sum_period_purchase_value),sum_period_sales_value)| {
                Page {
                    recent_sales,
                    recent_purchases,
                    recent_inventory_inflow,
                    sold_this_period,
                    purchased_this_period,
                    purchase_times,
                    sales_times,
                    recent_purchase_value,
                    recent_sales_value,
                    recent_inventory_inflow_value,
                    sum_period_purchase_value,
                    sum_period_sales_value,
                }.apply(entries);
            });
        } else {
            for (a,row) in self.rows.iter_mut().enumerate() {
                if row.is_empty() {continue;}
                Page {
                    recent_sales: recent_sales.row_mut(a).as_slice_mut().unwrap(),
                    recent_purchases: recent_purchases.row_mut(a).as_slice_mut().unwrap(),
                    recent_inventory_inflow: recent_inventory_inflow.row_mut(a).as_slice_mut().unwrap(),
                    sold_this_period: sold_this_period.row_mut(a).as_slice_mut().unwrap(),
                    purchased_this_period: purchased_this_period.row_mut(a).as_slice_mut().unwrap(),
                    purchase_times: purchase_times.row_mut(a).as_slice_mut().unwrap(),
                    sales_times: sales_times.row_mut(a).as_slice_mut().unwrap(),
                    recent_purchase_value: recent_purchase_value.row_mut(a).as_slice_mut().unwrap(),
                    recent_sales_value: recent_sales_value.row_mut(a).as_slice_mut().unwrap(),
                    recent_inventory_inflow_value: recent_inventory_inflow_value.row_mut(a).as_slice_mut().unwrap(),
                    sum_period_purchase_value: sum_period_purchase_value.row_mut(a).as_slice_mut().unwrap(),
                    sum_period_sales_value: sum_period_sales_value.row_mut(a).as_slice_mut().unwrap(),
                }.apply(row);
            }
        }
    }
}
// Locality experiment, not an aggregation: individual additions still
// round in their original order. Only private price/turnover histories.
#[derive(Clone,Copy,Default)]
#[repr(C,align(64))]
struct Cell {
    recent_sales: f32,
    recent_purchases: f32,
    recent_inventory_inflow: f32,
    sold_this_period: f32,
    purchased_this_period: f32,
    purchase_times: i32,
    sales_times: i32,
    recent_purchase_value: f32,
    recent_sales_value: f32,
    recent_inventory_inflow_value: f32,
    sum_period_purchase_value: f32,
    sum_period_sales_value: f32,
}

impl Page<'_> {
    fn store(&self, out: &mut [Cell]) {
        for (g,c) in out.iter_mut().enumerate() {
            c.recent_sales = self.recent_sales[g];
            c.recent_purchases = self.recent_purchases[g];
            c.recent_inventory_inflow = self.recent_inventory_inflow[g];
            c.sold_this_period = self.sold_this_period[g];
            c.purchased_this_period = self.purchased_this_period[g];
            c.purchase_times = self.purchase_times[g];
            c.sales_times = self.sales_times[g];
            c.recent_purchase_value = self.recent_purchase_value[g];
            c.recent_sales_value = self.recent_sales_value[g];
            c.recent_inventory_inflow_value = self.recent_inventory_inflow_value[g];
            c.sum_period_purchase_value = self.sum_period_purchase_value[g];
            c.sum_period_sales_value = self.sum_period_sales_value[g];
        }
    }

    fn load(&mut self, data:&[Cell]) {
        for (g,c) in data.iter().enumerate() {
            self.recent_sales[g] = c.recent_sales;
            self.recent_purchases[g] = c.recent_purchases;
            self.recent_inventory_inflow[g] = c.recent_inventory_inflow;
            self.sold_this_period[g] = c.sold_this_period;
            self.purchased_this_period[g] = c.purchased_this_period;
            self.purchase_times[g] = c.purchase_times;
            self.sales_times[g] = c.sales_times;
            self.recent_purchase_value[g] = c.recent_purchase_value;
            self.recent_sales_value[g] = c.recent_sales_value;
            self.recent_inventory_inflow_value[g] = c.recent_inventory_inflow_value;
            self.sum_period_purchase_value[g] = c.sum_period_purchase_value;
            self.sum_period_sales_value[g] = c.sum_period_sales_value;
        }
    }
}

impl Ledger {
    pub(super) fn post(&mut self, p:usize, credit:Credit) {
        if self.cells.is_empty() {
            self.rows[p].push(credit);
            return;
        }
        let current=&mut self.cells[p*self.n..][..self.n];
        let x=credit.x as usize;
        let y=credit.y as usize;
        current[x].recent_sales += credit.out as f32;
        current[y].recent_purchases += credit.incoming as f32;
        current[y].recent_inventory_inflow += credit.incoming as f32;
        current[x].sold_this_period += credit.out as f32;
        current[y].purchased_this_period += credit.incoming as f32;
        current[y].purchase_times += 1;
        current[x].sales_times += 1;
        current[y].recent_purchase_value += (credit.incoming * credit.buy) as f32;
        current[x].recent_sales_value += (credit.out * credit.sales) as f32;
        current[y].recent_inventory_inflow_value += (credit.incoming * credit.buy) as f32;
        if credit.include {
            current[y].sum_period_purchase_value += credit.buy as f32;
            current[x].sum_period_sales_value += credit.sales as f32;
        }
        self.due[p]+=1;
    }

    pub(super) fn packed(&self)->bool { !self.cells.is_empty() }

    pub(super) fn around(&mut self,p:usize,mut page:Page<'_>,publish:bool) {
        let row=&mut self.cells[p*self.n..][..self.n];
        if publish { page.store(row); }
        else if self.due[p]!=0 {
            self.front+=self.due[p];
            self.due[p]=0;
            page.load(row);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn copy_pages(&mut self,publish:bool,
        recent_sales:&mut ArrayViewMut2<'_, f32>,
        recent_purchases:&mut ArrayViewMut2<'_, f32>,
        recent_inventory_inflow:&mut ArrayViewMut2<'_, f32>,
        sold_this_period:&mut ArrayViewMut2<'_, f32>,
        purchased_this_period:&mut ArrayViewMut2<'_, f32>,
        purchase_times:&mut ArrayViewMut2<'_, i32>,
        sales_times:&mut ArrayViewMut2<'_, i32>,
        recent_purchase_value:&mut ArrayViewMut2<'_, f32>,
        recent_sales_value:&mut ArrayViewMut2<'_, f32>,
        recent_inventory_inflow_value:&mut ArrayViewMut2<'_, f32>,
        sum_period_purchase_value:&mut ArrayViewMut2<'_, f32>,
        sum_period_sales_value:&mut ArrayViewMut2<'_, f32>,
    ) {
        let g=self.n;
        if !self.packed() {return;}
        if !publish { self.back=self.due.iter().sum(); }
        self.cells.par_chunks_mut(g)
            .zip(recent_sales.as_slice_mut().expect("standard order").par_chunks_mut(g))
            .zip(recent_purchases.as_slice_mut().expect("standard order").par_chunks_mut(g))
            .zip(recent_inventory_inflow.as_slice_mut().expect("standard order").par_chunks_mut(g))
            .zip(sold_this_period.as_slice_mut().expect("standard order").par_chunks_mut(g))
            .zip(purchased_this_period.as_slice_mut().expect("standard order").par_chunks_mut(g))
            .zip(purchase_times.as_slice_mut().expect("standard order").par_chunks_mut(g))
            .zip(sales_times.as_slice_mut().expect("standard order").par_chunks_mut(g))
            .zip(recent_purchase_value.as_slice_mut().expect("standard order").par_chunks_mut(g))
            .zip(recent_sales_value.as_slice_mut().expect("standard order").par_chunks_mut(g))
            .zip(recent_inventory_inflow_value.as_slice_mut().expect("standard order").par_chunks_mut(g))
            .zip(sum_period_purchase_value.as_slice_mut().expect("standard order").par_chunks_mut(g))
            .zip(sum_period_sales_value.as_slice_mut().expect("standard order").par_chunks_mut(g))
            .for_each(|((((((((((((row,recent_sales),recent_purchases),recent_inventory_inflow),sold_this_period),purchased_this_period),purchase_times),sales_times),recent_purchase_value),recent_sales_value),recent_inventory_inflow_value),sum_period_purchase_value),sum_period_sales_value)| {
                let mut page=Page {
                    recent_sales,
                    recent_purchases,
                    recent_inventory_inflow,
                    sold_this_period,
                    purchased_this_period,
                    purchase_times,
                    sales_times,
                    recent_purchase_value,
                    recent_sales_value,
                    recent_inventory_inflow_value,
                    sum_period_purchase_value,
                    sum_period_sales_value,
                };
                if publish {page.store(row);} else {page.load(row);}
            });
    }
}

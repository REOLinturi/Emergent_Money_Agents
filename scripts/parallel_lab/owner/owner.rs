//! Offline per-owner boundary snapshots. Not linked into -Ordered or -Control.
use super::*;

const FIELDS: usize = 41;

struct Rows {
    values: Vec<f64>,
    activity: Vec<f32>,
    bought: Vec<f32>,
    sold: Vec<f32>,
}

impl Rows {
    fn new(n: usize, g: usize, k: usize) -> Self {
        Self {
            values: Vec::with_capacity(n * g * FIELDS),
            activity: Vec::with_capacity(n * k),
            bought: Vec::with_capacity(n * k * g),
            sold: Vec::with_capacity(n * k * g),
        }
    }

    fn send(self, engine: &Bound<'_, PyAny>, key: &str) -> PyResult<()> {
        let py = engine.py();
        engine.setattr(
            key,
            (
                self.values.into_pyarray_bound(py),
                self.activity.into_pyarray_bound(py),
                self.bought.into_pyarray_bound(py),
                self.sold.into_pyarray_bound(py),
            ),
        )
    }
}

pub(super) struct Capture {
    n: usize,
    g: usize,
    k: usize,
    cfg: Vec<f64>,
    original: Vec<f64>,
    before: Rows,
    after: Rows,
    original_loss: Vec<f32>,
    pub(super) seconds: f64,
    pub(super) contacts: Vec<i32>,
    pub(super) links: Vec<i32>,
    pub(super) quotes: Vec<f32>,
    pub(super) loss: Vec<f32>,
}

impl Capture {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        n: usize,
        g: usize,
        k: usize,
        cache: &signals::Signals,
        loss: ArrayView1<'_, f32>,
        rates: &[f32],
        targets: &[f32],
        fallback: f64,
        mut cfg: Vec<f64>,
    ) -> PyResult<Self> {
        if n > 10000 || g > 128 || k > 128 || n * g * k > 100_000_000 {
            return Err(PyValueError::new_err(
                "Owner replay exceeds the capture memory limit",
            ));
        }
        cfg.extend_from_slice(&cache.scale);
        cfg.extend((0..g).map(|i| vector_value_or_default(rates, i, fallback).clamp(0., 1.)));
        cfg.extend((0..g).map(|i| vector_value_or_default(targets, i, 1.).max(0.)));
        Ok(Self {
            n,
            g,
            k,
            cfg,
            original: cache.table.clone(),
            original_loss: loss.to_vec(),
            before: Rows::new(n, g, k),
            after: Rows::new(n, g, k),
            seconds: 0.,
            contacts: Vec::with_capacity(n * k),
            links: Vec::with_capacity(n),
            quotes: Vec::with_capacity(n * k * g),
            loss: Vec::with_capacity(n),
        })
    }

    pub(super) fn boundary(
        &mut self,
        after: bool,
        actor: usize,
        activity: ArrayView1<'_, f32>,
        bought: ArrayView2<'_, f32>,
        sold: ArrayView2<'_, f32>,
        cells: impl Fn(usize) -> [f64; FIELDS],
    ) -> PyResult<()> {
        let row = if after {
            &mut self.after
        } else {
            &mut self.before
        };
        if row.values.len() != actor * self.g * FIELDS {
            return Err(PyValueError::new_err(
                "Only consecutive owner turns are supported",
            ));
        }
        row.activity.extend_from_slice(
            activity
                .as_slice()
                .ok_or_else(|| PyValueError::new_err("Non-contiguous activity"))?,
        );
        row.bought.extend_from_slice(
            bought
                .as_slice()
                .ok_or_else(|| PyValueError::new_err("Non-contiguous purchases"))?,
        );
        row.sold.extend_from_slice(
            sold.as_slice()
                .ok_or_else(|| PyValueError::new_err("Non-contiguous sales"))?,
        );
        for g in 0..self.g {
            row.values.extend_from_slice(&cells(g));
        }
        Ok(())
    }

    pub(super) fn finish(
        self,
        engine: &Bound<'_, PyAny>,
        cache: &signals::Signals,
        loss: ArrayView1<'_, f32>,
    ) -> PyResult<()> {
        if self.contacts.len() != self.n * self.k
            || self.links.len() != self.n
            || self.loss.len() != self.n
            || self.after.values.len() != self.n * self.g * FIELDS
        {
            return Err(PyValueError::new_err("Incomplete capture"));
        }
        let py = engine.py();
        self.before.send(engine, "_owner_before")?;
        self.after.send(engine, "_owner_after")?;
        engine.setattr(
            "_owner_common",
            (
                self.cfg.into_pyarray_bound(py),
                self.contacts.into_pyarray_bound(py),
                self.links.into_pyarray_bound(py),
                self.original.into_pyarray_bound(py),
                cache.table.clone().into_pyarray_bound(py),
                self.quotes.into_pyarray_bound(py),
                self.loss.into_pyarray_bound(py),
                self.original_loss.into_pyarray_bound(py),
                loss.to_vec().into_pyarray_bound(py),
                self.seconds,
            ),
        )
    }
}

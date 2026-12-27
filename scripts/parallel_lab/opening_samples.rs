// Sample real first inventory searches. This is diagnostic only: no offers
// are injected and nothing is sent to another agent.
pub(super) struct Panels {
    pub data: Vec<u32>,
    pub keys: Vec<u64>,
    samples: usize,
    population: usize,
    count: usize,
}

impl Panels {
    pub(super) fn new(population: usize) -> pyo3::PyResult<Option<Self>> {
        let Some(n) = std::env::var_os("EM_LAB_CAPTURE") else { return Ok(None); };
        let samples = n.to_string_lossy().parse::<usize>().ok().filter(|v| *v > 0 && *v <= 2048)
            .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("EM_LAB_CAPTURE must be 1..2048"))?;
        Ok(Some(Self { data: vec![], keys: vec![], samples: samples.min(population), population, count: 0 }))
    }

    fn mask(&mut self, value: u128) {
        for j in 0..4 {
            self.data.push((value >> (32*j)) as u32);
        }
    }

    pub(super) fn collect(&mut self, actor: usize, m: &Market) {
        if self.count >= self.samples || actor < self.count*self.population/self.samples { return; }
        let mut active = 0u128;
        for (x,r) in m.rows.iter().enumerate() {
            if !r.filled { continue; }
            active |= 1 << x;
            // Keep every positive score, not just the winner. Code is
            // [float bits:32, unused:8, need:8, slot:8, offer:8].
            let keys = r.heap.as_ref().map(|h| h.as_slice()).unwrap_or(&r.candidates);
            self.keys.extend(keys.iter().map(|&k|
                (k & 0xffff_ffff_0000_0000) | ((x as u64) << 16) | (!k & 0xffff)));
        }
        self.data.extend([actor as u32, self.keys.len() as u32]);
        self.mask(active);
        self.mask(m.own);
        for (&s,&a) in m.supply_by_slot.iter().zip(&m.accept) {
            self.mask(s);
            self.mask(a);
        }
        self.data.extend_from_slice(&m.inputs);
        self.count += 1;
    }
}

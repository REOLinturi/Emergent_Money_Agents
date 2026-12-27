// Finite lead over the serial world: neither a plan nor a reservation. The
// window is discarded at each cycle boundary. Only price keys may survive.
use rayon::prelude::*;
use pyo3::prelude::*;
enum Pending {
    Cpu(std::sync::mpsc::Receiver<Vec<Market>>),
    Gpu(Vec<Market>,PyObject),
}

#[derive(Default)]
pub(super) struct Window {
    pub(super) shadow:Shadow,
    pub(super) drafting: bool,
    pub(super) shopping: bool,
    pub(super) changed:u128,
    pub(super) follow:bool,
    pub(super) bound:bool,
    pub(super) counts:[u64;12],
    replay:Option<Draft>,
    pub(super) precise:bool,
    pub(super) observe_ahead:bool,
    pub(super) prepare_both:bool,
    joined:bool,
    pub(super) stamps:Vec<usize>,
    pub(super) local_changes:u128,
    pub(super) verify: bool,
    pub(super) indexed: bool,
    width: usize,
    captured: usize,
    epoch: usize,
    pending: Option<Pending>,
    overlap: bool,
    first: usize,
    prepared: Vec<Option<Market>>,
    device: bool,
    table: bool,
    sparse: bool,
    fused:bool,
    resident:bool,
    pub(super) initial_book:Option<PyObject>,
    direct_default:u32,
    pub(super) snapshot_writes:Vec<u128>,
    original_ids:Vec<i32>,
    pub(super) reset_stats:[u64;5],
    pub(super) transfer:[u64;3],
    quotes_only: bool,
    signs: bool,
    defer: bool,
    joint: bool,
    heads: usize,
    directory: Option<PyObject>,
    published: usize,
    pub(super) tally: [u64;10],
}

impl Window {
    pub(super) fn requested(kernel: Kernel) -> PyResult<Self> {
        let Some(w) = std::env::var_os("EM_LAB_WIDTH") else { return Ok(Self::default()); };
        let width = w.to_string_lossy().parse::<usize>().ok().filter(|v| *v <= 128 && *v > 0)
            .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("EM_LAB_WIDTH must be 1..128"))?;
        let device = match std::env::var("EM_LAB_DEVICE").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("cpu") => false,
            Ok("cuda") => true,
            _ => return Err(pyo3::exceptions::PyValueError::new_err("Expected cpu or cuda")),
        };
        if !kernel.enabled() {
            return Err(pyo3::exceptions::PyValueError::new_err("Select an opening kernel first"));
        }
        let heads = std::env::var("EM_LAB_HEADS").unwrap_or_else(|_|"0".into())
            .parse::<usize>().ok().filter(|&v| v<=32 && (device || v==0))
            .ok_or_else(||pyo3::exceptions::PyValueError::new_err("EM_LAB_HEADS must be 0..32 (CUDA)"))?;
        let signs=std::env::var_os("EM_LAB_SIGNS").is_some();
        if signs && ((!device && std::env::var_os("EM_LAB_QUOTES").is_some()) || heads!=0 || (!device && std::env::var_os("EM_LAB_TABLE").is_some())) {
            return Err(pyo3::exceptions::PyValueError::new_err("signs requires a plain CPU or GPU window"));
        }
        let both=std::env::var_os("EM_LAB_BOTH").is_some();
        if both && !signs {
            return Err(pyo3::exceptions::PyValueError::new_err("both requires signs"));
        }
        let drafting=std::env::var_os("EM_LAB_DRAFT").is_some();
        if drafting && (device || std::env::var_os("EM_LAB_PIPE").is_some() || !signs || !both || ["INDEX","LINEAR","OBS","PRECISE"].iter()
                .any(|k|std::env::var_os(format!("EM_LAB_{k}")).is_none()) ||
                std::env::var_os("EM_LAB_LEDGER").is_some()) {
            return Err(pyo3::exceptions::PyValueError::new_err("draft requires CPU, signs, both, index, linear, obs, precise, no ledger"));
        }
        let follow=std::env::var_os("EM_LAB_FOLLOW").is_some();
        if follow && !drafting {
            return Err(pyo3::exceptions::PyValueError::new_err("follow requires draft"));
        }
        let bound=std::env::var_os("EM_LAB_BOUND").is_some();
        if bound && !follow {
            return Err(pyo3::exceptions::PyValueError::new_err("bound requires follow"));
        }
        let shopping=std::env::var_os("EM_LAB_SHOPPING").is_some();
        if shopping && !bound {
            return Err(pyo3::exceptions::PyValueError::new_err("shopping requires a checked full draft"));
        }
        let sparse=std::env::var_os("EM_LAB_SPARSE").is_some();
        if sparse && (!device || !signs || std::env::var_os("EM_LAB_TABLE").is_none()) {
            return Err(pyo3::exceptions::PyValueError::new_err("sparse requires CUDA signs and table"));
        }
        let fused=std::env::var_os("EM_LAB_FUSED").is_some();
        let resident=std::env::var_os("EM_LAB_RESIDENT").is_some();
        if (fused && !sparse) || (resident && !fused) {
            return Err(pyo3::exceptions::PyValueError::new_err("fused requires sparse, resident requires fused"));
        }
        let joined=std::env::var_os("EM_LAB_JOINED").is_some();
        if joined && (!both || drafting || std::env::var_os("EM_LAB_LINEAR").is_none()
            || device && (!fused || resident)) {
            return Err(pyo3::exceptions::PyValueError::new_err("joined requires linear, signs, both; fused non-resident on CUDA"));
        }
        Ok(Self {width,device,heads,signs,drafting,shopping,follow,bound,sparse,fused,resident,joined,
            precise:std::env::var_os("EM_LAB_PRECISE").is_some(),
            observe_ahead:std::env::var_os("EM_LAB_OBS").is_some(),
            prepare_both:both,
            defer:std::env::var_os("EM_LAB_DEFER").is_some() && std::env::var_os("EM_LAB_CAPTURE").is_none(),
            joint:std::env::var_os("EM_LAB_JOINT").is_some(),
            indexed:std::env::var_os("EM_LAB_INDEX").is_some(),quotes_only:!device && std::env::var_os("EM_LAB_QUOTES").is_some(),
            table:device && std::env::var_os("EM_LAB_TABLE").is_some(),
            overlap:std::env::var_os("EM_LAB_PIPE").is_some(),
            verify:std::env::var_os("EM_LAB_VERIFY").is_some(),..Default::default()})
    }

    pub(super) fn setup_observation(&mut self,ok:bool)->PyResult<()> {
        self.shadow.start(ok && self.quotes_only && !self.overlap)
    }

    pub(super) fn touched_peer(&mut self,actor:usize,s:usize) {
        self.shadow.touch(actor-self.first,s);
    }

    pub(super) fn report_open(&mut self,actor:usize,inventory:bool,m:&Market,p:&[i32],
            best:Option<BasketCandidate>,c:&[Option<BasketCandidate>]) {
        self.shadow.inspect(actor-self.first,inventory,m,p,best,c);
    }

    pub(super) fn cycle_start(&mut self,py:Python<'_>,peers:ndarray::ArrayView2<'_,i32>,
        raw:ndarray::ArrayView3<'_,f32>,initial:f32,terms:super::TradeTerms<'_>,linear:bool)->PyResult<()> {
        if self.sparse && !linear {
            return Err(pyo3::exceptions::PyValueError::new_err("sparse requires live linear prices"));
        }
        if !self.resident {return Ok(());}
        if terms.familiarity.is_some() || terms.standards.iter().any(|&v|v!=0.) {
            return Err(pyo3::exceptions::PyValueError::new_err("resident requires unmodified direct quotes"));
        }
        // The lifetime of the borrowed engine views ends at the synchronous
        // snapshot operation. No worker holds a mutable engine pointer.
        use numpy::IntoPyArray;
        self.direct_default=initial.to_bits();
        self.snapshot_writes=vec![0;peers.nrows()];
        self.original_ids=peers.iter().copied().collect();
        self.transfer[0]+=((raw.len()+peers.len())*4) as u64;
        self.initial_book=Some(py.import_bound("scripts.parallel_lab.device")?.call_method1(
            "start_book",(peers.to_owned().into_pyarray_bound(py),raw.to_owned().into_pyarray_bound(py)))?.unbind());
        Ok(())
    }

    pub(super) fn classic_gpu(&self)->bool {self.device && !self.signs}

    pub(super) fn due(&self, actor: usize) -> bool {
        self.width != 0 && actor % self.width == 0
    }

    pub(super) fn batch<F,Q>(&mut self, py: Python<'_>, actor: usize, population: usize,
                           kernel: Kernel, predict: F, quote: Q) -> PyResult<()>
    where F: Fn(usize) -> Market + Send + Sync, Q: Fn(usize,usize)->[u32;3] + Sync {
        if self.quotes_only || (!self.device && !self.overlap && (self.joint || self.signs)) {
            let stop=(actor+self.width).min(population);
            self.first=actor;
            self.epoch=actor;
            let quotes_only=self.quotes_only;
            let cert=self.signs;
            let both=self.prepare_both;
            let joined=self.joined;
            let verify=self.verify;
            let shopping=self.shopping;
            self.prepared=(actor..stop).into_par_iter().map(|a| {
                let mut m=predict(a);
                if shopping && m.script.is_some() {
                    // A change forces a live replan, not a second speculative opening.
                } else if joined { m.certify::<true>(verify); }
                else if cert {
                    m.cpu_signs(verify);
                    if both { m.sign_open(u128::MAX >> (128-m.rows.len())); }
                }
                else if !cert && !quotes_only {m.seed(u128::MAX >> (128-m.rows.len()),kernel);}
                Some(m)
            }).collect();
            self.tally[0]+=1;
            self.tally[1]+=(stop-actor) as u64;
            return Ok(());
        }
        if self.table && actor==0 {
            self.published = 0;
        }
        if actor==0 || !self.overlap {
            self.start(py,actor,actor,population,kernel,&predict,&quote)?;
        }
        let batch = match self.pending.take().expect("expected submitted panel") {
            Pending::Cpu(rx) => rx.recv().map_err(|_|pyo3::exceptions::PyRuntimeError::new_err(
                "CPU preparation failed"))?,
            Pending::Gpu(mut panels,handle) => {
                let call = handle.bind(py).call_method0("finish")?;
                self.decode(call,&mut panels,kernel)?;
                panels
            }
        };
        self.tally[0] += 1;
        self.tally[1] += batch.len() as u64;
        self.first = actor;
        self.epoch = self.captured;
        self.prepared = batch.into_iter().map(Some).collect();
        if self.overlap && actor+self.width < population {
            self.start(py,actor,actor+self.width,population,kernel,&predict,&quote)?;
        }
        Ok(())
    }

    fn start<F,Q>(&mut self,py:Python<'_>,epoch:usize,start:usize,pop:usize,kernel:Kernel,
                predict:&F, quote:&Q) -> PyResult<()>
    where F: Fn(usize)->Market + Send + Sync, Q: Fn(usize,usize)->[u32;3] + Sync {
        self.captured=epoch;
        let stop = (start+self.width).min(pop);
        let mut batch: Vec<Market> = (start..stop).into_par_iter().map(predict).collect();
        if !self.device {
            let (tx,rx)=std::sync::mpsc::sync_channel(1);
            let cert=self.signs;
            let both=self.prepare_both;
            let joined=self.joined;
            let verify=self.verify;
            let work = move || {
                let answer = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    batch.par_iter_mut().for_each(|m| {
                        if joined {m.certify::<true>(verify);}
                        else if cert {
                            m.cpu_signs(verify);
                            if both {m.sign_open(u128::MAX >> (128-m.rows.len()));}
                        } else { m.seed(u128::MAX >> (128-m.rows.len()),kernel); }
                    });
                    batch
                }));
                if let Ok(data)=answer { let _=tx.send(data); }
            };
            if self.overlap && epoch!=start && rayon::current_thread_index().is_none() {
                rayon::spawn(work);
            } else {
                work();
            }
            self.pending = Some(Pending::Cpu(rx));
        } else {
            let g = batch[0].rows.len();
            let k = batch[0].accept.len();
            let full = 10 + k*8 + batch[0].inputs.len() - if self.table {3*g*k} else {0};
            let first=self.published;
            let update=self.directory.is_some() && self.table && self.published < epoch;
            let incremental=update && self.fused;
            if self.table && (self.directory.is_none() || update) {
                let (begin,end) = if self.directory.is_none() {(0,pop)} else {(first,epoch)};
                if !incremental {
                    let mut words = vec![0u32;(end-begin)*g*3];
                    words.par_chunks_exact_mut(g*3).enumerate().for_each(|(i,dest)| {
                        for j in 0..g { dest[3*j..3*j+3].copy_from_slice(&quote(begin+i,j)); }
                    });
                    use numpy::IntoPyArray;
                    self.directory=Some(py.import_bound("scripts.parallel_lab.device")?.call_method1(
                        "publish",(self.directory.as_ref().map(|o|o.bind(py)),begin*g*3,words.into_pyarray_bound(py)))?.unbind());
                }
                self.transfer[0]+=((end-begin)*g*3*4) as u64;
                self.published=epoch;
            }
            let need=if self.fused { batch.iter().map(|m|m.accept.iter().map(|v|v.count_ones() as usize).sum::<usize>())
                .max().unwrap_or(1).max(1).div_ceil(256)*256 } else {0usize};
            let handle = py.import_bound("scripts.parallel_lab.device")?.call_method1(
                "reserve",(g,k,batch.len(),self.table,self.heads,self.signs,batch[0].linear,self.sparse,self.resident,need,self.width,self.joined))?;
            let cap:usize=handle.getattr("capacity")?.extract()?;
            let joined=self.joined;
            let stride = if joined {10+k*12+k*g+cap} else if self.resident {10+k*8+cap} else if self.sparse {10+k*8+k*g+cap} else {full};
            self.transfer[1]+=(batch.len()*stride*4) as u64;
            self.transfer[2]+=(batch.len()*(4+8*if joined {3*cap} else if self.signs {2*cap} else if self.heads!=0 {g*self.heads} else {cap})) as u64;
            {
                let packet = handle.getattr("upload")?;
                let mut packet: numpy::PyReadwriteArray1<'_,u32> = packet.extract()?;
                let words = packet.as_slice_mut()?;
                if words.len()!=batch.len()*stride {
                    return Err(pyo3::exceptions::PyValueError::new_err("Invalid upload length"));
                }
                let table=self.table;
                let signs=self.signs;
                let sparse=self.sparse;
                let resident=self.resident;
                let initial=self.direct_default;
                let writes=&self.snapshot_writes;
                if resident {
                    for (i,m) in batch.iter().enumerate() {
                        let a=start+i;
                        for s in Bits(writes[a]) {
                            let at=3*g+s*(1+5*g);
                            let id=m.inputs[at] as i32;
                            if id<0 {continue;}
                            self.reset_stats[0]+=1;
                            let returned=self.original_ids[a*k+s]==id;
                            self.reset_stats[1]+=returned as u64;
                            let from=&m.inputs[at+1+3*g..at+1+4*g];
                            if self.verify {
                                assert!(from.iter().all(|&v|v==initial),"invalid reset: actor {a} slot {s} peer {id}");
                            }
                            if returned && self.reset_stats[1]==1 {
                                self.reset_stats[2]=a as u64;
                                self.reset_stats[3]=s as u64;
                                self.reset_stats[4]=id as u64;
                            }
                        }
                    }
                }
                words.par_chunks_exact_mut(stride).zip(batch.par_iter()).enumerate().for_each(|(i,(dest,m))| {
                    dest[0] = (start+i) as u32;
                    dest[1] = initial;
                    let mask = |dest:&mut [u32],v:u128| {
                        for i in 0..4 { dest[i]=(v >> (32*i)) as u32; }
                    };
                    mask(&mut dest[2..6],u128::MAX >> (128-g));
                    mask(&mut dest[6..10],m.own);
                    let mut offset=0u32;
                    for s in 0..k {
                        if signs {
                            dest[10+s*8]=offset;
                            if sparse {
                                let at=3*g+s*(1+5*g);
                                dest[11+s*8]=m.inputs[at];
                                if resident {dest[12+s*8]=((writes[start+i]>>s)&1) as u32;}
                                let base=10+k*8;
                                if joined { mask(&mut dest[base+s*4..],m.supply_by_slot[s]); }
                                let base=if joined {base+k*4} else {base};
                                if !resident {
                                    dest[base+s*g..base+(s+1)*g].copy_from_slice(&m.inputs[at+1+3*g..at+1+4*g]);
                                }
                                let factors=if resident {base} else {base+k*g};
                                for (j,y) in Bits(m.accept[s]).enumerate() {
                                    let col=offset as usize+j;
                                    if col>=cap {break;}
                                    dest[factors+col]=m.inputs[at+1+4*g+y];
                                }
                            }
                            offset+=m.accept[s].count_ones();
                        } else {mask(&mut dest[10+s*8..],m.supply_by_slot[s]);}
                        mask(&mut dest[14+s*8..],m.accept[s]);
                    }
                    if sparse { return; }
                    let q = &mut dest[10+k*8..];
                    if !table {
                        q.copy_from_slice(&m.inputs);
                    } else {
                        q[..3*g].copy_from_slice(&m.inputs[..3*g]);
                        for s in 0..k {
                            let old=3*g+s*(1+5*g);
                            let at=3*g+s*(1+2*g);
                            q[at]=m.inputs[old];
                            if m.linear {
                                q[at+1..at+1+2*g].copy_from_slice(&m.inputs[old+1+3*g..old+1+5*g]);
                                continue;
                            }
                            for j in 0..g {
                                q[at+1+j]=m.inputs[old+1+5*j+3];
                                q[at+1+j+g]=m.inputs[old+1+5*j+4];
                            }
                        }
                    }
                });
            }
            if incremental {
                let updates=handle.getattr("prices")?;
                let mut updates:numpy::PyReadwriteArray1<'_,u32>=updates.extract()?;
                let mut words=updates.as_slice_mut()?.chunks_exact_mut(3*g);
                for a in first..epoch {
                    let row=words.next().expect("capacity for closing prices");
                    for j in 0..g {row[3*j..3*j+3].copy_from_slice(&quote(a,j));}
                }
            }
            handle.call_method1("submit",(self.directory.as_ref().map(|o|o.bind(py)),
                first*g*3,if incremental {(epoch-first)*g*3} else {0},self.initial_book.as_ref().map(|o|o.bind(py))))?;
            self.pending=Some(Pending::Gpu(batch,handle.unbind()));
        }
        Ok(())
    }

    fn decode(&mut self,call:Bound<'_,PyAny>,batch:&mut[Market],kernel:Kernel)->PyResult<()> {
        let g=batch[0].rows.len();
        let k=batch[0].accept.len();
        let all=u128::MAX >> (128-g);
        let (sizes,keys): (numpy::PyReadonlyArray1<'_,u32>,numpy::PyReadonlyArray2<'_,u64>)
            = call.extract()?;
        let counts = sizes.as_slice()?;
        let view = keys.as_array();
        if counts.len()!=batch.len() || view.nrows()!=batch.len() {
            return Err(pyo3::exceptions::PyValueError::new_err("Mismatched device output size"));
        }
        if self.signs {
            let verify=self.verify;
            let both=self.prepare_both;
            let joined=self.joined;
            let cap = view.ncols()/if joined {3} else {2};
            let lost=batch.par_iter_mut().enumerate().map(|(i,m)| -> PyResult<u64> {
                let row=view.row(i);
                let keys=row.as_slice().unwrap();
                let count=counts[i] as usize;
                if (!joined && count!=0) || (joined && count & 0x80000000 != 0) {
                    if Signs::new(&m.accept,&keys[..2*cap]).is_some() {
                        return Err(pyo3::exceptions::PyValueError::new_err("Unexpected sign overflow"));
                    }
                    return Ok(1);
                }
                m.signs=Signs::new(&m.accept,&keys[..2*cap]);
                if m.signs.is_none() {
                    return Err(pyo3::exceptions::PyValueError::new_err("Short sign packet"));
                }
                if verify {m.verify_signs();}
                if joined && count<=cap {
                    for r in &mut m.rows {r.filled=true;}
                    for &key in &keys[2*cap..2*cap+count] {
                        let x=((key>>16)&255) as usize;
                        let s=((key>>8)&255) as usize;
                        let y=(key&255) as usize;
                        let score=f32::from_bits((key>>32) as u32);
                        if x>=g || y>=g || s>=k || x==y || !(score>0.) {
                            return Err(pyo3::exceptions::PyValueError::new_err("Malformed joined key"));
                        }
                        m.rows[x].push(s,y,score);
                    }
                    if verify {m.check_open();}
                } else if both {
                    // A capacity miss must NEVER limit the number of eligible pairs.
                    m.sign_open(all);
                }
                Ok(u64::from(joined && count>cap))
            }).try_reduce(||0u64,|a,b|Ok(a+b))?;
            self.tally[2]+=lost;
            return Ok(());
        }
        if self.heads!=0 {
            if view.ncols()!=g*self.heads {
                return Err(pyo3::exceptions::PyValueError::new_err("Invalid lead width"));
            }
            for (i,m) in batch.iter_mut().enumerate() {
                for (x,r) in m.rows.iter_mut().enumerate() {
                    r.filled = true;
                    for j in 0..self.heads {
                        let key = view[[i,x*self.heads+j]];
                        if key==0 {break;}
                        let code = !(key as u32) as usize;
                        let (s,y)=(code>>8,code&255);
                        let score = f32::from_bits((key>>32) as u32);
                        if y==x || s>=k || y>=g || !(score>0.) {
                            return Err(pyo3::exceptions::PyValueError::new_err("Malformed leading offer"));
                        }
                        r.push(s,y,score);
                        if j+1==self.heads { r.bound=key; }
                    }
                }
            }
            return Ok(());
        }
        self.tally[2] += counts.iter().filter(|&&c| c as usize>view.ncols()).count() as u64;
        batch.par_iter_mut().enumerate().try_for_each(|(i,m)| -> PyResult<()> {
            let count = counts[i] as usize;
            if count > view.ncols() {
                // Overflow is not top-k truncation: redo ALL alternatives.
                m.seed(all,kernel);
                return Ok(());
            }
            for r in &mut m.rows { r.filled = true; }
            for &key in view.row(i).iter().take(count) {
                let x = ((key>>16)&255) as usize;
                let s = ((key>>8)&255) as usize;
                let y = (key&255) as usize;
                let score = f32::from_bits((key>>32) as u32);
                if x>=g || y>=g || s>=k || x==y || !(score>0.) {
                    return Err(pyo3::exceptions::PyValueError::new_err("Malformed GPU score"));
                }
                m.rows[x].push(s,y,score);
            }
            Ok(())
        })
    }

    // Only actors in [epoch, actor) could have published changed roles,
    // bid/ask or transparency. All link changes go through ensure_friend_link:
    // an insertion resets just the overwritten slot, not the other links.
    // Validate both ends of each edge including any replaced reciprocal.
    pub(super) fn take_quotes(&mut self,actor:usize,friends:&[i32],back:&[i32],
            bids:ndarray::ArrayView1<'_,f32>,mut refresh: impl FnMut(usize,&mut Vec<u32>))
            ->Option<Vec<u32>> {
        let i = actor.checked_sub(self.first)?;
        let old = self.prepared.get_mut(i)?.as_mut()?;
        let n = old.rows.len();
        let stride = 1+5*n;
        let mut data = std::mem::take(&mut old.inputs);
        for x in 0..n { data[3*x+1] = bids[x].to_bits(); }
        let mut revised = false;
        for (s,&id) in friends.iter().enumerate() {
            let at = 3*n+s*stride;
            if id!=data[at] as i32 || (id>=0 &&
               ((self.epoch..actor).contains(&(id as usize)) || old.reciprocal[s]!=back[s])) {
                if self.shopping {old.changed |= 1<<s;}
                refresh(s,&mut data);
                // Entire old slot becomes a miss, including the runner-ups.
                if self.indexed { old.clear_offer(s); }
                if let Some(signs)=&mut old.signs { signs.accepted[s]=0; }
                old.accept[s] = 0;
                old.supply_by_slot[s] = 0;
                revised = true;
                self.tally[8] += 1;
            }
        }
        old.repriced=revised;
        self.tally[4] += revised as u64;
        Some(data)
    }

    pub(super) fn merge(&mut self, actor: usize, m: &mut Market, active: u128, kernel: Kernel) {
        if self.quotes_only { m.seed(active,kernel); return; }
        let old = actor.checked_sub(self.first).and_then(|i| self.prepared.get_mut(i))
            .and_then(Option::take);
        let Some(mut old) = old else { m.seed(active,kernel); return; };
        self.tally[3] += 1;
        if !old.inputs.is_empty() || !m.validated {
            self.tally[9] += 1;
            m.seed(active,kernel);
            return;
        }
        if self.signs {
            m.signs=old.signs.take();
            if let Some(signs)=m.signs.as_ref() {
                self.tally[5]+=signs.masks.len() as u64;
                if self.prepare_both {
                    m.merge_keys(&mut old,active,&mut self.tally,self.defer);
                } else { m.sign_open(active); }
            } else {
                m.seed(active,kernel);
            }
            return;
        }
        m.merge_keys(&mut old,active,&mut self.tally,self.defer);
    }
}

impl Market {
    // All keys depend only on immutable quotes. Keep exactly the intersection
    // of the old/new feasible sets. Enumerate the difference on the live inputs.
    fn merge_keys(&mut self, old: &mut Market, active: u128, tally: &mut [u64;10], defer:bool) {
        for x in Bits(active) {
            let r = &mut old.rows[x];
            tally[5] += r.candidates.len() as u64;
            if !defer {
                r.candidates.retain(|&key| {
                    let code = !(key as u32) as usize;
                    let (s,y) = (code >> 8,code&255);
                    (self.own & self.accept[s] & old.accept[s] & (1<<y))!=0 && self.supply_by_slot[s] & (1<<x)!=0
                });
                r.leader = r.candidates.iter().copied().max().unwrap_or(0);
            } else if old.repriced {
                // Remove every key based on an outdated price/role/link. Gate
                // changes alone cannot change a score, so first() can validate
                // them on demand. New openings are always added below.
                let before=r.candidates.len();
                r.candidates.retain(|&key| old.accept[(!(key as u32) >> 8) as usize]!=0);
                if before!=r.candidates.len() {
                    r.leader = r.candidates.iter().copied().max().unwrap_or(0);
                }
            }
            tally[6] += r.candidates.len() as u64;
            std::mem::swap(r,&mut self.rows[x]);
        }
        for s in 0..self.accept.len() {
            let sold = self.supply_by_slot[s] & active;
            let new_payments = self.own & self.accept[s];
            let common = new_payments & old.own & old.accept[s];
            for (purchases,payments) in [(sold, new_payments & !common),
                    (sold & !old.supply_by_slot[s], common)] {
                if purchases == 0 || payments == 0 { continue; }
                tally[7] += purchases.count_ones() as u64 * payments.count_ones() as u64
                    - (purchases & payments).count_ones() as u64;
                self.add_block(s,purchases,payments,false);
            }
        }
    }
}

#[cfg(test)]
mod repair_tests {
    use super::*;
    #[test]
    fn repair_after_open_and_close_on_both_sides() {
        for n in [5,30,100,128] {
            let k = 6;
            let all = u128::MAX >> (128-n);
            for mask in [all,0xdead_beef_f00d_cafe & all] {
                let mut live = lab_tests::market(n,k);
                let reference = lab_tests::market(n,k);
                let mut forecast = lab_tests::market(n,k);
                // Open and shut each side independently.
                forecast.own ^= 0x69 & all;
                for s in 0..k {
                    forecast.supply_by_slot[s] ^= (0x129u128 << s) & all;
                    forecast.accept[s] ^= (0x5u128 << s) & all;
                }
                forecast.seed(all,Kernel::Lanes);
                live.merge_keys(&mut forecast,mask,&mut [0;10],false);
                lab_tests::check(reference,live,mask);
            }
        }
    }

    #[test]
    fn refresh_publication_replacement_and_back_link_only() {
        let n = 6;
        let old_ids = [2,3,7,9,11,4,-1];
        let k = old_ids.len();
        let stride = 5*n+1;
        let mut old = lab_tests::market(n,k);
        old.reciprocal = vec![3; k];
        for (s,&id) in old_ids.iter().enumerate() { old.inputs[3*n+stride*s] = id as u32; }
        old.seed(63,Kernel::Lanes);
        let mut window = Window { first: 3, epoch: 3, prepared: vec![None,None,Some(old)],..Default::default() };
        let mut touched = Vec::new();
        let ids = [2,3,7,13,11,4,-1];
        let back = [3,3,3,-1,5,3,-1];
        let bids = ndarray::Array1::<f32>::ones(n);
        let packet = window.take_quotes(5,&ids,&back,bids.view(),|s,data| {
            touched.push(s);
            data[3*n+stride*s] = ids[s] as u32;
        }).unwrap();
        assert_eq!(touched,vec![1,3,4,5]);
        for (s,&id) in ids.iter().enumerate() { assert_eq!(packet[3*n+stride*s] as i32,id); }
        let m = window.prepared[2].as_ref().unwrap();
        assert!(m.inputs.is_empty());
        assert_eq!(m.accept[3],0);
        assert_ne!(m.accept[2],0);
    }

    #[test]
    fn hidden_runner_up_wins_after_refusal() {
        for n in [30usize,100,128] {
            for depth in [1,3,7] {
                let mut m = lab_tests::market(n,7);
                let mut oracle = lab_tests::market(n,7);
                let ids = (0..7).collect::<Vec<i32>>();
                let blocked=vec![false;n];
                let mask=u128::MAX >> (128-n);
                m.seed(mask,Kernel::Lanes);
                for x in Bits(mask) {
                    let r=&mut m.rows[x];
                    r.candidates.sort_unstable_by(|a,b| b.cmp(a));
                    if r.candidates.len()<=depth {continue;}
                    r.candidates.truncate(depth);
                    r.bound=r.candidates[depth-1];
                    let mut refused=vec![];
                    for _ in 0..depth+1 {
                        let a=oracle.first(x,&ids,&blocked,&refused).unwrap();
                        let b=m.first(x,&ids,&blocked,&refused).unwrap();
                        assert_eq!((a.order,a.score.to_bits()),(b.order,b.score.to_bits()));
                        refused.push((x,b.friend_slot as usize,b.offer_good as usize));
                    }
                    assert_eq!(m.rows[x].bound,0);
                }
            }
        }
    }
}

// Masks at capture time are only a way to initialize the transpose.
// Compare the current eligibility of *every* contact, including new ones.
impl Market {
    fn clear_offer(&mut self, s: usize) {
        let mask = !(1u128<<s);
        for x in Bits(self.supply_by_slot[s]) { self.sellers[x] &= mask; }
        for y in Bits(self.accept[s]) { self.buyers[y] &= mask; }
    }

    fn from_masks(inputs:Vec<u32>, own:u128, old:&mut Market, peers:&[i32],
                  status:&[super::availability::Gates]) -> Self {
        let n=old.rows.len();
        let mut m=Self::empty(n,peers.len(),inputs);
        std::mem::swap(&mut m.sellers,&mut old.sellers);
        std::mem::swap(&mut m.buyers,&mut old.buyers);
        m.own=own;
        for (s,&id) in peers.iter().enumerate() {
            let gate=if id<0 {Default::default()} else {status[id as usize]};
            m.supply_by_slot[s]=gate.supply;
            m.accept[s]=gate.accept;
            let bit=1u128<<s;
            for x in Bits(gate.supply^old.supply_by_slot[s]) {m.sellers[x]^=bit;}
            for y in Bits(gate.accept^old.accept[s]) {m.buyers[y]^=bit;}
        }
        m
    }
}

impl Window {
    pub(super) fn indexed_market(&mut self,actor:usize,inputs:Vec<u32>,own:u128,
                      peers:&[i32],status:&[super::availability::Gates]) -> Market {
        let old=self.prepared[actor-self.first].as_mut().expect("prepared quote");
        let m=Market::from_masks(inputs,own,old,peers,status);
        if self.verify {
            let d=Market::from_contacts(Vec::new(),own,m.rows.len(),peers,status);
            assert_eq!(m.sellers,d.sellers);
            assert_eq!(m.buyers,d.buyers);
            assert_eq!(m.accept,d.accept);
            assert_eq!(m.supply_by_slot,d.supply_by_slot);
        }
        m
    }

    pub(super) fn back(&self,actor:usize,s:usize,id:i32)->Option<i32>{
        let old=self.prepared.get(actor.checked_sub(self.first)?)?.as_ref()?;
        let n=old.rows.len();
        let fid=old.inputs.get(3*n+s*(1+5*n)).copied()? as i32;
        (fid==id).then(||old.reciprocal[s])
    }
}
#[test]
fn patch_transpose_after_multiple_changes() {
    let n=100;
    let k=7;
    let mut old = lab_tests::market(n,k);
    let peers=[1,-1,0,2,1,-1,1];
    let mut gates=[super::availability::Gates::default();3];
    for i in 0..3 {
        for j in 0..n { gates[i].set(j,(i+j)%3==0,(i+j)%5==0); }
    }
    old.clear_offer(1);
    old.accept[1]=0;
    old.supply_by_slot[1]=0;
    let current=Market::from_masks(vec![],17,&mut old,&peers,&gates);
    let fresh=Market::from_contacts(vec![],17,n,&peers,&gates);
    assert_eq!(current.sellers,fresh.sellers);
    assert_eq!(current.buyers,fresh.buyers);
}

#[test]
fn defer_gates_but_never_old_quotes() {
    for n in [7,30,65,100,128] {
        let k=7;
        let ids = (0..k as i32).collect::<Vec<_>>();
        let mut live=lab_tests::market(n,k);
        let mut reference=lab_tests::market(n,k);
        let mut forecast=lab_tests::market(n,k);
        let all=u128::MAX>>(128-n);
        forecast.own^=0x5f&all;
        for s in 0..k {
            forecast.supply_by_slot[s] ^= (0x4bu128<<s)&all;
            forecast.accept[s] ^= (0x27u128<<s)&all;
        }
        // Replace a contact, with stale high bids which must never win.
        for g in 0..n { forecast.inputs[3*n+1+5*g+1]=1.0e6f32.to_bits(); }
        forecast.seed(all,Kernel::Lanes);
        forecast.accept[0]=0;
        forecast.supply_by_slot[0]=0;
        forecast.repriced=true;
        live.merge_keys(&mut forecast,all,&mut [0;10],true);
        let mut blocked=vec![false;n];
        let mut refused=vec![];
        for z in 0..8 {
            for x in 0..n {
                let a=live.first(x,&ids,&blocked,&refused);
                let b=reference.first(x,&ids,&blocked,&refused);
                let pack=|v:Option<BasketCandidate>|v.map(|c|(c.score.to_bits(),c.order));
                assert_eq!(pack(a),pack(b));
                if z%3==1 {
                    if let Some(c)=b { refused.push((x,c.friend_slot as usize,c.offer_good as usize)); }
                }
            }
            blocked[z%n]=true;
            for m in [&mut live,&mut reference] {
                m.update((z+2)%n,z%k,z%3==0,z%2==1,z%4==0);
            }
        }
    }
}

impl Market {
    pub(super) fn set_personal(&mut self, evidence:super::Observations) {
        self.observed=Some(evidence);
    }

    pub(super) fn depends_on(&self,s:usize,y:usize)->bool {
        self.own & self.accept[s] & (1<<y) == 0
    }
}

impl Window {
    // All reads are private and non-binding. Any earlier trade writing this
    // actor's counters, or a link reassignment, forces an ordinary rescan.
    pub(super) fn prepared_evidence(&mut self,a:usize)->Option<super::Observations> {
        if !self.observe_ahead || self.stamps[a]>self.epoch {return None;}
        let m=self.prepared.get_mut(a.checked_sub(self.first)?)?.as_mut()?;
        let mut observed=m.observed.take()?;
        for g in Bits(self.local_changes) {
            observed.goods[g].dirty=true;
        }
        Some(observed)
    }
}

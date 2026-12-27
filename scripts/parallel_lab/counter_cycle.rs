{
    use counter::{Stats,Receipt};
    use rayon::prelude::*;
    use std::sync::{Mutex,atomic::{AtomicUsize,Ordering::Relaxed}};
    use ndarray::{Array1,Array2,Axis};
    let width:usize=width_raw.parse().ok().filter(|w| (1..=64).contains(w))
        .ok_or_else(||PyValueError::new_err("Expected desk width 1..64"))?;
    let serial=std::env::var_os("EM_LAB_DESKSERIAL").is_some();
    if !search_probe_stats.live || personal.as_ref().map_or(true,|m| m.surplus.previous()) ||
        !search_options.target_cache || goods<64 || local_liquidity_stock_bias<=EPSILON as f64 ||
        search_probe_stats.panels.is_some() || search_probe_stats.choices.is_some() ||
        search_probe_stats.quotes.is_some() || search_probe_stats.access.is_some() ||
        search_probe_stats.transfers.is_some() || search_probe_stats.trace.is_some() ||
        group.is_some() || std::env::var_os("EM_LAB_WIDTH").is_some() ||
        std::env::var_os("EM_LAB_LEDGER").is_some() || std::env::var_os("EM_LAB_NEWS").is_some()
    {
        return Err(PyValueError::new_err("Counter trial requires unmodified personal live baskets"));
    }
    // A repeat or a self-link would give the same physical balance two
    // different names in a shortlist. Reject rather than approximate it.
    for (a,row) in friend_id.rows().into_iter().enumerate() {
        let ids=row.as_slice().unwrap();
        if ids.iter().enumerate().any(|(s,&p)|p>=0 &&
            (p as usize==a || p as usize>=population || ids[..s].contains(&p))) {
            return Err(PyValueError::new_err("Counter trial requires unique, non-self contacts"));
        }
    }
    let trial_rule=personal.as_ref().unwrap().surplus;
    let trial_rule_c=personal.as_ref().unwrap().consumption;
    let ready=std::env::var_os("EM_LAB_READY").is_some();
    let parallel_contacts=std::env::var_os("EM_LAB_ACCOUNTS").is_some();
    let inbox=std::env::var_os("EM_LAB_INBOX").is_some();
    engine.setattr("_desk_options",(parallel_contacts,inbox))?;
    if (parallel_contacts||inbox) && (!transparency_recent_count || signals.is_none() ||
        !personal.as_ref().unwrap().probe_supported() ||
        !friend_activity.is_standard_layout() || !friend_id.is_standard_layout() ||
        !friend_purchased.is_standard_layout() || !friend_sold.is_standard_layout() ||
        !transparency.is_standard_layout() || !talent_mask.is_standard_layout() ||
        !reputation_product_experience.is_standard_layout() ||
        !reputation_seller_activity.is_standard_layout() ||
        !reputation_seller_breadth.is_standard_layout()) {
        return Err(PyValueError::new_err("Owner accounts need contiguous four-period recent observations"));
    }
    let mut reports=Vec::new();
    if inbox {
        search_probe_stats.ledger.rows=(0..population).map(|_|Vec::with_capacity(80)).collect();
        search_probe_stats.ledger.parallel=true;
    }
    let mut closed=vec![false;population];
    let trace=search_probe_stats.attempts.is_some();
    let mut deferred=if ready && trace {vec![Vec::<f64>::new();population]} else {Vec::new()};
    let mut misses=0u64;
    let mut skips=0u64;
    let contrast=std::env::var_os("EM_LAB_CONTRAST").is_some();
    let seat_probe=std::env::var_os("EM_LAB_SEATS").is_some();
    let mut seats=if seat_probe {vec![0i64;population*10]} else {vec![]};
    let draw=std::env::var_os("EM_LAB_DRAW").is_some();
    engine.setattr("_desk_draw",draw)?;
    let preflight=std::env::var_os("EM_LAB_PREFLIGHT").is_some();
    if preflight && (contrast || serial || !draw || !ready || seat_probe) {
        return Err(PyValueError::new_err("Preflight requires an isolated, randomised service order"));
    }
    let mut estimated=[0u64;7];
    let daily=std::env::var_os("EM_LAB_DAILY").is_some();
    engine.setattr("_desk_daily",daily)?;
    if daily && (!ready || contrast || seat_probe) {
        return Err(PyValueError::new_err("Day lotteries require dependency scheduling"));
    }
    let rule=relations::Rule::from_env()?;
    let directed=rule!=relations::Rule::Reference;
    if directed && (preflight || !ready || contrast || !parallel_contacts || !inbox) {
        return Err(PyValueError::new_err("Use the ready owner path for address book experiments"));
    }
    let mut directory=relations::Preferences::begin(rule,engine,population,acquaintances,activity_discount,cycle)?;
    let day=counter::Day::new(population,seed,cycle,daily);
    let mut actual_order=Vec::<i64>::new();
    let mut offsets=if trace {vec![0i64;population]} else {vec![]};
    let mut effects=Vec::<f64>::new();
    if contrast && (!serial || ready || draw) {return Err(PyValueError::new_err("Use the serial desk for order contrasts"));}
    let banks:Vec<_>=(0..population).map(|_|Mutex::new(counter::Counter::default())).collect();
    let mut first=0;
    let mut totals_by_group=[0u64;18];
    let mut by_position=vec![0u64;5*width];
    let mut worker_mask=0u128;
    while first<population {
        let (owners,random)=if ready {
            counter::ready(first,width,&closed,&day,friend_id.view(),seed,cycle)
        } else {
            let peers=counter::prefix(first,width,friend_id.view(),seed,cycle);
            ((first..first+peers.len()).collect::<Vec<_>>(),peers)
        };
        let end=first+owners.len();
        for (i,&id) in owners.iter().enumerate() {
            if day.rank[id]>first+i {skips+=1;misses+= (day.rank[id]-first-i) as u64;}
        }
        let epoch=first+1;
        let seq=AtomicUsize::new(0);
        let starts=AtomicUsize::new(0);
        let busy=AtomicUsize::new(0);
        let peak=AtomicUsize::new(0);
        let begin=Instant::now();
        if inbox {
            let ledger=&mut search_probe_stats.ledger;
            // Credits received while passive are never used before the
            // owner's next purchase. Apply them before *any* owner reads.
            for &a in &owners {
                let pending=&mut ledger.rows[a];
                ledger.front+=pending.len() as u64;
                if !pending.is_empty() {
                    receipts::Page {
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
                    }.apply(pending);
                }
            }
        }
        let gates=&search_probe_stats.availability;
        let task=|index:usize,epoch:usize,preview:bool| {
            let local=AtomicUsize::new(0);
            let seq=if preview {&local} else {&seq};
            let mut observed=[0u128;128];
            let sandbox:Vec<_>=if preview {
                (0..=acquaintances).map(|_|Mutex::new(counter::Counter::default())).collect()
            } else {Vec::new()};
            let a=owners[index];
            let other=busy.fetch_add(1,Relaxed);
            let dispatch=if seat_probe {starts.fetch_add(1,Relaxed)} else {0};
            peak.fetch_max(other+1,Relaxed);
            let worker=rayon::current_thread_index().unwrap_or(127);
            let mut stats=Stats::default();
            stats.dispatch=dispatch;
            let mut log=Vec::new();
            let mut receipts=Vec::new();
            let mut proposed=0i32;
            let mut accepted=0u64;
            let mut introduced=false;
            let mut utility=0.;
            let mut active_quantity=0.;
            let mut failures=0u64;
            let contacts=friend_id.row(a).to_vec();
            let mut back:Vec<_>=contacts.iter().map(|&id| if id<0 {-1} else {
                find_friend_slot_scan_internal(friend_id.view(),id as usize,a as i32)
            }).collect();
            let inputs=pack_linear(0,a,goods,initial_transparency,terms,role.view(),
                    purchase_price.view(),sales_price.view(),transparency.view(),&contacts,&back);
            let mut d=live_basket::Market::from_contacts(inputs,0,goods,&contacts,gates);
            d.set_linear();
            let mut fail=false;
            let mut stop=Array1::from_vec(vec![timeout[a]]);
            let mut increment=Array1::from_vec(vec![recent_needs_increment[a]]);
            let mut needs_produced=0.;
            let mut extra=0.;
            let n=goods;
            macro_rules! one {($arr:ident)=>{$arr.row(a).insert_axis(Axis(0))};}
            let base=one!(base_need);
            let eff=one!(efficiency);
            let bid=one!(purchase_price);
            let ask=one!(sales_price);
            let limits=one!(stock_limit);
            let mut wallet=one!(stock).mapv(|q|q.wide());
            let mut sales=one!(recent_sales).to_owned();
            let mut buys=one!(recent_purchases).to_owned();
            let mut times=one!(purchase_times).to_owned();
            let mut production=one!(recent_production).to_owned();
            let mut inflow=one!(recent_inventory_inflow).to_owned();
            let mut sold=friend_sold.index_axis(Axis(0),a).to_owned().insert_axis(Axis(0));
            let clarity=transparency.index_axis(Axis(0),a).insert_axis(Axis(0));
            let mut pending=Array2::zeros((1,n));
            let mut level=Array1::from_vec(vec![needs_level[a]]);
            let mut time=Array1::from_vec(vec![time_remaining[a]]);
            let mut made=one!(produced_this_period).to_owned();
            let debt=period_time_debt[a];
            let (target_total,stock_used)=prepare_agent_for_consumption_internal(0,n,period_length,history,basic_round_elastic,
                stock_limit_multiplier,max_needs_increase,max_needs_reduction,small_needs_increase,
                lifestyle_promotion_threshold,small_needs_reduction,base,pending.view_mut(),
                wallet.view_mut(),bid,ask,one!(purchased_last_period),sales.view(),one!(sold_this_period),
                one!(sold_last_period),buys.view(),eff,ndarray::aview1(&[period_failure[a]]),
                ndarray::aview1(&[debt]),level.view_mut(),increment.view_mut(),
                elastic_need,None,(1.0-activity_discount) as f32,Some(trial_rule));
            let prices=Array2::from_shape_fn((1,n),|(_,g)|bid[[0,g]].min(ask[[0,g]]));
            let mut evidence=Observations::capture(a,n,friend_id.view(),friend_sold.view(),transparency.view());
            let ours=|g| effective_need_value(base,elastic_need,level.view(),0,g);
            let others=|p,g| effective_need_value(base_need,elastic_need,needs_level.view(),p,g);
            for stage in [CONSUMPTION_DEAL,SURPLUS_DEAL] {
                let inventory=stage==SURPLUS_DEAL;
                if inventory {
                    let active=if basic_round_elastic && level[0]>=small_needs_increase {level[0]} else {1.};
                    needs_produced=produce_need_internal(0,n,eff,pending.view_mut(),time.view_mut(),production.view_mut(),
                        made.view_mut(),stop.view_mut(),
                        trial_rule_c==consumption::Rule::Baseline,base,elastic_need,active);
                    if contrast {
                        let mut delivered=0.;
                        let mut minimum=0.;
                        for g in 0..n {
                            let basic=base[[0,g]];
                            minimum+=basic as f64;
                            let goal=if basic_round_elastic && level[0]>=small_needs_increase {
                                effective_need_value(base,elastic_need,level.view(),0,g)
                            } else {basic};
                            delivered+=(goal-pending[[0,g]]) as f64;
                        }
                        utility=delivered/minimum;
                    }
                    fail=time[0]<0. || pending.iter().copied().sum::<f32>()>EPSILON;
                    let id=random[index];
                    if !directed && id>=0 {
                        let p=id as usize;
                        assert!(!owners.contains(&p));
                        let account=if preview {&sandbox[acquaintances]} else {&banks[p]};
                        let mut b=counter::acquire(account,&mut stats);
                        b.open(epoch,p,a,&mut stats,stock.view(),friend_id.view(),friend_activity.view());
                        let slot=b.visit(a,initial_transactions,false);
                        receipts.push((seq.fetch_add(1,Relaxed),Receipt::Introduce{peer:p,slot}));
                        introduced=true;
                    }
                    if debt<0. {time[0]+=debt/2.;}
                    extra=surplus_production_internal(0,n,switch_time,stock_limit_multiplier,price_hike_f32,
                        base,wallet.view_mut(),limits,one!(talent_mask),times.view(),eff,ask,time.view_mut(),
                        production.view_mut(),made.view_mut());
                }
                let price=if inventory {prices.view()} else {bid};
                let mut own=0u128;
                for g in 0..n { if wallet[[0,g]]>(ours(g)+1.) as f64 {own|=1<<g;} }
                let mut unbookable=Vec::new();
                d.restart(own,price.row(0));
                let mut forbidden=vec![false;n*n];
                let mut cache=vec![None;n];
                let mut targets=vec![None;n];
                if inventory {d.fill_trial(n);}
                let mut attempts=0;
                while attempts<max_attempts {
                    for x in d.finalists.changes() {
                        let goal=*targets[x].get_or_insert_with(||basket_stage_max_need(0,x,stage,
                            terms.single_inflow,history,local_liquidity_stock_bias,local_liquidity_min_sales,
                            aspirational_stock_target,0.,0.,0.,elastic_need,base,wallet.view(),limits,price,
                            ask,level.view(),pending.view(),sales.view(),buys.view(),inflow.view(),
                            production.view(),one!(friend_id),sold.view(),clarity,Some(&mut evidence)));
                        let candidate=if goal<=0. {None} else {
                            d.first(x,&contacts,&forbidden[x*n..][..n],&unbookable)
                        };
                        d.finalists.publish(x,cache[x],candidate);
                        cache[x]=candidate;
                    }
                    let Some(pick)=d.finalists.best(&cache) else {break;};
                    let x=pick.need_good as usize;
                    let y=pick.offer_good as usize;
                    let p=pick.friend_id as usize;
                    let s=pick.friend_slot as usize;
                    assert!(!owners.contains(&p));
                    let target=targets[x].unwrap();
                    let (incoming,outgoing)=d.costs(s,x,y);
                    if preview {observed[s]|=(1u128<<x)|(1u128<<y);}
                    let account=if preview {&sandbox[s]} else {&banks[p]};
                    let mut b=counter::acquire(account,&mut stats);
                    b.open(epoch,p,a,&mut stats,stock.view(),friend_id.view(),friend_activity.view());
                    // An intervening introduction can evict an old relationship.
                    // Retry at the new terms, never at the remembered discount.
                    if back[s]>=0 && !b.has_original(a,back[s]) {
                        drop(b);
                        stats.stale_link+=1;
                        back[s]=-1;
                        d.reprice(s,|g|terms.quote(initial_transparency,p,a,g));
                        cache.fill(None);
                        continue;
                    }
                    assert_eq!(day.rank[p]<day.rank[a],closed[p], "Direct order inversion {a}/{p}");
                    let have=b.balance(x);
                    let here=b.balance(y);
                    let cap=if role[[p,y]]==ROLE_RETAILER {stock_limit[[p,y]]} else {others(p,y)};
                    if have<=(others(p,x)+1.) as f64 || here>=(cap-1.) as f64 {
                        drop(b);
                        // No transaction occurred. Discard only the stale gates
                        // for this partner and search again with the same wallet.
                        stats.stale_stock+=1;
                        for (g,held) in [(x,have),(y,here)] {
                            let need=others(p,g);
                            let limit=if role[[p,g]]==ROLE_RETAILER {stock_limit[[p,g]]} else {need};
                            d.update(g,s,wallet[[0,g]]>(ours(g)+1.) as f64,
                                held>(need+1.) as f64, held<(limit-1.) as f64);
                        }
                        d.finalists.spent(y);
                        continue;
                    }
                    let (mut code,q,rate)=lab_quantity(sales_price[[p,x]] as f64,purchase_price[[p,y]] as f64,
                        incoming,price[[0,x]] as f64,outgoing,ask[[0,y]] as f64,ours(y) as f64,
                        others(p,x) as f64,others(p,y) as f64,wallet[[0,y]],have,here,
                        role[[p,y]],stock_limit[[p,y]],target,min_trade_quantity,trade_rounding_buffer);
                    let gift=q*rate;
                    let out=gift/outgoing.max(EPSILON as f64);
                    let take=q/incoming.max(EPSILON as f64);
                    let debit=|v:f64,t:f64| v-t>=0. && v-t<v;
                    let credit=|v:f64,t:f64| (v+t).is_finite() && v+t>v;
                    if code==PLAN_OK && (!debit(wallet[[0,y]],out) || !debit(have,take)
                        || !credit(here,gift) || (inventory&&!credit(wallet[[0,x]],q))) {
                        code=PLAN_UNBOOKABLE;
                    }
                    attempts+=1;
                    proposed+=1;
                    if trace {
                        log.extend([a as f64,stage as f64,p as f64,x as f64,s as f64,y as f64,
                            code as f64,pick.score as f64,target,q,rate,incoming,outgoing]);
                    }
                    if code!=PLAN_OK {
                        failures+=1;
                        if code==PLAN_UNBOOKABLE {
                            unbookable.push((x,s,y));
                        } else {
                            forbidden[x*n+y]=true;
                        }
                        continue;
                    }
                    if have!=stock[[p,x]].wide() || here!=stock[[p,y]].wide() {stats.revised+=1;}
                    let slot=if directed {
                        b.answer(a,back[s])
                    } else {b.visit(a,initial_transactions,true)};
                    b.accept(x,y,take,gift);
                    let after=[b.balance(y),b.balance(x)];
                    wallet[[0,y]]-=out;
                    if inventory {wallet[[0,x]]+=q;}
                    receipts.push((seq.fetch_add(1,Relaxed),Receipt::Trade{pick,stage,slot,q,rate,incoming,outgoing}));
                    drop(b);
                    accepted+=1;
                    if contrast {active_quantity+=q*price[[0,x]] as f64;}
                    if inventory {
                        inflow[[0,x]]+=q as f32;
                    } else {
                        let v=&mut pending[[0,x]];
                        *v=trial_rule_c.remaining(*v,q as f32,min_trade_quantity as f32);
                    }
                    sales[[0,y]]+=gift as f32;
                    buys[[0,x]]+=q as f32;
                    times[[0,x]]+=1;
                    sold[[0,s,y]]+=1.;
                    evidence.goods[y].dirty=true;
                    unbookable.retain(|&(u,_,v)| {
                        if u==x || u==y || v==x || v==y {
                            d.reset(u);
                            false
                        } else { true }
                    });
                    for (g,held) in [y,x].into_iter().zip(after) {
                        targets[g]=None;
                        let peer_need=others(p,g);
                        let capacity=if role[[p,g]]==ROLE_RETAILER {stock_limit[[p,g]]} else {peer_need};
                        d.update(g,s,wallet[[0,g]]>(ours(g)+1.) as f64,
                            held>(peer_need+1.) as f64,held<((capacity-1.) as f64));
                    }
                    if target-q>=1. && wallet[[0,y]]<1. { forbidden[x*n+y]=true; }
                    d.finalists.spent(y);
                }
            }
            if preview {
                // Initial offers are the same in both runs. Only these
                // live gates, quantities and original contact terms were
                // additionally read during this owner's entire turn.
                assert!(random[index]<0 || !contacts.contains(&random[index]));
                for (s,&id) in contacts.iter().enumerate() {
                    if observed[s]!=0 {
                        stats.reads.push((id as usize,back[s],observed[s]));
                    }
                }
            }
            busy.fetch_sub(1,Relaxed);
            (a,wallet,production,made,pending,level[0],time[0],increment[0],stop[0],fail,
             target_total,stock_used,needs_produced,extra,proposed,accepted,log,receipts,stats,worker,introduced,
             utility,active_quantity,failures)
        };
        // For each opening, repeat exactly this local game in reverse, then
        // discard all of the reverse work. An epoch change invalidates every
        // shadow balance. The subsequent forward run is the only one posted.
        let mut reverse=Vec::new();
        if contrast {
            for a in (first..end).rev() {
                let t=task(a-first,epoch+population,false);
                reverse.push((t.15,t.18.stale_stock+t.18.stale_link,t.21,t.22,t.23,t.9,t.6));
            }
            seq.store(0,Relaxed);
        }
        // Only permute jobs already known to be eligible. Do not feed
        // this stream back into link sampling or anyone's decisions.
        let mut roster:Vec<_>=(0..owners.len()).collect();
        if draw {counter::draw_lots(&mut roster,seed,cycle,first);}
        let mut jobs:Vec<_>=if preflight && owners.len()>1 {
            let drafts:Vec<_>=roster.par_iter().map(|&i|task(i,epoch,true)).collect();
            let mut results=Vec::with_capacity(roster.len());
            for (i,mut report) in roster.into_iter().zip(drafts) {
                let a=owners[i];
                assert_eq!(report.0,a);
                estimated[0]+=1;
                estimated[1]+=report.14 as u64;
                let invalid=report.18.reads.iter().any(|&(p,back,mask)|
                    banks[p].lock().expect("validate").invalid(epoch,a,back,mask));
                if invalid {
                    // Not a reservation. The entire scratch turn, including
                    // observations, is discarded before reading a live wallet.
                    estimated[2]+=1;
                    estimated[3]+=report.14 as u64;
                    let actual=task(i,epoch,false);
                    estimated[4]+=actual.14 as u64;
                    results.push(actual);
                    continue;
                }
                report.18.checked.clear();
                report.18.locks=0;
                report.18.revised=0;
                let audit=&mut report.18;
                for (ticket,r) in &mut report.17 {
                    let p=match *r {
                        Receipt::Introduce{peer,..}=>peer,
                        Receipt::Trade{pick,..}=>pick.friend_id as usize,
                    };
                    let mut b=counter::acquire(&banks[p],audit);
                    b.open(epoch,p,a,audit,stock.view(),friend_id.view(),friend_activity.view());
                    match r {
                        Receipt::Introduce{slot,..}=>*slot=b.visit(a,initial_transactions,false),
                        Receipt::Trade{pick,slot,q,rate,incoming,..}=>{
                            let x=pick.need_good as usize;
                            let y=pick.offer_good as usize;
                            if b.balance(x)!=stock[[p,x]].wide() || b.balance(y)!=stock[[p,y]].wide() {
                                audit.revised+=1;
                            }
                            *slot=b.visit(a,initial_transactions,true);
                            b.accept(x,y,*q/(*incoming).max(EPSILON as f64),*q* *rate);
                            estimated[5]+=1;
                        }
                    }
                    *ticket=seq.fetch_add(1,Relaxed);
                }
                estimated[6]+=report.18.reads.len() as u64;
                results.push(report);
            }
            results
        } else if serial || first+1==end {
            roster.into_iter().map(|i|task(i,epoch,false)).collect()
        } else {
            roster.into_par_iter().map(|i|task(i,epoch,false)).collect()
        };
        if draw {jobs.sort_unstable_by_key(|r| r.0);}
        let posted=seq.load(Relaxed);
        let work_ns=begin.elapsed().as_nanos() as u64;
        let record_start=Instant::now();
        totals_by_group[0]+=1;
        totals_by_group[1]+=(end-first) as u64;
        totals_by_group[2]+=((end-first)*(end-first)) as u64;
        totals_by_group[3]+=work_ns;
        totals_by_group[4]+=(peak.load(Relaxed)*(end-first)) as u64;
        totals_by_group[5]+=if peak.load(Relaxed)>1 {(end-first) as u64} else {0};
        let mut order=vec![None;posted];
        let mut check=Vec::new();
        // Keep the receipt id even for a random introduction. An insertion can
        // change which old experience is remembered when several buyers visit.
        for (a,wallet,production,made,pending,level,time,increment,stop,fail,
             target_total,stock_used,must,extra,proposed,accepted,log,receipts,stats,worker,introduced,
             utility,active_quantity,failures) in jobs {
            if contrast {
                let (rev,stale,u,value,reject,failed,time_left)=reverse.pop().unwrap();
                effects.extend([a as f64,(a-first) as f64,(end-first) as f64,
                    accepted as f64,rev as f64,(stats.stale_stock+stats.stale_link) as f64,stale as f64,
                    utility,u,active_quantity,value,failures as f64,reject as f64,
                    fail as u8 as f64,failed as u8 as f64,time as f64,time_left as f64]);
            }
            worker_mask|=1u128<<worker;
            totals_by_group[6]+=stats.locks;
            totals_by_group[7]+=stats.contended;
            totals_by_group[8]+=stats.waited_ns;
            totals_by_group[9]+=stats.stale_stock;
            totals_by_group[10]+=stats.stale_link;
            totals_by_group[11]+=stats.shared;
            totals_by_group[12]+=stats.revised;
            totals_by_group[13]+=accepted;
            totals_by_group[14]+=proposed as u64;
            check.extend(stats.checked);
            let j=5*owners.iter().position(|&id|id==a).unwrap();
            if seat_probe {
                let ticket=receipts.iter().find_map(|&(id,r)|match r {
                    Receipt::Trade{..}=>Some(id as i64),_=>None,
                }).unwrap_or(-1);
                seats[a*10..a*10+10].copy_from_slice(&[
                    first as i64, (j/5) as i64, owners.len() as i64, stats.dispatch as i64,
                    ticket,posted as i64,proposed as i64,accepted as i64,
                    (stats.stale_link+stats.stale_stock) as i64,worker as i64,
                ]);
            }
            by_position[j]+=1;
            by_position[j+1]+=accepted;
            by_position[j+2]+=stats.stale_stock+stats.stale_link;
            by_position[j+3]+=proposed as u64;
            by_position[j+4]+=stats.contended;
            for g in 0..goods {stock[[a,g]]=S::amount(wallet[[0,g]]);}
            recent_production.row_mut(a).assign(&production.row(0));
            produced_this_period.row_mut(a).assign(&made.row(0));
            need.row_mut(a).assign(&pending.row(0));
            needs_level[a]=level;
            recent_needs_increment[a]=increment;
            timeout[a]=stop;
            period_failure[a]=fail;
            time_remaining[a]=time;
            if period_time_debt[a]<0. {period_time_debt[a]/=2.;}
            totals.cycle_need_total+=target_total;
            totals.stock_consumption_total+=stock_used;
            totals.production_total+=must;
            totals.production_total+=extra;
            totals.surplus_output_total+=extra;
            exchange_totals.proposed_count+=proposed;
            if ready && trace {deferred[a]=log;}
            else if let Some(trace)=search_probe_stats.attempts.as_mut() {trace.extend(log);}
            assert_eq!(receipts.len(),accepted as usize+introduced as usize);
            for (ticket,r) in receipts {
                assert!(order[ticket].replace((a,r)).is_none());
            }
        }
        // The economic decisions are final. Publish only recorded facts, no
        // new negotiation, cancellation, reduction or reservation at this point.
        for entry in order {
            let (agent_id,receipt)=entry.unwrap();
            let (friend_idx,slot)=match receipt {
                Receipt::Introduce{peer,slot}=>(peer,slot),
                Receipt::Trade{pick,slot,..}=>(pick.friend_id as usize,slot),
            };
            if slot==relations::UNKNOWN {
                assert!(directed);
            } else if friend_id[[friend_idx,slot]]!=agent_id as i32 {
                assert!(!directed);
                let found=ensure_friend_link_array_only(agent_id,friend_idx,acquaintances,goods,
                    initial_transparency,initial_transactions,&mut friend_id,&mut friend_activity,
                    &mut friend_purchased,&mut friend_sold,&mut transparency);
                assert_eq!(found,slot as i32);
            }
            let Receipt::Trade{pick,stage:deal_type,slot:reciprocal_slot,q:max_exchange,rate,incoming,outgoing}=receipt
                else {continue;};
            if trace {
                assert_eq!(day.rank[friend_idx]<day.rank[agent_id],closed[friend_idx]);
                actual_order.extend([agent_id as i64,offsets[agent_id],closed[friend_idx] as i64]);
                offsets[agent_id]+=1;
            }
            let friend_slot=pick.friend_slot as usize;
            let need_good=pick.need_good as usize;
            let offer_good=pick.offer_good as usize;
            let my_gift_out=(max_exchange*rate)/outgoing.max(EPSILON as f64);
            let friend_need_out=max_exchange/incoming.max(EPSILON as f64);
            let friend_gift_in=max_exchange*rate;
            let totals=&mut exchange_totals;
            if let Some(book) = personal.as_mut() {
                book.record(agent_id, friend_idx, need_good, offer_good,
                            max_exchange, friend_need_out, friend_gift_in, my_gift_out,
                            deal_type == SURPLUS_DEAL, sales_price[[agent_id, offer_good]],
                            sales_price[[friend_idx, need_good]]);
            }

            if deal_type == SURPLUS_DEAL {
                recent_inventory_inflow[[agent_id, need_good]] += max_exchange as f32;
                totals.inventory_trade_volume += max_exchange;
            }
            recent_sales[[agent_id, offer_good]] += friend_gift_in as f32;
            sold_this_period[[agent_id, offer_good]] += friend_gift_in as f32;
            recent_purchases[[agent_id, need_good]] += max_exchange as f32;
            purchased_this_period[[agent_id, need_good]] += max_exchange as f32;
            stock[[friend_idx, need_good]] -= S::amount(friend_need_out);
            if stock[[friend_idx, need_good]].wide() < 0.0 {
                stock[[friend_idx, need_good]] = S::from(0.0);
            }
            stock[[friend_idx, offer_good]] += S::amount(friend_gift_in);
            totals.inventory_trade_volume += friend_gift_in;

            market_periodic_tce_cost.add(need_good, (friend_need_out - max_exchange).max(0.0));
            market_periodic_tce_cost.add(offer_good, (my_gift_out - friend_gift_in).max(0.0));

            purchase_times[[agent_id, need_good]] += 1;
            sales_times[[agent_id, offer_good]] += 1;
            if !inbox {
            recent_inventory_inflow[[friend_idx, offer_good]] += friend_gift_in as f32;
            recent_sales[[friend_idx, need_good]] += friend_need_out as f32;
            sold_this_period[[friend_idx, need_good]] += friend_need_out as f32;
            recent_purchases[[friend_idx, offer_good]] += friend_gift_in as f32;
            purchased_this_period[[friend_idx, offer_good]] += friend_gift_in as f32;

            purchase_times[[friend_idx, offer_good]] += 1;
            sales_times[[friend_idx, need_good]] += 1;
            }

            friend_activity[[agent_id, friend_slot]] += 1.0;
            friend_purchased[[agent_id, friend_slot, need_good]] += 1.0;
            friend_sold[[agent_id, friend_slot, offer_good]] += 1.0;
            if reciprocal_slot!=relations::UNKNOWN {
                friend_activity[[friend_idx, reciprocal_slot]] += 1.0;
                friend_purchased[[friend_idx, reciprocal_slot, offer_good]] += 1.0;
                friend_sold[[friend_idx, reciprocal_slot, need_good]] += 1.0;
            }

            let my_need_purchase_price = if deal_type==SURPLUS_DEAL {
                purchase_price[[agent_id,need_good]].min(sales_price[[agent_id,need_good]])
            } else { purchase_price[[agent_id,need_good]] };
            let my_offer_sales_price = sales_price[[agent_id, offer_good]];
            let friend_need_sales_price = sales_price[[friend_idx, need_good]];
            let friend_offer_purchase_price = purchase_price[[friend_idx, offer_good]];
            if directed {
                let mine=my_need_purchase_price as f64*max_exchange-my_offer_sales_price as f64*my_gift_out;
                let other=friend_offer_purchase_price as f64*friend_gift_in-friend_need_sales_price as f64*friend_need_out;
                directory.traded(agent_id,friend_idx,friend_slot,reciprocal_slot,mine,other);
            }
            let exchange_value_to_me = exchange_value_to_me_like_numpy_float32(
                my_need_purchase_price,
                my_offer_sales_price,
                rate,
                outgoing,
            );
            let exchange_value_to_friend = exchange_value_to_friend_like_numpy_float32(
                friend_offer_purchase_price,
                friend_need_sales_price,
                rate,
                incoming,
            );
            let my_value_correction = exchange_value_to_me.max(EPSILON as f64).sqrt();
            let friend_value_correction = exchange_value_to_friend.max(EPSILON as f64).sqrt();
            let my_purchase_unit_value =
                div_like_numpy_float32(my_need_purchase_price, my_value_correction);
            let my_sales_unit_value =
                mul_like_numpy_float32(my_offer_sales_price, my_value_correction);
            let friend_purchase_unit_value =
                div_like_numpy_float32(friend_offer_purchase_price, friend_value_correction);
            let friend_sales_unit_value =
                mul_like_numpy_float32(friend_need_sales_price, friend_value_correction);

            add_assign_like_numpy_float32(
                &mut recent_purchase_value[[agent_id, need_good]],
                max_exchange * my_purchase_unit_value,
            );
            add_assign_like_numpy_float32(
                &mut recent_sales_value[[agent_id, offer_good]],
                friend_gift_in * my_sales_unit_value,
            );
            if deal_type == SURPLUS_DEAL {
                add_assign_like_numpy_float32(
                    &mut recent_inventory_inflow_value[[agent_id, need_good]],
                    max_exchange * my_purchase_unit_value,
                );
            }

            if inbox {
                search_probe_stats.ledger.rows[friend_idx].push(receipts::Credit {
                    x:need_good as u16,y:offer_good as u16,out:friend_need_out,incoming:friend_gift_in,
                    sales:friend_sales_unit_value,buy:friend_purchase_unit_value,include:true,
                });
            } else {
            add_assign_like_numpy_float32(
                &mut recent_purchase_value[[friend_idx, offer_good]],
                friend_gift_in * friend_purchase_unit_value,
            );
            add_assign_like_numpy_float32(
                &mut recent_sales_value[[friend_idx, need_good]],
                friend_need_out * friend_sales_unit_value,
            );
            add_assign_like_numpy_float32(
                &mut recent_inventory_inflow_value[[friend_idx, offer_good]],
                friend_gift_in * friend_purchase_unit_value,
            );
            }
            // Counts already include this settlement. A gain rounded to 1
            // is not a zero-price observation for either participant.
            if personal.as_ref().is_some_and(|p| p.complete)
                || (my_value_correction > 1.0 && friend_value_correction > 1.0)
            {
                add_assign_like_numpy_float32(
                    &mut sum_period_purchase_value[[agent_id, need_good]],
                    my_purchase_unit_value,
                );
                add_assign_like_numpy_float32(
                    &mut sum_period_sales_value[[agent_id, offer_good]],
                    my_sales_unit_value,
                );
                if !inbox {
                add_assign_like_numpy_float32(
                    &mut sum_period_purchase_value[[friend_idx, offer_good]],
                    friend_purchase_unit_value,
                );
                add_assign_like_numpy_float32(
                    &mut sum_period_sales_value[[friend_idx, need_good]],
                    friend_sales_unit_value,
                );
                }
            }

            proposal_friend_slot[agent_id] = friend_slot as i32;
            proposal_target_agent[agent_id] = friend_idx as i32;
            proposal_need_good[agent_id] = need_good as i32;
            proposal_offer_good[agent_id] = offer_good as i32;
            proposal_quantity[agent_id] = max_exchange as f32;
            proposal_score[agent_id] = pick.score;
            accepted_mask[agent_id] = true;
            accepted_quantity[agent_id] = max_exchange as f32;

            totals.accepted_count += 1;
            totals.accepted_volume += max_exchange;
            for g in [need_good,offer_good] {
                let other=effective_need_value(base_need,elastic_need,needs_level.view(),friend_idx,g);
                let cap=if role[[friend_idx,g]]==ROLE_RETAILER {stock_limit[[friend_idx,g]]} else {other};
                let amount=stock[[friend_idx,g]].wide();
                search_probe_stats.availability[friend_idx].set(g,amount>(other+1.) as f64,amount<(cap-1.) as f64);
            }
        }
        for p in check {
            let b=banks[p].lock().expect("counterparty");
            if trace {b.check(p,stock.view(),friend_id.view(),friend_activity.view());}
        }
        totals_by_group[15]+=record_start.elapsed().as_nanos() as u64;
        let closing=Instant::now();
        for &agent_id in &owners {
            closed[agent_id]=true;
            period_time_debt[agent_id] += time_remaining[agent_id];
            if period_time_debt[agent_id] > 0.0 {
                period_time_debt[agent_id] = 0.0;
            }

            let produced_leisure_total = leisure_production_internal(
                agent_id,
                goods,
                stock.view_mut(),
                stock_limit.view(),
                talent_mask,
                purchase_price.view(),
                time_remaining.view_mut(),
                recent_production.view_mut(),
                produced_this_period.view_mut(),
            );
            totals.production_total += produced_leisure_total;
            totals.surplus_output_total += produced_leisure_total;

            end_agent_period_internal(
                agent_id,
                cycle,
                goods,
                acquaintances,
                history,
                initial_efficiency,
                gifted_efficiency_floor,
                initial_transparency_for_execution,
                stock_limit_multiplier as f64,
                activity_discount,
                spoilage_rate,
                &storage_spoilage_rates,
                &storage_target_multipliers,
                stock_spoil_threshold,
                price_reduction,
                price_hike,
                price_leap,
                min_trade_quantity,
                max_stocklimit_decrease,
                max_stocklimit_increase,
                max_efficiency_downgrade,
                max_efficiency_upgrade,
                base_need,
                stock.view_mut(),
                stock_limit.view_mut(),
                previous_stock_limit.view_mut(),
                efficiency.view_mut(),
                learned_efficiency.view_mut(),
                recent_production.view_mut(),
                recent_sales.view_mut(),
                recent_purchases.view_mut(),
                recent_inventory_inflow.view_mut(),
                recent_purchase_value.view_mut(),
                recent_sales_value.view_mut(),
                recent_inventory_inflow_value.view_mut(),
                produced_this_period.view_mut(),
                produced_last_period.view_mut(),
                sold_this_period.view_mut(),
                sold_last_period.view_mut(),
                purchased_this_period.view_mut(),
                purchased_last_period.view_mut(),
                purchase_times.view_mut(),
                sales_times.view_mut(),
                sum_period_purchase_value.view_mut(),
                sum_period_sales_value.view_mut(),
                spoilage.view_mut(),
                periodic_spoilage.view_mut(),
                talent_mask,
                role.view_mut(),
                purchase_price.view_mut(),
                sales_price.view_mut(),
                friend_activity.view_mut(),
                friend_purchased.view_mut(),
                friend_sold.view_mut(),
                friend_id.view(),
                reputation_product_experience.view_mut(),
                reputation_seller_activity.view_mut(),
                reputation_seller_breadth.view_mut(),
                transparency.view_mut(),
                needs_level.view(),
                elastic_need,
                market_periodic_spoilage.view_mut(),
                use_value_price_floor_fraction,
                legacy_price_floor,
                transparency_recent_count,
                endogenous_standardization_strength,
                endogenous_standardization_need_power,
                signals.as_mut(),
                personal.as_mut(),
                parallel_contacts,
            );
            if search_probe_stats.live {
                search_probe_stats.availability[agent_id] = availability::row(
                    agent_id,base_need,elastic_need,needs_level.view(),stock.view(),stock_limit.view(),role.view(),
                );
            }
        }
        if parallel_contacts {
            let mut ids=owners.clone();
            if daily {ids.sort_unstable();}
            histories::finish_group(&ids,signals.as_mut().unwrap(),
                initial_transparency_for_execution,history,activity_discount as f32,
                endogenous_standardization_strength,friend_id.view(),talent_mask,friend_activity.view_mut(),
                friend_purchased.view_mut(),friend_sold.view_mut(),transparency.view_mut(),
                reputation_product_experience.view_mut(),reputation_seller_activity.view_mut(),
                reputation_seller_breadth.view_mut(),&mut reports);
        }
        totals_by_group[16]+=closing.elapsed().as_nanos() as u64;
        while first<population && closed[day.ids[first]] {first+=1;}
    }
    if trace {
        assert_eq!(actual_order.len() as u64,3*totals_by_group[13]);
        engine.setattr("_desk_receipts",actual_order.into_pyarray_bound(engine.py()))?;
        engine.setattr("_desk_calendar",day.ids.iter().map(|&v|v as i32).collect::<Vec<_>>().into_pyarray_bound(engine.py()))?;
    }
    if ready && trace {
        let log=search_probe_stats.attempts.as_mut().unwrap();
        for data in deferred {log.extend(data);}
    }
    if inbox {
        let q=&search_probe_stats.ledger;
        let received=q.front+q.rows.iter().map(|r| r.len() as u64).sum::<u64>();
        assert_eq!(received,totals_by_group[13]);
    }
    // Contact revisions affect tomorrow only. No trades, settlements or
    // basic consumption are delayed to this point.
    directory.next_day(engine,seed,cycle,initial_transparency,initial_transactions,
        &mut friend_activity,&mut friend_id,&mut friend_purchased,&mut friend_sold,&mut transparency)?;
    if seat_probe {engine.setattr("_desk_seats",seats.into_pyarray_bound(engine.py()))?;}
    engine.setattr("_desk_preflight",estimated.to_vec())?;
    engine.setattr("_desk_advanced",(skips,misses))?;
    totals_by_group[17]=worker_mask.count_ones() as u64;
    assert_eq!(totals_by_group[1] as usize,population);
    assert_eq!(totals_by_group[13],exchange_totals.accepted_count as u64);
    if contrast {
        engine.setattr("_desk_effects",effects.into_pyarray_bound(engine.py()))?;
    }
    engine.setattr("_parallel_counter",totals_by_group.to_vec())?;
    engine.setattr("_parallel_queue",by_position)?;
}

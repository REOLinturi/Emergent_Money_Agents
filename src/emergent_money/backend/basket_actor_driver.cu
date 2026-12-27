// Source-preserving device orchestration. Every event completes before the
// next event; a normal schedule finishes phases 0..4 before the next actor.
extern "C" __global__ void population_actor_events(
    const DeviceTables* tables, const int2* events, const int first, const int count,
    const int N, const int runtime_G, const int runtime_F, const int history,
    const int basic_elastic, const int recent_count, const int reputation_enabled,
    const unsigned long long seed, const unsigned long long cycle, const float initial,
    const int max_attempts, const int chunk, const int pairwise,
    const int session_chunk_budget, int* continuation, int* progress,
    unsigned long long* dispatch_times
) {
    // ACTUAL_DIMENSIONS
    cg::grid_group grid=cg::this_grid();
    const int tid=blockIdx.x*blockDim.x+threadIdx.x, stride=gridDim.x*blockDim.x;
    if(tid==0) {
        unsigned long long now;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
        dispatch_times[0]=now;
    }
    const DeviceTables& p=*tables;
    float* quotes=p.local+(long long)FIELD_COUNT*(F+1)*G;
    if(tid==0) for(int i=0;i<5;++i) progress[i]=0;
    grid.sync();
    for(int event=first;event<first+count;++event) {
        const int actor=events[event].x, phase=events[event].y;
        if(phase==0) {
            population_prepare_consumption(p.core,p.purchased_last,p.sold_last,p.efficiency,
                p.failure,p.debt,p.levels,p.increment,p.elastic,p.stage_params,p.counters,
                N,G,actor,history,basic_elastic);
        } else if(phase==1 || phase==3) {
          if(*continuation!=event) {
            if(tid==0) *p.invalid=0;
            for(long long i=tid;i<(long long)FIELD_COUNT*(F+1)*G;i+=stride)
                population_gather(p.core,p.roles,p.levels,p.ids,p.sold,p.purchased,p.activity,
                    p.transparency,p.purchase_times,p.sales_times,p.elastic,p.tce,p.standards,
                    p.local,p.local_roles,p.local_levels,p.local_ids,p.local_sold,p.local_purchased,
                    p.local_activity,p.local_transparency,p.local_times,p.local_elastic,p.local_tce,
                    p.reciprocal,N,G,F,actor,initial,i);
            grid.sync();
            for(long long i=tid;i<(3+5*F)*G;i+=stride)
                population_quotes(p.core,p.roles,p.ids,p.transparency,p.standards,p.reciprocal,
                    quotes,N,G,F,actor,initial,i);
            grid.sync();
            for(long long i=tid;i<(long long)G*F*G;i+=stride)
                wave_score_keys(quotes,p.keys,p.invalid,G,F,0,G,i);
            grid.sync();
            wave_score_control(p.invalid,p.control);
            grid.sync();
            if(p.control[4]) {
                if(tid==0) {progress[0]=1;progress[1]=actor;progress[2]=phase;}
                grid.sync();
                break;
            }
          }
            do {
                basket_session(p.keys,p.keys,p.local,p.local_roles,p.local_levels,p.local_elastic,
                    p.local_ids,p.local_sold,p.local_purchased,p.local_activity,p.local_transparency,
                    p.local_times,p.local_tce,p.params,p.forbidden,p.dirty,p.own,p.supply,p.accept,
                    p.frontiers,p.best,p.targets,p.target_valid,p.budget_sensitive,p.observations,
                    p.observation_valid,p.dependencies,p.control,p.trace,p.totals,G,F,
                    phase==1?2:1,history,pairwise,max_attempts,chunk,0,0);
                grid.sync();
                if(tid==0) ++progress[4];
                grid.sync();
                if(!p.control[2] && progress[4]>=session_chunk_budget) break;
            } while(!p.control[2]);
            if(!p.control[2]) {
                if(tid==0) *continuation=event;
                grid.sync();
                break;
            }
            if(tid==0) *continuation=-1;
            for(long long i=tid;i<(long long)FIELD_COUNT*(F+1)*G;i+=stride)
                population_scatter(p.core,p.purchase_times,p.sales_times,p.sold,p.purchased,
                    p.activity,p.tce,p.local,p.local_ids,p.local_times,p.local_sold,
                    p.local_purchased,p.local_activity,p.local_tce,N,G,F,actor,i);
            grid.sync();
            population_publish_links(p.ids,p.activity,p.purchased,p.sold,p.transparency,
                p.reciprocal,p.local_ids,p.control,p.trace,p.stage_totals,p.proposal_slot,
                p.proposal_peer,p.proposal_need,p.proposal_offer,p.proposal_quantity,
                p.proposal_score,p.accepted_mask,p.accepted_quantity,G,F,actor,phase==1?2:1,initial);
        } else if(phase==2) {
            population_produce_need(p.core,p.efficiency,p.time_remaining,p.produced,p.timeout,
                p.counters,N,G,actor);
            grid.sync();
            population_advance_surplus(p.core,p.efficiency,p.talent,p.purchase_times,p.time_remaining,
                p.produced,p.need,p.failure,p.debt,p.ids,p.activity,p.purchased,p.sold,p.transparency,
                p.stage_params,p.counters,N,G,F,actor,seed,cycle,initial);
        } else {
            population_finish_leisure(p.core,p.talent,p.time_remaining,p.debt,p.produced,
                p.counters,N,G,actor);
            grid.sync();
            population_close_goods(p.core,p.previous_limit,p.efficiency,p.learned,p.talent,
                p.produced,p.produced_last,p.sold_last,p.purchased_last,p.roles,p.purchase_times,
                p.sales_times,p.spoilage,p.market_spoilage,p.levels,p.elastic,p.storage_rates,
                p.storage_targets,p.period_params,N,G,actor,history);
            grid.sync();
            population_fold_spoilage(p.spoilage,p.periodic_spoilage,G,actor);
            grid.sync();
            for(int f=blockIdx.x;f<F;f+=gridDim.x)
                population_close_transparency(p.core,p.talent,p.ids,p.activity,p.purchased,p.sold,
                    p.transparency,p.experience,p.seller_activity,p.seller_breadth,p.period_params,
                    N,G,F,actor,history,cycle,recent_count,f);
            grid.sync();
            if(reputation_enabled) population_refresh_reputation(p.ids,p.purchased,p.sold,
                p.experience,p.seller_activity,p.seller_breadth,G,F,actor);
        }
        grid.sync();
        if(tid==0) ++progress[3];
        grid.sync();
        if(progress[4]>=session_chunk_budget) break;
    }
    if(tid==0) {
        unsigned long long now;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
        dispatch_times[1]=now;
    }
}

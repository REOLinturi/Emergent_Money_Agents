// One actor owns all binding commits. Other blocks only search immutable quotes
// and live local eligibility between cooperative grid barriers.
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
typedef unsigned long long Key;
const Key INVALID_KEY = ~0ULL;
const double EPS = (double)1.0e-6f;

__device__ double observation_count(float value) {
    // Decayed histories can contain f32 subnormals. Preserve their positivity
    // explicitly: accepting-partner breadth must not silently lose a contact.
    const unsigned int bits=__float_as_uint(value), mantissa=bits&0x7fffffu;
    if ((bits&0x7f800000u)==0 && mantissa!=0) {
        const double magnitude=(double)mantissa*0x1p-149;
        return bits&0x80000000u ? -magnitude : magnitude;
    }
    return (double)value;
}
enum Field { STOCK, NEED, BASE, LIMIT, BUY, SELL, PRODUCTION, SALES, PURCHASES,
    INFLOW, SOLD_PERIOD, PURCHASED_PERIOD, PURCHASE_VALUE, SALES_VALUE, INFLOW_VALUE,
    SUM_PURCHASE_VALUE, SUM_SALES_VALUE, FIELD_COUNT };

struct Local {
    float* a; const int* roles; const float* levels; const float* elastic;
    const int* ids; float* sold; const float* transparency; const double* params;
    double* targets; unsigned char* target_valid; unsigned char* budget_sensitive;
    double* observations; unsigned char* observation_valid;
    int G, F, history;
    __device__ float& at(int field, int row, int good) const {
        return a[((long long)field * (F+1) + row) * G + good];
    }
    __device__ float effective(int row, int good) const {
        return __fadd_rn(at(BASE,row,good), __fmul_rn(fmaxf(__fsub_rn(levels[row],1.f),0.f),elastic[good]));
    }
    __device__ void observation(int good, int& known, int& accepting,
                               double& volume, double& tce) const {
        if(observation_valid[good]) {
            known=(int)observations[4*good];accepting=(int)observations[4*good+1];
            volume=observations[4*good+2];tce=observations[4*good+3];return;
        }
        known=accepting=0; volume=tce=0.;
        for (int f=0;f<F;++f) if(ids[f]>=0) {
            ++known; double v=observation_count(sold[f*G+good]); volume+=v;
            if(v>0.) {++accepting; tce+=transparency[f*G+good];}
        }
    }
    __device__ double source(int good, bool production) const {
        float v=__fadd_rn(at(PURCHASES,0,good),at(INFLOW,0,good));
        if(production) v=__fadd_rn(v,at(PRODUCTION,0,good));
        return (double)v;
    }
    __device__ double turnover(int good) const {
        double v=at(SALES,0,good), w=source(good,true);
        return v>EPS || w>EPS ? fmin(v,w)/fmax(fmax(v,w),EPS) : 1.;
    }
    __device__ double maximum_need(int good, int deal) const {
        if(target_valid[good]) return targets[good];
        double value=compute_maximum_need(good,deal);
        targets[good]=value; target_valid[good]=1;
        return value;
    }
    __device__ double compute_maximum_need(int good, int deal) const {
        budget_sensitive[good]=0;
        double current=effective(0,good), stock=at(STOCK,0,good);
        if(deal==2) {
            if(stock>=current || at(NEED,0,good)<1.f) return 0.;
            return at(NEED,0,good);
        }
        double base=at(LIMIT,0,good), target=base;
        int known, accepting; double volume,tce;
        observation(good,known,accepting,volume,tce);
        double breadth=known>0 ? (double)accepting/known : 0.;
        if(params[0]>EPS && known>0 && volume>=params[1] && breadth>EPS) {
            double window=fmax(params[1]*(history>1?history:1),1.);
            double score=fmin(fmax((accepting>0?tce/accepting:0.)*sqrt(breadth)*
                fmax(turnover(good),.25)*fmin(volume/window,1.),0.),1.);
            double scale=fmax(fmax(fmax(fmin((double)at(SALES,0,good),source(good,false)),0.),volume),fmax(params[1],1.));
            if(score>EPS && scale>EPS) target=base+params[0]*scale*score;
        }
        if(params[3]>EPS && (double)at(BUY,0,good)<=(double)at(SELL,0,good)+EPS
                && known>0 && accepting>0) {
            double own=fmax((double)at(BASE,0,good)*(double)levels[0],.5);
            double norm=volume/fmax(own*known*(history>1?history:1),EPS);
            if(norm>=params[4] && breadth>EPS) {
                double score=fmin(fmax((tce/accepting)*sqrt(breadth)*fmax(turnover(good),.25)*
                    fmin(fmax(norm/fmax(params[4],EPS),0.),1.),0.),1.);
                budget_sensitive[good]=score>EPS;
                double budget=0.;
                for(int g=0;g<G;++g) budget+=source(g,false);
                double own_turn=fmax(fmin((double)at(SALES,0,good),source(good,false)),0.);
                double flow=fmax(volume,own_turn)/(known>1?known:1);
                double scale=fmax(fmax(flow,(budget/G)*breadth),own*fmax(params[5],0.));
                if(score>EPS && scale>EPS) target=fmax(target,base+params[3]*scale*score);
            }
        }
        double aspiration=params[2]>EPS ? fmax(fmin(current*params[2],base),0.) : 0.;
        target=fmax(target,aspiration);
        bool legacy=at(SALES,0,good)>__fsub_rn(at(PRODUCTION,0,good),(float)current);
        if(!(legacy || target>base+EPS || (aspiration>EPS && stock<aspiration-EPS))) return 0.;
        if(stock>=target-current) return 0.;
        return fmax(target-stock,0.);
    }
};

__device__ void add(float& value, double delta) { value=__fadd_rn(value,(float)delta); }

struct TradeCommit {
    int active, need, offer, f, row, indexes_active, gains;
    double quantity, maximum, out, peer_out, peer_in, mp, ms, fp, fs;
    float own_before, peer_need_before, peer_offer_before;
};

__device__ void commit_accounting(Local s, const TradeCommit& c, int deal, int task,
    int* times, float* tce_cost, float* activity, float* purchased, float* sold, double* totals) {
    const int need=c.need,offer=c.offer,row=c.row,f=c.f,size=(s.F+1)*s.G;
    float* destination=0;
    double delta=0.;
    int operation=0;
    // Cases select addresses only. The shared load/add/store below executes
    // together across lanes; disjoint fields retain their original rounding.
    switch(task) {
        case 0: destination=&s.at(deal==1?STOCK:NEED,0,need);delta=c.quantity;operation=deal==1?0:2;break;
        case 1: if(deal==1) {destination=&s.at(INFLOW,0,need);delta=c.quantity;}break;
        case 2: destination=&s.at(SALES,0,offer);delta=c.peer_in;break;
        case 3: destination=&s.at(SOLD_PERIOD,0,offer);delta=c.peer_in;break;
        case 4: destination=&s.at(PURCHASES,0,need);delta=c.quantity;break;
        case 5: destination=&s.at(PURCHASED_PERIOD,0,need);delta=c.quantity;break;
        case 6: destination=&s.at(STOCK,0,offer);delta=c.out;operation=1;break;
        case 7: destination=&s.at(STOCK,row,need);delta=c.peer_out;operation=1;break;
        case 8: destination=&s.at(STOCK,row,offer);delta=c.peer_in;break;
        case 9: destination=&s.at(INFLOW,row,offer);delta=c.peer_in;break;
        case 10: destination=&tce_cost[need];delta=fmax(c.peer_out-c.quantity,0.);break;
        case 11: destination=&tce_cost[offer];delta=fmax(c.out-c.peer_in,0.);break;
        case 12: destination=&s.at(SALES,row,need);delta=c.peer_out;break;
        case 13: destination=&s.at(SOLD_PERIOD,row,need);delta=c.peer_out;break;
        case 14: destination=&s.at(PURCHASES,row,offer);delta=c.peer_in;break;
        case 15: destination=&s.at(PURCHASED_PERIOD,row,offer);delta=c.peer_in;break;
        case 20: destination=&activity[f];delta=1.;break;
        case 21: destination=&purchased[f*s.G+need];delta=1.;break;
        case 22: destination=&sold[f*s.G+offer];delta=1.;break;
        case 23: destination=&s.at(PURCHASE_VALUE,0,need);delta=c.quantity*c.mp;break;
        case 24: destination=&s.at(SALES_VALUE,0,offer);delta=c.peer_in*c.ms;break;
        case 25: destination=&s.at(PURCHASE_VALUE,row,offer);delta=c.peer_in*c.fp;break;
        case 26: destination=&s.at(SALES_VALUE,row,need);delta=c.peer_out*c.fs;break;
        case 27: if(deal==1) {destination=&s.at(INFLOW_VALUE,0,need);delta=c.quantity*c.mp;}break;
        case 28: destination=&s.at(INFLOW_VALUE,row,offer);delta=c.peer_in*c.fp;break;
        case 29: if(c.gains) {destination=&s.at(SUM_PURCHASE_VALUE,0,need);delta=c.mp;}break;
        case 30: if(c.gains) {destination=&s.at(SUM_SALES_VALUE,0,offer);delta=c.ms;}break;
        case 31: if(c.gains) {destination=&s.at(SUM_PURCHASE_VALUE,row,offer);delta=c.fp;}break;
        case 32: if(c.gains) {destination=&s.at(SUM_SALES_VALUE,row,need);delta=c.fs;}break;
    }
    if(destination) {
        if(operation==0) add(*destination,delta);
        else if(operation==1) *destination=fmaxf(__fsub_rn(*destination,(float)delta),0.f);
        else {
            float value=__fsub_rn(*destination,(float)delta);
            *destination=value<(float)s.params[6]?0.f:value;
        }
    }
    if(task>=16 && task<=19) {
        const int index=task==16?need:task==17?size+offer:task==18?row*s.G+offer:size+row*s.G+need;
        ++times[index];
    }
    if(task==33) {
        if(deal==1) totals[1]+=c.quantity;
        totals[1]+=c.peer_in;
        totals[0]+=c.quantity;
    }
}

__device__ void invalidate_after_trade(Local s, const TradeCommit& c, int deal, int pairwise,
    const Key* raw_keys, unsigned char* forbidden, unsigned char* dirty, unsigned char* own,
    unsigned char* supply, unsigned char* accept, Key* frontiers, Key* best, const unsigned int* deps) {
    const int need=c.need,offer=c.offer,f=c.f,row=c.row,G=s.G,cells=s.F*G;
    const float own_threshold=__fadd_rn(s.effective(0,need),1.f);
    const float accept_threshold=s.roles[row*G+need]==11?
        __fsub_rn(s.at(LIMIT,row,need),1.f):__fsub_rn(s.effective(row,need),1.f);
    const float supply_threshold=__fadd_rn(s.effective(row,offer),1.f);
    const bool exhausted=!(s.at(STOCK,0,offer)>__fadd_rn(s.effective(0,offer),1.f));
    const bool own_cross=deal==1 && c.own_before<=own_threshold && s.at(STOCK,0,need)>own_threshold;
    const bool accept_cross=c.peer_need_before>=accept_threshold && s.at(STOCK,row,need)<accept_threshold;
    const bool supply_cross=isfinite(supply_threshold) && c.peer_offer_before<=supply_threshold &&
        s.at(STOCK,row,offer)>supply_threshold;
    bool local_changed=false;
    for(int g=threadIdx.x;g<G;g+=blockDim.x) {
        if(g==need || g==offer || s.budget_sensitive[g]) s.target_valid[g]=0;
        if(g==need || g==offer) {
            own[g]=s.at(STOCK,0,g)>__fadd_rn(s.effective(0,g),1.f);
            supply[f*G+g]=s.at(STOCK,row,g)>__fadd_rn(s.effective(row,g),1.f);
            float cap=s.roles[row*G+g]==11?__fsub_rn(s.at(LIMIT,row,g),1.f):__fsub_rn(s.effective(row,g),1.f);
            accept[f*G+g]=s.at(STOCK,row,g)<cap;
        }
        if(exhausted && !pairwise) {
            if(g!=offer && !forbidden[g*G+offer]) {
                forbidden[g*G+offer]=1;
                local_changed=true;
            }
        } else if(g==need && c.maximum-c.quantity>=1. && s.at(STOCK,0,offer)<1.f)
            forbidden[need*G+offer]=1;
    }
    if(threadIdx.x==0) s.observation_valid[offer]=0;
    const bool changed=__syncthreads_or(local_changed)!=0;
    const bool dirty_all=!c.indexes_active && (own_cross || accept_cross);
    // One lane owns each good's cache entries. Preserve first-trade full
    // invalidation and later dependency resets, including replenishment.
    for(int g=threadIdx.x;g<G;g+=blockDim.x) {
        const bool exhausted_dep=changed && (!c.indexes_active || G>128 || deps[offer*G+g]);
        const bool own_dep=own_cross && (G>128 || deps[need*G+g]);
        const bool accept_dep=accept_cross && (G>128 || raw_keys[(long long)g*cells+f*G+need]!=INVALID_KEY);
        if(exhausted_dep || dirty_all || own_dep || accept_dep || (g==offer && supply_cross)) {
            dirty[g]=1;
            frontiers[g]=0;
        } else if(g==need || g==offer || (best[g]!=INVALID_KEY && ((unsigned int)best[g])%G==offer))
            dirty[g]=1;
        if(exhausted_dep || g==need || g==offer) best[g]=INVALID_KEY;
    }
}

__device__ void session_barrier(cg::grid_group grid) {
    if(gridDim.x==1) __syncthreads(); else grid.sync();
}

__device__ Key warp_minimum(Key value) {
#if __CUDA_ARCH__ >= 800
    // Lexicographic score/slot minimum using native unsigned warp reductions.
    const unsigned int high=__reduce_min_sync(0xffffffff,(unsigned int)(value>>32));
    const unsigned int low=__reduce_min_sync(0xffffffff,
        (unsigned int)(value>>32)==high?(unsigned int)value:~0u);
    return ((Key)high<<32)|low;
#else
    for(int step=16;step>0;step/=2)
        value=min(value,__shfl_down_sync(0xffffffff,value,step));
    return value;
#endif
}

__device__ Key row_minimum(Key value, Key* scratch) {
    value=warp_minimum(value);
    if(threadIdx.x%32==0) scratch[threadIdx.x/32]=value;
    __syncthreads();
    if(threadIdx.x<32) {
        value=threadIdx.x<blockDim.x/32?scratch[threadIdx.x]:INVALID_KEY;
        value=warp_minimum(value);
        if(threadIdx.x==0) scratch[0]=value;
    }
    __syncthreads();
    return scratch[0];
}

__device__ void refresh_common_pairs(const unsigned char* own, const unsigned char* accept,
    unsigned int* common, int G, int cells) {
    const int lane=threadIdx.x%32,warp=threadIdx.x/32,warps=blockDim.x/32;
    unsigned int* inverse=common+1+cells;
    if(threadIdx.x==0) common[0]=0;
    for(int local=threadIdx.x;local<cells;local+=blockDim.x) inverse[local]=~0u;
    __syncthreads();
    for(int word=warp;word<(cells+31)/32;word+=warps) {
        const int local=word*32+lane;
        const bool eligible=local<cells && own[local%G] && accept[local];
        const unsigned int bits=__ballot_sync(0xffffffff,eligible);
        if(!bits) continue;
        unsigned int start=lane==0?atomicAdd(common,__popc(bits)):0;
        start=__shfl_sync(0xffffffff,start,0);
        if(eligible) {
            const unsigned int index=start+__popc(bits&((1u<<lane)-1u));
            common[1+index]=local;inverse[local]=index;
        }
    }
}

__device__ void update_common_pairs(const unsigned char* own, const unsigned char* accept,
    unsigned int* common, int G, int F, int need, int offer) {
    __shared__ unsigned int changes[513];
    unsigned int* inverse=common+1+F*G;
    if(threadIdx.x==0) changes[0]=0;
    __syncthreads();
    for(int pair=threadIdx.x;pair<2*F;pair+=blockDim.x) {
        const int good=pair%2?offer:need,local=(pair/2)*G+good;
        const bool wanted=own[good] && accept[local];
        if(wanted!=(inverse[local]!=~0u)) {
            const unsigned int index=atomicAdd(changes,1u);
            changes[1+index]=local;
        }
    }
    __syncthreads();
    if(threadIdx.x==0) for(unsigned int c=0;c<changes[0];++c) {
        const unsigned int local=changes[1+c],position=inverse[local];
        const bool wanted=own[local%G] && accept[local];
        if(wanted && position==~0u) {
            const unsigned int index=common[0]++;
            common[1+index]=local;inverse[local]=index;
        } else if(!wanted && position!=~0u) {
            const unsigned int last=common[--common[0]+1];
            common[1+position]=last;inverse[last]=position;inverse[local]=~0u;
        }
    }
}

extern "C" __global__ void basket_session(
    const Key* keys, const Key* raw_keys, float* values, const int* roles, const float* levels,
    const float* elastic, const int* ids, float* sold, float* purchased, float* activity,
    const float* raw_tce, int* times, float* tce_cost, const double* params,
    unsigned char* forbidden, unsigned char* dirty, unsigned char* own,
    unsigned char* supply, unsigned char* accept, Key* frontiers, Key* best,
    double* targets, unsigned char* target_valid, unsigned char* budget_sensitive,
    double* observations, unsigned char* observation_valid,
    unsigned int* deps, int* control, double* trace, double* totals,
    int G, int F, int deal, int history, int pairwise, int max_attempts, int chunk,
    int sorted, int warp_rows
) {
    cg::grid_group grid=cg::this_grid();
    const int tid=blockIdx.x*blockDim.x+threadIdx.x, stride=gridDim.x*blockDim.x;
    const int cells=F*G;
    unsigned int* common=(unsigned int*)(supply+((cells+3)/4)*4);
    Local s={values,roles,levels,elastic,ids,sold,raw_tce,params,
        targets,target_valid,budget_sensitive,observations,observation_valid,G,F,history};
    __shared__ Key reductions[256];
    __shared__ double observed_sold[256], observed_tce[256];
    __shared__ TradeCommit commit;
    // Effective quote TCE values are frozen for one session, as in Rust. Packed
    // quote inputs occupy score keys only; quantity TCE is passed below via trace
    // scratch populated by the wrapper in an extra values tail.
    const float* quotes=values+(long long)FIELD_COUNT*(F+1)*G;
    if(!control[3]) {
        for(int g=tid;g<G;g+=stride) {
            own[g]=s.at(STOCK,0,g)>__fadd_rn(s.effective(0,g),1.f);
            dirty[g]=1;frontiers[g]=0;best[g]=INVALID_KEY;
            target_valid[g]=budget_sensitive[g]=observation_valid[g]=0;
        }
        for(int i=tid;i<G*G;i+=stride) {forbidden[i]=0;deps[i]=0;}
        if(tid==0) {control[0]=control[1]=control[2]=0;totals[0]=totals[1]=0.;}
        session_barrier(grid);
        for(int i=tid;i<cells;i+=stride) {
            int f=i/G,g=i%G;
            supply[i]=ids[f]>=0 && s.at(STOCK,f+1,g)>__fadd_rn(s.effective(f+1,g),1.f);
            float cap=roles[(f+1)*G+g]==11 ? __fsub_rn(s.at(LIMIT,f+1,g),1.f) : __fsub_rn(s.effective(f+1,g),1.f);
            accept[i]=ids[f]>=0 && s.at(STOCK,f+1,g)<cap;
        }
        for(long long i=tid;i<(long long)G*cells;i+=stride) if(raw_keys[i]!=INVALID_KEY) {
            int need=i/cells,offer=(int)(i%cells)%G;
            atomicOr(&deps[offer*G+need],1u);
        }
        session_barrier(grid);
        if(blockIdx.x==0) refresh_common_pairs(own,accept,common,G,cells);
        if(tid==0) control[3]=1;
    }
    session_barrier(grid);
    for(int iteration=0;iteration<chunk && !control[2];++iteration) {
        if(warp_rows) {
            const int lane=threadIdx.x%32, worker=tid/32, workers=stride/32;
            for(int need=worker;need<G;need+=workers) {
                if(!dirty[need]) continue;
                double max_need=lane==0?s.maximum_need(need,deal):0.;
                max_need=__shfl_sync(0xffffffff,max_need,0);
                Key chosen=INVALID_KEY;
                int start=0;
                if(sorted && lane==0 && max_need>0.) {
                    int end=cells;
                    while(start<end) {int mid=start+(end-start)/2;
                        if(keys[(long long)need*cells+mid]<frontiers[need]) start=mid+1; else end=mid;}
                }
                start=__shfl_sync(0xffffffff,start,0);
                if(max_need>0. && !sorted) {
                    for(int local=lane;local<cells;local+=32) {
                        int f=local/G,offer=local%G;
                        if(!own[offer] || !supply[f*G+need] || !accept[local] || forbidden[need*G+offer]) continue;
                        Key key=keys[(long long)need*cells+local];
                        if(key!=INVALID_KEY && key>=frontiers[need]) chosen=min(chosen,key);
                    }
                }
                if(max_need>0. && sorted) {
                    for(int tile=start;tile<cells;tile+=32) {
                        int index=tile+lane;Key key=index<cells?keys[(long long)need*cells+index]:INVALID_KEY;
                        int local=(unsigned int)key,f=local/G,offer=local%G;
                        Key candidate=(key!=INVALID_KEY && own[offer] && supply[f*G+need] &&
                            accept[local] && !forbidden[need*G+offer])?key:INVALID_KEY;
                        for(int step=16;step>0;step/=2) candidate=min(candidate,__shfl_down_sync(0xffffffff,candidate,step));
                        candidate=__shfl_sync(0xffffffff,candidate,0);
                        if(candidate!=INVALID_KEY) {chosen=candidate;break;}
                    }
                }
                for(int step=16;step>0;step/=2) chosen=min(chosen,__shfl_down_sync(0xffffffff,chosen,step));
                if(lane==0) {best[need]=chosen;if(max_need>0.) frontiers[need]=chosen;dirty[need]=0;}
            }
        } else for(int need=blockIdx.x;need<G;need+=gridDim.x) {
            if(!dirty[need]) continue;
            if(!observation_valid[need]) {
                // Widen independent observations here; only the exact ordered
                // f64 additions remain serial below, including subnormals.
                for(int f=threadIdx.x;f<F;f+=blockDim.x) {
                    observed_sold[f]=observation_count(sold[f*G+need]); observed_tce[f]=(double)raw_tce[f*G+need];
                }
                __syncthreads();
                if(threadIdx.x==0) {
                    int known=0,accepting=0;double volume=0.,tce=0.;
                    // Preserve Rust's ascending friend-slot reduction order.
                    for(int f=0;f<F;++f) if(ids[f]>=0) {
                        ++known;double v=observed_sold[f];volume+=v;
                        if(v>0.) {++accepting;tce+=observed_tce[f];}
                    }
                    observations[4*need]=known;observations[4*need+1]=accepting;
                    observations[4*need+2]=volume;observations[4*need+3]=tce;
                    observation_valid[need]=1;
                }
                __syncthreads();
            }
            __shared__ double max_need;
            __shared__ int start;
            if(threadIdx.x==0) {
                max_need=s.maximum_need(need,deal); start=0;
                if(sorted && max_need>0.) {
                    int end=cells;
                    while(start<end) {int mid=start+(end-start)/2;
                        if(keys[(long long)need*cells+mid]<frontiers[need]) start=mid+1; else end=mid;}
                }
            }
            __syncthreads();
            Key chosen=INVALID_KEY;
            if(max_need>0. && !sorted) {
                // Enumeration order is irrelevant: the full canonical integer
                // score/slot key determines the same winner, including ties.
                for(int index=threadIdx.x;index<(int)common[0];index+=blockDim.x) {
                    const int local=common[index+1],f=local/G,offer=local%G;
                    if(!supply[f*G+need] || forbidden[need*G+offer]) continue;
                    const Key key=keys[(long long)need*cells+local];
                    if(key!=INVALID_KEY && key>=frontiers[need]) chosen=min(chosen,key);
                }
            }
            if(max_need>0. && sorted) {
                for(int tile=start;tile<cells;tile+=blockDim.x) {
                    int index=tile+threadIdx.x;
                    Key candidate=index<cells?keys[(long long)need*cells+index]:INVALID_KEY;
                    int local=(unsigned int)candidate, f=local/G,offer=local%G;
                    candidate=(candidate!=INVALID_KEY && own[offer] &&
                        supply[f*G+need] && accept[local] && !forbidden[need*G+offer])?candidate:INVALID_KEY;
                    const Key tile_best=row_minimum(candidate,reductions);
                    if(tile_best!=INVALID_KEY) {chosen=tile_best;break;}
                }
            }
            chosen=row_minimum(chosen,reductions);
            if(threadIdx.x==0) {
                best[need]=chosen;
                if(max_need>0.) frontiers[need]=chosen;
                dirty[need]=0;
            }
            __syncthreads();
        }
        session_barrier(grid);
        // The winner is the smallest score key, then the first need row. This
        // preserves the serial strict-score comparison, including exact ties.
        if(blockIdx.x==0) {
            Key winner=INVALID_KEY;
            for(int g=threadIdx.x;g<G;g+=blockDim.x) if(best[g]!=INVALID_KEY)
                winner=min(winner,(best[g]&0xffffffff00000000ULL)|(Key)g);
            winner=warp_minimum(winner);
            if(threadIdx.x%32==0) reductions[threadIdx.x/32]=winner;
            __syncthreads();
            if(threadIdx.x<32) {
                winner=threadIdx.x<blockDim.x/32?reductions[threadIdx.x]:INVALID_KEY;
                winner=warp_minimum(winner);
                if(threadIdx.x==0) reductions[0]=winner;
            }
        }
        if(tid==0) {
            commit.active=0;
            int need=reductions[0]==INVALID_KEY?-1:(int)(unsigned int)reductions[0];
            Key key=need<0?INVALID_KEY:best[need];
            if(need<0 || control[0]>=max_attempts) {control[2]=1;}
            else {
                int local=(unsigned int)key,f=local/G,offer=local%G,row=f+1;
                double maximum=s.maximum_need(need,deal);
                if(maximum<=0.) {control[2]=1;}
                else {
                    float score=__uint_as_float(~(unsigned int)(key>>32));
                    int peer=(3+5*f)*G;
                    double incoming=quotes[peer+3*G+need], outgoing=quotes[peer+4*G+offer];
                    double ratio=((double)s.at(SELL,row,need)/fmax((double)s.at(BUY,row,offer)*incoming,EPS)+
                        ((double)s.at(BUY,0,need)*outgoing)/fmax((double)s.at(SELL,0,offer),EPS))/2.;
                    double quantity=(((double)s.at(STOCK,0,offer)-(double)s.effective(0,offer))*outgoing)/fmax(ratio,EPS);
                    int reason=0;
                    if(quantity<=params[6]) reason=1;
                    else {
                        quantity=fmin(quantity,maximum);
                        quantity=fmin(quantity,((double)s.at(STOCK,row,need)-(double)s.effective(row,need))*incoming);
                        if(quantity<=params[6]) reason=2;
                        else {
                            bool retailer=roles[row*G+offer]==11;
                            double cap=retailer ? (double)__fsub_rn(s.at(LIMIT,row,offer),s.at(STOCK,row,offer)) :
                                (double)s.effective(row,offer)-(double)s.at(STOCK,row,offer);
                            quantity=fmin(quantity,cap/fmax(ratio,EPS));
                            if(quantity<=params[6]) reason=retailer?3:4;
                            else {quantity=(double)(float)(quantity-params[7]); if(quantity<params[6]) reason=5;}
                        }
                    }
                    double* event=trace+(long long)control[0]*10;
                    event[0]=need;event[1]=f;event[2]=offer;event[3]=reason;event[4]=score;
                    event[5]=maximum;event[6]=quantity;event[7]=ratio;event[8]=incoming;event[9]=outgoing;
                    bool indexes_active=control[0]>0;
                    ++control[0];
                    if(reason) {forbidden[need*G+offer]=1;dirty[need]=1;best[need]=INVALID_KEY;}
                    else {
                        ++control[1];
                        double out=quantity*ratio/fmax(outgoing,EPS), peer_out=quantity/fmax(incoming,EPS), peer_in=quantity*ratio;
                        float own_before=s.at(STOCK,0,need), peer_need_before=s.at(STOCK,row,need), peer_offer_before=s.at(STOCK,row,offer);
                        double me=(double)__fdiv_rn(s.at(BUY,0,need),fmaxf(__fmul_rn((float)(ratio/fmax(outgoing,EPS)),s.at(SELL,0,offer)),(float)EPS));
                        double them=(double)__fdiv_rn(__fmul_rn(s.at(BUY,row,offer),(float)ratio),
                            fmaxf(__fdiv_rn(s.at(SELL,row,need),fmaxf((float)incoming,(float)EPS)),(float)EPS));
                        double cm=sqrt(fmax(me,EPS)),cf=sqrt(fmax(them,EPS));
                        double mp=__fdiv_rn(s.at(BUY,0,need),(float)cm),ms=__fmul_rn(s.at(SELL,0,offer),(float)cm);
                        double fp=__fdiv_rn(s.at(BUY,row,offer),(float)cf),fs=__fmul_rn(s.at(SELL,row,need),(float)cf);
                        commit={1,need,offer,f,row,(int)indexes_active,(int)(cm>1. && cf>1.),
                            quantity,maximum,out,peer_out,peer_in,mp,ms,fp,fs,
                            own_before,peer_need_before,peer_offer_before};
                    }
                    if(control[0]>=max_attempts) control[2]=1;
                }
            }
        }
        if(blockIdx.x==0) {
            __syncthreads();
            if(commit.active) {
                commit_accounting(s,commit,deal,threadIdx.x,times,tce_cost,activity,purchased,sold,totals);
                __syncthreads();
                invalidate_after_trade(s,commit,deal,pairwise,raw_keys,forbidden,dirty,
                    own,supply,accept,frontiers,best,deps);
                update_common_pairs(own,accept,common,G,F,commit.need,commit.offer);
            }
        }
        session_barrier(grid);
    }
}

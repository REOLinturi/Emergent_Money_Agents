// The all-device owner trial intentionally supports just the R instrument:
// stock in f64, proportional consumption, four observations, no extra round.
// Keep chronological f32 accumulations. Neither peer IDs nor scheduling
// metadata are sufficient to learn another household's private valuation.
namespace owners {
using namespace closing;
enum Calendar { LEVEL, TREND, DEBT, TIME, TIMEOUTS, FAILED, SPOILED, STRIDE };
enum Rules { BUDGET, UP, DOWN, PROMOTE, MILD_UP, MILD_DOWN, SWITCH, HISTORY };

__device__ double publication(double e,double s,double breadth,double scale) {
    double sales=s/fmax(s+scale,closing::EPS);
    return fmin(1.,fmax(0.,0.5*(e/fmax(e+scale,closing::EPS))+0.5*sqrt(fmax(breadth,0.)*sales)));
}

extern "C" __global__ void publish(int n,const float* cells,const double* c,double* signal) {
    const int a=blockIdx.x,g=threadIdx.x;
    if(g>=n)return;
    const float* z=cells+Address(a)*MEMORY0*n+g;
    signal[a*n+g]=publication(z[REPUTATION_PRODUCT_EXPERIENCE*n],z[REPUTATION_SELLER_ACTIVITY*n],
                              z[REPUTATION_SELLER_BREADTH*n],c[HEADER+g]);
}

extern "C" __global__ void morning(int n,int k,const float* rules,const double* c,
        const float* elastic,float* cells,float* calendar,double* scores,
        const int* ids,int* back) {
    const int a=blockIdx.x,g=threadIdx.x;
    float* row=calendar+a*STRIDE;
    if(!g){row[TIME]=rules[BUDGET];row[SPOILED]=0.f;}
    if(g<k) {
        scores[a*k+g]*=c[ACTIVITY_DISCOUNT];
        int p=ids[a*k+g],reverse=-1;
        if(p>=0)for(int j=0;j<k;j++)
            if(ids[p*k+j]==a){reverse=j;break;}
        back[a*k+g]=reverse;
    }
    if(g<n){
        float* z=cells+Address(a)*MEMORY0*n+g;
        z[PRODUCED_THIS_PERIOD*n]=z[SOLD_THIS_PERIOD*n]=z[PURCHASED_THIS_PERIOD*n]=0.;
        z[SPOILAGE*n]=0.;
        z[EFFECTIVE_NEED*n]=float(z[BASE_NEED*n])+fmaxf(row[LEVEL]-1.f,0.f)*elastic[g];
    }
}

#define READ_G(field) float(z[(field)*n+g])
#define PUT_G(field,value) z[(field)*n+g]=float(value)
extern "C" __global__ void prepare(int count,int n,const int* ids,const float* rules,const double* c,
        const float* elastic,float* cells,float* calendar,double* wallet,float* remaining,double* totals) {
    const int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=count) return;
    const int a=ids[i];
    float* z=cells+Address(a)*MEMORY0*n;
    double* bank=wallet+a*n;
    float* row=calendar+a*STRIDE;
    const float budget=rules[BUDGET];
    const float prior=row[LEVEL],debt=row[DEBT];
    float wealth=budget,total=0.f;
    for(int g=0;g<n;g++){
        const float need=READ_G(EFFECTIVE_NEED),proposal=need*rules[UP];
        const float cost=fmaxf(::EPS,READ_G(EFFICIENCY));
        const float bid=READ_G(PURCHASE_PRICE);
        float surplus=float(bank[g]-double(proposal));
        if(surplus<0.f){
            if(READ_G(PURCHASED_LAST_PERIOD)>-surplus) surplus*=bid;
            else surplus/=cost;
        }else if(READ_G(RECENT_SALES)>surplus){
            const float change=READ_G(SOLD_THIS_PERIOD)-READ_G(SOLD_LAST_PERIOD);
            surplus=fminf(surplus,float(c[STOCK_LIMIT_MULTIPLIER])*(change+need))*READ_G(SALES_PRICE);
        }else surplus=fminf(surplus,proposal)*fminf(bid,1.f/cost);
        wealth+=surplus;
        total+=READ_G(RECENT_PURCHASES)>need ? bid*need : need/cost;
    }
    const float stock_level=total<=::EPS ? 1.f : (total+wealth)/total;
    const bool enough=double(debt)>(1.-double(rules[UP]))*double(budget) && stock_level>rules[UP];
    const float change=row[FAILED] || stock_level<rules[DOWN] ? rules[DOWN] :
        enough?rules[UP] : stock_level>rules[PROMOTE]?rules[MILD_UP]:rules[MILD_DOWN];
    const float level=debt<-budget?1.f:fmaxf(prior*change,1.f);
    row[LEVEL]=level;
    row[TREND]=float((double(level)/fmax(double(prior),closing::EPS)+
                  double(rules[HISTORY])*double(row[TREND]))/(double(rules[HISTORY])+1.));
    float wanted=0.f,used=0.f;
    for(int g=0;g<n;g++){
        const float base=READ_G(BASE_NEED);
        const float need=base+fmaxf(0.f,level-1.f)*elastic[g];
        PUT_G(EFFECTIVE_NEED,need);
        const float goal=level>=rules[MILD_UP]?need:base;
        const double take=fmin(bank[g],double(goal));
        bank[g]-=take;
        remaining[a*n+g]=goal-float(take);
        wanted+=goal;
        used+=float(take);
    }
    totals[a*DAY_TOTALS+WANTED]=wanted;
    totals[a*DAY_TOTALS+FROM_STOCK]=used;
}

// Time-constrained local production is sequential for an owner. Distinct
// owners work concurrently, never borrowing time or output from each other.
extern "C" __global__ void supply(int count,int n,const int* ids,int leisure,
        const float* rules,const double* c,float* cells,float* calendar,
        double* wallet,float* remaining,double* totals) {
    const int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=count) return;
    const int a=ids[i];
    float* z=cells+Address(a)*MEMORY0*n;
    double* bank=wallet+a*n;
    float* row=calendar+a*STRIDE;
    float* pending=remaining+a*n;
    float time=row[TIME];
    if(!leisure) {
        float needed=0.f, self=0.f;
        for(int g=0;g<n;g++)if(pending[g]>0.f)
            needed+=pending[g]/fmaxf(READ_G(EFFICIENCY),::EPS);
        if(needed>::EPS) {
            const float avail=fmaxf(time,0.f);
            const float scale=needed<=avail+::EPS?1.f:avail>::EPS?avail/needed:0.f;
            for(int g=0;g<n;g++)if(pending[g]>0.f) {
                const float made=pending[g]*scale;
                PUT_G(RECENT_PRODUCTION,READ_G(RECENT_PRODUCTION)+made);
                PUT_G(PRODUCED_THIS_PERIOD,READ_G(PRODUCED_THIS_PERIOD)+made);
                pending[g]-=made;
                self+=made;
            }
            if(scale>=1.f)time=fmaxf(0.f,time-needed);
            else {time=0.f;row[TIMEOUTS]+=1.f;}
        }
        totals[a*DAY_TOTALS+SELF_MADE]=self;
        float missing=0.f;
        for(int g=0;g<n;g++)missing+=pending[g];
        row[FAILED]=float(time<0.f || missing>::EPS);
        if(row[DEBT]<0.f) {row[DEBT]/=2.f;time+=row[DEBT];}
    }else row[DEBT]=fminf(0.f,row[DEBT]+time);
    double output=0.;
    const double threshold=float(c[STOCK_LIMIT_MULTIPLIER])*float(z[BASE_NEED*n]);
    while(time>=1.f) {
        int winner=-1;
        float score=0.f,cap=0.f;
        for(int g=0;g<n;g++){
            if((READ_G(TALENT_MASK)>0.f)==bool(leisure)) continue;
            const float room=float(z[STOCK_LIMIT*n+g]-bank[g]);
            if(room<=1.f) continue;
            float merit=READ_G(PURCHASE_PRICE);
            if(!leisure) {
                const float speed=READ_G(EFFICIENCY),price=READ_G(SALES_PRICE);
                if(!(READ_G(PURCHASE_TIMES)==0.f && bank[g]>threshold) &&
                   1.f/fmaxf(speed,::EPS)>float(c[PRICE_HIKE])*price)continue;
                merit=speed-1.f/fmaxf(price,::EPS);
            }
            if(merit>=score){score=merit;winner=g;cap=room;}
        }
        if(winner<0)break;
        const int g=winner;
        const float speed=leisure?1.f:READ_G(EFFICIENCY);
        const float potential=speed*time, made=fminf(cap,potential);
        if(made<=0.f)break;
        bank[g]+=double(made);
        PUT_G(RECENT_PRODUCTION,READ_G(RECENT_PRODUCTION)+made);
        PUT_G(PRODUCED_THIS_PERIOD,READ_G(PRODUCED_THIS_PERIOD)+made);
        output+=made;
        if(leisure) time-=made;
        else if(potential<cap) time=0.f;
        else time-=rules[SWITCH]+made/fmaxf(speed,::EPS);
    }
    totals[a*DAY_TOTALS+UNSOLD]+=output;
    row[TIME]=time;
}
#undef READ_G
#undef PUT_G

extern "C" __global__ void packet(int n,int k,const int* ids,const int* links,const int* back,
        const float* cells,const Visibility* tx,const float* sold,const double* bank,
        float initial,int inventory_stage,float* out,double* image,
        int recognise,const float* previous
#if PAGES
        ,BOOK_INPUTS
#endif
#if DATED
        ,DATED_ARGS
#endif
        ) {
    const int i=blockIdx.x,s=blockIdx.y-1,g=threadIdx.x;
    if(g>=n)return;
    const int a=ids[i],p=s<0?a:links[a*k+s];
    float* d=out+i*(9*n+k*(1+8*n));
    double* b=image+i*(k+1)*n+(s+1)*n;
    if(s>=0) {
        d+=9*n+s*(1+8*n);
        if(!g)*d=float(p);
        d++;
    }
    if(p<0) {
        for(int j=0;j<8;j++) d[j*n+g]=0.f;
        b[g]=0.;
        return;
    }
    const float* z=cells+Address(p)*MEMORY0*n+g;
    b[g]=bank[p*n+g];
    d[g]=float(z[EFFECTIVE_NEED*n]);
    d[n+g]=float(z[PURCHASE_PRICE*n]);
    d[2*n+g]=float(z[SALES_PRICE*n]);
    d[3*n+g]=float(z[closing::ROLE*n]);
    d[4*n+g]=float(z[STOCK_LIMIT*n]);
    if(s<0) {
        if(inventory_stage)d[n+g]=fminf(d[n+g],d[2*n+g]);
        d[5*n+g]=float(z[RECENT_SALES*n]);
        d[6*n+g]=float(z[RECENT_PURCHASES*n]);
        d[7*n+g]=float(z[RECENT_INVENTORY_INFLOW*n]);
        d[8*n+g]=float(z[RECENT_PRODUCTION*n]);
    }else {
        const int rev=back[a*k+s];
        const Address here=Address(a*k+s)*n+g;
#if DATED
        const Knowledge frozen=KNOWLEDGE;
        d[5*n+g]=frozen.quote(BOOK_STATE,a*k+s,n,k,g,p);
#else
        d[5*n+g]=tx_at(tx,here);
#endif
        if (rev<0 && recognise) {
            // Frozen at the last close. No extra addresses, bids,
            // private product experience, or caller's view of the deal.
            const double times=previous[a*k+s];
            double familiar=initial;
            if(times>0.)familiar+=((1.-familiar)*0.7)*(times/(times+n));
            d[6*n+g]=float(familiar);
        }
#if DATED
        else d[6*n+g]=rev<0?initial:frozen.quote(BOOK_STATE,p*k+rev,n,k,g,a);
#else
        else d[6*n+g]=rev<0?initial:tx_at(tx,Address(p*k+rev)*n+g);
#endif
#if PAGES
        d[7*n+g]=BOOK_STATE.get(a*k+s,n,n+g);
#else
        d[7*n+g]=sold[here];
#endif
    }
}

extern "C" __global__ void finish(int n,int k,const int* ids,const int* links,
        const double* c,float* cells,double* memory,float* calendar,double* bank,
        float* visits,float* bought,float* sold,Visibility* tx,double* signal
#if PAGES
        ,BOOK_INPUTS
#endif
#if DATED
        ,float* prior_activity,int* tx_stamp,const int* priority
#endif
        ) {
    const int a=ids[blockIdx.x],g=threadIdx.x;
    const float discount=float(c[ACTIVITY_DISCOUNT]);
    __shared__ float activity[128],losses[128];
    if(g<k) activity[g]=visits[a*k+g];
    __syncthreads();
    if(g<k) {
        const int address=a*k+g;
        visits[address]=activity[g]*discount;
#if DATED
        prior_activity[address]=activity[g];
        const int p=links[address];
        tx_stamp[address]=int(p>=0 && priority[p]<priority[a]);
#endif
    }
    if(g<n){
        float* z=cells+Address(a)*MEMORY0*n+g;
        double* mem=memory+a*9*n+g;
        // The current cell is private to this lane. Use a copy so that the
        // new role never replaces the previous role before pricing is done.
        double next[FIELDS];
        // Stride-n output via shared temporary would exceed some GPUs;
        // the input is gathered into a compact local row instead.
        double previous[FIELDS];
        #pragma unroll
        for(int j=0;j<MEMORY0;j++)previous[j]=z[j*n];
        previous[STOCK]=bank[a*n+g];
        #pragma unroll
        for(int j=0;j<9;j++)previous[MEMORY0+j]=mem[j*n];
        closing::learn(c,n,g,previous,next,1);
        const double initial=c[INITIAL_TRANSPARENCY_FOR_EXECUTION];
        const bool gifted=next[TALENT_MASK]>0.;
        int known=0;
        float own=0.f,sales=0.f,breadth=0.f;
        for(int s=0;s<k;s++){
            const int p=links[a*k+s];
            const Address j=Address(a*k+s)*n+g;
            const double times=activity[s];
#if PAGES
            const Books history=BOOK_STATE;
            const int edge=a*k+s;
            const double count=double(history.get(edge,n,g)+history.get(edge,n,n+g));
            const float b=history.discount(edge,n,g,discount);
            const float t=history.discount(edge,n,n+g,discount);
#else
            const double count=double(bought[j]+sold[j]);
            const float b=bought[j]*discount, t=sold[j]*discount;
            bought[j]=b;sold[j]=t;
#endif
#if !DATED
            double familiar=initial;
            if(times>0.)familiar+=((1.-familiar)*0.7)*(times/(times+n));
            double value=familiar+((1.-familiar)*0.7)*(count/fmax(count+4.,closing::EPS));
            if(p>=0)
                value+=((1.-value)*c[ENDOGENOUS_STANDARDIZATION_STRENGTH])*signal[p*n+g];
            if(gifted)value+=(1.-value)*0.5;
            tx_put(tx,j,float(fmin(value,1.)));
#endif
            if(p>=0){
                ++known;
                own+=b+t;
                sales+=t;
                breadth+=float(t>::EPS);
            }
        }
        breadth/=float(known?known:1);
        next[REPUTATION_PRODUCT_EXPERIENCE]=own;
        next[REPUTATION_SELLER_ACTIVITY]=sales;
        next[REPUTATION_SELLER_BREADTH]=breadth;
        signal[a*n+g]=publication(own,sales,breadth,c[HEADER+g]);
        #pragma unroll
        for(int j=1;j<MEMORY0;j++)z[j*n]=float(next[j]);
        #pragma unroll
        for(int j=0;j<9;j++)mem[j*n]=next[MEMORY0+j];
        losses[g]=float(next[SPOILAGE]);
        bank[a*n+g]=next[STOCK];
    }
    __syncthreads();
#if DATED && HALF_TAG
    // Two products share a byte. Never clear this byte until both lanes
    // have read the original counts, even when only one good was present.
    if(g<k)BOOK_STATE.clear_tags(a*k+g);
    __syncthreads();
#endif
    if(!g){
        float waste=0.f;
        for(int j=0;j<n;j++) waste+=losses[j];
        calendar[a*STRIDE+SPOILED]=waste;
#if DATED
        // Every live cell has been folded into the owner's new dated
        // record, including every exceptional count. Only now reuse slots.
        extras[a*SparseBooks::STRIDE]=0;
        finished[a]=1;
#endif
    }
}

__device__ Key draw(Key& state) {
    Key v=(state+=0x9e3779b97f4a7c15ull);
    v=(v^(v>>30))*0xbf58476d1ce4e5b9ull;
    v=(v^(v>>27))*0x94d049bb133111ebull;
    return v^(v>>31);
}

__device__ bool member(const int* ids,int k,int p) {
    for(int s=0;s<k;s++)if(ids[s]==p)return true;
    return false;
}

// Only the owner can replace an address. Today's visitors have already
// left. Draws use a separate per-owner stream independent of GPU timing.
extern "C" __global__ void contacts(int population,int n,int k,Key seed,Key cycle,
        float initial,int* links,double* score,float* visits,float* bought,
        float* sold,Visibility* tx,int* changes,CUSTOMER_ARGS
#if PAGES
        ,BOOK_INPUTS
#endif
#if DATED
        ,int* tx_stamp
#endif
        ) {
    const int a=blockIdx.x,g=threadIdx.x;
    __shared__ int replaced;
    if(!g) {
        const int* ids=links+a*k;
        const double* codes=score+a*k;
        Key rng=seed+(cycle+1)*1000003ull+Key(a)*97ull+17ull;
        int other=-1;
        for(int j=0;j<max(2*k,8);j++){
            int p=int(draw(rng)%Key(population));
            if(p!=a && !member(ids,k,p)){other=p;break;}
        }
        if(other<0)for(int p=0;p<population;p++)if(p!=a && !member(ids,k,p)){other=p;break;}
        int slot=-1;
        for(int s=0;s<k;s++)if(ids[s]<0){slot=s;break;}
        if(slot<0) {
            rng=seed^(Key(a)*0x9e3779b97f4a7c15ull)^(cycle*0xdb4f0b9175ae2165ull);
            slot=0;
            Key ties=1;
            for(int s=1;s<k;s++){
                if(codes[s]<codes[slot]){slot=s;ties=1;}
                else if(codes[s]==codes[slot] && draw(rng)%(++ties)==0)slot=s;
            }
        }
        // Random solicitation and the tie lottery use independent streams,
        // including for an address book that still has free slots.
        if(ids[slot]<0)
            rng=seed^(Key(a)*0x9e3779b97f4a7c15ull)^(cycle*0xdb4f0b9175ae2165ull);
        const int address=a*k+slot;
        const double held=ids[slot]<0?0.:codes[slot];
        double best=held;
        Key ties=0;
        int callers=0;
        if(inbound) {
            for(int j=first[a];j>=0;j=linknext[j]) {
                callers++;
                const double earned=payoff[j];
                if(earned>best){best=earned;other=j/k;ties=1;}
                else if(ties && earned==best && draw(rng)%(++ties)==0)other=j/k;
            }
        }
        const int won=ties>0;
        changes[a*5]=int(other>=0 && !won);
        changes[a*5+1]=won;
        changes[a*5+2]=int(other>=0 && ids[slot]>=0 && held>0.);
        changes[a*5+3]=int(won && ids[slot]>=0);
        changes[a*5+4]=callers;
        replaced=other<0?-1:address;
        if(replaced>=0){
            score[replaced]=won?best:0.;
            links[replaced]=other;
            visits[replaced]=2.f;
            if(recognise)calls[replaced]=0.f;
        }
    }
    __syncthreads();
    if(replaced>=0 && g<n){
        const Address j=Address(replaced)*n+g;
#if PAGES
        const Books history=BOOK_STATE;
#if !BIT_BOOK
        history.index[(unsigned long long)replaced*2*n+g]=0;
        history.index[(unsigned long long)replaced*2*n+n+g]=0;
#endif
        if(!g)history.drop(replaced);
#else
        bought[j]=sold[j]=0.f;
#endif
#if DATED
        if(!g)tx_stamp[replaced]=-1;
#else
        tx_put(tx,j,initial);
#endif
    }
}
} // namespace owners

// The cycle headline only uses "any known peer for this owner and good".
// Store that exact predicate, not an approximated contact count. The local
// dashboard tables and resumable exports still need the complete state.
extern "C" __global__ void circulation(int n,int k,const int* links,
        const float* bought,const float* sold,float* seen
#if PAGES
        ,BOOK_INPUTS
#endif
        ) {
    const int a=blockIdx.x,g=threadIdx.x;
    if(g>=n)return;
    for(int e=a*k;e<(a+1)*k;e++){
        if(links[e]<0)continue;
#if PAGES
        const Books history=BOOK_STATE;
        const double b=history.get(e,n,g), s=history.get(e,n,n+g);
#else
        const double b=bought[e*n+g], s=sold[e*n+g];
#endif
        if(b>1.e-6 || s>1.e-6){
            seen[a*n+g]=1.f;
            return;
        }
    }
    seen[a*n+g]=0.f;
}

// One complete inventory-shopping decision chain per block, one owner
// thread per good. Inputs are contemporaneous direct quotations captured
// before the session. No prices, rankings or balances from future decisions.
#ifndef GROUP_ROWS
#define GROUP_ROWS 0
#endif
#ifndef COOP_EVIDENCE
#define COOP_EVIDENCE 0
#endif
#if LOCAL_REFRESH && !PRESERVE
#error LOCAL_REFRESH requires incremental winners
#endif
using U = unsigned;
using Key = unsigned long long;
constexpr int N=128, W=4;
constexpr float EPS=1.e-6f;
enum Item {NEED,BID,ASK,ROLE,LIMIT,SALES,BUYS,INFLOW,MADE};
enum Peer {IN=5,OUT=6,SOLD=7};

struct Market {
    int n,k;
    const float* info;
    double* stocks;
    float* observed;
#if FULL_DAY
    float* pending;
    int inventory;
#endif

    __device__ int base(int s) const {return 9*n+s*(1+8*n);}
    __device__ float peer(int s,int field,int g) const {return info[base(s)+1+field*n+g];}
    __device__ float actor(int field,int g) const {return info[field*n+g];}
    __device__ float capacity(int s,int g) const {
        return peer(s,ROLE,g)==11.f ? peer(s,LIMIT,g) : peer(s,NEED,g);
    }
    __device__ double& other(int s,int g) const {return stocks[(s+1)*n+g];}
    __device__ bool accepts(int s,int y) const {return other(s,y)<double(capacity(s,y)-1.f);}
    __device__ bool supplies(int s,int x) const {return other(s,x)>double(peer(s,NEED,x)+1.f);}
};

// Bits indexed by product then slot. Additions and removals are both
// propagated. They express gates, not a cap on the number of partners.
struct Four {
    U v[W];
    __device__ bool has(int g) const {return v[g>>5] & (1u<<(g&31));}
    __device__ void set(int g,bool active) {
        const U b=1u<<(g&31);
        v[g>>5]=(v[g>>5]&~b)|(active?b:0u);
    }
    __device__ void zero() {for(int j=0;j<W;++j)v[j]=0;}
};

struct Store {
    Four gives[N], takes[N], available;
    float bid[N], ask[N], role[N];
    float sold[N], buys[N], arrived[N];
    double held[N];
    Key winners[4], choice;
#if GROUP_ROWS
    Four blocked[N];
    Key selection[N];
#endif
#if COOP_EVIDENCE
    double turns[N], clarity[N];
    int sellers[N];
    float evidence[N], known_terms[N];
#endif
    int known, stop;
#if INVENTORY_PASS
    double quantity,rate;
#endif
    int x,y,slot,paid,opened,all,refill;
};

struct Evidence {
    double turn,clarity;
    int sellers;
    __device__ void add(float amount,float tx) {
        turn+=double(amount);
        if(amount>0.f){sellers++; clarity+=double(tx);}
    }
};

__device__ Evidence original(const Market& m,int g) {
    Evidence e{0.,0.,0};
    for(int s=0;s<m.k;++s) {
        if (m.info[m.base(s)]<0) continue;
        const float amount=m.observed[s*m.n+g];
        e.add(amount,m.peer(s,IN,g));
    }
    return e;
}

#if COOP_EVIDENCE
// The number of sales to one partner changes on payment in y. Accumulate
// the observations of the payment good in their original f64 order.
// Never subtract a small old observation from the sum of larger ones.
__device__ void refresh_evidence(const Market& m, Store& b, int g) {
    const int y=b.y;
    if(g<m.k) {
        b.evidence[g]=m.info[m.base(g)]<0 ? 0.f : m.observed[g*m.n+y];
        b.known_terms[g]=m.peer(g,IN,y);
    }
    __syncthreads();
    if(g==y) {
        Evidence e{0.,0.,0};
        for(int p=0;p<m.k;++p)e.add(b.evidence[p],b.known_terms[p]);
        b.turns[y]=e.turn; b.clarity[y]=e.clarity; b.sellers[y]=e.sellers;
    }
    __syncthreads();
}
#endif

__device__ double maximum(Market m,const Store& b,int g,const double* cfg) {
#if FULL_DAY
    if(!m.inventory)
        return b.held[g]<double(m.actor(NEED,g)) && m.pending[g]>=1.f ? m.pending[g] : 0.;
#endif
#if COOP_EVIDENCE
    const Evidence e{b.turns[g],b.clarity[g],b.sellers[g]};
#else
    const Evidence e=original(m,g);
#endif
    const double turn=e.turn,clarity=e.clarity;
    const int sellers=e.sellers;
    const double need=m.actor(NEED,g), limit=m.actor(LIMIT,g);
    const double own=b.sold[g], history=cfg[0], lower=cfg[1];
    const float sources=b.buys[g]+(cfg[2]!=0. ? 0.f : b.arrived[g]);
    const double volume=double(sources+m.actor(MADE,g));
    double target=limit;
    if (b.known>0 && sellers>0 && turn>=lower) {
        const double frequency=turn/fmax(lower*fmax(history,1.),1.);
        const double flow=(own>EPS || volume>EPS) ? fmin(own,volume)/fmax(fmax(own,volume),double(EPS)) : 1.;
        const double reliability=(clarity/sellers)*sqrt(double(sellers)/b.known)*fmax(flow,.25)*fmin(frequency,1.);
        const double scale=fmax(fmax(fmin(own,double(sources)),turn),fmax(lower,1.));
        if (reliability>double(EPS) && scale>double(EPS))
            target=limit+cfg[3]*scale*fmin(1.,reliability);
    }
    const double aspiration=cfg[4]>double(EPS)? fmax(0.,fmin(need*cfg[4],limit)):0.;
    target=fmax(target,aspiration);
    if(!(b.sold[g]>m.actor(MADE,g)-float(need) || target>limit+double(EPS) ||
           (aspiration>double(EPS) && b.held[g]<aspiration-double(EPS))))return 0.;
    return b.held[g]>=target-need ? 0. : fmax(target-b.held[g],0.);
}

__device__ Key score(const Market& m,const Store& b,int x,int s,int y) {
    float margin=m.peer(s,BID,y)/fmaxf(m.peer(s,ASK,x),EPS)*m.peer(s,IN,x);
    margin-=b.ask[y]/fmaxf(b.bid[x]*m.peer(s,OUT,y),EPS);
    if(!(margin>0.f))return 0;
    margin*=b.role[y];
    margin*=m.peer(s,ROLE,x);
    if(b.role[x]==12.f) margin/=2.f;
    if(!(margin>0.f))return 0;
    return (Key(__float_as_uint(margin))<<32) | Key(~U((x<<16)|(s<<8)|y));
}

__device__ Key quotes(const Market& m,const Store& b,int x,int y,const Four& refused) {
    Key best=0;
    if(x==y || !b.available.has(y) || refused.has(y)) return 0;
    #pragma unroll
    for(int j=0;j<W;++j) {
        U slots=b.gives[x].v[j]&b.takes[y].v[j];
        while(slots){
            const int s=32*j+__ffs(slots)-1;
            const Key key=score(m,b,x,s,y);
            if(key>best) best=key;
            slots&=slots-1;
        }
    }
    return best;
}

__device__ Key find_row(const Market& m,const Store& b,int x,const Four& refused) {
    Key best=0;
    for(int j=0;j<W;++j) {
        U ys=b.available.v[j]&~refused.v[j];
        while(ys) {
            const int y=32*j+__ffs(ys)-1;
            const Key v=quotes(m,b,x,y,refused);
            if(v>best)best=v;
            ys&=ys-1;
        }
    }
    return best;
}

__device__ Key warp_max(Key z) {
    #pragma unroll
    for(int off=16;off;off>>=1){
        Key v=__shfl_xor_sync(0xffffffffu,z,off);
        z=(v>z)?v:z;
    }
    return z;
}

#if GROUP_ROWS
// A row is re-searched only when its best payment disappears. One
// warp evaluates the remaining payment types cooperatively. New payment
// opportunities are still compared by *all* rows, including empty ones.
__device__ void replace_rows(const Market& m,Store& b,int lane,int g,bool dirty) {
    const int stripe=g>>5;
    U work=__ballot_sync(0xffffffffu,dirty);
    while(work) {
        int x=32*stripe+__ffs(work)-1;
        work&=work-1;
        Key pick=0;
        for(int y=lane;y<m.n;y+=32) {
            Key z=quotes(m,b,x,y,b.blocked[x]);
            if(z>pick) pick=z;
        }
        Key best=warp_max(pick);
        if(lane==0)b.selection[x]=best;
    }
    __syncwarp();
}
#endif

// All other lanes are waiting for the result of this binding trade.
// 'target' is a freshly recomputed quantity, never a delayed stock estimate.
__device__ int settle(const Market& m, Store& b,int a, double goal,
    const double* cfg,Key best,double* audit) {
    int v=~U(best);
    int x=v>>16, y=v&255, s=(v>>8)&255;
    const double price=m.peer(s,ASK,x), peer_bid=m.peer(s,BID,y);
    const double tx=m.peer(s,IN,x),ty=m.peer(s,OUT,y);
    const double r=(price/fmax(peer_bid*tx,double(EPS))+
                   (double(b.bid[x])*ty)/fmax(double(b.ask[y]),double(EPS)))/2.;
    double q=(b.held[y]-double(m.actor(NEED,y)))*ty/fmax(r,double(EPS));
    int code=0;
    const double min_q=cfg[5];
    if(q<=min_q)code=1;
    else {
        q=fmin(fmin(q,goal),(m.other(s,x)-double(m.peer(s,NEED,x)))*tx);
        if(q<=min_q) code=2;
        else {
            q=fmin(q,(double(m.capacity(s,y))-m.other(s,y))/fmax(r,double(EPS)));
            if(q<=min_q)code=m.peer(s,ROLE,y)==11.f?3:4;
            else {q=double(float(q-cfg[6])); if(q<min_q)code=5;}
        }
    }
    const double paid=q*r, outgoing=paid/fmax(ty,double(EPS)), sent=q/fmax(tx,double(EPS));
    const double mine=b.held[y]-outgoing, his=m.other(s,x)-sent;
#if FULL_DAY
    const bool direct=!m.inventory;
#else
    constexpr bool direct=false;
#endif
    const double mine_new=direct?b.held[x]:b.held[x]+q, his_new=m.other(s,y)+paid;
    if(code==0 && (!(mine>=0. && mine<b.held[y] && his>=0. && his<m.other(s,x)) ||
        !((direct || (isfinite(mine_new) && mine_new>b.held[x])) && isfinite(his_new) && his_new>m.other(s,y))))code=6;
    if(audit){
        audit[0]=a; audit[1]=direct?2.:1.; audit[2]=m.info[m.base(s)]; audit[3]=x;
        audit[4]=s; audit[5]=y; audit[6]=code; audit[7]=__uint_as_float(U(best>>32));
        audit[8]=goal; audit[9]=q; audit[10]=r; audit[11]=tx; audit[12]=ty;
    }
    b.x=x; b.y=y; b.slot=s; b.paid=code==0; b.opened=0; b.all=0;
    if(code==0){
#if INVENTORY_PASS
        b.quantity=q; b.rate=r;
#endif
        b.held[y]=mine; b.held[x]=mine_new;
        m.other(s,x)=his; m.other(s,y)=his_new;
        b.buys[x]+=float(q); b.sold[y]+=float(paid);
        if(!direct) b.arrived[x]+=float(q);
#if FULL_DAY
        else {
            const float left=m.pending[x]-float(q);
            m.pending[x]=left<float(min_q)?0.f:left;
        }
#endif
        m.observed[s*m.n+y]+=1.f;
        const bool ok=b.held[x]>double(m.actor(NEED,x)+1.f);
        b.all=ok && !b.available.has(x);
        b.opened=ok && m.accepts(s,x) && !b.takes[x].has(s);
        b.available.set(x,ok);
        b.available.set(y,b.held[y]>double(m.actor(NEED,y)+1.f));
        b.refill=m.supplies(s,y) && !b.gives[y].has(s);
        b.gives[x].set(s,m.supplies(s,x)); b.gives[y].set(s,m.supplies(s,y));
        b.takes[x].set(s,m.accepts(s,x)); b.takes[y].set(s,m.accepts(s,y));
    }
    // A nonrepresentable transfer requires a per-peer blacklist. Fail
    // closed and require full Rust retry rather than shrink the offer set.
    if(code==6)return -1;
    return code!=0 || (goal-q>=1. && b.held[y]<1.);
}


#if SHARED_COUNTER
// One lane in one block owns the proposed transaction. A counterparty
// has just one balance, however many people were quoted the same stock.
// Never wait holding a second lock, or across a warp/block barrier.
struct Counters {
    int* locks;
    volatile double* balances;
    int* serial;
    int* tickets;
    int* misses;
    int spin_limit;
#if INVENTORY_PASS
    float* goods;
    float* history;
    const int* back;
    double* lost;
#if FULL_DAY
    DayBank day;
#endif
#if LIFT_JOURNAL
    unsigned* heads;
    Key* entries;
    unsigned* cursor;
    unsigned capacity;

    // There is only one writer per slot. The actor is private, the
    // counterparty locked. No concurrent reader until the next kernel.
    __device__ void post(int edge,int good) const {
        const unsigned at=atomicAdd(cursor,1u);
        if(at>=capacity)return; // A high-water failure rejects the entire pass.
        entries[at]=(Key(heads[edge])<<8)|unsigned(good);
        heads[edge]=at+1u;
    }
#endif
#endif
};

__device__ int claim(const Market& m, Store& b, int actor, double goal,
                     const double* cfg,Key best,double* audit,Counters bank,int idx) {
    const int v=~U(best);
    const int x=v>>16, y=v&255, s=(v>>8)&255;
    const int p=int(m.info[m.base(s)]);
    int blocked=0;
    while(atomicCAS(bank.locks+p,0,1)!=0) {
        if(++blocked>=bank.spin_limit)return -3;
        __nanosleep(64);
    }
    __threadfence();
    volatile double* cell=bank.balances+p*m.n;
    m.other(s,x)=cell[x];
    m.other(s,y)=cell[y];
    int result=0;
    if(!m.supplies(s,x) || !m.accepts(s,y)){
        // A freshness check, not a rejected negotiation. Only two
        // new observations. Supply(x) and acceptance(y) were open:
        // only supply(y) and acceptance(x) can be newly available.
#if LOCAL_REFRESH
        b.all=0;
        b.opened=b.available.has(x) && m.accepts(s,x) && !b.takes[x].has(s);
        b.refill=m.supplies(s,y) && !b.gives[y].has(s);
#endif
        b.gives[x].set(s,m.supplies(s,x)); b.gives[y].set(s,m.supplies(s,y));
        b.takes[x].set(s,m.accepts(s,x)); b.takes[y].set(s,m.accepts(s,y));
        b.paid=0;b.x=x;b.y=y;b.slot=s;
        if(audit){
            audit[0]=actor; audit[1]=1; audit[2]=p; audit[3]=x;
#if FULL_DAY
            audit[1]=m.inventory?1:2;
#endif
            audit[4]=s; audit[5]=y; audit[6]=7;
            audit[7]=__uint_as_float(U(best>>32));audit[8]=goal;
            audit[9]=cell[x];audit[10]=cell[y];
            audit[11]=m.peer(s,IN,x);audit[12]=m.peer(s,OUT,y);
        }
        result=2;
    } else {
        result=settle(m,b,actor,goal,cfg,best,audit);
        if(b.paid){
            cell[x]=m.other(s,x);
            cell[y]=m.other(s,y);
#if INVENTORY_PASS
            // The current customer is exclusively owned by this block.
            // No other active customer can be a direct neighbour.
            const double trade=b.quantity;
            const double receipt=trade*b.rate;
            const int reverse=bank.back[actor*m.k+s];
#if FULL_DAY
            bank.day.record(m.n,m.k,actor,p,s,reverse,x,y,trade,b.rate,m.peer(s,IN,x),
                m.peer(s,OUT,y),b.bid[x],b.ask[y],m.peer(s,BID,y),m.peer(s,ASK,x),
                __uint_as_float(U(best>>32)));
#else
            float* product=bank.goods+p*9*m.n;
            product[SALES*m.n+x]+=float(trade/fmax(double(m.peer(s,IN,x)),double(EPS)));
            product[BUYS*m.n+y]+=float(receipt);
            product[INFLOW*m.n+y]+=float(receipt);
#endif
#if LIFT_JOURNAL
            if(reverse>=0)bank.post(p*m.k+reverse,x);
            bank.post(actor*m.k+s,y);
#else
#if !PAGES
            if(reverse>=0)bank.history[(p*m.k+reverse)*m.n+x]+=1.f;
            bank.history[(actor*m.k+s)*m.n+y]+=1.f;
#endif
#endif
            bank.lost[actor*m.n+x]+=trade/fmax(double(m.peer(s,IN,x)),double(EPS))-trade;
            bank.lost[actor*m.n+y]+=receipt/fmax(double(m.peer(s,OUT,y)),double(EPS))-receipt;
#endif
        }
    }
    // Diagnostic ticket serialises only the receipt, never the search.
    if(audit)bank.tickets[idx]=atomicAdd(bank.serial,1);
#if !FULL_DAY
    bank.misses[idx]=blocked;
#endif
    __threadfence();
    atomicExch(bank.locks+p,0);
    return result;
}
#endif

// Grid = one agent for each sampled live turn. Correctness requires a
// separate private counterparty image for each such opening: two sampled
// turns are not concurrent writers to the original economy.
extern "C" __global__ void inventory(int n,int k,int limit,int tracing,
        const int* ids,const double* cfg,const float* info,const double* opening,
        double* stock,float* observations,int* counts,double* decisions,int* payments, double* compact
#if SHARED_COUNTER
        ,int* locks,double* balances,int* serial,int* tickets,int* misses,int spins
#if INVENTORY_PASS
        ,float* products,float* record,const int* back,double* losses,int* status
#if FULL_DAY
        ,int inventory_stage,float* pending,float* cells,double* memory,float* visits,float* bought,
        double* scores,double* daily,CUSTOMER_ARGS
#if PAGES
        ,BOOK_INPUTS
#endif
#endif
#if LIFT_JOURNAL
        ,unsigned* heads,Key* entries,unsigned* cursor,unsigned capacity
#endif
#endif
#endif
#if PHASES
        ,Key* samples
#endif
        ) {
    const int a=blockIdx.x,g=threadIdx.x;
    __shared__ Store b;
    __shared__ int forbid;
#if PHASES
    // Diagnostic build only. One clock, on the same SM throughout a
    // block. Count time *including* all phase-finish waits.
    Key measure[8]={};
    Key since=clock64();
    #define END_PHASE(i) do { __syncthreads(); if(!g){Key now=clock64(); measure[i]+=now-since; since=now;} } while(false)
#else
    #define END_PHASE(i)
#endif
    const int off=a*n*(k+1);
    const Market m{n,k,info+a*(9*n+k*(1+8*n)),stock+off,observations+a*k*n
#if FULL_DAY
        ,pending+ids[a]*n,inventory_stage
#endif
    };
    Four refused;
    refused.zero();
    if(g<n){
        b.held[g]=opening[off+g]; b.bid[g]=m.actor(BID,g);
        b.ask[g]=m.actor(ASK,g); b.role[g]=m.actor(ROLE,g);
        b.sold[g]=m.actor(SALES,g); b.buys[g]=m.actor(BUYS,g);
        b.arrived[g]=m.actor(INFLOW,g);
        b.takes[g].zero(); b.gives[g].zero();
        for(int s=0;s<k;s++){
            m.other(s,g)=opening[off+(s+1)*n+g];
            m.observed[s*n+g]=m.peer(s,SOLD,g);
            if(m.info[m.base(s)]>=0.f){
                b.takes[g].set(s,m.accepts(s,g));
                b.gives[g].set(s,m.supplies(s,g));
            }
        }
    }
    if(!g){
        b.stop=0; b.known=0; b.available.zero();
        for(int s=0;s<k;s++)b.known+=(m.info[m.base(s)]>=0.f);
        for(int z=0;z<n;z++)b.available.set(z,opening[off+z]>double(m.actor(NEED,z)+1.f));
    }
    __syncthreads();
#if COOP_EVIDENCE
    if(g<n){
        Evidence e=original(m,g);
        b.turns[g]=e.turn;b.clarity[g]=e.clarity;b.sellers[g]=e.sellers;
    }
#endif
    double target=g<n ? maximum(m,b,g,cfg) : 0.;
    END_PHASE(0);
    Key head=target>0.?find_row(m,b,g,refused):0;
    END_PHASE(1);
#if GROUP_ROWS
    b.blocked[g].zero();
#endif
    int tried=0,settled=0,outdated=0;
    while(true){
        Key candidate=warp_max(head);
        if((g&31)==0)b.winners[g>>5]=candidate;
        __syncthreads();
        if(g==0) {
            Key best=b.winners[0];
            for(int j=1;j<4;j++) if(b.winners[j]>best)best=b.winners[j];
            b.choice=best;
            if(best && tried>=limit)b.stop=1;
        }
        __syncthreads();
        END_PHASE(2);
        if(!b.choice || b.stop)break;
        if(head==b.choice) {
#if SHARED_COUNTER
            const Counters bank{locks,balances,serial,tickets,misses,spins
#if INVENTORY_PASS
                ,products,record,back,losses
#if FULL_DAY
                ,{cells,memory,visits,bought,scores,CUSTOMERS,daily,inventory_stage
#if PAGES
                    ,BOOK_STATE
#endif
                }
#endif
#if LIFT_JOURNAL
                ,heads,entries,cursor,capacity
#endif
#endif
            };
            forbid=claim(m,b,ids[a],target,cfg,head,
                tracing==1?decisions+13*(a*limit+tried):nullptr,bank,a*limit+tried);
#else
            forbid=settle(m,b,ids[a],target,cfg,head,
                tracing==1?decisions+13*(a*limit+tried):nullptr);
#endif
            if(tracing==2 && forbid>=0){
                // Save just the chosen peer, products, terms and outcome.
                // The exact trace uses the separate 13-field format.
                const int code=~U(head);
                const int x=code>>16,y=code&255,s=(code>>8)&255;
                double *r=compact+4*(a*limit+tried);
                r[0]=double(code);
                r[1]=double(b.paid);
                r[2]=b.held[x]; r[3]=b.held[y];
            }
        }
        __syncthreads();
        // Every lane tested the same stop value before entering settle.
        // On arithmetic/lock failure abandon the entire group, not a row.
        if(forbid<0){
            if(!g)b.stop=forbid==-3?3:2;
            break;
        }
        END_PHASE(3);
        tried++;
        settled+=b.paid;
        outdated+=(forbid==2);
#if SHARED_COUNTER && !LOCAL_REFRESH
        if(forbid==2){
            head=target>0.?find_row(m,b,g,refused):0;
            END_PHASE(7);
            continue;
        }
#endif
#if COOP_EVIDENCE
        if(b.paid)refresh_evidence(m,b,g);
#endif
        END_PHASE(4);
#if GROUP_ROWS
        bool dirty=false;
#endif
        if(g<n) {
            const int x=b.x,y=b.y,s=b.slot;
            if(g==x && forbid==1)refused.set(y,true);
            const bool learned=b.paid || forbid==2;
#if PRESERVE
            // A successful delivery can shrink the winner's supply but
            // cannot improve a competitor's terms for the same x. The
            // only newly spendable good is x, and x cannot pay for x.
            const bool had_need=target>0.;
            if(b.paid && (g==x||g==y))target=maximum(m,b,g,cfg);
            const int preferred=(~U(head)>>8)&255;
            const int method=~U(head)&255;
            const bool lost=head && (!b.available.has(method)
                || !b.gives[g].has(preferred) || !b.takes[method].has(preferred)
                || refused.has(method));
            if(!(target>0.))head=0;
            else if(!had_need || lost || (learned && g==y && b.refill)){
#if GROUP_ROWS
                dirty=true;
#else
                head=find_row(m,b,g,refused);
#endif
            } else if(learned && g!=x){
                if(b.all){
                    const Key v=quotes(m,b,g,x,refused);
                    if(v>head)head=v;
                } else if(b.opened && b.gives[g].has(s) && !refused.has(x)) {
                    const Key v=score(m,b,g,s,x);
                    if(v>head)head=v;
                }
            }
#else
            if(g==x || (g==y && b.paid)){
                if(b.paid)target=maximum(m,b,g,cfg);
#if GROUP_ROWS
                dirty=target>0.;
                head=0;
#else
                head=target>0.?find_row(m,b,g,refused):0;
#endif
            } else if(b.paid && target>0.) {
                // Issuing y can only delete y opportunities elsewhere.
                // Acquiring x can add x offers everywhere or at this peer.
                if(head && int(~U(head)&255)==y &&
                    (!b.available.has(y) || !b.takes[y].has((~U(head)>>8)&255))){
#if GROUP_ROWS
                    dirty=true;
#else
                    head=find_row(m,b,g,refused);
#endif
                } else if(b.all) {
                    const Key v=quotes(m,b,g,x,refused);
                    if(v>head)head=v;
                } else if(b.opened && b.gives[g].has(s) && !refused.has(x)) {
                    const Key v=score(m,b,g,s,x);
                    if(v>head)head=v;
                }
            }
#endif
        }
#if GROUP_ROWS
        END_PHASE(5);
        b.blocked[g]=refused;
        __syncwarp();
        replace_rows(m,b,g&31,g,dirty);
        if(dirty)head=b.selection[g];
#endif
        END_PHASE(6);
    }
    if(g<n) m.stocks[g]=b.held[g];
#if INVENTORY_PASS
    // A group boundary publishes each owner's updated wallet before any
    // later group assembles an opening. Seller credits were already posted.
    const int ident=ids[a];
    if(g<n){
        balances[ident*n+g]=b.held[g];
#if !FULL_DAY
        float* self=products+ident*9*n;
        self[SALES*n+g]=b.sold[g];
        self[BUYS*n+g]=b.buys[g];
        self[INFLOW*n+g]=b.arrived[g];
#endif
    }
    if(!g){
        status[3*ident]=b.stop ? -b.stop : tried;
        status[3*ident+1]=settled;
        status[3*ident+2]=outdated;
    }
#endif
    if(!g) {
        counts[a]=b.stop ? -b.stop : tried;
        payments[a]=settled;
#if PHASES
        for(int i=0;i<8;i++)samples[a*8+i]=measure[i];
#endif
        #undef END_PHASE
    }
}

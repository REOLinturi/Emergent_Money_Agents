// Independent observer. The existing diagnostic tape is read only AFTER settlement.
// No writes to model inputs, address books, ledgers or the service order.
using U64 = unsigned long long;
constexpr int G=100;
enum Column {PAY, DIRECT, ACTIVE, CHANGE, PAY_NET, DIRECT_NET, ACTIVE_NET, CHANGE_NET,
             PAY_LOSS, LEG_LOSS, PAY_VALUE, CHANGE_VALUE, PAY_RETAIL, CHOSEN_RETAIL,
             PAY_PEOPLE, PAY_RECIPIENTS, PAY_DIVERSE, PAY_MULTIPLE_PEERS, PAY_BOTH,
             ALL_PAYEES, OFFERING, ACQUIRE, SUPPLY, TURNOVER, TURNOVER_VALUE,
             PRIOR, PRIOR_VALUE, UNILATERAL, PAY_EDGES, DIRECT_EDGES, ACTIVE_EDGES, CHANGE_EDGES,
             PAIR_GOOD, SAME_TWO, OTHER_TWO, SAME_THREE, OTHER_THREE, SAME_CENTRES, OTHER_CENTRES, NDAY};
enum Field {OWN_OUT, INV_OUT, OWN_GOT, INV_GOT, MY_FEE, THEIR_FEE, PARTY, ITEM, NW};
enum Route {ISSUED, OUTSIDE, THIRD, MEDIUM, DISTRIBUTION, MEDIUM_NET, DISTRIBUTION_NET, NR};
constexpr int AGG=128;

// Map a (person, good, partner) or (person, good, other good) position
// to one lossless entry. Zero is reserved for an empty cell.
struct Book {
    U64 *keys;
    double *sent, *got;
    U64 mask;
    int *fault;
    __device__ void post(int position,int other,double amount,bool out) const {
        U64 key=(U64(position+1)<<18)|U64(other);
        U64 slot=((key^(key>>19))*0x9e3779b97f4a7c15ull);
        slot=(slot^(slot>>30))&mask;
        for(int i=0;i<512;i++,slot=(slot+1)&mask){
            U64 was=atomicCAS(keys+slot,0ull,key);
            if(!was || was==key) {
                atomicAdd((out?sent:got)+slot,amount);
                return;
            }
        }
        atomicExch(fault,1);
    }
    __device__ void leg(int a,int b,int g,int counter,double amount,bool out) const {
        post(a*G+g,b,amount,out);
        post(a*G+g,131072+counter,amount,out);
    }
};

__device__ void first_or_other(int* cell,int id,int flag,int* bits) {
    int was=atomicCAS(cell,-1,id);
    if(was!=-1 && was!=id)atomicOr(bits,flag);
}

// One block per owner's actual turn, NOT a scan of all 10,000 proposals.
// Only the two trading legs of accepted exchanges enter the accounts.
extern "C" __global__ void count_legs(int n,int cap,int stage,
        const int* ids,const int* lengths,const double* records,
        const float* asks,const int* finished,const int* links,const int* reverse,
        double* cash, int* flags,int* first,double* daily,int* goods_seen,double* ledger,
        U64* keys,double* sent,double* got,U64 mask,int* fault,unsigned* pair_goods) {
    int slot=blockIdx.x;
    int owner=ids[slot], length=lengths[slot];
    if(length<0 || length>cap){atomicExch(fault,2); return;}
    int size=n*G;
    const Book bank{keys,sent,got,mask,fault};
    // Stripe hot products across 128 partials, incl. g0 and dominant media.
    double* out=daily+((owner%AGG)*NDAY*G);
    // Count each directed buyer/partner/good once per stage and side even
    // if the same basket produces thousands of small, genuine agreements.
    __shared__ unsigned seen[2*G*4];
    for(int j=threadIdx.x;j<2*G*4;j+=blockDim.x)seen[j]=0;
    __syncthreads();
    for(int i=threadIdx.x;i<length;i+=blockDim.x){
        const double* r=records+(slot*cap+i)*13;
        if(r[6]!=0.) continue;
        int b=int(r[2]), x=int(r[3]), y=int(r[5]), friend_slot=int(r[4]);
        if(r[0]!=owner || r[1]!=(stage?1.:2.) || x==y || x<0 || x>=G ||
           y<0 || y>=G || b<0 || b>=n || b==owner || friend_slot<0 || friend_slot>=G ||
           links[owner*G+friend_slot]!=b || !(r[11]>0. && r[11]<=1. && r[12]>0. && r[12]<=1.)){
            atomicExch(fault,3);continue;
        }
        double q=r[9], z=q*r[10];
        double debit=z/fmax(r[12],double(1.e-6f)), give=q/fmax(r[11],double(1.e-6f));
        int a=owner*G+y, p=b*G+x, bx=b*G+y, ax=owner*G+x;
        double price=double(asks[a]);
        if(!(q>0. && z>0. && debit>=z && give>=q && price>0. &&
             isfinite(debit) && isfinite(give) && isfinite(price))){
            atomicExch(fault,4); continue;
        }
        atomicAdd(out+(stage?ACTIVE:DIRECT)*G+x,1.);
        atomicAdd(out+(stage?CHANGE:PAY)*G+y,1.);
        atomicAdd(out+(stage?ACTIVE_NET:DIRECT_NET)*G+x,q);
        atomicAdd(out+(stage?CHANGE_NET:PAY_NET)*G+y,z);
        atomicAdd(out+LEG_LOSS*G+x,give-q);
        atomicAdd(out+LEG_LOSS*G+y,debit-z);
        atomicAdd(out+(stage?CHANGE_VALUE:PAY_VALUE)*G+y,price*debit);
        int rev=reverse[owner*G+friend_slot];
        if(rev<0)atomicAdd(out+UNILATERAL*G+y,1.);
        const unsigned bit=1u<<(friend_slot&31);
        if(!(atomicOr(seen+4*y+(friend_slot>>5),bit)&bit))
            atomicAdd(out+(stage?CHANGE_EDGES:PAY_EDGES)*G+y,1.);
        if(!(atomicOr(seen+4*(G+x)+(friend_slot>>5),bit)&bit))
            atomicAdd(out+(stage?ACTIVE_EDGES:DIRECT_EDGES)*G+x,1.);
        // A reciprocal edge has two local addresses. Only in that case
        // does the lower person's slot also cover the opposite direction.
        int edge=(rev>=0 && b<owner)?b*G+rev:owner*G+friend_slot;
        const unsigned bitx=1u<<(x&31),bity=1u<<(y&31);
        if(!(atomicOr(pair_goods+4*edge+(x>>5),bitx)&bitx))atomicAdd(out+PAIR_GOOD*G+x,1.);
        if(!(atomicOr(pair_goods+4*edge+(y>>5),bity)&bity))atomicAdd(out+PAIR_GOOD*G+y,1.);
        // All credit/debit statistics use the opening personal sale quote.
        atomicAdd(out+TURNOVER*G+x,give);
        atomicAdd(out+TURNOVER*G+y,debit);
        atomicAdd(out+TURNOVER_VALUE*G+x,give*double(asks[p]));
        atomicAdd(out+TURNOVER_VALUE*G+y,debit*price);
        atomicOr(flags+bx,1);
        int paid_flags=atomicOr(flags+a,2);
        atomicOr(flags+p,4);
        int stock_flags=atomicOr(flags+ax,8);
        if(stage) {
            // Look at the previous accepted agreement in this same turn.
            // An adjacent product match alone does NOT prove lot provenance.
            for(int j=i-1;j>=0;--j) {
                const double* last=records+(slot*cap+j)*13;
                if(last[6]!=0.)continue;
                if(int(last[3])==y) {
                    bool same=int(last[2])==b, inverse=int(last[5])==x;
                    int kind=inverse?(same?SAME_TWO:OTHER_TWO):(same?SAME_THREE:OTHER_THREE);
                    atomicAdd(out+kind*G+y,1.);
                    if(!inverse){
                        int flag=same?512:1024;
                        if(!(atomicOr(flags+a,flag)&flag))
                            atomicAdd(out+(same?SAME_CENTRES:OTHER_CENTRES)*G+y,1.);
                    }
                }
                break;
            }
            if(stock_flags&256)atomicAdd(out+CHOSEN_RETAIL*G+x,1.);
            atomicAdd(ledger+OWN_GOT*size+ax,q);
            bank.leg(owner,b,x,y,q,false);
        } else {
            if(paid_flags&256)atomicAdd(out+PAY_RETAIL*G+y,1.);
            atomicAdd(out+PAY_LOSS*G+y,debit-z);
            atomicAdd(cash+a,debit);
            atomicOr(flags+bx,16);
            atomicOr(flags+a,32);
            first_or_other(first+a,b,64,flags+a);
            first_or_other(first+size+a,x,128,flags+a);
            atomicExch(goods_seen+y*G+x,1);
        }
        // No neighbour can be in this group. The first receipt may precede the own turn.
        if(!finished[b])atomicAdd(cash+size+bx,z);
        atomicAdd(ledger+OWN_OUT*size+a,debit);
        atomicAdd(ledger+INV_OUT*size+p,give);
        atomicAdd(ledger+INV_GOT*size+bx,z);
        atomicAdd(ledger+MY_FEE*size+a,debit-z);
        atomicAdd(ledger+THEIR_FEE*size+p,give-q);
        bank.leg(owner,b,y,x,debit,true);
        bank.leg(b,owner,x,y,give,true);
        bank.leg(b,owner,y,x,z,false);
    }
}

// Direct purchases consume x. y paid out of the participant's inherited
// position cannot be identified exactly; give every earlier receipt credit.
extern "C" __global__ void finish_daily(int n,const int* flags,const double* cash,
        const float* asks,const double* opening,double* daily) {
    int g=threadIdx.x;
    if(g>=G)return;
    const int size=n*G;
    double* out=daily+blockIdx.x*NDAY*G+g;
    double payer=0,recipient=0,diverse=0,multiple=0,both=0,prior=0,value=0;
    double all_payees=0,offering=0,acquire=0,supply=0;
    for(int p=blockIdx.x;p<n;p+=AGG) {
        int i=p*G+g,f=flags[i];
        payer+=bool(f&32);recipient+=bool(f&16);
        diverse+=bool(f&128);multiple+=bool(f&64);both+=((f&192)==192);
        all_payees+=bool(f&1);offering+=bool(f&2);
        acquire+=bool(f&8);supply+=bool(f&4);
        double paid=cash[i],early=cash[i+size];
        double lower=fmax(0.,paid-early-1.e-7-1.e-9*(opening[i]+paid+early));
        prior+=lower;value+=lower*asks[i];
    }
    out[PAY_PEOPLE*G]=payer;out[PAY_RECIPIENTS*G]=recipient;
    out[PAY_DIVERSE*G]=diverse;out[PAY_MULTIPLE_PEERS*G]=multiple;
    out[PAY_BOTH*G]=both;out[ALL_PAYEES*G]=all_payees;out[OFFERING*G]=offering;
    out[ACQUIRE*G]=acquire;out[SUPPLY*G]=supply;
    out[PRIOR*G]=prior;out[PRIOR_VALUE*G]=value;
}

// Credit even an impossible reversal across time, just as in G71. Each
// (agent,good) receives separate credits by counterparty and countergood.
extern "C" __global__ void returns(int count,int size,const U64* keys,
        const double* sent,const double* got,double* ledger) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=count || !keys[i])return;
    double same=fmin(sent[i],got[i]);
    if(same>0.) {
        int cell=int(keys[i]>>18)-1;
        atomicAdd(ledger+((keys[i]&131072ull)?ITEM:PARTY)*size+cell,same);
    }
}
extern "C" __global__ void finish_routes(int n,int span,const double* v,const double* opening,
        const double* made,const float* price,double* out,int* fault) {
    int g=threadIdx.x;
    if(g>=G)return;
    int size=n*G;
    double mass[NR]={}, value[NR]={};
    for(int a=blockIdx.x;a<n;a+=AGG){
        int i=a*G+g;
        const double* t=v+i;
        double issued=t[OWN_OUT*size]+t[INV_OUT*size],credit=t[OWN_GOT*size]+t[INV_GOT*size];
        double eps=1.e-5*span+1.e-5*made[i]+1.e-9*(opening[i]+credit+issued);
        double free=opening[i]+made[i]+eps;
        double outside=fmax(0.,issued-free);
        double allowed=free+t[PARTY*size]+t[ITEM*size];
        double other=fmax(0.,issued-allowed);
        double medium=fmax(0.,t[OWN_OUT*size]-allowed-t[OWN_GOT*size]);
        double supply=fmax(0.,t[INV_OUT*size]-allowed-t[INV_GOT*size]);
        if(outside>credit+eps || medium+supply>other+eps || medium>t[INV_GOT*size]+eps ||
           supply>t[OWN_GOT*size]+eps || t[MY_FEE*size]+t[THEIR_FEE*size]>issued+eps)
            atomicExch(fault,5);
        double vals[NR]={issued,outside,other,medium,supply,fmax(0.,medium-t[MY_FEE*size]),
                          fmax(0.,supply-t[THEIR_FEE*size])};
        for(int j=0;j<NR;j++){
            mass[j]+=vals[j];
            value[j]+=vals[j]*price[i];
        }
    }
    for(int j=0;j<NR;j++){
        out[(blockIdx.x*2*NR+j)*G+g]=mass[j];
        out[(blockIdx.x*2*NR+j+NR)*G+g]=value[j];
    }
}

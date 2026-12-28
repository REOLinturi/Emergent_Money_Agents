// Single-day closure for a connected lift. Original input tables can be
// shared, but every active owner has a separate chronological journal.
// A receipt is read by its seller before that person's turn. After their
// turn only the live wallet and published quote can affect another turn.
constexpr int B=10000;
struct Receipt {
    double paid;
    float q,tx,bid_value,ask_value;
    int xy,next;
};
static_assert(sizeof(Receipt)==32,"Unexpected layout");

struct DayBank {
    float *cells;
    double *memory;
    float *history;
    double *sums;
    int inventory;
    const int *rank;
    Receipt *events;
    int *head,*tail;
    unsigned *top;
    unsigned capacity;

    __device__ void record(int n,int k,int a,int p,int s,int reverse,
                           int x,int y,double q,double r,float in,float out,
                           float bid,float ask,float their_bid,float their_ask,
                           float merit) const {
        using namespace closing;
        const int row=blockIdx.x;
        // VALUES
        float* self=cells+row*MEMORY0*n;
        // SELF
        self[PURCHASE_TIMES*n+x]+=1.f;
        self[SALES_TIMES*n+y]+=1.f;
        memory[(row*9+0)*n+y]+=debit;
        memory[(row*9+1)*n+x]+=q;
        memory[(row*9+8)*n+y]+=paid;
        const int edge=row*k+s;
        float* h0=history+edge*402;
        h0[0]+=1.f;
        h0[2+x]+=1.f;
        h0[102+y]+=1.f;

        // Only the seller lock holder appends. A release to an already
        // closed seller cannot affect today's published terms.
        if(rank[p]>rank[a]){
            unsigned j=atomicAdd(top,1u);
            if(j>=capacity){atomicExch(top+1,1u);return;}
            if(double(float(q))!=q){atomicExch(top+1,2u);return;}
            Receipt one{paid,float(q),in,t,w,(x<<16)|(y<<8)|(reverse+1),-1};
            events[j]=one;
            int last=tail[p];
            if(last<0)head[p]=j;
            else events[last].next=j;
            tail[p]=j;
        }
        double* summary=sums+row*DAY_TOTALS;
        summary[VOLUME]+=q;
        if(inventory)summary[STORED]+=q;
        summary[STORED]+=paid;
        summary[LAST_PEER]=p;summary[LAST_SLOT]=s;summary[LAST_X]=x;summary[LAST_Y]=y;
        summary[LAST_Q]=q;summary[LAST_SCORE]=merit;
        summary[DIRECTED_COUNT]+=int(reverse<0);
    }
};
#undef POST
// INVENTORY
namespace owners {
using namespace closing;
enum Calendar { LEVEL,TREND,DEBT,TIME,TIMEOUTS,FAILED,SPOILED,STRIDE };
enum Rules { BUDGET, UP, DOWN, PROMOTE, MILD_UP, MILD_DOWN, SWITCH, HISTORY };

// OPERATIONS
// P=5 public rows are the only product terms needed by other buyers.
extern "C" __global__ void start(const double* stock,const float* original,
        double* bank,float* terms,int* head,int* tail) {
    const int a=blockIdx.x,g=threadIdx.x;
    if(g>=100)return;
    if(!g)head[a]=tail[a]=-1;
    bank[a*100+g]=stock[(a%B)*100+g];
    const float* z=original+(a%B)*MEMORY0*100+g;
    float* dest=terms+a*500+g;
    dest[0]=z[EFFECTIVE_NEED*100];
    dest[100]=z[PURCHASE_PRICE*100];
    dest[200]=z[SALES_PRICE*100];
    dest[300]=z[closing::ROLE*100];
    dest[400]=z[STOCK_LIMIT*100];
}

extern "C" __global__ void restore(const int* ids,const int* links,const int* back,
        const float* source,const double* mem,const float* period,
        const float* visits,const float* bought,const float* sold,
        float* cells,double* memory,float* calendar,float* history,double* total) {
    int i=blockIdx.x,s=blockIdx.y,g=threadIdx.x;
    if(g>=100)return;
    int a=ids[i],p=a%B;
    if(s==100){
        for(int j=0;j<MEMORY0;j++)cells[(i*MEMORY0+j)*100+g]=source[(p*MEMORY0+j)*100+g];
        for(int j=0;j<9;j++)memory[(i*9+j)*100+g]=mem[(p*9+j)*100+g];
        if(g<STRIDE)calendar[i*STRIDE+g]=period[p*STRIDE+g];
        if(g<DAY_TOTALS)total[i*DAY_TOTALS+g]=0.;
    }else{
        const int j=i*100+s,e=p*100+s,rev=back[a*100+s];
        float *h=history+j*402;
        h[2+g]=bought[e*100+g];
        h[102+g]=sold[e*100+g];
        if(!g)h[0]=visits[e];
        if(rev>=0){
            int other=(links[a*100+s]%B)*100+rev;
            h[202+g]=bought[other*100+g];
            h[302+g]=sold[other*100+g];
            if(!g)h[1]=visits[other];
        }
    }
}

extern "C" __global__ void open_sales(const int* ids,int count,const int* head,
        const Receipt* events,unsigned* top,float* cells,double* memory,float* history,
        int* seen) {
    const int i=blockDim.x*blockIdx.x+threadIdx.x,n=100;
    if(i>=count)return;
    int a=ids[i],hits=0;
    float* peer=cells+i*MEMORY0*n;
    for(int j=head[a];j>=0;){
        if(unsigned(j)>=top[0] || j>=int(top[2]) || ++hits>int(top[0])){
            atomicExch(top+1,3u);return;
        }
        Receipt v=events[j];
        const int x=v.xy>>16,y=(v.xy>>8)&255,s=(v.xy&255)-1;
        const float t=v.bid_value,w=v.ask_value;
        const double q=v.q,paid=v.paid,sent=q/fmax(double(v.tx),closing::EPS);
        // PEER
        if(s>=0){
            float* h=history+(i*100+s)*402;
            h[0]+=1.f;h[1]+=1.f;
            h[2+y]+=1.f; h[102+x]+=1.f;
            h[202+x]+=1.f; h[302+y]+=1.f;
        }
        j=v.next;
    }
    seen[a]=hits;
}
#undef POST

// Both public quotes are frozen at the last close of the quoting party.
// If that party went first, our own signal at their close is yesterday's.
// There is only one possible source of today's trades on that particular
// edge: that earlier trader. We received all those same receipts.
extern "C" __global__ void assemble(const int* ids,const int* links,const int* back,
        const int* rank,const float* original,const double* sig0,const float* tx,
        const double* params,const float* cells,const float* history,
        const double* wallet,const float* terms,float* out,double* image,int stage) {
    const int i=blockIdx.x,s=blockIdx.y-1,g=threadIdx.x,n=100;
    if(g>=n)return;
    const int a=ids[i],p=s<0?a:links[a*n+s];
    float* dest=out+i*81000;
    image[(i*101+s+1)*n+g]=wallet[p*n+g];
    if(s<0){
        const float* z=cells+i*MEMORY0*n+g;
        dest[g]=z[EFFECTIVE_NEED*n];
        dest[n+g]=stage?fminf(z[PURCHASE_PRICE*n],z[SALES_PRICE*n]):z[PURCHASE_PRICE*n];
        dest[n*2+g]=z[SALES_PRICE*n];
        dest[n*3+g]=z[closing::ROLE*n];
        dest[n*4+g]=z[STOCK_LIMIT*n];
        dest[n*5+g]=z[RECENT_SALES*n];
        dest[n*6+g]=z[RECENT_PURCHASES*n];
        dest[n*7+g]=z[RECENT_INVENTORY_INFLOW*n];
        dest[n*8+g]=z[RECENT_PRODUCTION*n];
        return;
    }
    dest+=900+s*801;
    if(!g)*dest=float(p);
    dest++;
    for(int j=0;j<5;j++)dest[n*j+g]=terms[p*500+n*j+g];
    int rev=back[a*n+s];
    const float* h=history+(i*n+s)*402;
    dest[5*n+g]=tx[((a%B)*n+s)*n+g];
    float other=float(params[INITIAL_TRANSPARENCY_FOR_EXECUTION]);
    if(rev>=0){
        if(rank[p]>rank[a])other=tx[((p%B)*n+rev)*n+g];
        else{
            double value=params[INITIAL_TRANSPARENCY_FOR_EXECUTION];
            const double times=h[1];
            if(times>0.)value+=((1.-value)*.7)*(times/(times+n));
            double product=double(h[202+g]+h[302+g]);
            value+=((1.-value)*.7)*(product/fmax(product+4.,closing::EPS));
            value+=((1.-value)*params[ENDOGENOUS_STANDARDIZATION_STRENGTH])*sig0[(a%B)*n+g];
            if(original[((p%B)*MEMORY0+TALENT_MASK)*n+g]>0.f)value+=(1.-value)*.5;
            other=float(fmin(value,1.));
        }
    }
    dest[6*n+g]=other;
    dest[7*n+g]=h[102+g];
}

// Close only the fields needed by later quotes in this single day.
// Reuse the full G60 learn function including all private price memories.
extern "C" __global__ void close_quote(const int* ids,const double* params,
        const float* cells,const double* memory,double* wallet,float* terms,
        float* debug) {
    int i=blockIdx.x,g=threadIdx.x,n=100;
    if(g>=n)return;
    int a=ids[i];
    double before[FIELDS],after[FIELDS];
    #pragma unroll
    for(int k=0;k<MEMORY0;k++)before[k]=cells[(i*MEMORY0+k)*n+g];
    before[STOCK]=wallet[a*n+g];
    #pragma unroll
    for(int k=0;k<9;k++)before[MEMORY0+k]=memory[(i*9+k)*n+g];
    closing::learn(params,n,g,before,after,1);
    float* out=terms+a*500+g;
    out[0]=float(after[EFFECTIVE_NEED]);
    out[n]=float(after[PURCHASE_PRICE]);
    out[2*n]=float(after[SALES_PRICE]);
    out[3*n]=float(after[closing::ROLE]);
    out[4*n]=float(after[STOCK_LIMIT]);
    wallet[a*n+g]=after[STOCK];
    debug[i*n+g]=float(after[SPOILAGE]);
}
} // namespace owners

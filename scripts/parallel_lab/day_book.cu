// Owner arrays and helpers are compiled into a separate namespace.
// The basket stage also works independently in the replay tools.
enum Daily {
    WANTED, FROM_STOCK, SELF_MADE, UNSOLD, VOLUME, STORED,
    LAST_PEER, LAST_SLOT, LAST_X, LAST_Y, LAST_Q, LAST_SCORE, DIRECTED_COUNT, DAY_TOTALS
};
// Both sides get their own receipt. A seller can serve several clients
// concurrently, but one sale (including both debits and both credits) is
// the unit of ownership. All peer writes here occur under its one lock.
// A caller can be valued as a counterparty but never buys a reciprocal
// address. The edge index belongs to the caller; only the person served
// reads the private profit and can nominate that caller after the session.
struct Incoming {
    int active;
    volatile int* first;
    volatile int* last;
    volatile int* next;
    volatile double* gain;
    int* overflow;
    int recognise;
    volatile float* calls;

    __device__ void remember(int k,int edge,int p,int reverse,double value,
                             volatile double* score) const {
        // One private, decayed count of completed exchanges with this
        // caller. The physical key is their outgoing slot. It carries no
        // unsolicited address and gives them no access to the count.
        if(recognise)calls[edge]+=1.f;
        if(!active)return;
        if(reverse>=0){
            score[p*k+reverse]+=value;
            return;
        }
        // Only while holding p's seller lock. Do not rank order stolen
        // opportunities or observations about p's other customers.
        if(next[edge]==-2){
            const int tail=last[p];
            if(tail>=0)next[tail]=edge;
            else first[p]=edge;
            last[p]=edge;
            next[edge]=-1;
            gain[edge]=value;
        }else gain[edge]+=value;
    }
};
#define CUSTOMER_ARGS int inbound,int* first,int* last,int* linknext,double* payoff,int* overflow,int recognise,float* calls
#define CUSTOMERS Incoming{inbound,first,last,linknext,payoff,overflow,recognise,calls}

struct DayBank {
    volatile float* cells;
    volatile double* memory;
    volatile float* visits;
    volatile float* bought;
    volatile double* score;
    Incoming customers;
    double* sums;
    int inventory;
#if PAGES
    Books books;
#endif

    __device__ void record(int n,int k,int a,int p,int s,int reverse,
                           int x,int y,double q,double r,float in,float out,
                           float bid,float ask,float their_bid,float their_ask,
                           float merit) const {
        using namespace closing;
        const double tx=fmax(double(in),closing::EPS), ty=fmax(double(out),closing::EPS);
        const double paid=q*r, sent=q/tx, debit=paid/ty;
        const float mine=bid/fmaxf(float(r/ty)*ask,::EPS);
        const float theirs=(their_bid*float(r))/fmaxf(their_ask/fmaxf(in,::EPS),::EPS);
        const float f=float(sqrt(fmax(double(mine),closing::EPS)));
        const float h=float(sqrt(fmax(double(theirs),closing::EPS)));
        const float u=bid/f, v=ask*f, t=their_bid/h, w=their_ask*h;
        volatile float* self=cells+Address(a)*MEMORY0*n;
        volatile float* peer=cells+Address(p)*MEMORY0*n;
        #define POST(row,field,i,d) row[(field)*n+(i)]=float(row[(field)*n+(i)])+float(d)
        if(inventory) {
            POST(self,RECENT_INVENTORY_INFLOW,x,q);
            POST(self,RECENT_INVENTORY_INFLOW_VALUE,x,q*u);
        }
        POST(self,RECENT_SALES,y,paid);
        POST(self,SOLD_THIS_PERIOD,y,paid);
        POST(self,RECENT_PURCHASES,x,q);
        POST(self,PURCHASED_THIS_PERIOD,x,q);
        POST(self,RECENT_SALES_VALUE,y,paid*v);
        POST(self,RECENT_PURCHASE_VALUE,x,q*u);
        POST(self,SUM_PERIOD_PURCHASE_VALUE,x,u);
        POST(self,SUM_PERIOD_SALES_VALUE,y,v);
        // These four nonnegative int32 counters are packed in f32 slots.
        // Past this point +1 would not be exact; never publish such a day.
        if (self[PURCHASE_TIMES*n+x]>=16777216.f || self[SALES_TIMES*n+y]>=16777216.f ||
            peer[PURCHASE_TIMES*n+y]>=16777216.f || peer[SALES_TIMES*n+x]>=16777216.f)
            atomicExch(customers.overflow,1);
        self[PURCHASE_TIMES*n+x]+=1.f;
        self[SALES_TIMES*n+y]+=1.f;
        memory[(a*9+0)*n+y]+=debit;
        memory[(a*9+1)*n+x]+=q;
        memory[(a*9+8)*n+y]+=paid;
        POST(peer,RECENT_INVENTORY_INFLOW,y,paid);
        POST(peer,RECENT_INVENTORY_INFLOW_VALUE,y,paid*t);
        POST(peer,RECENT_SALES,x,sent);
        POST(peer,SOLD_THIS_PERIOD,x,sent);
        POST(peer,RECENT_PURCHASES,y,paid);
        POST(peer,PURCHASED_THIS_PERIOD,y,paid);
        POST(peer,RECENT_SALES_VALUE,x,sent*w);
        POST(peer,RECENT_PURCHASE_VALUE,y,paid*t);
        POST(peer,SUM_PERIOD_PURCHASE_VALUE,y,t);
        POST(peer,SUM_PERIOD_SALES_VALUE,x,w);
        peer[PURCHASE_TIMES*n+y]+=1.f;
        peer[SALES_TIMES*n+x]+=1.f;
        memory[(p*9+0)*n+x]+=sent;
        memory[(p*9+1)*n+y]+=paid;
        memory[(p*9+8)*n+x]+=q;
        #undef POST
        const int edge=a*k+s;
        visits[edge]+=1.f;
#if PAGES
        books.add(edge,n,x);
        books.add(edge,n,n+y);
#else
        bought[edge*n+x]+=1.f;
#endif
        if(reverse>=0){
            visits[p*k+reverse]+=1.f;
#if PAGES
            books.add(p*k+reverse,n,y);
            books.add(p*k+reverse,n,n+x);
#else
            bought[(p*k+reverse)*n+y]+=1.f;
#endif
        }
        score[edge]+=double(bid)*q-double(ask)*debit;
        customers.remember(k,edge,p,reverse,double(their_bid)*paid-double(their_ask)*sent,score);
        double* row=sums+a*DAY_TOTALS;
        row[VOLUME]+=q;
        if(inventory) row[STORED]+=q;
        row[STORED]+=paid;
        row[LAST_PEER]=p; row[LAST_SLOT]=s; row[LAST_X]=x; row[LAST_Y]=y;
        row[LAST_Q]=q; row[LAST_SCORE]=merit;
        row[DIRECTED_COUNT]+=int(reverse<0);
    }
};

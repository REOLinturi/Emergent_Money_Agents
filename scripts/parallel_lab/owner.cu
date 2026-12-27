// Real turn boundaries from the four-period study. Independent block per
// owner, one lane per good; no atomics and no writes to another owner.
// Compile without FMA. Keep f32 publication points and ordered f32 sums.
enum Cell {
    STOCK = 0,
    STOCK_LIMIT = 1,
    PREVIOUS_STOCK_LIMIT = 2,
    EFFICIENCY = 3,
    LEARNED_EFFICIENCY = 4,
    RECENT_PRODUCTION = 5,
    RECENT_SALES = 6,
    RECENT_PURCHASES = 7,
    RECENT_INVENTORY_INFLOW = 8,
    RECENT_PURCHASE_VALUE = 9,
    RECENT_SALES_VALUE = 10,
    RECENT_INVENTORY_INFLOW_VALUE = 11,
    PRODUCED_THIS_PERIOD = 12,
    PRODUCED_LAST_PERIOD = 13,
    SOLD_THIS_PERIOD = 14,
    SOLD_LAST_PERIOD = 15,
    PURCHASED_THIS_PERIOD = 16,
    PURCHASED_LAST_PERIOD = 17,
    PURCHASE_TIMES = 18,
    SALES_TIMES = 19,
    SUM_PERIOD_PURCHASE_VALUE = 20,
    SUM_PERIOD_SALES_VALUE = 21,
    SPOILAGE = 22,
    ROLE = 23,
    PURCHASE_PRICE = 24,
    SALES_PRICE = 25,
    REPUTATION_PRODUCT_EXPERIENCE = 26,
    REPUTATION_SELLER_ACTIVITY = 27,
    REPUTATION_SELLER_BREADTH = 28,
    TALENT_MASK = 29,
    BASE_NEED = 30,
    EFFECTIVE_NEED = 31,
    MEMORY0 = 32,
    MEMORY1 = 33,
    MEMORY2 = 34,
    MEMORY3 = 35,
    MEMORY4 = 36,
    MEMORY5 = 37,
    MEMORY6 = 38,
    MEMORY7 = 39,
    MEMORY8 = 40,
    FIELDS = 41
};
enum Parameters {
    INITIAL_EFFICIENCY = 0,
    GIFTED_EFFICIENCY_FLOOR = 1,
    INITIAL_TRANSPARENCY_FOR_EXECUTION = 2,
    STOCK_LIMIT_MULTIPLIER = 3,
    ACTIVITY_DISCOUNT = 4,
    STOCK_SPOIL_THRESHOLD = 5,
    PRICE_REDUCTION = 6,
    PRICE_HIKE = 7,
    PRICE_LEAP = 8,
    MIN_TRADE_QUANTITY = 9,
    MAX_STOCKLIMIT_DECREASE = 10,
    MAX_STOCKLIMIT_INCREASE = 11,
    MAX_EFFICIENCY_DOWNGRADE = 12,
    MAX_EFFICIENCY_UPGRADE = 13,
    USE_VALUE_PRICE_FLOOR_FRACTION = 14,
    ENDOGENOUS_STANDARDIZATION_STRENGTH = 15,
    HOLD_BID = 16,
    HEADER = 17
};

constexpr double EPS = (double)1e-6f;
constexpr int CONSUMER = 10, MERCHANT = 11, PRODUCER = 12;
__device__ double mul32(double x, double y) {
    return (double)((float)x * (float)y);
}

__device__ double period(double base, double sum, double count, double leap) {
    return fmin((base + sum)/(1.+count), base*leap);
}

// Purely local part of closing, with four periods including the current one.
__device__ void learn(const double *c, int n, int g, const double *old, double *out, int stride=0) {
    if(!stride)stride=n;
    #define X(field) old[(field)*stride]
    #define Y(field) out[(field)*stride]
    const double need=X(EFFECTIVE_NEED), stock=X(STOCK);
    const double rate=c[HEADER+n+g], target=c[STOCK_LIMIT_MULTIPLIER]*c[HEADER+2*n+g]*need;
    const double prev=X(PREVIOUS_STOCK_LIMIT);
    const float limit = (float)fmin(fmax(target+X(RECENT_SALES),c[MAX_STOCKLIMIT_DECREASE]*prev),
                                   c[MAX_STOCKLIMIT_INCREASE]*prev);
    Y(STOCK_LIMIT)=Y(PREVIOUS_STOCK_LIMIT)=(double)limit;
    double skill=c[INITIAL_EFFICIENCY];
    const double produced=X(RECENT_PRODUCTION), bought=X(RECENT_PURCHASES), sales=X(RECENT_SALES);
    if(X(TALENT_MASK)>0.) {
        const double floor=c[GIFTED_EFFICIENCY_FLOOR];
        skill=fmax(sqrt(fmax((produced+1.)/fmax(4.*X(BASE_NEED),EPS),EPS)),floor);
        skill=fmax(floor,fmin(fmax(skill,X(EFFICIENCY)*c[MAX_EFFICIENCY_DOWNGRADE]),
                          X(EFFICIENCY)*c[MAX_EFFICIENCY_UPGRADE]));
    }
    Y(LEARNED_EFFICIENCY)=Y(EFFICIENCY)=(float)skill;
    int role=CONSUMER;
    if(sales>(produced+bought)/2.) {
        if(produced>bought) role=PRODUCER;
        else if(produced<bought) role=MERCHANT;
    }
    Y(ROLE)=role;
    const double cost=1./fmax(Y(EFFICIENCY),EPS);
    const double tol=fmax(c[MIN_TRADE_QUANTITY],EPS), cut=c[PRICE_REDUCTION],
                 hike=c[PRICE_HIKE], leap=c[PRICE_LEAP];
    const double s2=(1.-rate)*(1.-rate);
    const double cap=fmax(fmax(need*4.,(double)limit),tol)/fmax(s2*s2,EPS);
    const double factor=stock>cap ? cap/fmax(stock,EPS) : 1.;
    const double floor=fmax(0.,cost*c[USE_VALUE_PRICE_FLOOR_FRACTION]*factor);
    const double ask_floor=role==MERCHANT ? floor/fmax(cut,EPS) : floor;
    const int level=(int)(stock>need)+(int)(stock>((double)limit+need));
    const double sold=role==PRODUCER ? X(MEMORY8) : X(MEMORY0);
    const double acquired=X(MEMORY1);
    const bool clears=sold>0. && sold+tol>=acquired;
    const int buys=(int)X(PURCHASE_TIMES), sells=(int)X(SALES_TIMES);
    double bid=X(PURCHASE_PRICE), ask=X(SALES_PRICE);
    if(level==0) {
        if(role==CONSUMER) {
            if((float)bought<(float)produced+1.f) bid=cost;
            else if(!buys && (float)bid<(float)cost) bid=mul32(bid,leap);
        } else if(role==MERCHANT) {
            if(clears && bid*hike<ask) bid=mul32(bid,hike);
            else if(acquired>sold+tol) bid=mul32(bid,cut);
        }
    } else if(level==1) {
        if(role==MERCHANT) {
            if(buys>1 && acquired>(double)(limit/2.f))
                bid=((float)X(SUM_PERIOD_PURCHASE_VALUE)+4.f*(float)bid)/(float)(buys+4);
            if(bid>ask) bid=mul32(ask,cut);
            if(acquired>sold+tol) bid=mul32(bid,cut);
        } else if(role==PRODUCER && acquired>X(PRODUCED_THIS_PERIOD)) bid=mul32(bid,cut);
    } else if(role==CONSUMER || buys>0) bid=mul32(bid,cut);
    if(floor>0.) {
        bid=fmax(bid,floor);
        if(ask<ask_floor) ask=(float)ask_floor;
    }
    if(role==MERCHANT && (float)bid>=(float)ask) bid=fmax(mul32(ask,cut),floor);
    bid=(float)bid;
    const double prior=ask;
    double mean=period(prior,X(SUM_PERIOD_SALES_VALUE),sells,leap);
    #pragma unroll
    for(int j=6;j>=2;j-=2) {
        mean+=period(prior,X(MEMORY0+j),X(MEMORY0+j+1),leap);
        if(j>2) {
            Y(MEMORY0+j)=X(MEMORY0+j-2);
            Y(MEMORY0+j+1)=X(MEMORY0+j-1);
        }
    }
    Y(MEMORY2)=X(SUM_PERIOD_SALES_VALUE);
    Y(MEMORY3)=sells;
    Y(MEMORY0)=Y(MEMORY1)=Y(MEMORY8)=0.;
    if(level==0) {
        if(role==CONSUMER) {
            const double wanted=fmin(cost,bid);
            if(ask<wanted) ask=hike*wanted;
        } else if(role==MERCHANT) {
            if(sells>1 && clears) {
                ask=fmin((double)(((float)X(SUM_PERIOD_SALES_VALUE)+(float)ask)/(float)(sells+1)),leap*prior);
                if(ask>prior) ask=fmax(mean/4.,prior);
            }
            ask=fmax(ask,bid);
            if(!sells && stock>tol) ask=mul32(ask,cut);
        } else if(ask<cost) ask=hike*cost;
    } else if(level==1) {
        if(role==CONSUMER) ask=stock>(double)limit/2. ? fmin(bid*2.,cost) : fmax(cost,bid);
        else if(role==MERCHANT) {
            if(sold<need) ask=mul32(ask,cut);
        } else if(sold<need) ask=cost;
        else if(ask<cost) ask=hike*cost;
    } else if(role==CONSUMER) ask=mul32(ask,cut);
    else if(role==MERCHANT) {
        if(sold<need) ask=ask>bid ? bid : mul32(ask,cut);
    } else if(sold<need) {
        ask=sold<=(double)(float)c[MIN_TRADE_QUANTITY] && ask>cost ? cost : mul32(ask,cut);
    }
    if(floor>0.) ask=fmax(ask,ask_floor);
    if(role==MERCHANT && (float)bid>=(float)ask) {
        const double discounted=mul32(ask,cut);
        bid=(float)fmax(floor,discounted);
        if(discounted<floor) ask=fmax(ask,ask_floor);
    }
    if(role==MERCHANT && X(ROLE)==MERCHANT && stock>need && acquired>sold+tol && c[HOLD_BID]!=0.)
        bid=fmin(bid,X(PURCHASE_PRICE));
    Y(PURCHASE_PRICE)=(float)bid;
    Y(SALES_PRICE)=(float)ask;
    const double loss=stock>target && stock>c[STOCK_SPOIL_THRESHOLD]*(double)limit && stock>limit
                          ? (stock-(double)limit)*rate : 0.;
    Y(SPOILAGE)=(float)loss;
    Y(STOCK)=stock-loss;
    #pragma unroll
    for(int j=RECENT_PRODUCTION;j<=RECENT_INVENTORY_INFLOW_VALUE;++j) Y(j)=mul32(X(j),c[ACTIVITY_DISCOUNT]);
    Y(PURCHASE_TIMES)=Y(SALES_TIMES)=Y(SUM_PERIOD_PURCHASE_VALUE)=Y(SUM_PERIOD_SALES_VALUE)=0.;
    Y(PRODUCED_LAST_PERIOD)=Y(PRODUCED_THIS_PERIOD)=X(PRODUCED_THIS_PERIOD);
    Y(SOLD_LAST_PERIOD)=Y(SOLD_THIS_PERIOD)=X(SOLD_THIS_PERIOD);
    Y(PURCHASED_LAST_PERIOD)=Y(PURCHASED_THIS_PERIOD)=X(PURCHASED_THIS_PERIOD);
    Y(BASE_NEED)=X(BASE_NEED);
    Y(TALENT_MASK)=X(TALENT_MASK);
    Y(EFFECTIVE_NEED)=need;
    #undef X
    #undef Y
}

// Pass 1: the agent publishes only a score derived from its own contacts.
// All rollups follow Rust's original order, including quiet/empty slots.
extern "C" __global__ void close_owner(
    int first, int n, int k, const double *c, const int *links, const double *old,
    const float *activity, const float *bought, const float *sold,
    double *updated, float *new_activity, float *new_bought, float *new_sold,
    double *published, float *agent_loss) {
    const int a=first+blockIdx.x, g=threadIdx.x;
    const int cell=a*FIELDS*n+g;
    const float discount=(float)c[ACTIVITY_DISCOUNT];
    __shared__ float waste[128];
    if(g<k) new_activity[a*k+g]=activity[a*k+g]*discount;
    if(g<n) {
        learn(c,n,g,old+cell,updated+cell);
        waste[g]=(float)updated[cell+SPOILAGE*n];
        float experience=0.f, sales=0.f, breadth=0.f;
        int known=0;
        for(int p=a*k;p<(a+1)*k;++p) {
            const int j=p*n+g;
            float b=bought[j]*discount, s=sold[j]*discount;
            new_bought[j]=b;
            new_sold[j]=s;
            if(links[p]>=0) {
                ++known;
                experience+=b+s;
                sales+=s;
                breadth+=(float)(s>(float)EPS);
            }
        }
        breadth/=(float)(known>0?known:1);
        updated[cell+REPUTATION_PRODUCT_EXPERIENCE*n]=(double)experience;
        updated[cell+REPUTATION_SELLER_ACTIVITY*n]=(double)sales;
        updated[cell+REPUTATION_SELLER_BREADTH*n]=(double)breadth;
        const double scale=c[HEADER+g];
        const double exp_signal=(double)experience/fmax((double)experience+scale,EPS);
        const double sales_signal=(double)sales/fmax((double)sales+scale,EPS);
        const double signal=0.5*exp_signal+0.5*sqrt(fmax((double)breadth,0.)*sales_signal);
        published[a*n+g]=fmin(fmax(signal,0.),1.);
    }
    __syncthreads();
    if(g==0) {
        float total=0.f;
        for(int j=0;j<n;++j) total+=waste[j];
        agent_loss[a]=total;
    }
}

// Pass 2: contact prices use only the last *visible* publication. -1 =
// deliberately stale, for falsification only. Positive widths simulate the
// incorrect assumption that everyone in a fixed group sees the old version.
extern "C" __global__ void read_contacts(
    int first, int n, int k, const double *c, const int *links, const double *old,
    const float *activity, const float *bought, const float *sold,
    const double *prior, const double *published, float *quotes, int width) {
    const int a=first+blockIdx.x, g=threadIdx.x;
    if(g>=n) return;
    const int cutoff=width<0 ? 0 : (width>0 ? (a/width)*width : a);
    bool talented=old[(a*FIELDS+TALENT_MASK)*n+g]>0.;
    const double initial=c[INITIAL_TRANSPARENCY_FOR_EXECUTION];
    for(int p=a*k;p<(a+1)*k;++p) {
        const double tx=(double)activity[p];
        double familiar=initial;
        if(tx>0.) familiar+=((1.-familiar)*0.7)*(tx/(tx+n));
        const int j=p*n+g, id=links[p];
        const double count=(double)(bought[j]+sold[j]);
        double value=familiar+((1.-familiar)*0.7)*(count/fmax(count+4.,EPS));
        if(id>=0) {
            const double signal=(id<cutoff ? published : prior)[id*n+g];
            value+=((1.-value)*c[ENDOGENOUS_STANDARDIZATION_STRENGTH])*signal;
        }
        if(talented) value+=(1.-value)*0.5;
        quotes[j]=(float)fmin(value,1.);
    }
}

// Not a public market signal. Reproduce the reporting sum in original agent order.
extern "C" __global__ void total_loss(int n, int population, const double *updated,
                                    const float *prior, float *loss) {
    const int g=threadIdx.x;
    if(g<n) {
        float acc=prior[g];
        for(int a=0;a<population;++a) acc+=(float)updated[(a*FIELDS+SPOILAGE)*n+g];
        loss[g]=acc;
    }
}

// Live mode: quantities are settled by Rust, reports are added back in
// owner/good order. Reputation is published by the contact kernel.
extern "C" __global__ void owner_prices(int n, const double* c, const double* old, double* out) {
    const int g=threadIdx.x;
    if(g<n) {
        const int offset=blockIdx.x*FIELDS*n+g;
        learn(c,n,g,old+offset,out+offset);
        out[offset+REPUTATION_PRODUCT_EXPERIENCE*n]=0.;
        out[offset+REPUTATION_SELLER_ACTIVITY*n]=0.;
        out[offset+REPUTATION_SELLER_BREADTH*n]=0.;
    }
}

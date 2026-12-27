// Non-behavioural statistics. No writes into prices, roles, needs, or history.
// A block reduces a page of owners for each product. Consecutive lanes
// read consecutive products. Arithmetic per input uses the NumPy f64 rules.
namespace reports {
constexpr int NPART=22, NOWNER=5;
constexpr double SMALL=1.e-6;
using namespace closing;
extern "C" __global__ void products(int count,int n,const float* rows,
        const float* days,const float* elastic,const double* stock,
        const float* seen,double* aggregates) {
    const int page=blockIdx.x,g=threadIdx.x;
    if(g>=n)return;
    const int end=min(count,int((page+1)*128));
    double r[NPART]={};
    for(int a=page*128;a<end;a++){
        const int address=a*n+g;
        const float* z=rows+Address(a)*MEMORY0*n+g;
        const double need=double(z[BASE_NEED*n])+fmax(double(days[a*owners::STRIDE+owners::LEVEL])-1.,0.)*elastic[g];
        const double incoming=z[RECENT_PURCHASES*n], outgoing=z[RECENT_SALES*n];
        const double added=z[RECENT_INVENTORY_INFLOW*n];
        const double paid=z[RECENT_PURCHASE_VALUE*n];
        r[0]+=stock[address]; r[1]+=need;
        r[2]+=incoming; r[3]+=outgoing;
        r[4]+=double(incoming>SMALL);r[5]+=double(outgoing>SMALL);
        r[6]+=seen[address];
        r[7]+=paid;
        r[8]+=z[PRODUCED_THIS_PERIOD*n];
        if(z[closing::ROLE*n] != MERCHANT)continue;
        r[9]+=incoming; r[10]+=outgoing; r[11]+=added;
        r[12]+=double(incoming>SMALL);
        r[13]+=paid; r[14]+=z[RECENT_SALES_VALUE*n]; r[15]+=z[RECENT_INVENTORY_INFLOW_VALUE*n];
        r[16]+=double(paid>SMALL);
        const double fallback=incoming*double(z[PURCHASE_PRICE*n]);
        r[17]+=fallback; r[18]+=outgoing*double(z[SALES_PRICE*n]);
        r[19]+=added*double(z[PURCHASE_PRICE*n]);r[20]+=double(fallback>SMALL);
        r[21]+=1.;
    }
    #pragma unroll
    for(int i=0;i<NPART;i++)aggregates[(page*NPART+i)*n+g]=r[i];
}

// Match the eight-lane pairwise summation used for short contiguous
// double sums by the host. A threshold of 1 in the aspiration test must
// not be crossed simply by changing the order of addition.
struct Sum {
    double lane[8];
    __device__ void clear() {
        #pragma unroll
        for(int i=0;i<8;i++)lane[i]=0.;
    }
    __device__ double total() const {
        return ((lane[0]+lane[1])+(lane[2]+lane[3]))+
               ((lane[4]+lane[5])+(lane[6]+lane[7]));
    }
};
extern "C" __global__ void households(int count,int n,const float* rows,
        const float* days,const float* elastic,const double* stock,const float* rest,
        const float* quote,double rise,double cap,double budget,double* distribution) {
    const int a=blockIdx.x, g=threadIdx.x;
    __shared__ double cells[7][128];
    if(g<n){
        const int address=a*n+g;
        const float* z=rows+Address(a)*MEMORY0*n+g;
        const double base=z[BASE_NEED*n];
        const double need=base+fmax(double(days[a*owners::STRIDE+owners::LEVEL])-1.,0.)*elastic[g];
        const double bid=z[PURCHASE_PRICE*n], ask=z[SALES_PRICE*n];
        const double speed=fmax(double(z[EFFICIENCY*n]),SMALL);
        const double units=stock[address], over=units-need*rise;
        double value;
        if(over<0.)
            value=double(z[PURCHASED_LAST_PERIOD*n])>-over?over*bid:over/speed;
        else if(double(z[RECENT_SALES*n])>over){
            const double move=double(z[SOLD_THIS_PERIOD*n])-double(z[SOLD_LAST_PERIOD*n]);
            value=fmin(over,cap*(move+need))*ask;
        }else value=fmin(over,need*rise)*fmin(bid,1./speed);
        const double done=fmax(need-double(rest[address]),0.);
        cells[0][g]=base;
        cells[1][g]=done;
        cells[2][g]=value;
        cells[3][g]=double(z[RECENT_PURCHASES*n])>need?bid*need:need/speed;
        cells[4][g]=units*double(quote[g]);
        cells[5][g]=base>SMALL?done/fmax(base,SMALL):0.;
        cells[6][g]=double(z[PRODUCED_THIS_PERIOD*n])/speed;
    }
    __syncthreads();
    if(g<7 && g!=5){
        Sum acc;acc.clear();
        int j=0;
        for(;j+8<=n;j+=8){
            #pragma unroll
            for(int i=0;i<8;i++)acc.lane[i]+=cells[g][j+i];
        }
        double x=acc.total();
        for(;j<n;j++)x+=cells[g][j];
        cells[g][0]=x;
    }else if(g==5){
        double x=cells[g][0];
        for(int j=1;j<n;j++)x=fmin(x,cells[g][j]);
        cells[g][0]=x;
    }
    __syncthreads();
    if(!g){
        const double total=cells[3][0];
        double* out=distribution+a*(NOWNER+1);
        out[0]=cells[4][0];
        out[1]=cells[0][0]>SMALL?fmax(cells[1][0]/cells[0][0],0.):1.;
        out[2]=total;
        out[3]=total>SMALL?(total+(budget+cells[2][0]))/total:1.;
        out[4]=cells[5][0];
        out[5]=cells[6][0];
    }
}
}

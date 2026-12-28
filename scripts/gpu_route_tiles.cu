// Append to the ordinary observer source, outside every model kernel.
// 20 bits per person, 7 bits per good. Store the credited quantities
// rather than their quotient. Both bilateral transparencies were f32.
struct Receipt {
    U64 tag;
    double q,z;
    float tx,ty;
};
static_assert(sizeof(Receipt)==32,"Unexpected padding");
constexpr U64 PERSON=(1ull<<20)-1;
constexpr int KIND=1<<20;
constexpr int BITS=21;
extern "C" __global__ void keep_trades(int n,int cap,int stage,const int* owners,const int* counts,
        const double* tape,Receipt* buffer,unsigned* head,unsigned capacity,int* fault) {
    int a=owners[blockIdx.x], count=counts[blockIdx.x];
    if(count<0 || count>cap || a<0 || a>=n || stage<0 || stage>1){atomicExch(fault,10);return;}
    for(int t=threadIdx.x;t<count;t+=blockDim.x){
        const double* r=tape+(U64(blockIdx.x)*cap+t)*13;
        if(r[6]!=0.)continue;
        int b=int(r[2]),x=int(r[3]),y=int(r[5]);
        double z=r[9]*r[10];
        if(!(r[0]==a && r[1]==(stage?1.:2.) && b>=0 && b<n && a!=b &&
              x>=0 && x<G && y>=0 && y<G && x!=y && r[2]==b && r[3]==x && r[5]==y &&
              r[9]>0. && z>0. && isfinite(z) && isfinite(r[9]) &&
              r[11]>0. && r[11]<=1. && r[12]>0. && r[12]<=1. &&
              double(float(r[11]))==r[11] && double(float(r[12]))==r[12])){
            atomicExch(fault,11);continue;
        }
        unsigned j=atomicAdd(head,1u);
        if(j>=capacity){atomicExch(fault,12);continue;}
        buffer[j]=Receipt{U64(a)|(U64(b)<<20)|(U64(x)<<40)|(U64(y)<<47)|(U64(stage)<<54),
                          r[9],z,float(r[11]),float(r[12])};
    }
}

struct Tile {
    U64* keys;
    double *sent, *got;
    U64 mask;
    int* fault;
    __device__ void post(int position,int other,double value,bool out) const {
        U64 key=(U64(position+1)<<BITS)|U64(other);
        U64 slot=((key^(key>>19))*0x9e3779b97f4a7c15ull);
        slot=(slot^(slot>>30))&mask;
        for(int i=0;i<512;i++,slot=(slot+1)&mask){
            U64 was=atomicCAS(keys+slot,0ull,key);
            if(!was || was==key) {
                atomicAdd((out?sent:got)+slot,value);
                return;
            }
        }
        atomicExch(fault,13);
    }
    __device__ void leg(int a,int peer,int g,int counter,double amount,bool out) const {
        post(a*G+g,peer,amount,out);
        post(a*G+g,KIND+counter,amount,out);
    }
};

// Build a temporary list of receipt numbers, once per distinct owner
// tile. Keep a single receipt even if its owners are in different tiles.
extern "C" __global__ void refs(int n,int width,int nt,const Receipt* buffer,
        unsigned* next,const unsigned* ends,int* index,int fill,int* fault) {
    int j=blockDim.x*blockIdx.x+threadIdx.x;
    if(j>=nt)return;
    const U64 tag=buffer[j].tag;
    int a=int(tag&PERSON), b=int((tag>>20)&PERSON);
    if(a>=n || b>=n){atomicExch(fault,15);return;}
    int first=a/width, second=b/width;
    for(int k=0;k<1+(first!=second);k++) {
        int tile=k?second:first;
        unsigned pos=atomicAdd(next+tile,1u);
        if(fill){
            if(pos>=ends[tile]){atomicExch(fault,16);return;}
            index[pos]=j;
        }
    }
}

// Group a bounded chunk by the unordered pair of tiles. The owner,
// direction and good ids stay in the receipt, never inferred from the bin.
extern "C" __global__ void split_pairs(int n,int width,int nt,const Receipt* in,
        unsigned* next,const unsigned* ends,Receipt* out,int fill,int* fault) {
    int j=blockDim.x*blockIdx.x+threadIdx.x;
    if(j>=nt)return;
    Receipt r=in[j];
    int a=int(r.tag&PERSON), b=int((r.tag>>20)&PERSON);
    if(a>=n || b>=n){atomicExch(fault,19);return;}
    a/=width;
    b/=width;
    int hi=max(a,b), lo=min(a,b);
    int bin=hi*(hi+1)/2+lo;
    unsigned pos=atomicAdd(next+bin,1u);
    if(fill){
        if(pos>=ends[bin]){atomicExch(fault,20);return;}
        out[pos]=r;
    }
}

// A tile owns positions of its local people; the opposite id stays global.
// Internal and cross-boundary trades use the same code.
extern "C" __global__ void account(int n,int lo,int count,int nt,const Receipt* buffer,
        U64* keys,double* sent,double* got,U64 mask,double* ledger,int* fault,unsigned* legs,
        const int* index,int limit,int indexed) {
    int j=blockDim.x*blockIdx.x+threadIdx.x;
    if(j>=nt)return;
    if(indexed){
        j=index[j];
        if(j<0 || j>=limit){atomicExch(fault,17);return;}
    }
    Receipt r=buffer[j];
    int a=int(r.tag&PERSON),b=int((r.tag>>20)&PERSON);
    int x=int((r.tag>>40)&127),y=int((r.tag>>47)&127);
    bool stock=(r.tag>>54)==1;
    if(a>=n || b>=n || x>=G || y>=G || x==y || a==b || (r.tag>>54)>1) {
        atomicExch(fault,14);return;
    }
    if(indexed && (a<lo || a>=lo+count) && (b<lo || b>=lo+count)){
        atomicExch(fault,18);return;
    }
    const Tile bank{keys,sent,got,mask,fault};
    int size=count*G;
    if(a>=lo && a<lo+count){
        double debit=r.z/fmax(double(r.ty),double(1.e-6f));
        atomicAdd(ledger+OWN_OUT*size+(a-lo)*G+y,debit);
        atomicAdd(ledger+MY_FEE*size+(a-lo)*G+y,debit-r.z);
        bank.leg(a-lo,b,y,x,debit,true);
        if(stock){
            atomicAdd(ledger+OWN_GOT*size+(a-lo)*G+x,r.q);
            bank.leg(a-lo,b,x,y,r.q,false);
        }
        atomicAdd(legs,1u);
    }
    if(b>=lo && b<lo+count){
        double give=r.q/fmax(double(r.tx),double(1.e-6f));
        atomicAdd(ledger+INV_OUT*size+(b-lo)*G+x,give);
        atomicAdd(ledger+INV_GOT*size+(b-lo)*G+y,r.z);
        atomicAdd(ledger+THEIR_FEE*size+(b-lo)*G+x,give-r.q);
        bank.leg(b-lo,a,x,y,give,true);
        bank.leg(b-lo,a,y,x,r.z,false);
        atomicAdd(legs+1,1u);
    }
}

extern "C" __global__ void account_returns(int count,int size,const U64* keys,
        const double* sent,const double* got,double* ledger) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=count || !keys[i])return;
    double same=fmin(sent[i],got[i]);
    if(same>0.) {
        int cell=int(keys[i]>>BITS)-1;
        atomicAdd(ledger+((keys[i]&U64(KIND))?ITEM:PARTY)*size+cell,same);
    }
}

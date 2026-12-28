// Readdress a settled window, never a quote or a decision. A pair always
// has opposite offsets in the two directions, even across different days.
__device__ int shift_peer(int a,int b,int copies) {
    unsigned h=unsigned(min(a,b))*2654435761u + unsigned(max(a,b))*2246822519u;
    h^=h>>16;
    h*=3266489917u;
    h^=h>>13;
    int k=h%copies;
    return a<b ? k : -k;
}

__device__ void emit_tile(Receipt v,int a,int b,Receipt* local,unsigned* head) {
    v.tag=(v.tag & ~((1ull<<40)-1)) | U64(a) | (U64(b)<<20);
    local[atomicAdd(head,1u)]=v;
}

extern "C" __global__ void lift_window(int n,int copies,int lo,int hi,int nt,
        const Receipt* src,Receipt* local,unsigned* head,int* fault) {
    int j=blockDim.x*blockIdx.x+threadIdx.x;
    if(j>=nt)return;
    Receipt v=src[j];
    int a=v.tag&PERSON,b=(v.tag>>20)&PERSON;
    if(a>=n || b>=n || a==b){atomicExch(fault,1);return;}
    int delta=shift_peer(a,b,copies);
    // Each copy contributes at most two rows per base receipt. If both
    // endpoints live here only the first branch emits that particular row.
    for(int i=lo/n;i<=(hi-1)/n;++i){
        int p=i*n+a,q=i*n+b;
        if(p>=lo && p<hi)
            emit_tile(v,p,((i+copies+delta)%copies)*n+b,local,head);
        if(q>=lo && q<hi){
            int other=((i+copies-delta)%copies)*n+a;
            if(other<lo || other>=hi)emit_tile(v,other,q,local,head);
        }
    }
}

extern "C" __global__ void check_sums(int n,int lo,int count,const double* actual,
        const double* want,double* errors,int* fault) {
    int j=blockDim.x*blockIdx.x+threadIdx.x;
    if(j>=count*800)return;
    int field=j/(count*100), person=(j/100)%count;
    double a=actual[j], b=want[(field*n+(lo+person)%n)*100+j%100];
    if(!isfinite(a) || !isfinite(b) || a<0 || b<0){atomicExch(fault,2);return;}
    errors[j]=fabs(a-b)/(2.e-6+3.e-10*fabs(b));
}

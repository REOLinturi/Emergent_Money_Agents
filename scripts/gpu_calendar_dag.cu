// Acyclic orientation by the original visit permutation. Count both directed
// entries of a reciprocal pair; the parallel arcs cancel in the same step.
extern "C" __global__ void rank_ids(int n, const int* perm, int* rank, int* error) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=n)return;
    const int a=perm[i];
    if(a<0 || a>=n || atomicCAS(rank+a,-1,i)!=-1)atomicExch(error,1);
}

extern "C" __global__ void degrees(int n,int k,const int* links,const int* rank,
        int* received,int* before,int* after,int* error) {
    const int i=blockIdx.x*4+(threadIdx.x>>5), lane=threadIdx.x&31;
    if(i>=n)return;
    __shared__ int table[4][256];
    int* row=table[threadIdx.x>>5];
    for(int j=lane;j<256;j+=32)row[j]=-1;
    __syncwarp();
    int out=0,in=0;
    for(int j=lane;j<k;j+=32) {
        const int p=links[i*k+j];
        if(p==-1)continue;
        if(p<0 || p>=n || p==i) {atomicExch(error,2);continue;}
        int slot=(p*157u)&255;
        for(;;slot=(slot+1)&255){
            int was=atomicCAS(row+slot,-1,p);
            if(was==-1)break;
            if(was==p){atomicExch(error,2);break;}
        }
        atomicAdd(received+p,1);
        if(rank[i]<rank[p]) {out++;atomicAdd(before+p,1);}
        else {in++;atomicAdd(after+p,1);}
    }
    for(int step=16;step;step/=2){
        in+=__shfl_down_sync(0xffffffff,in,step);
        out+=__shfl_down_sync(0xffffffff,out,step);
    }
    if(!lane) {atomicAdd(before+i,in);atomicAdd(after+i,out);}
}

extern "C" __global__ void fill(int n,int k,const int* links,const int* rank,
        int* next,int* cursor) {
    int edge=blockIdx.x*blockDim.x+threadIdx.x;
    if(edge>=n*k)return;
    int a=edge/k, b=links[edge];
    if(b<0)return;
    if(rank[a]>rank[b]){int t=a;a=b;b=t;}
    next[atomicAdd(cursor+a,1)]=b;
}

extern "C" __global__ void roots(int n,const int* before,int* queue,int* ends){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n && !before[i])queue[atomicAdd(ends+1,1)]=i;
}

// One kernel boundary before a dependent vertex is touched. No polling
// between blocks, and no colour information is sent to any model agent.
extern "C" __global__ void advance(int level,const int* first,const int* next,
        const int* rank,int* before,int* queue,int* ends,unsigned long long* mask,
        int* answer,int* error) {
    int lo=ends[level],hi=ends[level+1];
    if(hi<=lo)return;
    const int lane=threadIdx.x&31;
    for(int i=lo+blockIdx.x*(blockDim.x>>5)+(threadIdx.x>>5);
            i<hi;i+=gridDim.x*(blockDim.x>>5)) {
        int a=queue[i];
        unsigned long long available=~mask[a];
        if(!available){if(!lane)atomicExch(error,3);continue;}
        int colour=__ffsll(available)-1;
        if(!lane)answer[rank[a]]=colour;
        for(int j=first[a]+lane;j<first[a+1];j+=32){
            int b=next[j];
            atomicOr(mask+b,1ull<<colour);
            if(atomicSub(before+b,1)==1){
                int pos=hi+atomicAdd(ends+level+2,1);
                queue[pos]=b;
            }
        }
    }
}

extern "C" __global__ void prefix(int level,int* ends) {
    if(!threadIdx.x)ends[level+2]+=ends[level+1];
}

// A single experimental pass through the inventory baskets. Prices,
// capacities and direct links remain fixed. Private counters and physical
// balances change on every receipt. Packet construction stays on device.
extern "C" __global__ void assemble(
    int n,int k,const int* ids,const int* links,const int* back,
    const float* products,const float* own_tx,const float* sales,
    float fallback,const double* bank,float* packet,double* images
#if LIFT_JOURNAL
    ,int opening_size,const unsigned* heads,const Key* entries
#endif
    ) {
    const int i=blockIdx.x, s=blockIdx.y-1, g=threadIdx.x;
    const int a=ids[i];
    if(g>=n)return;
    const int p=s<0?a:links[a*k+s];
    const int width=9*n+k*(1+8*n);
    float* dest=packet+i*width;
    double* wallet=images+i*(k+1)*n+(s+1)*n;
    if(s>=0) {
        dest+=9*n+s*(1+8*n);
        if(!g)*dest=float(p);
        ++dest;
    }
    if(p<0){
        for(int j=0;j<8;j++)dest[j*n+g]=0;
        wallet[g]=0.;
        return;
    }
    wallet[g]=bank[p*n+g];
    const float* raw=products+p*9*n;
    for(int j=0;j<5;j++)dest[j*n+g]=raw[j*n+g];
    if(s<0){
        dest[n+g]=fminf(raw[n+g],raw[2*n+g]);
        for(int j=5;j<9;j++)dest[j*n+g]=raw[j*n+g];
    } else {
        const int reverse=back[a*k+s];
#if LIFT_JOURNAL
        // Only the lift's immutable starting values repeat. Do not form
        // ((a*k+s)*n+g) for the full graph: it can exceed 32 bits.
        const int base=((a%opening_size)*k+s)*n+g;
        dest[5*n+g]=own_tx[base];
        dest[6*n+g]=reverse>=0?own_tx[((p%opening_size)*k+reverse)*n+g]:fallback;
        float bought_from_me=sales[base];
        for(unsigned j=heads[a*k+s];j;){
            const Key entry=entries[j-1];
            // Repeated increments preserve fp32 rounding. Every post
            // has the same unit weight, hence reverse traversal is safe.
            if((entry&255)==g)bought_from_me+=1.f;
            j=unsigned(entry>>8);
        }
        dest[7*n+g]=bought_from_me;
#else
        dest[5*n+g]=own_tx[(a*k+s)*n+g];
        dest[6*n+g]=reverse>=0?own_tx[(p*k+reverse)*n+g]:fallback;
        dest[7*n+g]=sales[(a*k+s)*n+g];
#endif
    }
}

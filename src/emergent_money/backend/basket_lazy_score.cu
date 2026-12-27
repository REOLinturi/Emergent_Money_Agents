// Conservative proof gate, not a clamp on prices or an economic eligibility rule.
extern "C" __global__ void basket_lazy_score_safe(
    const float* packed, unsigned int* unsafe, int goods, int friends
) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i >= (3+5*friends)*goods) return;
    const int field=i/goods;
    const int kind=field<3?field:(field-3)%5;
    const float value=packed[i];
    bool safe=isfinite(value) && value>=0.f;
    if(kind<2) safe=safe && value<=1.e20f;
    else if(kind==2) safe=safe && (value==0.f || value==10.f || value==11.f || value==12.f);
    else safe=safe && value<=1.f;
    if(!safe) atomicExch(unsafe,1u);
}

// Initial necessary masks only. The session recomputes and updates the same
// masks after every binding trade; these never cap the future choice set.
extern "C" __global__ void basket_lazy_initial_masks(
    const float* values, const int* roles, const float* levels, const float* elastic,
    const int* ids, unsigned char* own, unsigned char* supply, unsigned char* accept,
    int G, int F
) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x, lg=(F+1)*G;
    if(i<G) {
        const float effective=__fadd_rn(values[2*lg+i],
            __fmul_rn(fmaxf(__fsub_rn(levels[0],1.f),0.f),elastic[i]));
        own[i]=values[i]>__fadd_rn(effective,1.f);
    }
    if(i<F*G) {
        const int f=i/G,g=i%G,row=f+1,index=row*G+g;
        const float effective=__fadd_rn(values[2*lg+index],
            __fmul_rn(fmaxf(__fsub_rn(levels[row],1.f),0.f),elastic[g]));
        supply[i]=ids[f]>=0 && values[index]>__fadd_rn(effective,1.f);
        const float cap=roles[index]==11?__fsub_rn(values[3*lg+index],1.f):__fsub_rn(effective,1.f);
        accept[i]=ids[f]>=0 && values[index]<cap;
    }
}

// The canonical positive-score high word is at most 0xfffffffe, so this
// sentinel cannot alias a valid key or INVALID_KEY. Quotes never change within
// a session. Masks may change; they never permanently invalidate a key.
__device__ unsigned long long basket_lazy_key(
    unsigned long long* keys, const float* packed, int need, int local, int goods, int friends
) {
    const long long index=(long long)need*friends*goods+local;
    unsigned long long key=keys[index];
    if(key != ~0ULL-1) return key;
    key=basket_frozen_score_key(packed,need,local,goods,friends);
    keys[index]=key;
    return key;
}

__device__ bool basket_lazy_dependency(
    unsigned long long* keys, const float* packed, unsigned int* deps,
    int offer, int need, int goods, int friends
) {
    if(deps[offer*goods+need]) return true;
    for(int f=0;f<friends;++f) {
        if(basket_lazy_key(keys,packed,need,f*goods+offer,goods,friends)!=~0ULL) {
            deps[offer*goods+need]=1;
            return true;
        }
    }
    return false;
}

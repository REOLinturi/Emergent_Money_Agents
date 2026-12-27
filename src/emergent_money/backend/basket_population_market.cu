// Match the NumPy cultural-basket close, not an unordered GPU reduction.
// Eight-lane/pairwise ordering follows NumPy's loops_utils.h.src (BSD-3-Clause).
__device__ double market_wide(float value) {
    unsigned bits=__float_as_uint(value), magnitude=bits&0x7fffffffU;
    if (magnitude && magnitude<0x00800000U) {
        double result=(double)magnitude*0x1p-149;
        return bits&0x80000000U ? -result : result;
    }
    return (double)value;
}
__device__ float market_round(double value) {
    if (fabs(value)>0. && fabs(value)<0x1p-126) {
        unsigned bits=(unsigned)__double2ull_rn(fabs(value)*0x1p149);
        if (value<0.) bits|=0x80000000U;
        return __uint_as_float(bits);
    }
    return (float)value;
}
__device__ float market_add(float a, float b) {
    return market_round(market_wide(a)+market_wide(b));
}
__device__ float market_mul(float a, float b) {
    return market_round(market_wide(a)*market_wide(b));
}
__device__ float numpy_leaf(const float* a, int n) {
    if (n<8) {
        float sum=-0.f;
        for (int i=0; i<n; ++i) sum=market_add(sum,a[i]);
        return sum;
    }
    float lane[8];
    for (int j=0; j<8; ++j) lane[j]=a[j];
    int end=n/8*8;
    for (int i=8; i<end; i+=8)
        for (int j=0; j<8; ++j) lane[j]=market_add(lane[j],a[i+j]);
    float left=market_add(market_add(lane[0],lane[1]),market_add(lane[2],lane[3]));
    float right=market_add(market_add(lane[4],lane[5]),market_add(lane[6],lane[7]));
    float sum=market_add(left,right);
    for (int i=end; i<n; ++i) sum=market_add(sum,a[i]);
    return sum;
}
__device__ float numpy_pairwise(const float* a, int n) {
    // Explicit bounded DFS avoids CUDA's small recursive call stack at 10k.
    const float* starts[32];
    int sizes[32], phases[32];
    float left[32];
    int top=0; starts[0]=a; sizes[0]=n; phases[0]=0;
    for (;;) {
        if (sizes[top]>128) {
            int half=(sizes[top]/2)/8*8;
            phases[top]=1;
            starts[top+1]=starts[top]; sizes[top+1]=half; phases[++top]=0;
            continue;
        }
        float result=numpy_leaf(starts[top],sizes[top]);
        for (;;) {
            if (top==0) return result;
            --top;
            if (phases[top]==1) {
                left[top]=result; phases[top]=2;
                int half=(sizes[top]/2)/8*8;
                starts[top+1]=starts[top]+half; sizes[top+1]=sizes[top]-half; phases[++top]=0;
                break;
            }
            result=market_add(left[top],result);
        }
    }
}

extern "C" __global__ void population_market_costs(
    const float* produced, const float* efficiency, float* costs, const int N, const int G
) {
    long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=(long long)N*G) return;
    int actor=i/G, good=i%G;
    costs[(long long)good*N+actor]=market_round(
        market_wide(produced[i])/fmax(market_wide(efficiency[i]),market_wide(1.e-6f)));
}

extern "C" __global__ void population_market_goods(
    const float* produced, const float* costs, const int* roles,
    float* produced_now, float* recent, float* prices, const float* elastic,
    int* consumers, int* retailers, int* producers, double* raw_prices,
    const int N, const int G
) {
    int good=blockIdx.x*blockDim.x+threadIdx.x;
    if (good>=G) return;
    float output=0.f;
    int nc=0,nr=0,np=0;
    for (int actor=0; actor<N; ++actor) {
        long long i=(long long)actor*G+good;
        output=market_add(output,produced[i]);
        int role=roles[i]; nc+=role==10; nr+=role==11; np+=role==12;
    }
    if (G==1) output=market_add(0.f,numpy_pairwise(produced,N));
    double now=market_wide(output), memory=market_wide(recent[good]);
    double price=market_wide(prices[good]);
    if (now>N*market_wide(elastic[good]) && now>0.) {
        double weight=fmax(now+memory,1.e-6);
        double cost=market_wide(market_add(0.f,numpy_pairwise(costs+(long long)good*N,N)));
        price=(now/weight)*(cost/now)+(memory/weight)*price;
    }
    produced_now[good]=output;
    recent[good]=market_round(memory+now);
    prices[good]=market_round(price); raw_prices[good]=price;
    consumers[good]=nc; retailers[good]=nr; producers[good]=np;
}

extern "C" __global__ void population_market_close(
    const float* base, const float* prices, float* recent, float* elastic, float* previous,
    const double* raw_prices, float* work, const float* spoilage, const float* tce,
    float* spoilage_time, float* tce_time, const float* debt,
    double* scalars, const double* params, const int N, const int G
) {
    if (blockIdx.x || threadIdx.x) return;
    double weight=0., weighted=0.;
    for (int good=0; good<G; ++good) {
        double amount=market_wide(recent[good]);
        weight+=amount; weighted+=raw_prices[good]*amount;
    }
    double average=weight>0. ? weighted/weight :
        market_wide(market_round(market_wide(numpy_pairwise(prices,G))/G));
    scalars[0]=average;
    for (int good=0; good<G; ++good) {
        previous[good]=elastic[good];
        float ratio=market_round(market_wide((float)average)/fmax(market_wide(prices[good]),market_wide(1.e-6f)));
        if ((int)params[2]!=1) ratio=market_mul(ratio,ratio);
        work[good]=(int)params[2]==0 ? base[good] : market_mul(base[good],ratio);
    }
    double total=market_wide(market_add(0.f,numpy_pairwise(work,G)));
    float normalization=total>0. ? market_round(params[0]/total) : 1.f;
    for (int good=0; good<G; ++good) {
        float value=market_mul(work[good],normalization);
        value=fminf(value,market_mul(previous[good],(float)params[3]));
        work[good]=fmaxf(value,market_mul(previous[good],(float)params[4]));
    }
    total=market_wide(market_add(0.f,numpy_pairwise(work,G)));
    normalization=total>0. ? market_round(params[0]/total) : 1.f;
    for (int good=0; good<G; ++good) {
        elastic[good]=market_mul(work[good],normalization);
        spoilage_time[good]=market_mul(spoilage[good],prices[good]);
        tce_time[good]=market_mul(tce[good],prices[good]);
        recent[good]=market_mul(recent[good],(float)params[1]);
    }
    scalars[1]=market_wide(market_add(0.f,numpy_pairwise(tce_time,G)));
    scalars[2]=market_wide(market_add(0.f,numpy_pairwise(spoilage_time,G)));
    int losers=0;
    for (int actor=0; actor<N; ++actor) losers+=market_wide(debt[actor])<market_wide((float)-params[0]);
    scalars[4]=losers;
}

// Local period closing, in actor order. Only goods/contacts of this actor
// run in parallel; no other actor is prepared or rebalanced concurrently.
__device__ double wide(float value) {
    unsigned bits=__float_as_uint(value), magnitude=bits&0x7fffffffU;
    if (magnitude && magnitude<0x00800000U) {
        double result=ldexp((double)magnitude,-149);
        return bits&0x80000000U ? -result : result;
    }
    return (double)value;
}
__device__ double mul32(double value, double factor) {
    return wide(__fmul_rn((float)value,(float)factor));
}
__device__ float decay32(float value, float factor) {
    // A forgotten-history tail may be positive below FLT_MIN. Reconstruct
    // underflow rounding from bits rather than allowing device FTZ to erase it.
    double product=wide(value)*wide(factor), magnitude=fabs(product);
    if (magnitude>0. && magnitude<0x1p-126) {
        unsigned bits=(unsigned)__double2ull_rn(magnitude*0x1p149);
        if (product<0.) bits|=0x80000000U;
        return __uint_as_float(bits);
    }
    return __fmul_rn(value,factor);
}
__device__ float observation_add(float left, float right) {
    unsigned a=__float_as_uint(left), b=__float_as_uint(right);
    if ((a&0x7fffffffU)==0) return right;
    if ((b&0x7fffffffU)==0) return left;
    if ((a&0x7f800000U)==0 || (b&0x7f800000U)==0) {
        double sum=wide(left)+wide(right);
        if (fabs(sum)>=0x1p-126) return (float)sum;
        unsigned bits=(unsigned)__double2ull_rn(fabs(sum)*0x1p149);
        if (sum<0.) bits|=0x80000000U;
        return __uint_as_float(bits);
    }
    return __fadd_rn(left,right);
}
__device__ double pow_integer(double base, int exponent) {
    // Match Rust f64::powi's multiply/square order, not CUDA pow(double,double).
    double result=1.;
    while (exponent) {
        if (exponent&1) result*=base;
        exponent>>=1;
        if (exponent) base*=base;
    }
    return result;
}

extern "C" __global__ void population_close_goods(
    float* core, float* previous_limit, float* efficiency, float* learned,
    const float* talent, const float* produced, float* produced_last,
    float* sold_last, float* purchased_last, int* roles, int* purchase_times, int* sales_times,
    float* spoilage, float* market_spoilage, const float* levels, const float* elastic,
    const float* storage_rates, const float* storage_targets, const double* p,
    const int N, const int G, const int actor, const int history
) {
    const int good=blockIdx.x*blockDim.x+threadIdx.x;
    if (good>=G) return;
    const long long ng=(long long)N*G, row=(long long)actor*G, i=row+good;
    const double eps=wide(1.e-6f), discount=p[3], reduction=p[5], hike=p[6];
    const float effective=__fadd_rn(core[2*ng+i],__fmul_rn(fmaxf(__fsub_rn(levels[actor],1.f),0.f),elastic[good]));
    const double need=wide(effective), own_target=p[2]*fmax(wide(storage_targets[good]),0.)*need;
    const double rate=fmin(fmax(wide(storage_rates[good]),0.),1.);
    double target=own_target+wide(core[7*ng+i]);
    double lower=p[9]*wide(previous_limit[i]), upper=p[10]*wide(previous_limit[i]);
    core[3*ng+i]=(float)fmin(fmax(target,lower),upper); previous_limit[i]=core[3*ng+i];
    if (talent[i]>0.f) {
        double old=wide(efficiency[i]);
        double value=sqrt(fmax((wide(core[6*ng+i])+1.)/fmax((double)history*wide(core[2*ng+i]),eps),eps));
        value=fmax(value,p[1]); value=fmin(fmax(value,old*p[11]),old*p[12]); value=fmax(value,p[1]);
        efficiency[i]=(float)value; learned[i]=(float)value;
    } else {efficiency[i]=(float)p[0]; learned[i]=(float)p[0];}
    double production=wide(core[6*ng+i]), purchased_recent=wide(core[8*ng+i]), sold_recent=wide(core[7*ng+i]);
    int role=10;
    if (production>purchased_recent && sold_recent>(production+purchased_recent)/2.) role=12;
    else if (production<purchased_recent && sold_recent>(production+purchased_recent)/2.) role=11;
    roles[i]=role;
    const double cost=1./fmax(wide(efficiency[i]),eps), stock=wide(core[i]), limit=wide(core[3*ng+i]);
    double floor=0.;
    if (p[13]>0.) {
        double visible=fmax(fmax(need*(double)history,limit),fmax(p[8],eps));
        double survival=fmax(pow_integer(1.-rate,max(history,1)),eps);
        double capacity=visible/survival, inventory=stock>capacity ? capacity/fmax(stock,eps) : 1.;
        floor=fmax(cost*p[13]*inventory,0.);
    }
    if (p[14]>=0.) floor=fmax(floor,p[14]);
    const int scarcity=(stock>need)+(stock>limit+need);
    const double purchased=wide(core[11*ng+i]), sold=wide(core[10*ng+i]), tolerance=fmax(p[8],eps);
    double buy=wide(core[4*ng+i]);
    if (scarcity==0) {
        if (role==10) {
            if (core[8*ng+i]<__fadd_rn(core[6*ng+i],1.f)) buy=cost;
            else if (purchase_times[i]==0 && core[4*ng+i]<(float)cost) buy=mul32(buy,p[7]);
        } else if (role==11) {
            bool sell_through=sold>0. && sold+tolerance>=purchased;
            if (sell_through && buy*hike<wide(core[5*ng+i])) buy=mul32(buy,hike);
            else if (purchased>sold+tolerance) buy=mul32(buy,reduction);
        }
    } else if (scarcity==1) {
        if (role==11) {
            if (purchase_times[i]>1 && core[11*ng+i]>__fdiv_rn(core[3*ng+i],2.f))
                buy=wide(__fdiv_rn(__fadd_rn(core[15*ng+i],__fmul_rn((float)history,core[4*ng+i])),(float)(purchase_times[i]+history)));
            if (buy>wide(core[5*ng+i])) buy=mul32(wide(core[5*ng+i]),reduction);
            if (purchased>sold+tolerance) buy=mul32(buy,reduction);
        } else if (role==12 && core[11*ng+i]>produced[i]) buy=mul32(buy,reduction);
    } else if (role==10 || ((role==11 || role==12) && purchase_times[i]>0)) buy=mul32(buy,reduction);
    if (floor>0.) {
        buy=fmax(buy,floor);
        double sales_floor=role==11 ? floor/fmax(reduction,eps) : floor;
        if (wide(core[5*ng+i])<sales_floor) core[5*ng+i]=(float)sales_floor;
    }
    if (role==11 && buy>=wide(core[5*ng+i])) {
        double discounted=mul32(wide(core[5*ng+i]),reduction);
        if (discounted>=floor) buy=discounted;
        else {buy=floor; core[5*ng+i]=(float)fmax(wide(core[5*ng+i]),floor/fmax(reduction,eps));}
    }
    core[4*ng+i]=(float)buy;
    double sell=wide(core[5*ng+i]), previous_sell=sell;
    if (scarcity==0) {
        if (role==10) {double value=fmin(cost,wide(core[4*ng+i])); if (sell<value) sell=hike*value;}
        else if (role==11) {
            bool sell_through=sold>0. && sold+tolerance>=purchased;
            if (sales_times[i]>1 && sell_through) {
                double blended=wide(__fdiv_rn(__fadd_rn(core[16*ng+i],core[5*ng+i]),(float)(sales_times[i]+1)));
                sell=fmin(blended,p[7]*previous_sell);
            }
            sell=fmax(sell,wide(core[4*ng+i]));
            if (sales_times[i]==0 && stock>tolerance) sell=mul32(sell,reduction);
        } else if (role==12 && sell<cost) sell=hike*cost;
    } else if (scarcity==1) {
        if (role==10) {
            sell=fmax(cost,wide(core[4*ng+i]));
            if (stock>limit/2.) sell=fmin(wide(core[4*ng+i])*2.,cost);
        } else if (role==11) {if (core[10*ng+i]<(float)need) sell=mul32(sell,reduction);}
        else if (role==12) {if (core[10*ng+i]<(float)need) sell=cost; else if (sell<cost) sell=hike*cost;}
    } else if (role==10) sell=mul32(sell,reduction);
    else if (role==11 && core[10*ng+i]<(float)need) {
        sell=sell>wide(core[4*ng+i]) ? wide(core[4*ng+i]) : mul32(sell,reduction);
    } else if (role==12 && core[10*ng+i]<(float)need) {
        if (core[10*ng+i]<=(float)p[8] && sell>cost) sell=cost;
        else sell=mul32(sell,reduction);
    }
    if (floor>0.) sell=fmax(sell,role==11 ? floor/fmax(reduction,eps) : floor);
    if (role==11 && wide(core[4*ng+i])>=sell) {
        double discounted=mul32(sell,reduction);
        if (discounted>=floor) core[4*ng+i]=(float)discounted;
        else {core[4*ng+i]=(float)floor; sell=fmax(sell,floor/fmax(reduction,eps));}
    }
    core[5*ng+i]=(float)sell;
    spoilage[i]=0.f;
    if (stock>own_target && stock>p[4]*limit && core[i]>core[3*ng+i]) {
        float amount=(float)((stock-limit)*rate);
        spoilage[i]=amount; core[i]=__fsub_rn(core[i],amount);
        market_spoilage[good]=__fadd_rn(market_spoilage[good],amount);
    }
    for (int field=6; field<=9; ++field) core[field*ng+i]=decay32(core[field*ng+i],(float)discount);
    for (int field=12; field<=14; ++field) core[field*ng+i]=decay32(core[field*ng+i],(float)discount);
    purchase_times[i]=0; sales_times[i]=0; core[15*ng+i]=0.f; core[16*ng+i]=0.f;
    produced_last[i]=produced[i]; sold_last[i]=core[10*ng+i]; purchased_last[i]=core[11*ng+i];
}

extern "C" __global__ void population_fold_spoilage(
    const float* spoilage, float* periodic_spoilage, const int G, const int actor
) {
    // Fold in Rust's good order rather than changing the f32 reduction tree.
    if (blockIdx.x || threadIdx.x) return;
    float total=0.f;
    for (int good=0; good<G; ++good) total=__fadd_rn(total,spoilage[(long long)actor*G+good]);
    periodic_spoilage[actor]=total;
}

extern "C" __global__ void population_close_transparency(
    const float* core, const float* talent, const int* ids, float* activity,
    float* purchased, float* sold, float* transparency, const float* experience,
    const float* seller_activity, const float* seller_breadth, const double* p,
    const int N, const int G, const int F, const int actor, const int history,
    const unsigned long long cycle, const int recent_count
) {
    const int f=blockIdx.x;
    if (f>=F) return;
    const long long link=(long long)actor*F+f, row=(long long)actor*G, ng=(long long)N*G;
    const double eps=wide(1.e-6f), transactions=wide(activity[link]);
    double mean=0.;
    if (p[16]>0.) {
        for (int good=0; good<G; ++good) mean+=wide(core[2*ng+row+good]);
        mean=fmax(mean/(double)max(G,1),eps);
    }
    for (int good=threadIdx.x; good<G; good+=blockDim.x) {
        const long long i=link*G+good;
        double t=p[15];
        if (transactions>0.) t+=((1.-t)*.7)*(transactions/(transactions+(double)G));
        if (recent_count) {
            double count=wide(observation_add(purchased[i],sold[i]));
            t+=((1.-t)*.7)*(count/fmax(count+(double)max(history,1),eps));
        } else {
            double base=fmax(wide(core[2*ng+row+good]),eps);
            double multiple=wide(purchased[i])/fmax(base*(double)(cycle+1),eps);
            t+=((1.-t)*.7)*((10.*multiple)/fmax(10.*multiple+1.,eps));
            multiple=wide(core[8*ng+row+good])/fmax(base*(double)max(history,1),eps);
            t+=((1.-t)*.7)*(multiple/fmax(multiple+1.,eps));
        }
        if (p[16]>0. && ids[link]>=0) {
            long long peer=(long long)ids[link]*G+good;
            double base=fmax(wide(core[2*ng+row+good]),eps), ratio=fmax(base/fmax(mean,eps),eps);
            double scale=fmax((double)max(history,1)*pow(ratio,fmax(p[17],0.)),1.);
            double e=wide(experience[peer]), a=wide(seller_activity[peer]), b=wide(seller_breadth[peer]);
            double signal=fmin(fmax(.5*(e/fmax(e+scale,eps))+.5*sqrt(fmax(b,0.)*(a/fmax(a+scale,eps))),0.),1.);
            t+=((1.-t)*p[16])*signal;
        }
        if (talent[row+good]>0.f) t+=(1.-t)*.5;
        transparency[i]=(float)fmin(t,1.);
    }
    __syncthreads();
    if (recent_count) {
        for (int good=threadIdx.x; good<G; good+=blockDim.x) {
            long long i=link*G+good;
            purchased[i]=decay32(purchased[i],(float)p[3]); sold[i]=decay32(sold[i],(float)p[3]);
        }
        if (!threadIdx.x) activity[link]=decay32(activity[link],(float)p[3]);
    } else if (!threadIdx.x && activity[link]>1.f) activity[link]=decay32(activity[link],.9f);
}

extern "C" __global__ void population_refresh_reputation(
    const int* ids, const float* purchased, const float* sold, float* experience,
    float* activity, float* breadth, const int G, const int F, const int actor
) {
    const int good=blockIdx.x*blockDim.x+threadIdx.x;
    if (good>=G) return;
    int known=0, sellers=0; float e=0.f, a=0.f;
    for (int f=0; f<F; ++f) {
        const long long link=(long long)actor*F+f, i=link*G+good;
        if (ids[link]<0) continue;
        ++known; e=observation_add(e,observation_add(purchased[i],sold[i])); a=observation_add(a,sold[i]);
        if (sold[i]>1.e-6f) ++sellers;
    }
    long long i=(long long)actor*G+good;
    experience[i]=known ? e : 0.f; activity[i]=known ? a : 0.f;
    breadth[i]=known ? __fdiv_rn((float)sellers,(float)known) : 0.f;
}

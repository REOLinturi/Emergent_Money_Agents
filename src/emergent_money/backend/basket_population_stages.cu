// Serial per-actor reductions preserve Rust f32 order. No population-wide
// baseline preparation: the host schedules each actor's stages in turn.
__device__ float effective_need(float base, float level, float elastic) {
    return __fadd_rn(base, __fmul_rn(fmaxf(__fsub_rn(level,1.f),0.f),elastic));
}
__device__ double stage_wide(float value) {
    unsigned bits=__float_as_uint(value), magnitude=bits&0x7fffffffU;
    if (magnitude && magnitude<0x00800000U) {
        double result=(double)magnitude*0x1p-149;
        return bits&0x80000000U ? -result : result;
    }
    return (double)value;
}
__device__ float stage_round(double value) {
    if (fabs(value)>0. && fabs(value)<0x1p-126) {
        unsigned bits=(unsigned)__double2ull_rn(fabs(value)*0x1p149);
        if (value<0.) bits|=0x80000000U;
        return __uint_as_float(bits);
    }
    return (float)value;
}
__device__ float stage_add(float left, float right) {
    if ((__float_as_uint(left)&0x7f800000U)==0 || (__float_as_uint(right)&0x7f800000U)==0)
        return stage_round(stage_wide(left)+stage_wide(right));
    return __fadd_rn(left,right);
}
extern "C" __global__ void population_prepare_consumption(
    float* core, const float* purchased_last, const float* sold_last,
    const float* efficiency, const unsigned char* failure, const float* debt,
    float* levels, float* increment, const float* elastic, const float* params,
    double* counters, const int N, const int G, const int actor,
    const int history, const int basic_elastic
) {
    if (blockIdx.x || threadIdx.x) return;
    const long long ng=(long long)N*G, row=(long long)actor*G;
    float wealth=params[0], value=0.f;
    const float up=params[2], down=params[3], small_up=params[4];
    for (int good=0; good<G; ++good) {
        const long long i=row+good;
        const float need=effective_need(core[2*ng+i],levels[actor],elastic[good]);
        float surplus=__fsub_rn(core[i],__fmul_rn(need,up));
        const float eff=fmaxf(efficiency[i],1.e-6f);
        if (surplus<0.f) {
            surplus=purchased_last[i]>-surplus ? __fmul_rn(surplus,core[4*ng+i]) : __fdiv_rn(surplus,eff);
        } else if (core[7*ng+i]>surplus) {
            const float cap=__fmul_rn(params[1],__fadd_rn(__fsub_rn(core[10*ng+i],sold_last[i]),need));
            surplus=__fmul_rn(fminf(surplus,cap),core[5*ng+i]);
        } else {
            surplus=__fmul_rn(fminf(surplus,__fmul_rn(need,up)),fminf(core[4*ng+i],__fdiv_rn(1.f,eff)));
        }
        wealth=__fadd_rn(wealth,surplus);
        value=__fadd_rn(value,core[8*ng+i]>need ? __fmul_rn(core[4*ng+i],need) : __fdiv_rn(need,eff));
    }
    const float stock_level=value<=1.e-6f ? 1.f : __fdiv_rn(__fadd_rn(value,wealth),value);
    const double previous=levels[actor], d=debt[actor];
    if (stock_level<down || failure[actor]) levels[actor]=__fmul_rn(levels[actor],down);
    else if (d>(1.-(double)up)*(double)params[0] && (double)stock_level>(double)up) levels[actor]=__fmul_rn(levels[actor],up);
    else if (stock_level>params[5]) levels[actor]=__fmul_rn(levels[actor],small_up);
    else levels[actor]=__fmul_rn(levels[actor],params[6]);
    if (levels[actor]<1.f) levels[actor]=1.f;
    if (d<-(double)params[0]) levels[actor]=1.f;
    const double ratio=(double)levels[actor]/fmax(previous,(double)1.e-6f);
    increment[actor]=(float)((ratio+(double)history*(double)increment[actor])/(double)(history+1));
    float needs=0.f, consumed_total=0.f;
    for (int good=0; good<G; ++good) {
        const long long i=row+good;
        const float need=basic_elastic && levels[actor]>=small_up ? effective_need(core[2*ng+i],levels[actor],elastic[good]) : core[2*ng+i];
        const float consumed=fminf(core[i],need);
        core[ng+i]=__fsub_rn(need,consumed); core[i]=__fsub_rn(core[i],consumed);
        needs=__fadd_rn(needs,need); consumed_total=__fadd_rn(consumed_total,consumed);
    }
    counters[0]+=(double)needs; counters[6]+=(double)consumed_total;
}

extern "C" __global__ void population_produce_need(
    float* core, const float* efficiency, float* remaining,
    float* produced, int* timeout, double* counters,
    const int N, const int G, const int actor
) {
    if (blockIdx.x || threadIdx.x) return;
    const long long ng=(long long)N*G, row=(long long)actor*G;
    float required=0.f;
    for (int good=0; good<G; ++good) {
        const long long i=row+good; const float need=core[ng+i];
        if (need>0.f) required=__fadd_rn(required,__fdiv_rn(need,fmaxf(efficiency[i],1.e-6f)));
    }
    if (required<=1.e-6f) return;
    const float available=fmaxf(remaining[actor],0.f);
    const float scale=required<=__fadd_rn(available,1.e-6f) ? 1.f : available>1.e-6f ? __fdiv_rn(available,required) : 0.f;
    float output=0.f;
    for (int good=0; good<G; ++good) {
        const long long i=row+good; const float need=core[ng+i];
        if (need<=0.f) continue;
        const float amount=__fmul_rn(need,scale);
        // A zero output must not erase a subnormal learned production history.
        // Skipping these identity updates also preserves pending need exactly.
        if ((__float_as_uint(amount)&0x7fffffffu)==0) continue;
        core[6*ng+i]=__fadd_rn(core[6*ng+i],amount);
        produced[i]=__fadd_rn(produced[i],amount); core[ng+i]=__fsub_rn(need,amount);
        output=__fadd_rn(output,amount);
    }
    if (scale>=1.f) remaining[actor]=fmaxf(__fsub_rn(remaining[actor],required),0.f);
    else {remaining[actor]=0.f; ++timeout[actor];}
    counters[4]+=(double)output;
}

__device__ unsigned long long next_friend_draw(unsigned long long& state) {
    state+=0x9e3779b97f4a7c15ULL;
    unsigned long long value=state;
    value=(value^(value>>30))*0xbf58476d1ce4e5b9ULL;
    value=(value^(value>>27))*0x94d049bb133111ebULL;
    return value^(value>>31);
}
__device__ bool known_friend(const int* ids, int actor, int candidate, int F) {
    for (int f=0; f<F; ++f) if (ids[(long long)actor*F+f]==candidate) return true;
    return false;
}
__device__ void renew_friend(int* ids, float* activity, float* purchased,
    float* sold, float* transparency, int N, int G, int F, int actor,
    unsigned long long seed, unsigned long long cycle, float initial) {
    if (N<=1) return;
    unsigned long long rng=seed+(cycle+1)*1000003ULL+(unsigned long long)actor*97ULL+17ULL;
    int candidate=-1;
    for (int draw=0; draw<max(2*F,8); ++draw) {
        int c=(int)(next_friend_draw(rng)%(unsigned long long)N);
        if (c!=actor && !known_friend(ids,actor,c,F)) {candidate=c; break;}
    }
    if (candidate<0) for (int c=0; c<N; ++c) {
        if (c!=actor && !known_friend(ids,actor,c,F)) {candidate=c; break;}
    }
    if (candidate<0 || known_friend(ids,candidate,actor,F)) return;
    // Rust's ensure_friend_link_array_only installs the reciprocal link on
    // the sampled candidate, not on the initiating actor. Preserve direction.
    int slot=-1;
    for (int f=0; f<F; ++f) if (ids[(long long)candidate*F+f]<0) {slot=f; break;}
    if (slot<0) {
        slot=0;
        for (int f=1; f<F; ++f)
            if (stage_wide(activity[(long long)candidate*F+f])<stage_wide(activity[(long long)candidate*F+slot])) slot=f;
    }
    long long link=(long long)candidate*F+slot;
    ids[link]=actor; activity[link]=2.f;
    for (int good=0; good<G; ++good) {
        purchased[link*G+good]=0.f; sold[link*G+good]=0.f; transparency[link*G+good]=initial;
    }
}

extern "C" __global__ void population_advance_surplus(
    float* core, const float* efficiency, const float* talent, const int* purchase_times,
    float* remaining, float* produced, const float* need, unsigned char* failure,
    float* debt, int* ids, float* activity, float* purchased, float* sold,
    float* transparency, const float* params, double* counters,
    const int N, const int G, const int F, const int actor,
    const unsigned long long seed, const unsigned long long cycle, const float initial
) {
    if (blockIdx.x || threadIdx.x) return;
    const long long ng=(long long)N*G, row=(long long)actor*G;
    float pending=0.f;
    for (int good=0; good<G; ++good) pending=__fadd_rn(pending,need[row+good]);
    failure[actor]=stage_wide(remaining[actor])<0. || pending>1.e-6f;
    renew_friend(ids,activity,purchased,sold,transparency,N,G,F,actor,seed,cycle,initial);
    if (stage_wide(debt[actor])<0.) {
        float half=stage_round(stage_wide(debt[actor])/2.);
        remaining[actor]=stage_add(remaining[actor],half); debt[actor]=half;
    }
    double output=0.;
    while (remaining[actor]>=1.f) {
        int selected=-1; float limit=0.f, best=0.f;
        for (int good=0; good<G; ++good) {
            long long i=row+good;
            if (talent[i]<=0.f) continue;
            float cap=__fsub_rn(core[3*ng+i],core[i]);
            if (cap<=1.f) continue;
            bool profitable=(purchase_times[i]==0 && core[i]>__fmul_rn(params[1],core[2*ng+row]))
                || __fdiv_rn(1.f,fmaxf(efficiency[i],1.e-6f))<=__fmul_rn(params[8],core[5*ng+i]);
            if (!profitable) continue;
            float index=__fsub_rn(efficiency[i],__fdiv_rn(1.f,fmaxf(core[5*ng+i],1.e-6f)));
            if (index>=best) {best=index; selected=good; limit=cap;}
        }
        if (selected<0) break;
        long long i=row+selected;
        float capacity=__fmul_rn(efficiency[i],remaining[actor]);
        float amount=fminf(capacity,limit);
        if (amount<=0.f) break;
        core[i]=__fadd_rn(core[i],amount); produced[i]=__fadd_rn(produced[i],amount);
        core[6*ng+i]=__fadd_rn(core[6*ng+i],amount); output+=(double)amount;
        if (capacity<limit) remaining[actor]=0.f;
        else remaining[actor]=__fsub_rn(remaining[actor],__fadd_rn(params[7],__fdiv_rn(amount,fmaxf(efficiency[i],1.e-6f))));
    }
    counters[4]+=output; counters[5]+=output;
}

extern "C" __global__ void population_finish_leisure(
    float* core, const float* talent, float* remaining, float* debt,
    float* produced, double* counters, const int N, const int G, const int actor
) {
    if (blockIdx.x || threadIdx.x) return;
    const long long ng=(long long)N*G, row=(long long)actor*G;
    debt[actor]=stage_add(debt[actor],remaining[actor]);
    if (debt[actor]>0.f) debt[actor]=0.f;
    double output=0.;
    while (remaining[actor]>=1.f) {
        int selected=-1; float limit=0.f, best=0.f;
        for (int good=0; good<G; ++good) {
            long long i=row+good;
            if (talent[i]>0.f) continue;
            float cap=__fsub_rn(core[3*ng+i],core[i]);
            if (cap>1.f && core[4*ng+i]>=best) {best=core[4*ng+i]; selected=good; limit=cap;}
        }
        if (selected<0) break;
        long long i=row+selected; float amount=fminf(remaining[actor],limit);
        if (amount<=0.f) break;
        core[i]=__fadd_rn(core[i],amount); produced[i]=__fadd_rn(produced[i],amount);
        core[6*ng+i]=__fadd_rn(core[6*ng+i],amount); output+=(double)amount;
        remaining[actor]=__fsub_rn(remaining[actor],amount);
    }
    counters[4]+=output; counters[5]+=output;
}

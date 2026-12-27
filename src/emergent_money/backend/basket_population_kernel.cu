// Gather only an actor and its direct contacts. The population allocation is
// authoritative storage, not information available to the actor's heuristic.
const int POP_FIELDS = 17;
__device__ double activity_wide(float value) {
    unsigned bits=__float_as_uint(value), magnitude=bits&0x7fffffffU;
    if (magnitude && magnitude<0x00800000U) {
        double result=(double)magnitude*0x1p-149;
        return bits&0x80000000U ? -result : result;
    }
    return (double)value;
}
__device__ float effective_quote(float raw, float standard) {
    if (standard <= 0.f) return raw;
    raw = fminf(fmaxf(raw, 0.f), 1.f);
    return __fadd_rn(raw, __fmul_rn(__fsub_rn(1.f, raw), standard));
}

extern "C" __global__ void population_gather(
    const float* core, const int* roles, const float* levels,
    const int* ids, const float* sold, const float* purchased,
    const float* activity, const float* transparency,
    const int* purchase_times, const int* sales_times,
    const float* elastic, const float* tce, const float* standards,
    float* local, int* local_roles, float* local_levels, int* local_ids,
    float* local_sold, float* local_purchased, float* local_activity,
    float* local_transparency, int* local_times, float* local_elastic, float* local_tce,
    int* reciprocal, const int N, const int G, const int F, const int actor,
    const float initial_transparency
) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long ng = (long long)N * G, lg = (long long)(F+1) * G;
    if (i < POP_FIELDS * lg) {
        const int field = i / lg, row = (i % lg) / G, good = i % G;
        const int peer = row == 0 ? actor : ids[(long long)actor*F+row-1];
        const int source = peer < 0 ? actor : peer;
        local[i] = core[field*ng+(long long)source*G+good];
    }
    if (i < lg) {
        const int row = i/G, good = i%G;
        const int peer = row == 0 ? actor : ids[(long long)actor*F+row-1];
        const int source = peer < 0 ? actor : peer;
        local_roles[i] = roles[(long long)source*G+good];
        local_times[i] = purchase_times[(long long)source*G+good];
        local_times[lg+i] = sales_times[(long long)source*G+good];
    }
    if (i < F+1) {
        const int peer = i == 0 ? actor : ids[(long long)actor*F+i-1];
        local_levels[i] = levels[peer < 0 ? actor : peer];
    }
    if (i < F) {
        const int peer = ids[(long long)actor*F+i];
        local_ids[i] = peer;
        local_activity[i] = activity[(long long)actor*F+i];
        int slot = -1;
        if (peer >= 0) for (int f=0; f<F; ++f) {
            if (ids[(long long)peer*F+f] == actor) {slot=f; break;}
        }
        reciprocal[i] = slot;
    }
    if (i < (long long)F*G) {
        const long long source = (long long)actor*F*G+i;
        local_sold[i] = sold[source];
        local_purchased[i] = purchased[source];
        local_transparency[i] = transparency[source];
    }
    if (i < G) {local_elastic[i]=elastic[i]; local_tce[i]=tce[i];}
}

// Quote packing follows the same f32 operations as Rust, including the default
// receiving quote for a not-yet-registered reciprocal link.
extern "C" __global__ void population_quotes(
    const float* core, const int* roles, const int* ids,
    const float* transparency, const float* standards, const int* reciprocal,
    float* packed, const int N, const int G, const int F, const int actor,
    const float initial_transparency
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const long long ng = (long long)N*G;
    if (i >= (3+5*F)*G) return;
    const int good=i%G, channel=i/G;
    if (channel < 3) {
        packed[i] = channel == 2 ? (float)roles[(long long)actor*G+good]
            : core[(channel == 0 ? 4 : 5)*ng+(long long)actor*G+good];
        return;
    }
    const int f=(channel-3)/5, c=(channel-3)%5;
    const int peer=ids[(long long)actor*F+f];
    if (peer < 0) {packed[i]=0.f; return;}
    if (c < 3) {
        packed[i] = c == 2 ? (float)roles[(long long)peer*G+good]
            : core[(c == 0 ? 4 : 5)*ng+(long long)peer*G+good];
    } else {
        const int r=reciprocal[f];
        const float raw = c == 3 ? transparency[((long long)actor*F+f)*G+good]
            : r < 0 ? initial_transparency : transparency[((long long)peer*F+r)*G+good];
        packed[i]=effective_quote(raw, standards[good]);
    }
}

extern "C" __global__ void population_scatter(
    float* core, int* purchase_times, int* sales_times,
    float* sold, float* purchased, float* activity, float* tce,
    const float* local, const int* local_ids, const int* local_times,
    const float* local_sold, const float* local_purchased,
    const float* local_activity, const float* local_tce,
    const int N, const int G, const int F, const int actor
) {
    const long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    const long long ng=(long long)N*G, lg=(long long)(F+1)*G;
    if (i < POP_FIELDS*lg) {
        const int field=i/lg, row=(i%lg)/G, good=i%G;
        const int peer=row==0 ? actor : local_ids[row-1];
        if (peer >= 0) core[field*ng+(long long)peer*G+good]=local[i];
    }
    if (i < lg) {
        const int row=i/G, good=i%G, peer=row==0 ? actor : local_ids[row-1];
        if (peer >= 0) {
            purchase_times[(long long)peer*G+good]=local_times[i];
            sales_times[(long long)peer*G+good]=local_times[lg+i];
        }
    }
    if (i < (long long)F*G) {
        const long long target=(long long)actor*F*G+i;
        sold[target]=local_sold[i]; purchased[target]=local_purchased[i];
    }
    if (i < F) activity[(long long)actor*F+i]=local_activity[i];
    if (i < G) tce[i]=local_tce[i];
}

// Serial replay publishes contact observations in accepted-trade order. These
// do not change prices/roles within a session. Unique, non-self contacts make
// the local commit and reciprocal rows disjoint; no global clearing is used.
extern "C" __global__ void population_publish_links(
    int* ids, float* activity, float* purchased, float* sold, float* transparency,
    int* reciprocal, const int* local_ids, const int* control,
    const double* trace, double* stage_totals,
    int* proposal_slot, int* proposal_peer, int* proposal_need, int* proposal_offer,
    float* proposal_quantity, float* proposal_score,
    unsigned char* accepted_mask, float* accepted_quantity,
    const int G, const int F, const int actor, const int deal, const float initial_transparency
) {
    if (blockIdx.x || threadIdx.x) return;
    for (int i=0; i<control[0]; ++i) {
        const double* t=trace+(long long)i*10;
        if ((int)t[3] != 0) continue;
        const int need=t[0], f=t[1], offer=t[2], peer=local_ids[f];
        int r=reciprocal[f];
        if (r < 0) {
            for (int slot=0; slot<F; ++slot) if (ids[(long long)peer*F+slot]<0) {r=slot; break;}
            if (r < 0) {
                r=0;
                for (int slot=1; slot<F; ++slot) if (activity_wide(activity[(long long)peer*F+slot])<activity_wide(activity[(long long)peer*F+r])) r=slot;
            }
            ids[(long long)peer*F+r]=actor; activity[(long long)peer*F+r]=2.f;
            for (int good=0; good<G; ++good) {
                const long long index=((long long)peer*F+r)*G+good;
                purchased[index]=sold[index]=0.f; transparency[index]=initial_transparency;
            }
            reciprocal[f]=r;
        }
        const long long link=(long long)peer*F+r;
        activity[link]=__fadd_rn(activity[link],1.f);
        purchased[link*G+offer]=__fadd_rn(purchased[link*G+offer],1.f);
        sold[link*G+need]=__fadd_rn(sold[link*G+need],1.f);
        proposal_slot[actor]=f; proposal_peer[actor]=peer;
        proposal_need[actor]=need; proposal_offer[actor]=offer;
        proposal_quantity[actor]=(float)t[6]; proposal_score[actor]=(float)t[4];
        accepted_mask[actor]=1; accepted_quantity[actor]=(float)t[6];
        // Do not group totals by actor: the native stage accumulates each
        // trade in order, including both sides of an inventory exchange.
        stage_totals[2]+=t[6];
        if (deal==1) stage_totals[3]+=t[6];
        stage_totals[3]+=t[6]*t[7];
    }
    stage_totals[0]+=control[0]; stage_totals[1]+=control[1];
    stage_totals[4]+=control[0]>0 ? 1. : 0.;
}

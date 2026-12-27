// Input can be a captured real opening or a provisional, private quote tile.
// grid.y = turns, grid.x = peer slots in groups of WARPS / PIECES.
// One piece covers 32 needs at the time. No top-k list: if the result buffer
// fills, the caller must discard that actor's whole result and retry exactly.
typedef unsigned int U;
typedef unsigned long long K;

template<int PIECES,bool TABLE,bool LEAD>
__device__ void rank_impl(const U* rows, int stride, int goods, int slots, int capacity,
                          U* counts, K* out, const U* book) {
    const int actor = blockIdx.y;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int s = warp / PIECES;
    if (s >= slots) return;
    const int lane = threadIdx.x & 31;
    const U* row = rows + (long long) actor * stride;
    const U* gate = row + 10 + 8*s;
    const U* q = row + 10 + slots*8;
    const U* tile = q + 3*goods + s*(1+(TABLE?2:5)*goods);
    if ((int)tile[0] < 0) return;
    const U* peer = TABLE ? book + (long long)tile[0]*3*goods : tile+1;
    const int pitch = TABLE ? 3 : 5;
    const U bit = 1u << lane;
    for (int p = warp % PIECES; p < (goods+31)/32; p += PIECES) {
        const U sold = gate[p] & row[2+p];
        if (!sold) continue;
        const int x = 32*p + lane;
        const bool enabled = (bit & sold) && x < goods;
        const U* item = peer + (enabled ? pitch*x : 0);
        const float ask = fmaxf(__uint_as_float(item[2]),1.0e-6f);
        const float trust = TABLE ? __uint_as_float(tile[enabled ? 1+x : 1]) : __uint_as_float(item[3]);
        const float limit = enabled ? __uint_as_float(q[3*x+1]) : 0.f;
        const float role = (int)item[0];
        const bool producer = enabled && q[3*x] == 12;
        for (int group = 0; group < (goods+31)/32; ++group) {
            U candidates = gate[4+group] & row[6+group];
            while (candidates) {
                const int y = group*32 + __ffs(candidates)-1;
                candidates &= candidates-1;
                const float bid = __uint_as_float(peer[pitch*y+1]);
                const float factor = TABLE ? __uint_as_float(tile[1+goods+y]) : __uint_as_float(peer[5*y+4]);
                float value = (bid / ask) * trust;
                value -= __uint_as_float(q[3*y+2]) / fmaxf(limit*factor,1.0e-6f);
                value *= (float)(int)q[3*y];
                value *= role;
                if (producer) value /= 2.f;
                const bool keep = enabled && x!=y && value>0.f;
                if (LEAD) {
                    if (keep) {
                        K v = ((K)__float_as_uint(value)<<32) | (~(U)((s<<8)|y));
                        // Each level keeps the best offer that reached it.
                        // A displaced key, not the new maximum, moves on.
                        K* dest = out + ((long long)actor*goods+x)*capacity;
                        for (int j=0; j<capacity && v; ++j) {
                            K before = atomicMax(dest+j,v);
                            v = before < v ? before : v;
                        }
                    }
                    continue;
                }
                const U mask = __ballot_sync(0xffffffffu,keep);
                if (mask) {
                    U k = lane == 0 ? atomicAdd(counts+actor,__popc(mask)) : 0;
                    k = __shfl_sync(0xffffffffu,k,0) + __popc(mask & (bit-1));
                    if (keep && k < capacity) {
                        out[(long long)actor*capacity+k] =
                            ((K)__float_as_uint(value)<<32) | (x<<16) | (s<<8) | y;
                    }
                }
            }
        }
    }
}

#define RANK(NAME, PIECES) \
extern "C" __global__ void NAME(const U* r, int width, int n, int k, int c, U* counts, K* out) { \
    rank_impl<PIECES,false,false>(r,width,n,k,c,counts,out,nullptr); \
}
RANK(rank_peer,1)
RANK(rank_tile,4)

extern "C" __global__ void rank_table(const U* r, int width, int n, int k, int c, U* counts, K* out,
                                     const U* book) {
    rank_impl<4,true,false>(r,width,n,k,c,counts,out,book);
}

extern "C" __global__ void leader_tile(const U* r, int width, int n, int k, int c, U* counts, K* out) {
    rank_impl<4,false,true>(r,width,n,k,c,counts,out,nullptr);
}
extern "C" __global__ void leader_table(const U* r, int width, int n, int k, int c, U* counts, K* out,
                                      const U* book) {
    rank_impl<4,true,true>(r,width,n,k,c,counts,out,book);
}

// A sign certificate for each potential payment accepted by the peer at
// capture, including those the actor does not yet hold. No forecast of stock.
// row[10+s*8] is the offset of this peer's certificates, per actor.
template<bool LINEAR>
__device__ void rank_bits(const U* rows, int stride, int goods, int slots, int capacity,
                                      U* counts, K* out) {
    const int actor=blockIdx.y;
    const int s=blockIdx.x;
    const int p=threadIdx.x>>5;
    const int lane=threadIdx.x & 31;
    const int x=32*p+lane;
    const U* row=rows+(long long)actor*stride;
    const U* gate=row+10+8*s;
    const U* q=row+10+8*slots;
    const U* tile=q+3*goods+s*(1+5*goods);
    if ((int)tile[0]<0) return;
    const bool present=x<goods;
    const int idx=present?x:0;
    const float ask=fmaxf(__uint_as_float(tile[1+(LINEAR ? 2*goods+idx : 5*idx+2)]),1.e-6f);
    const float t=__uint_as_float(tile[1+(LINEAR ? 3*goods+idx : 5*idx+3)]);
    const float b=present ? __uint_as_float(q[3*x+1]) : 0.f;
    U word=gate[0];
    for (int group=0;group<(goods+31)/32;++group) {
        U payments=gate[4+group];
        while (payments) {
            const int y=32*group+__ffs(payments)-1;
            payments &= payments-1;
            if (word>=capacity || y>=goods) {
                if (threadIdx.x==0) atomicExch(counts+actor,1u);
                return;
            }
            const float bid=__uint_as_float(tile[1+(LINEAR ? goods+y : 5*y+1)]);
            const float factor=__uint_as_float(tile[1+(LINEAR ? 4*goods+y : 5*y+4)]);
            const float gain=(bid/ask)*t-__uint_as_float(q[3*y+2])/fmaxf(b*factor,1.e-6f);
            const U ok=__ballot_sync(0xffffffffu,present && x!=y && gain>0.f);
            if (lane==0) {
                U* dest=(U*)(out+2LL*((long long)actor*capacity+word));
                dest[p]=ok;
            }
            ++word;
        }
    }
}
extern "C" __global__ void rank_signs(const U* r, int width, int n, int k, int c, U* counts, K* out) {
    rank_bits<false>(r,width,n,k,c,counts,out);
}
extern "C" __global__ void rank_linear(const U* r, int width, int n, int k, int c, U* counts, K* out) {
    rank_bits<true>(r,width,n,k,c,counts,out);
}

// GPU dictionary: prices are published once per actor and updated on close.
// gate: offset, peer_id, [2 unused words], accepted[4].
// In sparse format a single outgoing quality word suffices per acceptable
// payment. Incoming quality is unique per directed edge and product.
template<bool SPARSE,bool RESIDENT=false,bool JOIN=false>
__device__ void rank_book_impl(const U* r, int width, int n, int k, int c, U* counts, K* out,
                               const U* book, const int* ids=nullptr, const float* original=nullptr) {
    const int actor=blockIdx.y;
    const int s=blockIdx.x;
    const int p=threadIdx.x>>5;
    const int lane=threadIdx.x & 31;
    const int x=32*p+lane;
    const U* row=r+(long long)actor*width;
    const U* gate=row+10+8*s;
    const U* supplies=row+10+8*k;
    const U* q=supplies+(JOIN?4*k:0);
    const int stride=1+2*n;
    const U* tile=SPARSE ? q : q+3*n+s*stride;
    const int peer=SPARSE ? (int)gate[1] : (int)tile[0];
    if (peer<0) return;
    const U* theirs=book+3LL*n*peer;
    const U* mine=SPARSE ? book+3LL*n*row[0] : q;
    const bool present=x<n;
    const int idx=present?x:0;
    const float ask=fmaxf(__uint_as_float(theirs[3*idx+2]),1.e-6f);
    const long long link=(long long)row[0]*k+s;
    const float t=RESIDENT ? (gate[2]==0 && ids[link]==peer ? original[link*n+idx] : __uint_as_float(row[1])) :
                             __uint_as_float(SPARSE ? q[s*n+idx] : tile[1+idx]);
    float b=__uint_as_float(mine[3*idx+1]);
    if (SPARSE) b=fminf(b,__uint_as_float(mine[3*idx+2]));
    U word=gate[0];
    for (int group=0;group<(n+31)/32;++group) {
        U payments=gate[4+group];
        while (payments) {
            const int y=32*group+__ffs(payments)-1;
            payments &= payments-1;
            if (word>=c || y>=n) {
                if (threadIdx.x==0) atomicOr(counts+actor,JOIN?0x80000000u:1u);
                return;
            }
            const float bid=__uint_as_float(theirs[3*y+1]);
            const float factor=__uint_as_float(SPARSE ? q[(RESIDENT?0:k*n)+word] : tile[1+n+y]);
            const float gain=(bid/ask)*t-__uint_as_float(mine[3*y+2])/fmaxf(b*factor,1.e-6f);
            const U ok=__ballot_sync(0xffffffffu,present && x!=y && gain>0.f);
            if (lane==0) {
                U* dest=(U*)(out+(JOIN?3LL:2LL)*actor*c+2LL*word);
                dest[p]=ok;
            }
            if (JOIN && ok && (row[6+group] & (1u<<(y&31)))) {
                const U selected=ok & supplies[s*4+p];
                if (selected) {
                    const U bit=1u<<lane;
                    U j=lane==0 ? atomicAdd(counts+actor,__popc(selected)) : 0;
                    j=__shfl_sync(0xffffffffu,j,0)+__popc(selected & (bit-1));
                    if ((selected & bit) && j<c) {
                        float score=gain*(float)(int)mine[3*y];
                        score*=(float)(int)theirs[3*x];
                        if(mine[3*x]==12) score/=2.f;
                        out[(3LL*actor+2)*c+j]=((K)__float_as_uint(score)<<32) | (x<<16) | (s<<8) | y;
                    }
                }
            }
            ++word;
        }
    }
}
extern "C" __global__ void rank_book(const U* r, int w, int n, int k, int c, U* counts, K* out,const U* book) {
    rank_book_impl<false>(r,w,n,k,c,counts,out,book);
}
extern "C" __global__ void rank_short(const U* r, int w, int n, int k, int c, U* counts, K* out,const U* book) {
    rank_book_impl<true>(r,w,n,k,c,counts,out,book);
}
extern "C" __global__ void rank_cycle(const U* r, int w, int n, int k, int c, U* counts, K* out,
                                     const U* book,const int* ids,const float* original) {
    rank_book_impl<true,true>(r,w,n,k,c,counts,out,book,ids,original);
}
extern "C" __global__ void rank_joined(const U* r, int w, int n, int k, int c, U* counts, K* out,const U* book) {
    rank_book_impl<true,false,true>(r,w,n,k,c,counts,out,book);
}

// Necessary live-availability filter only, not quantity planning or commit.
extern "C" __global__ void basket_first_eligible(
    const unsigned long long* keys, const unsigned char* own,
    const unsigned char* supply, const unsigned char* accept,
    const unsigned char* forbidden, const unsigned long long* frontier,
    unsigned long long* result, const int goods, const int friends
) {
    const int need = blockIdx.x;
    const long long cells = (long long)friends * goods;
    unsigned long long best = ~0ULL;
    for (long long local = threadIdx.x; local < cells; local += blockDim.x) {
        const int slot = local / goods;
        const int offer = local % goods;
        const unsigned long long key = keys[(long long)need * cells + local];
        if (key >= frontier[need] && own[offer] && supply[slot * goods + need]
            && accept[local] && !forbidden[need * goods + offer]) {
            best = min(best, key);
        }
    }
    __shared__ unsigned long long minima[256];
    minima[threadIdx.x] = best;
    __syncthreads();
    for (int stride = 128; stride > 0; stride /= 2) {
        if (threadIdx.x < stride)
            minima[threadIdx.x] = min(minima[threadIdx.x], minima[threadIdx.x + stride]);
        __syncthreads();
    }
    if (threadIdx.x == 0) result[need] = minima[0];
}

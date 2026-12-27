// Isolated wave scorer. Arithmetic follows Rust's separate float32 operations.
extern "C" __global__ void wave_score_keys(
    const float* packed, unsigned long long* keys, unsigned int* invalid,
    const int goods, const int friends, const long long first_row,
    const long long rows
) {
    const long long cells = (long long)friends * goods;
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * cells) return;
    const long long row = first_row + i / cells;
    const int agent = row / goods;
    const int need = row % goods;
    const unsigned int local = i % cells;
    const int slot = local / goods;
    const int offer = local % goods;
    if (need == offer) {
        keys[i] = ~0ULL;
        return;
    }
    const long long base = (long long)agent * (3 + 5 * friends) * goods;
    const long long peer = base + (3 + 5 * slot) * goods;
    if (packed[peer + 2 * goods + need] == 0.0f) {
        keys[i] = ~0ULL;
        return;
    }
    float score = __fmul_rn(
        __fdiv_rn(packed[peer + offer], fmaxf(packed[peer + goods + need], 1.0e-6f)),
        packed[peer + 3 * goods + need]
    );
    const float denominator = fmaxf(
        __fmul_rn(packed[base + need], packed[peer + 4 * goods + offer]), 1.0e-6f
    );
    score = __fsub_rn(score, __fdiv_rn(packed[base + goods + offer], denominator));
    score = __fmul_rn(score, packed[base + 2 * goods + offer]);
    score = __fmul_rn(score, packed[peer + 2 * goods + need]);
    if (packed[base + 2 * goods + need] == 12.0f) score = __fdiv_rn(score, 2.0f);
    if (isnan(score)) {
        atomicExch(invalid, 1u);
        keys[i] = ~0ULL;
    } else if (score > 0.0f) {
        keys[i] = ((unsigned long long)(~__float_as_uint(score)) << 32) | local;
    } else {
        keys[i] = ~0ULL;
    }
}

// Ordered after the exhaustive scorer, before any binding session work.
extern "C" __global__ void wave_score_control(const unsigned int* invalid, int* control) {
    if(blockIdx.x || threadIdx.x) return;
    const int failed=*invalid!=0;
    control[0]=control[1]=0;
    control[2]=control[3]=control[4]=failed;
}

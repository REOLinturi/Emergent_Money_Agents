// A 32-bit transparency in [0.5, 1] has high byte 0x3f, including
// the exactly transparent case. Keep all other bits, never quantize.
using Address = unsigned long long;
#if PACK_TX
using Visibility = unsigned char;
__device__ float tx_at(const Visibility* t,Address i){
    const Address pos=3*i;
    const unsigned word=0x3f000000u|unsigned(t[pos])|(unsigned(t[pos+1])<<8)|
                        (unsigned(t[pos+2])<<16);
    return __uint_as_float(word);
}
__device__ void tx_put(Visibility* t,Address i,float x){
    const unsigned word=__float_as_uint(x);
    const Address pos=3*i;
    t[pos]=word;t[pos+1]=word>>8;t[pos+2]=word>>16;
}
extern "C" __global__ void store_tx(Address off,int m,const float* input,Visibility* out,int* fault){
    const int j=blockDim.x*blockIdx.x+threadIdx.x;
    if(j>=m)return;
    const float value=input[j];
    if(!(value>=.5f && value<=1.f)){atomicExch(fault,1);return;}
    tx_put(out,off+j,value);
}
extern "C" __global__ void load_tx(Address off,int m,float* output,const Visibility* src){
    const int j=blockDim.x*blockIdx.x+threadIdx.x;
    if(j<m)output[j]=tx_at(src,off+j);
}
#else
using Visibility = float;
__device__ float tx_at(const Visibility* t,Address i){return t[i];}
__device__ void tx_put(Visibility* t,Address i,float x){t[i]=x;}
#endif

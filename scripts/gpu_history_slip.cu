// Host-only transit format for one window. Use one of the *two* replay
// tiles as side information, never a current acquaintanceship or a price.
struct Slip { U64 z; unsigned q,lo,mid,hi; };
static_assert(sizeof(Slip)==24,"Padding in transit");
constexpr unsigned TX_BASE=0x3f000100u;
constexpr unsigned TX_END=0x3f800000u;

__device__ bool encode_slip(Receipt v,int n,int width,int groups,Slip& out){
    const int a=v.tag&PERSON,b=(v.tag>>20)&PERSON;
    const unsigned x=(v.tag>>40)&127,y=(v.tag>>47)&127;
    const unsigned tx=__float_as_uint(v.tx), ty=__float_as_uint(v.ty);
    if(a>=n || b>=n || a==b || x>=G || y>=G || x==y || (v.tag>>54)>1 ||
       !(v.q>0.) || !isfinite(v.q) || !(v.z>0.) || !isfinite(v.z) ||
       !(v.tx>0.f && v.tx<=1.f) || !(v.ty>0.f && v.ty<=1.f))return false;
    const int p=a/width,t=b/width, s=(p+t)%groups;
    const U64 position=(U64(s)*width+a%width)*width+b%width;
    if(position>>35 || tx<TX_BASE || ty<TX_BASE || double(float(v.q))!=v.q)return false;
    const unsigned fx=tx-TX_BASE, fy=ty-TX_BASE;
    out.z=__double_as_longlong(v.z);
    out.q=__float_as_uint(float(v.q))|(unsigned(p>t)<<31);
    out.lo=unsigned(position);
    out.mid=unsigned(position>>32)|(unsigned(v.tag>>40)<<3)|(fx<<18);
    out.hi=(fx>>14)|(fy<<9);
    return true;
}

__device__ bool decode_slip(Slip v,int n,int width,int groups,int tile,Receipt& out){
    const U64 pos=(U64(v.mid&7)<<32)|v.lo;
    const unsigned local_b=pos%width;
    const unsigned quotient=unsigned(pos/width);
    const int local_a=quotient%width,s=quotient/width;
    if(s>=groups || tile<0 || tile>=groups)return false;
    const int other=(s+groups-tile)%groups;
    const int p=(v.q>>31)?max(other,tile):min(other,tile);
    const int t=other+tile-p;
    const int a=p*width+local_a,b=t*width+local_b;
    const U64 tag=U64(a)|(U64(b)<<20)|(U64((v.mid>>3)&0x7fff)<<40);
    const unsigned tx=TX_BASE+(v.mid>>18)+((v.hi&511)<<14), ty=TX_BASE+(v.hi>>9);
    if(a>=n || b>=n || a==b || tx>TX_END || ty>TX_END || (other==tile && (v.q>>31)))return false;
    out=Receipt{tag,double(__uint_as_float(v.q&0x7fffffff)),__longlong_as_double(v.z),
                __uint_as_float(tx),__uint_as_float(ty)};
    return true;
}

__device__ bool identical(Receipt a,Receipt b) {
    return a.tag==b.tag && __double_as_longlong(a.q)==__double_as_longlong(b.q)
           && __double_as_longlong(a.z)==__double_as_longlong(b.z)
           && __float_as_uint(a.tx)==__float_as_uint(b.tx)
           && __float_as_uint(a.ty)==__float_as_uint(b.ty);
}

extern "C" __global__ void store_slip(int n,int width,int groups,int take,
        const Receipt* src,Slip* dst,int* status){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=take)return;
    Receipt orig=src[i],a,b;
    Slip s;
    if(!encode_slip(orig,n,width,groups,s)){
        // Reject malformed receipts, but preserve valid unusual values by
        // sending the original chunk. No lossy conversion is permitted.
        if(!(orig.q>0.) || !(orig.z>0.) || !isfinite(orig.q) || !isfinite(orig.z) ||
           !(orig.tx>0.f && orig.tx<=1.f) || !(orig.ty>0.f && orig.ty<=1.f) ||
           (orig.tag&PERSON)>=n || ((orig.tag>>20)&PERSON)>=n ||
           (orig.tag&PERSON)==((orig.tag>>20)&PERSON) ||
           ((orig.tag>>40)&127)>=G || ((orig.tag>>47)&127)>=G ||
           ((orig.tag>>40)&127)==((orig.tag>>47)&127) || (orig.tag>>54)>1)
            atomicOr(status,2);
        else atomicOr(status,1);
        return;
    }
    const int left=int(orig.tag&PERSON)/width,right=int((orig.tag>>20)&PERSON)/width;
    if(!decode_slip(s,n,width,groups,left,a) || !decode_slip(s,n,width,groups,right,b)
            || !identical(orig,a) || !identical(orig,b)){
        atomicOr(status,4);
        return;
    }
    dst[i]=s;
}

extern "C" __global__ void read_slip(int n,int width,int groups,int take,
        const Slip* src,Receipt* dst,int tile,int* fault) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=take)return;
    Receipt v;
    if(!decode_slip(src[i],n,width,groups,tile,v)){
        atomicExch(fault,32);
        return;
    }
    dst[i]=v;
}

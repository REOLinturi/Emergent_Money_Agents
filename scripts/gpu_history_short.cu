// Experimental bit-preserving dated book for 100 goods and 100 contacts.
// The previous SparseBooks remains available as an independent shadow.
constexpr int CELL=200, PEERS=100, PAD=7, STEP=1024, ROW=40, DELTAS=1024;
constexpr int CODE_KEYS=262144;
struct ShortHistory {
    unsigned* bit;
    unsigned* wide;
    unsigned short* offsets;
    unsigned short* data;
    int* table;
    int* used;
    int* available;
    int* state;
    int capacity;
    unsigned* updates;
    int *overflow_id,*spares;
    unsigned* reserve;
    int count_spares;
    int* changes;
    const unsigned* palette;
    const unsigned* keys;
    const unsigned short* labels;
    float decay;
    __device__ void fail(int error) const { atomicCAS(state+1,0,error); }
    __device__ int rank(const unsigned *p,int col) const {
        int w=col>>5;
        int r=__popc(p[w]&((1u<<(col&31))-1u));
        #pragma unroll
        for(int i=0;i<6;i++)if(i<w)r+=__popc(p[i]);
        return r;
    }
    __device__ int size(const unsigned *p) const {
        int count=0;
        #pragma unroll
        for(int i=0;i<PAD;i++)count+=__popc(p[i]);
        return count;
    }
    __device__ bool present(int edge,int col) const {
        return (bit[edge*PAD+(col>>5)]>>(col&31))&1u;
    }
    __device__ bool is_wide(int edge,int col) const {
        return (wide[edge*PAD+(col>>5)]>>(col&31))&1u;
    }
    __device__ int at(int edge,int col) const {
        return int(offsets[edge])+rank(bit+edge*PAD,col)+rank(wide+edge*PAD,col);
    }
    __device__ Address location(int a,int slot) const {
        return Address(table[a*ROW+(slot>>10)])*STEP+(slot&1023);
    }
    __device__ float raw(int edge,int col) const {
        if(!present(edge,col)) return 0.f;
        const int a=edge/PEERS, j=at(edge,col);
        if((j+int(is_wide(edge,col)))>=used[a]*STEP){fail(17);return 0.f;}
        unsigned lo=data[location(a,j)];
        return __uint_as_float(is_wide(edge,col)?
            lo|(unsigned(data[location(a,j+1)])<<16):palette[lo]);
    }
    __device__ unsigned* entry(int edge,int col,bool create) const {
        const unsigned k=(edge%PEERS)*CELL+col+1;
        unsigned* row=updates+(edge/PEERS)*DELTAS;
        int j=(k*2654435761u)>>22;
        for(int i=0;i<48;++i){
            unsigned found=row[j]>>16;
            if(found==k || !found)return row+j;
            j=(j+1)&(DELTAS-1);
        }
        const int a=edge/PEERS;
        int extra=overflow_id[a];
        if(extra<0){
            if(!create)return nullptr;
            const int pos=atomicAdd(state+2,1);
            if(pos>=count_spares || pos<0){fail(1);return nullptr;}
            atomicMax(state+3,pos+1);
            atomicAdd(state+4,1);
            extra=spares[pos];
            overflow_id[a]=extra;
        }
        return reserve+Address(extra)*CELL*PEERS+k-1;
    }
    __device__ unsigned later(int edge,int col) const {
        const unsigned* pos=entry(edge,col,false);
        return pos?*pos&65535u:0u;
    }
    // Same writer as in the original book: the visiting owner, or the
    // sole customer holding the other endpoint's settlement lock.
    __device__ void put(int edge,int col,unsigned value) const {
        if(value>60000u){fail(2);return;}
        unsigned* pos=entry(edge,col,true);
        if(pos){
            if(!(*pos&65535u))++changes[edge/PEERS];
            *pos=(unsigned((edge%PEERS)*CELL+col+1)<<16)|value;
        }
    }
    __device__ void add(int edge,int n,int col) const {
        unsigned* pos=entry(edge,col,true);
        if(!pos)return;
        if(!*pos)*pos=(unsigned((edge%PEERS)*CELL+col+1)<<16);
        if(!(*pos&65535u))++changes[edge/PEERS];
        if((*pos&65535u)>=60000u){fail(2);return;}
        ++*pos;
    }
    __device__ float plus(int edge,int col,unsigned times) const {
        float val=raw(edge,col)*decay;
        for(unsigned j=0;j<times;++j)val+=1.f;
        return val;
    }
    __device__ float get(int edge,int n,int col) const {
        return plus(edge,col,later(edge,col));
    }
    __device__ float discount(int edge,int n,int col,float factor) const {
        // The entire owner is repacked between finish and the next visit.
        return get(edge,n,col)*factor;
    }
    __device__ void drop(int edge) const {
        #pragma unroll
        for(int i=0;i<PAD;++i)bit[edge*PAD+i]=wide[edge*PAD+i]=0;
        unsigned* row=updates+(edge/PEERS)*DELTAS;
        const int slot=edge%PEERS;
        for(int j=0;j<DELTAS;++j)
            if((row[j]&65535u) && int((row[j]>>16)-1u)/CELL==slot){
                row[j]&=0xffff0000u; // tombstone, preserve other probe chains
                --changes[edge/PEERS];
            }
        const int id=overflow_id[edge/PEERS];
        if(id>=0){
            unsigned* tail=reserve+(Address(id)*PEERS+slot)*CELL;
            for(int j=0;j<CELL;++j)if(tail[j]){
                tail[j]=0;
                --changes[edge/PEERS];
            }
        }
    }
    __device__ int encode(unsigned raw_bits) const {
        unsigned k=(raw_bits*2654435761u)>>14;
        for(int j=0;j<CODE_KEYS;++j){
            if(keys[k]==0xffffffffu)return -1;
            if(keys[k]==raw_bits)return labels[k];
            k=(k+1)&(CODE_KEYS-1);
        }
        fail(3);
        return -1;
    }
};

#define SHORT_INPUTS unsigned* archive_bits,unsigned* archive_wide,unsigned short* word_offsets, \
    unsigned short* short_data,int* blocks,int* sizes,int* free_blocks,int* guard,int limit_blocks, \
    unsigned* new_visits,int* overflow_id,int* spares,unsigned* spill,int nspares,int* updates_kept, \
    const unsigned* value_codes,const unsigned* code_keys,const unsigned short* code_values
#define SHORT_BOOK ShortHistory{archive_bits,archive_wide,word_offsets,short_data,blocks,sizes,free_blocks,guard,limit_blocks,new_visits,overflow_id,spares,spill,nspares,updates_kept,value_codes,code_keys,code_values,0.8f}

struct BothHistory {
    SparseBooks old;
    ShortHistory fresh;
    __device__ float audit(float expected,float actual,int kind) const {
        if(__float_as_uint(expected)!=__float_as_uint(actual))fresh.fail(kind);
        return actual;
    }
    __device__ float raw(int edge,int col) const {
        return audit(old.raw(edge,col),fresh.raw(edge,col),4);
    }
    __device__ float get(int edge,int n,int col) const {
        return audit(old.get(edge,n,col),fresh.get(edge,n,col),5);
    }
    __device__ float discount(int edge,int n,int col,float factor) const {
        return audit(old.discount(edge,n,col,factor),fresh.discount(edge,n,col,factor),6);
    }
    __device__ void add(int edge,int n,int col) const {
        fresh.add(edge,n,col);
        old.add(edge,n,col);
    }
    __device__ void drop(int edge) const {
        fresh.drop(edge);
        old.drop(edge);
    }
};

#define OLD_INPUTS RAW_INPUTS,unsigned char* later,unsigned* extras,int* finished,int* seeded,float decay,int width
#define OLD_BOOK SparseBooks{lookup,directory,pool,pages,top,maximum_pages,later,extras,finished,seeded,decay,width}

// During import, read the authoritative device state. At a normal close,
// rebuild only the current owners, not their passive trading partners.
extern "C" __global__ void recode(const int* ids,unsigned* temporary,SHORT_INPUTS
#if IMPORT
        ,OLD_INPUTS
#elif FUSED
        ,unsigned* current
#endif
        ) {
    const int i=blockIdx.x, s=blockIdx.y, a=ids[i], edge=a*PEERS+s;
    const int col=threadIdx.x;
    const ShortHistory bank=SHORT_BOOK;
    bool valid=false;
    int id=-1;
    unsigned value=0;
    if(col<CELL){
#if IMPORT
        const SparseBooks source=OLD_BOOK;
        valid=source.present(edge,col);
        if(valid)value=__float_as_uint(source.raw(edge,col));
#else
        const unsigned num=bank.later(edge,col);
        valid=num || bank.present(edge,col);
        if(valid)value=__float_as_uint(bank.plus(edge,col,num));
#if FUSED
        current[(i*PEERS+s)*CELL+col]=value;
#endif
#endif
        if(valid)id=bank.encode(value);
        temporary[(i*PEERS+s)*CELL+col]=id<0?value:unsigned(id);
    }
    const unsigned valid_bits=__ballot_sync(0xffffffffu,valid);
    const unsigned wide_bits=__ballot_sync(0xffffffffu,valid && id<0);
    // Reading a value by rank can inspect other words of this address.
    __syncthreads();
    if(col<CELL && !(col&31)){
        archive_bits[edge*PAD+(col>>5)]=valid_bits;
        archive_wide[edge*PAD+(col>>5)]=wide_bits;
    }
}

// Reclaim surplus blocks from owners whose new records are shorter.
// Never pop and push shared storage in the same launch.
extern "C" __global__ void recede(const int* ids,int* lengths,SHORT_INPUTS) {
    const int i=blockIdx.x, s=threadIdx.x, a=ids[i];
    const ShortHistory bank=SHORT_BOOK;
    __shared__ int scan[128];
    int length=0;
    if(s<PEERS){
        const int edge=a*PEERS+s;
        length=bank.size(archive_bits+edge*PAD)+bank.size(archive_wide+edge*PAD);
    }
    scan[s]=length;
    __syncthreads();
    for(int span=1;span<128;span*=2){
        const int part=s>=span?scan[s-span]:0;
        __syncthreads();
        scan[s]+=part;
        __syncthreads();
    }
    if(s<PEERS)word_offsets[a*PEERS+s]=scan[s]-length;
    if(!s){
        const int total=scan[PEERS-1], need=(total+STEP-1)/STEP;
        lengths[i]=need;
        const int old=sizes[a];
        if(need>ROW || old<0 || old>ROW){bank.fail(7);return;}
        if(need<old){
            const int start=atomicSub(guard,old-need)-(old-need);
            if(start<0 || start+old-need>limit_blocks){bank.fail(8);return;}
            for(int j=need;j<old;j++)free_blocks[start+j-need]=blocks[a*ROW+j];
            sizes[a]=need;
        }
    }
}

extern "C" __global__ void reserve_words(const int* ids,const int* lengths,SHORT_INPUTS
#if IMPORT
        ,OLD_INPUTS
#endif
        ) {
    const int i=blockIdx.x,a=ids[i],s=threadIdx.x;
    const ShortHistory bank=SHORT_BOOK;
    if(!s) {
        const int need=lengths[i],old=sizes[a];
        if(need>ROW || old<0 || old>need){bank.fail(9);return;}
        if(need>old) {
            const int start=atomicAdd(guard,need-old);
            if(start<0 || start+need-old>limit_blocks){bank.fail(10);sizes[a]=-1;return;}
            for(int j=old;j<need;j++)blocks[a*ROW+j]=free_blocks[start+j-old];
            sizes[a]=need;
        }
    }
#if IMPORT
    // Restore exact pending visit counts using one writer per person.
    if(!s){
        const SparseBooks source=OLD_BOOK;
        for(int edge=a*PEERS;edge<(a+1)*PEERS;edge++){
            int cursor=0;
            for(int w=0;w<PAD;w++){
                unsigned set=lookup[edge*PAD+w];
                while(set){
                    int col=32*w+__ffs(set)-1;
                    unsigned count=source.visits(edge,source.offset(edge,cursor++),col);
                    if(count)bank.put(edge,col,count);
                    set&=set-1;
                }
            }
        }
    }
#else
    for(int j=s;j<DELTAS;j+=blockDim.x)new_visits[a*DELTAS+j]=0;
    const int id=overflow_id[a];
    if(id>=0)for(int j=s;j<CELL*PEERS;j+=blockDim.x)spill[Address(id)*CELL*PEERS+j]=0;
    // Error returns in the allocation branch above must not bypass a
    // block barrier. Recycle the overflow index in the next launch.
    if(!s){
        atomicMax(guard+5,updates_kept[a]);
        updates_kept[a]=0;
    }
#endif
}

extern "C" __global__ void store_words(const int* ids,const unsigned* temporary,SHORT_INPUTS){
    const int i=blockIdx.x, s=blockIdx.y, a=ids[i], edge=a*PEERS+s;
    const int col=threadIdx.x;
    const ShortHistory bank=SHORT_BOOK;
#if !IMPORT
    if(!s && !col && overflow_id[a]>=0 && !guard[1]){
        int at=atomicSub(guard+2,1)-1;
        if(at>=0 && at<nspares)spares[at]=overflow_id[a];
        else bank.fail(20);
        overflow_id[a]=-1;
    }
#endif
    if(guard[1] || col>=CELL || !bank.present(edge,col))return;
    const int j=bank.at(edge,col);
    const unsigned value=temporary[(i*PEERS+s)*CELL+col];
    short_data[bank.location(a,j)]=value;
    if(bank.is_wide(edge,col))short_data[bank.location(a,j+1)]=value>>16;
}

extern "C" __global__ void full_audit(OLD_INPUTS,SHORT_INPUTS) {
    const int edge=blockIdx.x,col=threadIdx.x;
    const SparseBooks expected=OLD_BOOK;
    const ShortHistory actual=SHORT_BOOK;
    if(guard[1] || col>=CELL)return;
    const bool present=expected.present(edge,col);
    const unsigned delta=actual.later(edge,col);
    if(present!=(actual.present(edge,col)||bool(delta))){actual.fail(11);return;}
    if(!present)return;
    if(delta!=expected.visits(edge,expected.offset(edge,expected.rank(edge,col)),col)){
        actual.fail(12);return;
    }
    if(__float_as_uint(actual.raw(edge,col))!=__float_as_uint(expected.raw(edge,col))){
        actual.fail(13);return;
    }
    if(__float_as_uint(actual.get(edge,100,col))!=__float_as_uint(expected.get(edge,100,col)))
        actual.fail(14);
}

extern "C" __global__ void check_limits(int situation,SHORT_INPUTS) {
    const ShortHistory book=SHORT_BOOK;
    if(threadIdx.x || blockIdx.x)return;
    if(situation==1 || situation==4) {
        for(int col=0;col<CELL*PEERS;col++)
            book.add(col/CELL,100,col%CELL);
        if(situation==1)return;
        if(updates_kept[0]!=20000 || overflow_id[0]<0)book.fail(21);
        for(int col=0;col<CELL*PEERS;col++)
            if(book.later(col/CELL,col%CELL)!=1)book.fail(22);
        book.drop(50);
        for(int col=0;col<CELL*PEERS;col++)
            if(book.later(col/CELL,col%CELL)!=(col/CELL==50?0:1))book.fail(23);
        if(updates_kept[0]!=19800)book.fail(24);
    } else if(situation==2) {
        book.put(99,199,60000);
        book.add(99,100,199);
    } else if(situation==3) {
        for(int s=0;s<PEERS;s++){
            book.put(s,33,s+1);
            book.put(s,105,60000);
        }
        book.drop(44);
        for(int s=0;s<PEERS;s++){
            if(book.later(s,33)!=(s==44?0:s+1) ||
               book.later(s,105)!=(s==44?0:60000))book.fail(15);
        }
        book.add(44,100,33);
        if(book.later(44,33)!=1)book.fail(16);
    }
}

#undef BOOK_INPUTS
#undef BOOK_STATE
#if AUDIT
#define BOOK_INPUTS OLD_INPUTS,SHORT_INPUTS
#define BOOK_STATE BothHistory{OLD_BOOK,SHORT_BOOK}
using Books=BothHistory;
#else
#define BOOK_INPUTS int* finished,SHORT_INPUTS
#define BOOK_STATE SHORT_BOOK
using Books=ShortHistory;
#endif

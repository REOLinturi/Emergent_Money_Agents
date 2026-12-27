// Lossless sparse buy/sell counts. At most 2*kinds per directed edge.
// The one-byte indices encode slot+1 for up to 200 cells per address.
// Each edge has a single writer: the assigned visitor, or the customer
// holding the seller's lock. Pages are returned only *between* sessions.
constexpr int PAGE_BITS=4, PAGE_SIZE=16, DIR=14;
#if BIT_BOOK
// Sparsity changes the address, never the number of eligible goods.
// Bits 0..n-1 are purchase counters, n..2n-1 sale counters. Compact values
// are in bit order. Per-edge writes are single-owner or under seller lock.
// Readers only run between transaction kernels.
constexpr int WORDS=7;
struct SparseBooks {
    unsigned* mask;
    int* directory;
    float* pool;
    int* pages;
    int* top;
    int maximum;
#if DATED
    unsigned char* later;
    unsigned* extras;
#if HALF_TAG
    // A code of fifteen escapes to (slot, good and direction, count).
    // New columns can move cells; the natural key remains stable.
    static constexpr int NORMAL=15, STRIDE=129;
    __device__ unsigned tag_at(Address where) const {
        return (later[where>>1]>>(4*(where&1)))&15u;
    }
    __device__ void set_tag(Address where,unsigned tag) const {
        unsigned char& pair=later[where>>1];
        const int shift=4*(where&1);
        pair=(unsigned char)((unsigned(pair)&~(15u<<shift)) | (tag<<shift));
    }
    __device__ unsigned key(int edge,int col) const {
        return (unsigned((edge%width)*200+col)<<16);
    }
    __device__ unsigned* lookup_high(int edge,int col) const {
        const unsigned needle=key(edge,col);
        unsigned* book=extras+(edge/width)*STRIDE;
        for(unsigned j=1;j<=book[0];j++)
            if((book[j]&0xffff0000u)==needle)return book+j;
        atomicExch(top+1,3);
        return nullptr;
    }
    __device__ unsigned visits(int edge,Address where,int col) const {
        const unsigned tag=tag_at(where);
        if(tag<NORMAL)return tag;
        const unsigned* slot=lookup_high(edge,col);
        return slot?*slot&65535u:0u;
    }
    __device__ void update(int edge,Address pos,int col,unsigned count) const {
        if(count<NORMAL){set_tag(pos,count);return;}
        unsigned* book=extras+(edge/width)*STRIDE;
        if(book[0]>=STRIDE-1 || count>65535u){atomicExch(top+1,2);return;}
        book[++book[0]]=key(edge,col)|count;
        set_tag(pos,NORMAL);
    }
    __device__ void clear_tags(int edge) const {
        const int size=directory[edge*DIR];
        for(int i=0;i<size;i+=PAGE_SIZE){
            const Address p=offset(edge,i)>>1;
            // Each page belongs to a single edge.
            *reinterpret_cast<unsigned long long*>(later+p)=0;
        }
    }
#else
    // Codes 224..255 address exceptional counts of this owner.
    static constexpr int NORMAL=224, STRIDE=33;
    __device__ unsigned tag_at(Address where) const {return later[where];}
    __device__ void set_tag(Address where,unsigned tag) const {later[where]=(unsigned char)tag;}
    __device__ unsigned visits(int edge,Address where,int col) const {
        const unsigned tag=later[where];
        if(tag<NORMAL)return tag;
        return extras[(edge/width)*STRIDE+1+int(tag)-NORMAL];
    }
    __device__ void update(int edge,Address pos,int col,unsigned count) const {
        if(count<NORMAL){set_tag(pos,count);return;}
        unsigned* book=extras+(edge/width)*STRIDE;
        if(book[0]>=STRIDE-1){atomicExch(top+1,2);return;}
        const unsigned slot=book[0]++;
        book[1+slot]=count;
        set_tag(pos,NORMAL+slot);
    }
#endif
    const int* finished;
    const int* seeded;
    float decay;
    int width;
#endif

    __device__ Address offset(int edge,int entry) const {
        return Address(directory[edge*DIR+1+(entry>>PAGE_BITS)])*PAGE_SIZE+(entry&15);
    }
    __device__ int rank(int edge,int col) const {
        const unsigned* head=mask+edge*WORDS;
        const int limit=col>>5;
        int pos=__popc(head[limit]&((1u<<(col&31))-1u));
        #pragma unroll
        for(int i=0;i<WORDS-1;++i)if(i<limit)pos+=__popc(head[i]);
        return pos;
    }
    __device__ bool present(int edge,int col) const {
        return (mask[edge*WORDS+(col>>5)]>>(col&31))&1u;
    }
    __device__ float raw(int edge,int col) const {
        return present(edge,col)?pool[offset(edge,rank(edge,col))]:0.f;
    }
    __device__ float get(int edge,int n,int col) const {
#if DATED
        if(!present(edge,col))return 0.f;
        const Address where=offset(edge,rank(edge,col));
        const int a=edge/width;
        float value=pool[where];
        if(*seeded || finished[a])value*=decay;
        const unsigned times=visits(edge,where,col);
        for(unsigned i=0;i<times;i++)value+=1.f;
        return value;
#else
        return raw(edge,col);
#endif
    }
    __device__ void insert(int edge,int n,int col,float value) const {
        int* size=directory+edge*DIR;
        const int count=*size;
        if((count&15)==0) {
            const int head=atomicAdd(top,1);
            if(head>=maximum) {atomicExch(top+1,1);return;}
            size[1+(count>>PAGE_BITS)]=pages[head];
#if DATED && HALF_TAG
            *reinterpret_cast<unsigned long long*>(later+Address(pages[head])*8)=0;
#endif
        }
        // Insert in rank order, including when a value crosses a page.
        const int at=rank(edge,col);
        for(int j=count;j>at;--j){
            pool[offset(edge,j)]=pool[offset(edge,j-1)];
#if DATED
            set_tag(offset(edge,j),tag_at(offset(edge,j-1)));
#endif
        }
        pool[offset(edge,at)]=value;
#if DATED
        set_tag(offset(edge,at),0);
#endif
        *size=count+1;
        mask[edge*WORDS+(col>>5)]|=1u<<(col&31);
    }
    __device__ void add(int edge,int n,int col) const {
#if DATED
        if(!present(edge,col)){
            insert(edge,n,col,0.f);
            if(!present(edge,col))return; // marked failure, reject this run
        }
        const Address pos=offset(edge,rank(edge,col));
        const unsigned tag=tag_at(pos);
        if(tag<NORMAL)update(edge,pos,col,tag+1);
        else {
#if HALF_TAG
            unsigned* hit=lookup_high(edge,col);
            if(!hit || (*hit&65535u)==65535u)atomicExch(top+1,2);
            else ++*hit;
#else
            ++extras[(edge/width)*STRIDE+1+int(tag)-NORMAL];
#endif
        }
#else
        if(present(edge,col))pool[offset(edge,rank(edge,col))]+=1.f;
        else insert(edge,n,col,1.f);
#endif
    }
    __device__ float discount(int edge,int n,int col,float factor) const {
        if(!present(edge,col))return 0.f;
        const Address where=offset(edge,rank(edge,col));
#if DATED
        const float q=get(edge,n,col);
        pool[where]=q;
#if !HALF_TAG
        later[where]=0;
#endif
        return q*factor;
#else
        pool[where]*=factor;
        return pool[where];
#endif
    }
    __device__ void drop(int edge) const {
        int* size=directory+edge*DIR;
        const int count=(*size+15)>>PAGE_BITS;
        if(count) {
            const int dst=atomicSub(top,count)-count;
            if(dst<0 || dst+count>maximum){atomicExch(top+1,1);return;}
            for(int j=0;j<count;j++) pages[dst+j]=size[1+j];
        }
#if DATED && HALF_TAG
        // At most one address is replaced per owner in the contacts
        // kernel, after all sales. Evict overflow keys as well as tags:
        // the next visitor occupying this slot is a different person.
        unsigned* records=extras+(edge/width)*STRIDE;
        unsigned keep=0;
        for(unsigned j=1;j<=records[0];j++){
            if(int((records[j]>>16)/200u)!=edge%width)
                records[++keep]=records[j];
        }
        records[0]=keep;
#endif
        *size=0;
        #pragma unroll
        for(int j=0;j<WORDS;j++)mask[edge*WORDS+j]=0;
    }
};
#define RAW_INPUTS unsigned* lookup,int* directory,float* pool,int* pages,int* top,int maximum_pages
#if DATED
#define BOOK_INPUTS RAW_INPUTS,unsigned char* later,unsigned* extras,int* finished,int* seeded,float decay,int width
#define BOOK_STATE SparseBooks{lookup,directory,pool,pages,top,maximum_pages,later,extras,finished,seeded,decay,width}
#else
#define BOOK_INPUTS RAW_INPUTS
#define BOOK_STATE SparseBooks{lookup,directory,pool,pages,top,maximum_pages}
#endif
using Books=SparseBooks;
#else
struct Books {
    unsigned char* index;
    int* directory;
    float* pool;
    int* pages;
    int* top;
    int maximum;

    __device__ int offset(int edge,int entry) const {
        return directory[edge*DIR+1+(entry>>PAGE_BITS)]*PAGE_SIZE+(entry&15);
    }
    __device__ float get(int edge,int n,int col) const {
        const int id=index[(unsigned long long)edge*(2*n)+col];
        return id ? pool[offset(edge,id-1)] : 0.f;
    }
    __device__ void insert(int edge,int n,int col,float value) const {
        int* size=directory+edge*DIR;
        int entry=*size;
        if((entry&15)==0) {
            const int head=atomicAdd(top,1);
            if(head>=maximum) {atomicExch(top+1,1);return;}
            size[1+(entry>>PAGE_BITS)]=pages[head];
        }
        pool[offset(edge,entry)]=value;
        *size=entry+1;
        index[(unsigned long long)edge*(2*n)+col]=(unsigned char)(entry+1);
    }
    __device__ void add(int edge,int n,int col) const {
        const int id=index[(unsigned long long)edge*(2*n)+col];
        if(!id) insert(edge,n,col,1.f);
        else {
            volatile float* slot=pool+offset(edge,id-1);
            *slot+=1.f;
        }
    }
    __device__ float discount(int edge,int n,int col,float factor) const {
        const int id=index[(unsigned long long)edge*(2*n)+col];
        if(!id)return 0.f;
        float* v=pool+offset(edge,id-1);
        *v*=factor;
        return *v;
    }
    __device__ void drop(int edge) const {
        int* size=directory+edge*DIR;
        const int count=(*size+15)>>PAGE_BITS;
        if(count) {
            const int dst=atomicSub(top,count)-count;
            if(dst<0 || dst+count>maximum){atomicExch(top+1,1);return;}
            for(int j=0;j<count;j++) pages[dst+j]=size[1+j];
        }
        *size=0;
    }
};
#define BOOK_INPUTS unsigned char* lookup,int* directory,float* pool,int* pages,int* top,int maximum_pages
#define BOOK_STATE Books{lookup,directory,pool,pages,top,maximum_pages}

#endif

extern "C" __global__ void init_pages(int m,int* pages){
    const int j=blockDim.x*blockIdx.x+threadIdx.x;
    if(j<m)pages[j]=j;
}

extern "C" __global__ void pack_history(int lo,int count,int n,
    const float* buy,const float* sale,BOOK_INPUTS) {
    const int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=count)return;
    const Books dict=BOOK_STATE;
    for(int col=0;col<2*n;col++){
        const float q=col<n?buy[i*n+col]:sale[i*n+col-n];
        // Non-default bits, not an epsilon cut-off. Include negative zero.
        if(__float_as_uint(q))dict.insert(lo+i,n,col,q);
    }
}

extern "C" __global__ void unpack_history(int lo,int count,int n,
    float* buy,float* sale,BOOK_INPUTS) {
    const int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=count*n)return;
    const Books dict=BOOK_STATE;
    const int edge=lo+i/n,g=i%n;
    buy[i]=dict.get(edge,n,g);
    sale[i]=dict.get(edge,n,n+g);
}

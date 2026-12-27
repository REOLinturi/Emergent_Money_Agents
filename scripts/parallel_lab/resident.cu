// A snapshot contains only the masks, live base values, and actual pending
// increments in bit-rank order. Never dump a pool's unwritten slack or free list.
extern "C" __global__ void export_raw(int lo,int count,const int* prefix,
                                     float* base,unsigned* increments,BOOK_INPUTS) {
    const int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=count)return;
    const Books dict=BOOK_STATE;
    const int edge=lo+i, start=prefix[i];
    int j=0;
    for(int word=0;word<WORDS;word++){
        unsigned bits=lookup[edge*WORDS+word];
        while(bits){
            const int col=word*32+__ffs(bits)-1;
            const Address pos=dict.offset(edge,j);
            base[start+j]=pool[pos];
            increments[start+j]=dict.visits(edge,pos,col);
            bits&=bits-1;
            ++j;
        }
    }
}

// One restore thread per owner. The overflow slots are shared by all
// of one person's addresses, so no concurrent increments of their cursor.
extern "C" __global__ void import_raw(int lo,int count,const int* prefix,
                                     const float* base,const unsigned* increments,BOOK_INPUTS) {
    const int i=(blockDim.x*blockIdx.x+threadIdx.x)*width;
    if(i>=count)return;
    const Books dict=BOOK_STATE;
    for(int s=0;s<width;++s){
        const int edge=lo+i+s, start=prefix[i+s], length=prefix[i+s+1]-start;
        if(!length)continue;
        const int npages=(length+15)>>4;
        const int first=atomicAdd(top,npages);
        if(first+npages>maximum_pages){atomicExch(top+1,1);return;}
        directory[edge*DIR]=length;
        for(int p=0;p<npages;p++){
            directory[edge*DIR+1+p]=pages[first+p];
#if HALF_TAG
            *reinterpret_cast<unsigned long long*>(later+Address(pages[first+p])*8)=0;
#endif
        }
        int j=0;
        for(int word=0;word<WORDS;word++){
            unsigned bits=lookup[edge*WORDS+word];
            while(bits){
                const int col=word*32+__ffs(bits)-1;
                const Address pos=dict.offset(edge,j);
                pool[pos]=base[start+j];
                dict.update(edge,pos,col,increments[start+j]);
                bits&=bits-1;
                ++j;
            }
        }
    }
}

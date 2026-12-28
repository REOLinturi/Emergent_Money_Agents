// Stream the unchanged G60 archive in bounded groups. No dense book on host
// or device. A thread reads the exact bit pattern, not the decayed quote.
extern "C" __global__ void frame_codes(int first,const unsigned* masks,const int* prefix,
        const unsigned* raw,unsigned* temporary,SHORT_INPUTS) {
    const int local=blockIdx.x,edge=first+local,col=threadIdx.x;
    const ShortHistory bank=SHORT_BOOK;
    bool valid=false;
    int id=-1;
    if(col<CELL){
        const unsigned* row=masks+local*PAD;
        valid=(row[col>>5]>>(col&31))&1u;
        if(valid){
            const unsigned v=raw[prefix[local]+bank.rank(row,col)];
            id=bank.encode(v);
            temporary[local*CELL+col]=id<0?v:unsigned(id);
        }
    }
    const unsigned flags=__ballot_sync(0xffffffffu,valid && id<0);
    if(col<CELL && !(col&31)){
        const int word=col>>5;
        archive_bits[edge*PAD+word]=masks[local*PAD+word];
        archive_wide[edge*PAD+word]=flags;
    }
}

extern "C" __global__ void frame_visits(int first,const int* prefix,
        const unsigned* deltas,SHORT_INPUTS){
    const ShortHistory bank=SHORT_BOOK;
    // A block handles all 100 contacts, just one writer for the hash.
    const int a=blockIdx.x, s=threadIdx.x;
    const int lo=a*PEERS, begin=prefix[lo], end=prefix[lo+PEERS];
    for(int p=begin;p<end;p+=128){
        const int j=p+s;
        unsigned rem=j<end?deltas[j]:0;
        const unsigned warp=__ballot_sync(0xffffffffu,rem!=0);
        __shared__ unsigned votes[4];
        if(!(s&31))votes[s>>5]=warp;
        __syncthreads();
        if(s==0)for(int w=0;w<4;w++){
            unsigned bits=votes[w];
            while(bits){
                int pos=p+w*32+__ffs(bits)-1;
                int left=lo, right=lo+PEERS;
                while(right-left>1){
                    int mid=(right+left)>>1;
                    if(prefix[mid]<=pos)left=mid;
                    else right=mid;
                }
                int at=pos-prefix[left];
                const unsigned* mask=archive_bits+(first+left)*PAD;
                for(int h=0;h<PAD;h++){
                    unsigned slice=mask[h];
                    int width=__popc(slice);
                    if(at<width){
                        for(int i=0;i<at;i++)slice&=slice-1;
                        bank.put(first+left,h*32+__ffs(slice)-1,deltas[pos]);
                        break;
                    }
                    at-=width;
                }
                bits&=bits-1;
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ void frame_mask(int first, unsigned* masks,SHORT_INPUTS){
    const int local=blockIdx.x,edge=first+local,col=threadIdx.x;
    const ShortHistory bank=SHORT_BOOK;
    const bool present=col<CELL && (bank.present(edge,col) || bank.later(edge,col));
    const unsigned row=__ballot_sync(0xffffffffu,present);
    if(col<CELL && !(col&31))masks[local*PAD+(col>>5)]=row;
}

extern "C" __global__ void frame_values(int first, const unsigned* masks,
        const int* prefix,unsigned* raw,unsigned* visits_out,SHORT_INPUTS){
    const int local=blockIdx.x,edge=first+local,col=threadIdx.x;
    const ShortHistory bank=SHORT_BOOK;
    const unsigned* row=masks+local*PAD;
    if(col>=CELL || !((row[col>>5]>>(col&31))&1u))return;
    const int at=prefix[local]+bank.rank(row,col);
    raw[at]=__float_as_uint(bank.raw(edge,col));
    visits_out[at]=bank.later(edge,col);
}

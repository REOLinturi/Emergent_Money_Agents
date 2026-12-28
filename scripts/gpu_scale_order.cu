// Append to unmodified G60 for audit only. Independent replay of accepted
// receipts in settlement order. No service branch, phase ordering or choice
// can be inferred from a future group. This kernel is NEVER timed.
extern "C" __global__ void audit_sales(int count,int stage,const double* events,
        const float* packet_data,const int* ids,const int* links,const int* reverse,
        double* bank,float* pending,float* cells,double* memory,float* visits,float* bought,
        double* scores,double* daily,double* losses,int *err,const double* cfg,
        CUSTOMER_ARGS,BOOK_INPUTS) {
    constexpr int n=100,k=100;
    DayBank day{cells,memory,visits,bought,scores,CUSTOMERS,daily,stage,BOOK_STATE};
    for(int j=0;j<count;j++){
        const double* z=events+j*14;
        int a=z[0],p=z[2],x=z[3],s=z[4],y=z[5],i=z[13];
        int edge=a*k+s;
        if(a!=ids[i] || p!=links[edge] || int(z[1])!=(stage?1:2)) {*err=1;return;}
        const float* own=packet_data+i*81000;
        const float* peer=own+901+s*801;
        const double in=peer[5*n+x],out=peer[6*n+y];
        double price=peer[2*n+x],offer=peer[n+y],bid=own[n+x],ask=own[2*n+y];
        double rate=(price/fmax(offer*in,double(EPS))+(bid*out)/fmax(ask,double(EPS)))/2.;
        double* other=bank+p*n;
        double* wallet=bank+a*n;
        double need=peer[x],limit=peer[3*n+y]==11.f?peer[4*n+y]:peer[y];
        if(z[6]==7.){
            if(z[9]!=other[x] || z[10]!=other[y] ||
               (other[x]>double(peer[x]+1.f) && other[y]<double(float(limit)-1.f))) {*err=2;return;}
            continue;
        }
        if(z[6]!=0.)continue;
        double goal=stage?z[8]:pending[a*n+x];
        double q=fmin((wallet[y]-double(own[y]))*out/fmax(rate,double(EPS)),goal);
        q=fmin(q,(other[x]-need)*in);
        q=fmin(q,(limit-other[y])/fmax(rate,double(EPS)));
        q=double(float(q-cfg[6]));
        if(z[8]!=goal || z[9]!=q || z[10]!=rate || z[11]!=in || z[12]!=out ||
           !(q>=cfg[5])){*err=3;return;}
        double gift=q*rate,send=q/in,debit=gift/out;
        wallet[y]-=debit;
        if(stage)wallet[x]+=q;
        else {
            const float rem=pending[a*n+x]-float(q);
            pending[a*n+x]=rem<float(cfg[5])?0.f:rem;
        }
        other[x]-=send;
        other[y]+=gift;
        if(!(other[x]>=0. && wallet[y]>=0.)){*err=4;return;}
        day.record(n,k,a,p,s,reverse[edge],x,y,q,rate,float(in),float(out),
                   float(bid),float(ask),float(offer),float(price),float(z[7]));
        losses[a*n+x]+=send-q;
        losses[a*n+y]+=debit-gift;
    }
}

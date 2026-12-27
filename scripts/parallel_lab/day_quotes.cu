// Restore exactly the transparency known at the last close of this
// particular visiting owner. May be used with a one-way contact. An
// outside checkpoint supplies its entire first set of quotes; only new
// observations allow those quotes to be reconstructed subsequently.
#if DATED
struct Knowledge {
    float *prior;
    int *stamp;
    const double* initial_signal;
    const double* middle_signal;
    const double* current_signal;
    const double* options;
    const int* priority;
    const int* finished;
    const float* cells;
    const Visibility* opening;

    __device__ float quote(const Books& history,int edge,int n,int k,int good,int peer) const {
        const int a=edge/k;
        const int ticket=stamp[edge];
        if(ticket<0){
            if(ticket==-1)return float(options[closing::INITIAL_TRANSPARENCY_FOR_EXECUTION]);
            return tx_at(opening,Address(edge)*n+good);
        }
        double value=options[closing::INITIAL_TRANSPARENCY_FOR_EXECUTION];
        const double visits=prior[edge];
        if(visits>0.)value+=((1.-value)*.7)*(visits/(visits+n));
        const double count=double(history.raw(edge,good)+history.raw(edge,n+good));
        value+=((1.-value)*.7)*(count/fmax(count+4.,closing::EPS));
        if(peer>=0){
            const double* where = finished[a] ? (ticket?current_signal:middle_signal) :
                                                (ticket?middle_signal:initial_signal);
            value+=((1.-value)*options[closing::ENDOGENOUS_STANDARDIZATION_STRENGTH])*where[peer*n+good];
        }
        if(cells[Address(a)*closing::MEMORY0*n+closing::TALENT_MASK*n+good]>0.f)
            value+=(1.-value)*.5;
        return float(fmin(value,1.));
    }
};
#define DATED_ARGS float* prior_activity,int* tx_stamp,const double* sig0,const double* sig1,const double* sig2,const double* params,const int* priority
#define KNOWLEDGE Knowledge{prior_activity,tx_stamp,sig0,sig1,sig2,params,priority,finished,cells,tx}

extern "C" __global__ void assemble_tx(int start,int count,int n,int k,const int* links,
                    const float* cells,const Visibility* tx,float* out,BOOK_INPUTS,DATED_ARGS){
    const int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=count*n)return;
    const int edge=start+i/n;
    out[i]=KNOWLEDGE.quote(BOOK_STATE,edge,n,k,i%n,links[edge]);
}
#endif

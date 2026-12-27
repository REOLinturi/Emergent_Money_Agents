// One block per real owner. The old and current versions cannot alias:
// in live mode earlier members must never be peers of later members.
// A frozen end-of-day report never reads a concurrent publication.
// Outputs are returned before any row in the group can be touched again.
extern "C" __global__ void owner_history(
    int start, int n, int k, double initial, double horizon, float discount, double strength,
    const double* scale, const double* prior, double* latest, const float* src, float* dst, int frozen) {
    constexpr double eps=(double)1.e-6f;
    const int i=blockIdx.x, g=threadIdx.x, m=gridDim.x;
    const float* contacts=src;
    const float* talent=contacts+m*k;
    const float* activity=talent+m*n;
    const float* purchases=activity+m*k;
    const float* deliveries=purchases+m*k*n;
    float* bought=dst+m*k;
    float* sold=bought+m*k*n;
    float* transparency=sold+m*k*n;
    float* exp=transparency+m*k*n;
    float* sales=exp+m*n;
    float* breadth=sales+m*n;
    if(g<k) dst[i*k+g]=activity[i*k+g]*discount;
    if(g>=n) return;
    const bool gifted=talent[i*n+g]>0.f;
    float own_count=0.f, own_sales=0.f, partners=0.f;
    int known=0;
    for(int p=i*k;p<(i+1)*k;++p) {
        const int peer=(int)contacts[p];
        const int j=p*n+g;
        const double tx=(double)activity[p];
        double familiar=initial;
        if(tx>0.) familiar+=((1.-familiar)*0.7)*(tx/(tx+n));
        const double count=(double)(purchases[j]+deliveries[j]);
        double value=familiar+((1.-familiar)*0.7)*(count/fmax(count+horizon,eps));
        float b=purchases[j]*discount, s=deliveries[j]*discount;
        bought[j]=b;
        sold[j]=s;
        if(peer>=0) {
            const double published=(!frozen && peer<start?latest:prior)[peer*n+g];
            value+=((1.-value)*strength)*published;
            ++known;
            own_count+=b+s;
            own_sales+=s;
            partners+=(float)(s>(float)eps);
        }
        if(gifted) value+=(1.-value)*0.5;
        transparency[j]=(float)fmin(value,1.);
    }
    partners/=(float)(known>0?known:1);
    exp[i*n+g]=own_count;
    sales[i*n+g]=own_sales;
    breadth[i*n+g]=partners;
    const double exp_signal=(double)own_count/fmax((double)own_count+scale[g],eps);
    const double sale_signal=(double)own_sales/fmax((double)own_sales+scale[g],eps);
    latest[(start+i)*n+g]=fmin(fmax(0.5*exp_signal+0.5*sqrt((double)partners*sale_signal),0.),1.);
}

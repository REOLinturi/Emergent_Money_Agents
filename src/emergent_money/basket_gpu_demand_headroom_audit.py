"""Read-only demand/quantity headroom audit on the retained exact delta source."""
from __future__ import annotations

import hashlib
from pathlib import Path
import re

from .basket_gpu_actor_graph_probe import ActorGraphBasketPopulation
from .basket_gpu_observation_delta_probe import observation_delta_source
from .basket_gpu_session import specialize_session_source


NAMES = (
    'maximum_queries','cached_maximum_queries','maximum_computations',
    'positive_maxima','zero_maxima','positive_to_zero','zero_to_positive',
    'changed_maximum_bits','unchanged_maximum_bits',
    'intervals_valid','intervals_unknown','interval_violations',
    'positive_interval','zero_interval','ambiguous_interval',
    'selected_queries','selected_cache_misses','selected_positive',
    'selected_interval_valid','quantity_reason_proven','accepted_quantity_reason_proven',
    'counterfactual_plans_valid','demand_final_cap_strict','demand_final_cap_tie',
    'same_quantity_without_demand','same_reason_without_demand','same_both_without_demand',
    'accepted','failed','invalidation_margin_active','invalidation_margin_true',
    'invalidation_margin_false','quantity_and_invalidation_proven','invalidation_ambiguous',
    'private_error_evaluable','negligible_friction','nonnegligible_friction',
    'counterfactual_within_tce_tenth','counterfactual_outside_tce_tenth',
    'target_paths','legacy_or_aspiration_gate','reserve_only_gate','gate_rejected','stock_rejected',
)
EDGES = (-1.,-.1,-.01,-.0001,0.,.0001,.01,.1,1.)
HISTOGRAMS = (
    'target_minus_current_minus_stock_over_effective_need',
    'maximum_minus_uncapped_quantity_over_effective_need',
    'active_maximum_minus_quantity_minus_one_over_effective_need',
)
COUNTER_SLOTS = len(NAMES) + len(HISTOGRAMS)*(len(EDGES)+1)
MARKED = re.compile(r'/\* EM_DEMAND_HEADROOM_BEGIN \*/.*?'
                    r'/\* EM_DEMAND_HEADROOM_END \*/\n', re.S)

HELPERS = r'''
struct DemandEnvelope { double low,high; int valid; };
struct QuantityPlan { double value; int reason; };

__device__ double headroom_infinity() {
    return __longlong_as_double(0x7ff0000000000000ULL);
}

__device__ QuantityPlan audit_quantity_plan(double own,double peer,double receiver,
        double maximum,double minimum,double subtraction,int retailer) {
    double q=own;
    if(q<=minimum) return {q,1};
    q=fmin(q,maximum);q=fmin(q,peer);
    if(q<=minimum) return {q,2};
    q=fmin(q,receiver);
    if(q<=minimum) return {q,retailer?3:4};
    q=(double)(float)(q-subtraction);
    return {q,q<minimum?5:0};
}

__device__ int headroom_bin(double value) {
    const double edges[9]={-1.,-.1,-.01,-.0001,0.,.0001,.01,.1,1.};
    int bin=0;while(bin<9 && value>=edges[bin]) ++bin;
    return bin;
}
'''

ENVELOPE_METHOD = r'''
    __device__ DemandEnvelope demand_envelope(int good,int deal) const {
        const double current=effective(0,good),stock=at(STOCK,0,good),base=at(LIMIT,0,good);
        if(!isfinite(current) || !isfinite(stock) || current<0. || stock<0.) return {0.,headroom_infinity(),0};
        if(deal==2) {
            const double need=at(NEED,0,good);
            if(!isfinite(need) || need<0.) return {0.,headroom_infinity(),0};
            const double result=stock>=current || need<1.?0.:need;
            return {result,result,1};
        }
        if(!isfinite(base) || base<0.) return {0.,headroom_infinity(),0};
        for(int p=0;p<6;++p) if(!isfinite(params[p]) || params[p]<0.) return {0.,headroom_infinity(),0};
        for(int field=BUY;field<=INFLOW;++field)
            if(!isfinite(at(field,0,good)) || at(field,0,good)<0.f) return {0.,headroom_infinity(),0};
        const double flow=source(good,false);
        if(!isfinite(flow)) return {0.,headroom_infinity(),0};
        const bool legacy=at(SALES,0,good)>__fsub_rn(at(PRODUCTION,0,good),(float)current);
        const double aspiration=params[2]>EPS?fmax(fmin(current*params[2],base),0.):0.;
        const bool backstop=legacy || (aspiration>EPS && stock<aspiration-EPS);
        double upper=base;
        if(params[0]>EPS || params[3]>EPS) {
            if(!observation_valid[good]) upper=headroom_infinity();
            else {
                const double known=observations[4*good],accepting=observations[4*good+1];
                const double volume=observations[4*good+2],tce=observations[4*good+3];
                if(!isfinite(known) || !isfinite(accepting) || !isfinite(volume) || !isfinite(tce) ||
                        known<0. || known>F || accepting<0. || accepting>known || volume<0. || tce<0.)
                    return {0.,headroom_infinity(),0};
                const double breadth=known>0.?accepting/known:0.;
                if(params[0]>EPS && known>0. && volume>=params[1] && breadth>EPS) {
                    const double scale=fmax(fmax(fmax(fmin((double)at(SALES,0,good),flow),0.),volume),fmax(params[1],1.));
                    // The original score is clamped to [0,1]. Directed
                    // operations bound both rounded multiplies and the sum.
                    upper=__dadd_ru(base,__dmul_ru(params[0],scale));
                }
                // Do not scan the whole source budget to tighten this audit
                // bound. A potentially active second reserve stays unbounded.
                if(params[3]>EPS && at(BUY,0,good)<=(double)at(SELL,0,good)+EPS && known>0. && accepting>0.)
                    upper=headroom_infinity();
            }
        }
        if((!backstop && upper<=base+EPS) || stock>=__dsub_ru(upper,current)) return {0.,0.,1};
        const bool positive=backstop && stock<__dsub_rd(base,current);
        return {positive?fmax(__dsub_rd(base,stock),0.):0.,fmax(__dsub_ru(upper,stock),0.),1};
    }
'''


def audit_slots(goods):
    return 3*goods + 2*COUNTER_SLOTS + 5*goods + 4


def demand_headroom_source(normal, *, attempt_capacity):
    if (not isinstance(attempt_capacity,int) or isinstance(attempt_capacity,bool)
            or attempt_capacity<1):
        raise ValueError('Headroom audit requires allocated attempt capacity')
    source=observation_delta_source(normal,attempt_capacity=attempt_capacity)
    original=source

    def marked(code):
        return '/* EM_DEMAND_HEADROOM_BEGIN */\n'+code+'\n/* EM_DEMAND_HEADROOM_END */\n'

    def edit(old,new):
        nonlocal source
        if source.count(old)!=1:
            raise ValueError('Unexpected demand headroom audit anchor')
        source=source.replace(old,new)

    def before(anchor,code):
        edit(anchor,marked(code)+anchor)

    def after(anchor,code):
        edit(anchor,anchor+marked(code))

    before('struct Local {',HELPERS)
    after('    int G, F, history; int* observation_ranges;', ' double* audit;')
    before('    __device__ double maximum_need(int good, int deal) const {',ENVELOPE_METHOD)
    anchor=f'        warp_rows?nullptr:(int*)(trace+(long long){attempt_capacity}*10)'+'};'
    edit(anchor,anchor[:-2]+marked(f', trace+(long long){attempt_capacity}*10+3*G')+'};')
    after('            target_valid[g]=budget_sensitive[g]=observation_valid[g]=0;\n',f'''
            s.audit[2*{COUNTER_SLOTS}+3*G+g]=0.;
            s.audit[2*{COUNTER_SLOTS}+4*G+g]=0.;
''')
    after('    __device__ double maximum_need(int good, int deal) const {\n',f'''
        Key* counts=(Key*)audit+(deal==2?0:{COUNTER_SLOTS});
        atomicAdd(counts,1ULL);if(target_valid[good]) atomicAdd(counts+1,1ULL);
''')
    after('        targets[good]=value; target_valid[good]=1;\n',f'''
        atomicAdd(counts+2,1ULL);atomicAdd(counts+(value>0.?3:4),1ULL);
        double* stored=audit+2*{COUNTER_SLOTS};
        if(stored[3*G+good]) {{
            const double prior=stored[2*G+good];
            atomicAdd(counts+((Key)__double_as_longlong(prior)==(Key)__double_as_longlong(value)?8:7),1ULL);
            if(prior>0. && !(value>0.)) atomicAdd(counts+5,1ULL);
            if(!(prior>0.) && value>0.) atomicAdd(counts+6,1ULL);
        }}
        stored[2*G+good]=value;stored[3*G+good]=1.;
        const DemandEnvelope envelope=demand_envelope(good,deal);
        stored[good]=envelope.low;stored[G+good]=envelope.high;stored[4*G+good]=envelope.valid;
        atomicAdd(counts+(envelope.valid?9:10),1ULL);
        if(envelope.valid) {{
            if(!(value>=envelope.low && value<=envelope.high)) atomicAdd(counts+11,1ULL);
            atomicAdd(counts+(envelope.low>0.?12:envelope.high==0.?13:14),1ULL);
        }}
''')
    before('        if(!(legacy || target>base+EPS || (aspiration>EPS && stock<aspiration-EPS))) return 0.;',f'''
        Key* path_counts=(Key*)audit+{COUNTER_SLOTS};atomicAdd(path_counts+39,1ULL);
        const bool backstop=legacy || (aspiration>EPS && stock<aspiration-EPS);
        if(backstop) atomicAdd(path_counts+40,1ULL);
        else if(target>base+EPS) atomicAdd(path_counts+41,1ULL);
        else atomicAdd(path_counts+42,1ULL);
        if(stock>=target-current) atomicAdd(path_counts+43,1ULL);
        const double margin=((target-current)-stock)/fmax(current,.5);
        if(!isnan(margin)) atomicAdd(path_counts+{len(NAMES)}+headroom_bin(margin),1ULL);
''')
    before('                double maximum=s.maximum_need(need,deal);',f'''
                Key* selected_counts=(Key*)s.audit+(deal==2?0:{COUNTER_SLOTS});
                atomicAdd(selected_counts+15,1ULL);
                if(!target_valid[need]) atomicAdd(selected_counts+16,1ULL);
''')
    after('                else {\n                    float score=__uint_as_float(~(unsigned int)(key>>32));',
        '                    atomicAdd(selected_counts+17,1ULL);')
    before('                    double* event=trace+(long long)control[0]*10;',f'''
                    double* envelope=s.audit+2*{COUNTER_SLOTS};
                    double* selected=envelope+5*G;
                    selected[0]=0.;selected[1]=envelope[need];selected[2]=envelope[G+need];
                    atomicAdd(selected_counts+(reason?28:27),1ULL);
                    const double own=(((double)s.at(STOCK,0,offer)-(double)s.effective(0,offer))*outgoing)/fmax(ratio,EPS);
                    const double peer_cap=((double)s.at(STOCK,row,need)-(double)s.effective(row,need))*incoming;
                    const bool retailer=roles[row*G+offer]==11;
                    const double receiver=(retailer?(double)__fsub_rn(s.at(LIMIT,row,offer),s.at(STOCK,row,offer)):
                        (double)s.effective(row,offer)-(double)s.at(STOCK,row,offer))/fmax(ratio,EPS);
                    const bool safe=isfinite(own) && isfinite(peer_cap) && isfinite(receiver) &&
                        isfinite(maximum) && isfinite(quantity) && isfinite(ratio) && ratio>=0. && isfinite(incoming) && incoming>0. &&
                        isfinite(outgoing) && outgoing>0. && isfinite(params[6]) && params[6]>=0. &&
                        isfinite(params[7]) && params[7]>=0.;
                    if(safe) {{
                        atomicAdd(selected_counts+21,1ULL);
                        const double without_cap=fmin(fmin(own,peer_cap),receiver);
                        if(maximum<without_cap) atomicAdd(selected_counts+22,1ULL);
                        if(maximum==without_cap) atomicAdd(selected_counts+23,1ULL);
                        const QuantityPlan counter=audit_quantity_plan(own,peer_cap,receiver,headroom_infinity(),params[6],params[7],retailer);
                        const bool same_quantity=__double_as_longlong(counter.value)==__double_as_longlong(quantity);
                        const bool same_reason=counter.reason==reason;
                        if(same_quantity) atomicAdd(selected_counts+24,1ULL);
                        if(same_reason) atomicAdd(selected_counts+25,1ULL);
                        if(same_quantity && same_reason) atomicAdd(selected_counts+26,1ULL);
                        atomicAdd(selected_counts+{len(NAMES)+10}+headroom_bin((maximum-without_cap)/fmax((double)s.effective(0,need),.5)),1ULL);
                        if(envelope[4*G+need]) {{
                            atomicAdd(selected_counts+18,1ULL);
                            const QuantityPlan low=audit_quantity_plan(own,peer_cap,receiver,selected[1],params[6],params[7],retailer);
                            const QuantityPlan high=audit_quantity_plan(own,peer_cap,receiver,selected[2],params[6],params[7],retailer);
                            selected[0]=selected[1]>0. && low.reason==reason && high.reason==reason &&
                                __double_as_longlong(low.value)==__double_as_longlong(quantity) &&
                                __double_as_longlong(high.value)==__double_as_longlong(quantity);
                            if(selected[0]) {{atomicAdd(selected_counts+19,1ULL);if(!reason) atomicAdd(selected_counts+20,1ULL);}}
                        }}
                        if(!reason && !counter.reason) {{
                            const double pn=fmax((double)s.at(BUY,0,need),(double)s.at(SELL,row,need));
                            const double po=fmax((double)s.at(SELL,0,offer),(double)s.at(BUY,row,offer));
                            const double peer_out=quantity/fmax(incoming,EPS),out=quantity*ratio/fmax(outgoing,EPS),peer_in=quantity*ratio;
                            if(isfinite(pn) && isfinite(po) && pn>=0. && po>=0. &&
                                    isfinite(peer_out) && isfinite(out) && isfinite(peer_in)) {{
                                const double gain=__dadd_ru(__dmul_ru(pn,__dadd_ru(1.,__ddiv_ru(1.,fmax(incoming,EPS)))),
                                    __dmul_ru(po,__dadd_ru(ratio,__ddiv_ru(ratio,fmax(outgoing,EPS)))));
                                const double loss=__dadd_rd(__dmul_rd(pn,fmax(__dsub_rd(peer_out,quantity),0.)),
                                    __dmul_rd(po,fmax(__dsub_rd(out,peer_in),0.)));
                                const double dq=counter.value>=quantity?__dsub_ru(counter.value,quantity):__dsub_ru(quantity,counter.value);
                                const double error=__dmul_ru(dq,gain);
                                if(isfinite(gain) && isfinite(loss) && isfinite(error)) {{
                                    atomicAdd(selected_counts+34,1ULL);
                                    if(loss<=EPS) atomicAdd(selected_counts+35,1ULL);
                                    else {{
                                        atomicAdd(selected_counts+36,1ULL);
                                        atomicAdd(selected_counts+(error<=__ddiv_rd(loss,10.)?37:38),1ULL);
                                    }}
                                }}
                            }}
                        }}
                    }}
''')
    after('    const bool exhausted=!(s.at(STOCK,0,offer)>__fadd_rn(s.effective(0,offer),1.f));\n',f'''
    if(threadIdx.x==0) {{
        Key* counts=(Key*)s.audit+(deal==2?0:{COUNTER_SLOTS});
        const double* selected=s.audit+2*{COUNTER_SLOTS}+5*G;
        const bool active=!(exhausted && !pairwise) && s.at(STOCK,0,offer)<1.f;
        bool stable=true;
        if(active) {{
            atomicAdd(counts+29,1ULL);
            atomicAdd(counts+(c.maximum-c.quantity>=1.?30:31),1ULL);
            stable=__dsub_rd(selected[1],c.quantity)>=1. || __dsub_ru(selected[2],c.quantity)<1.;
            if(!stable) atomicAdd(counts+33,1ULL);
            atomicAdd(counts+{len(NAMES)+20}+headroom_bin(((c.maximum-c.quantity)-1.)/fmax((double)s.effective(0,need),.5)),1ULL);
        }}
        if(selected[0] && stable) atomicAdd(counts+32,1ULL);
    }}
''')
    if MARKED.sub('',source)!=original:
        raise ValueError('Headroom audit changed executable delta source')
    return source


def audit_result(values):
    if len(values)!=2*COUNTER_SLOTS:
        raise ValueError('Invalid demand headroom counter arena')
    result={}
    for stage,offset in (('consumption',0),('surplus',COUNTER_SLOTS)):
        counts=dict(zip(NAMES,map(int,values[offset:offset+len(NAMES)])))
        assert counts['maximum_queries']==counts['cached_maximum_queries']+counts['maximum_computations']
        assert counts['maximum_computations']==counts['positive_maxima']+counts['zero_maxima']
        assert counts['maximum_computations']==counts['intervals_valid']+counts['intervals_unknown']
        assert counts['intervals_valid']==counts['positive_interval']+counts['zero_interval']+counts['ambiguous_interval']
        assert counts['interval_violations']==0
        assert counts['selected_cache_misses']<=counts['selected_queries']
        assert counts['accepted']+counts['failed']==counts['selected_positive']<=counts['selected_queries']
        assert counts['quantity_and_invalidation_proven']<=counts['accepted_quantity_reason_proven']<=counts['accepted']
        assert counts['quantity_reason_proven']<=counts['selected_interval_valid']<=counts['counterfactual_plans_valid']
        assert counts['same_both_without_demand']<=min(counts['same_quantity_without_demand'],counts['same_reason_without_demand'])
        assert counts['invalidation_margin_active']==counts['invalidation_margin_true']+counts['invalidation_margin_false']
        assert counts['private_error_evaluable']==counts['negligible_friction']+counts['nonnegligible_friction']
        assert counts['nonnegligible_friction']==counts['counterfactual_within_tce_tenth']+counts['counterfactual_outside_tce_tenth']
        hist={name:list(map(int,values[offset+len(NAMES)+i*10:offset+len(NAMES)+(i+1)*10]))
              for i,name in enumerate(HISTOGRAMS)}
        assert sum(hist[HISTOGRAMS[0]])<=counts['target_paths']
        assert sum(hist[HISTOGRAMS[1]])==counts['counterfactual_plans_valid']
        assert sum(hist[HISTOGRAMS[2]])==counts['invalidation_margin_active']
        result[stage]=dict(counts=counts,histograms=hist)
    return result


class DemandHeadroomAuditPopulation(ActorGraphBasketPopulation):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        normal=(Path(__file__).parent/'backend/basket_session_kernel.cu').read_text(encoding='utf-8')
        code=specialize_session_source(demand_headroom_source(normal,
            attempt_capacity=self.session._attempt_capacity),self.goods,self.friends)
        self.experimental_session_sha256=hashlib.sha256(code.encode()).hexdigest()
        with self.stream:
            self.session.kernel=self.cp.RawKernel(code,'basket_session',
                options=('--std=c++17','--fmad=false','--ftz=false','--prec-div=true'),
                enable_cooperative_groups=True)
            size=audit_slots(self.goods)
            self.session.scratch['trace']=self.cp.zeros(
                (self.session._attempt_capacity+(size+9)//10,10),self.cp.float64)
            first=self.session._attempt_capacity*10+3*self.goods
            self.headroom_counts=self.session.scratch['trace'].reshape(-1)[
                first:first+2*COUNTER_SLOTS].view(self.cp.uint64)
        self.session.source_hash=self.experimental_session_sha256

    def run_actor_events(self,events,**kwargs):
        if self.session.warp_rows or kwargs.get('warp_rows',False):
            raise ValueError('Headroom audit requires block rows')
        return super().run_actor_events(events,**kwargs)

    def certificate_counts(self):
        with self.stream:
            return audit_result(self.cp.asnumpy(self.headroom_counts).tolist())

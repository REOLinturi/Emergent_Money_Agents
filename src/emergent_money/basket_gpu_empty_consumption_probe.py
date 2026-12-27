"""Omit scores for fulfilled consumption needs, with a numeric safety fallback."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from .basket_gpu_actor_graph_probe import ActorTurnGraph,KERNEL_SIGNATURE,device_index_source
from .basket_gpu_observation_sum_probe import CombinedObservationSumPopulation


GUARD_SOURCE = r'''
#include <cuda_runtime.h>
extern "C" __global__ void clear_consumption_guard(unsigned int* unsafe,
    unsigned int* invalid,const int* turn) {
    if(turn[2]) return;
    *unsafe=0;*invalid=0;
}
extern "C" __global__ void check_consumption_quotes(const float* packed,
    unsigned int* unsafe,const int* turn,int size) {
    if(turn[2]) return;
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<size && (!isfinite(packed[i]) || fabsf(packed[i])>0x1p32f))
        atomicOr(unsafe,1u);
}
'''


def empty_consumption_score_source(source, *, audit=False, screen_offers=False):
    code,_=device_index_source(source,actor_required=False)
    def signature(match):
        if match.group(1)!='wave_score_keys':return match.group(0)
        extra=', const float* local_state, const unsigned int* unsafe'
        if screen_offers:extra+=', const unsigned char* offers'
        if audit:extra+=', unsigned long long* counts'
        return 'extern "C" __global__ void consumption_score_keys('+match.group(2)+extra+') {'
    code,count=KERNEL_SIGNATURE.subn(signature,code)
    if count!=2 or code.count('consumption_score_keys(')!=1:
        raise ValueError('Unexpected empty-consumption scorer signature')
    anchor='    const int slot = local / goods;'
    if code.count(anchor)!=1:raise ValueError('Unexpected empty-consumption scorer anchor')
    guard='''    // NEED only decreases in this consumption session. An initially
    // sub-unit need can never pass maximum_need's unchanged >=1 gate.
    const bool empty_need=!*unsafe && local_state[(friends+1)*goods+need]<1.0f;
'''
    guard+='    const bool omit=empty_need'+(' || (!*unsafe && !offers[local%goods]);\n' if screen_offers else ';\n')
    if audit:
        guard+='''    if(local==0) {
        atomicAdd(counts,1ULL);if(empty_need) atomicAdd(counts+1,1ULL);
        if(*unsafe) atomicAdd(counts+2,1ULL);
    }
'''
        if screen_offers:
            guard+='''    if(local==0) {
        int inactive=0;
        if(!*unsafe && !empty_need) for(int g=0;g<goods;++g) inactive+=!offers[g];
        atomicAdd(counts+3,(unsigned long long)cells);
        atomicAdd(counts+4,empty_need?(unsigned long long)cells:(unsigned long long)inactive*friends);
    }
'''
    guard+='    if(omit) {keys[i]=~0ULL;return;}\n'
    return code.replace(anchor,guard+anchor)


def fused_quote_guard_source(source, *, screen_offers=False):
    """Observe existing quote stores; the existing gather/quote edge publishes the flag."""
    code,positions=device_index_source(source)
    def signature(match):
        if match.group(1) not in ('population_gather','population_quotes'):return match.group(0)
        extra=', unsigned int* unsafe'
        if screen_offers and match.group(1)=='population_gather':extra+=', unsigned char* offers'
        return 'extern "C" __global__ void '+match.group(1)+'('+match.group(2)+extra+') {'
    code=KERNEL_SIGNATURE.sub(signature,code)
    start=code.index('extern "C" __global__ void population_gather(')
    end=code.index('extern "C" __global__ void population_quotes(')
    gather=code[start:end]
    anchor='    const long long ng = (long long)N * G, lg = (long long)(F+1) * G;'
    if gather.count(anchor)!=1:raise ValueError('Unexpected fused gather guard anchor')
    gather=gather.replace(anchor,'    if(i==0) *unsafe=0;\n'+anchor)
    if screen_offers:
        gather=gather.replace(anchor,anchor+'''
    // Own stock only decreases in consumption; its current eligibility can
    // never be replenished by an incoming consumption trade (which reduces NEED).
    if(i<G) {
        const float current=__fadd_rn(core[2*ng+(long long)actor*G+i],
            __fmul_rn(fmaxf(__fsub_rn(levels[actor],1.f),0.f),elastic[i]));
        offers[i]=core[(long long)actor*G+i]>__fadd_rn(current,1.f);
    }
''')
    code=code[:start]+gather+code[end:]
    start=code.index('extern "C" __global__ void population_quotes(')
    end=code.index('extern "C" __global__ void population_scatter(')
    quotes=code[start:end]
    observe='    if(!isfinite(packed[i]) || fabsf(packed[i])>0x1p32f) atomicOr(unsafe,1u);\n'
    anchor='''            : core[(channel == 0 ? 4 : 5)*ng+(long long)actor*G+good];
        return;'''
    if quotes.count(anchor)!=1 or not quotes.endswith('}\n\n'):
        raise ValueError('Unexpected fused quote guard anchor')
    quotes=quotes.replace(anchor,anchor.replace('        return;',observe+'        return;'))
    quotes=quotes[:-3]+observe+'}\n\n'
    # Missing peers publish literal zero; no unsafe arithmetic was skipped.
    return code[:start]+quotes+code[end:],positions


class EmptyConsumptionTurnGraph(ActorTurnGraph):
    def session(self,deal):
        self.guard_deal=deal
        super().session(deal)

    def population(self,name,grid,block,arguments):
        if not getattr(self.owner,'fused_guard',False) or getattr(self,'guard_deal',None)!=2 or name not in ('gather','quotes'):
            return super().population(name,grid,block,arguments)
        if not hasattr(self,'fused_guard_module'):
            self.consumption_unsafe=self.cp.zeros(1,self.cp.uint32)
            path=Path(__file__).parent/'backend/basket_population_kernel.cu'
            code,_=fused_quote_guard_source(path.read_text(encoding='utf-8'),
                screen_offers=getattr(self.owner,'screen_offers',False))
            if getattr(self.owner,'screen_offers',False):
                self.consumption_offers=self.cp.empty(self.owner.goods,self.cp.uint8)
            self.source_hashes['fused_consumption_guard']=hashlib.sha256(code.encode()).hexdigest()
            self.fused_guard_module=self.cp.RawModule(code=code,
                options=('--fmad=false','--ftz=false','--prec-div=true'))
        full_name='population_'+name
        actor,cycle=self.positions[full_name]
        assert cycle is None
        args=list(arguments);args[actor]=self.turn;args.append(self.consumption_unsafe)
        if name=='gather' and getattr(self.owner,'screen_offers',False):args.append(self.consumption_offers)
        return self.enqueue(self.fused_guard_module.get_function(full_name),tuple(args),grid[0],block[0])

    def enqueue_scores(self,packed,deal):
        if deal!=2:
            super().enqueue_scores(packed,deal)
            return
        o,gpu=self.owner,self.owner.session
        if not getattr(o,'fused_guard',False):
            self.consumption_unsafe=self.cp.zeros(1,self.cp.uint32)
        source=(Path(__file__).parent/'backend/wave_score_kernel.cu').read_text(encoding='utf-8')
        audit=getattr(o,'audit_scores',False)
        screened=getattr(o,'screen_offers',False)
        code=empty_consumption_score_source(source,audit=audit,screen_offers=screened)
        self.source_hashes['empty_consumption_scores']=hashlib.sha256(code.encode()).hexdigest()
        self.source_hashes['consumption_numeric_guard']=hashlib.sha256(GUARD_SOURCE.encode()).hexdigest()
        self.consumption_module=self.cp.RawModule(code=code,
            options=('--fmad=false','--ftz=false','--prec-div=true'))
        if getattr(o,'fused_guard',False):
            self.enqueue(self.helpers['clear_score_failure'],(gpu.search._invalid,self.turn),1,1)
        else:
            self.consumption_guard_module=self.cp.RawModule(code=GUARD_SOURCE,options=('--std=c++17',))
            self.enqueue(self.consumption_guard_module.get_function('clear_consumption_guard'),
                (self.consumption_unsafe,gpu.search._invalid,self.turn),1,1)
            self.enqueue(self.consumption_guard_module.get_function('check_consumption_quotes'),
                (packed,self.consumption_unsafe,self.turn,np.int32(packed.size)),(packed.size+255)//256,256)
        args=(packed,gpu.search.keys,gpu.search._invalid,np.int32(o.goods),np.int32(o.friends),
            np.int64(0),np.int64(o.goods),self.turn,gpu.device['local'],self.consumption_unsafe)
        if screened:args+=(self.consumption_offers,)
        if audit:
            self.consumption_counts=self.cp.zeros(5 if screened else 3,self.cp.uint64)
            args+= (self.consumption_counts,)
        self.enqueue(self.consumption_module.get_function('consumption_score_keys'),args,
            (gpu.search.keys.size+255)//256,256)
        self.enqueue(self.kernels['wave_score_control'],
            (gpu.search._invalid,gpu.scratch['control'],self.turn),1,1)


class EmptyConsumptionBasketPopulation(CombinedObservationSumPopulation):
    """Normal full surplus scoring; only provably unused consumer rows omitted.

    Quotes must all be finite and <=2**32 in magnitude. Guarded divisions are
    <2**52, the incoming-weighted first term <2**84, their difference <2**85,
    and the first role product <2**117 before rounding. These stages stay
    finite. The final role product can overflow to infinity, but cannot create
    NaN; zero peer roles return BEFORE arithmetic, and the only following step
    is optional division by two. Thus omission preserves the normal NaN-score
    failure flag, not necessarily finiteness of every score. Unsafe quotes use
    the COMPLETE original scorer, including all failure checks.
    """
    graph_type=EmptyConsumptionTurnGraph


class EmptyConsumptionAuditPopulation(EmptyConsumptionBasketPopulation):
    audit_scores=True


class FusedEmptyConsumptionBasketPopulation(EmptyConsumptionBasketPopulation):
    fused_guard=True


class FusedEmptyConsumptionAuditPopulation(FusedEmptyConsumptionBasketPopulation):
    audit_scores=True


class ScreenedConsumptionBasketPopulation(FusedEmptyConsumptionBasketPopulation):
    """Additionally omit offers whose surplus cannot appear during consumption."""
    screen_offers=True


class ScreenedConsumptionAuditPopulation(ScreenedConsumptionBasketPopulation):
    audit_scores=True

from pathlib import Path

import numpy as np
import pytest

from emergent_money.basket_gpu_common_update_gate_probe import (MASK_UPDATE,GATED_MASK_UPDATE,
    CALL,common_update_source)
from emergent_money.basket_gpu_observation_sum_probe import observation_sum_source
from test_basket_gpu_session import cuda


def test_common_gate_only_skips_updates_on_identical_mask_bits():
    normal=(Path(__file__).resolve().parents[1]/'src/emergent_money/backend/basket_session_kernel.cu').read_text()
    combined=observation_sum_source(normal,'combined')
    code=common_update_source(normal)
    original=code.replace(GATED_MASK_UPDATE,MASK_UPDATE)
    original=original.replace('Key* best, const unsigned int* deps, int* common_dirty) {',
                              'Key* best, const unsigned int* deps) {')
    original=original.replace('    __shared__ int common_dirty;\n','')
    original=original.replace('                if(threadIdx.x==0) common_dirty=0;\n','')
    original=original.replace('own,supply,accept,frontiers,best,deps,&common_dirty);',
                              'own,supply,accept,frontiers,best,deps);')
    original=original.replace('                if(common_dirty) update_common_pairs(',
                              '                update_common_pairs(')
    assert original==combined
    assert code.count('__syncthreads_or')==combined.count('__syncthreads_or')
    audit=common_update_source(normal,audit=True)
    assert '                update_common_pairs(own,accept,common,G,F,commit.need,commit.offer);' in audit
    assert 'if(common_dirty) update_common_pairs' not in audit
    assert 'atomicAdd(counts,1ULL)' in audit
    with pytest.raises(ValueError,match='anchor'):
        common_update_source(normal.replace(CALL,''))


def test_membership_change_predicates_cover_thresholds_roles_and_replenishment(cuda):
    cases,G,F=512,3,3
    rng=np.random.default_rng(2031)
    values=np.zeros((cases,17,F+1,G),np.float32)
    values[:,0]=rng.uniform(0,5000,(cases,F+1,G))
    values[:,2]=rng.uniform(0,100,(cases,F+1,G))
    values[:,3]=rng.uniform(0,6000,(cases,F+1,G))
    levels=rng.uniform(1,50,(cases,F+1)).astype(np.float32)
    elastic=rng.uniform(0,100,(cases,G)).astype(np.float32)
    roles=rng.choice([0,10,11],(cases,F+1,G)).astype(np.int32)
    effective=values[:,2]+(np.maximum(levels-1,0)[:,:,None]*elastic[:,None,:])
    own_cap=effective[:,0]+np.float32(1)
    peer_cap=np.where(roles[:,2]==11,values[:,3,2],effective[:,2])-np.float32(1)
    # Below/equal/above each SAME rounded f32 threshold, both goods and roles.
    for c in range(64):
        for g in (0,2):
            for row,cap in ((0,own_cap),(2,peer_cap)):
                v=cap[c,g]
                values[c,0,row,g]=(np.nextafter(v,np.float32(-np.inf)),v,
                                   np.nextafter(v,np.float32(np.inf)))[(c//16)%3]
    own=np.zeros((cases,G),np.uint8)
    accept=np.zeros((cases,F,G),np.uint8)
    for c in range(cases):
        for i,(kind,g) in enumerate(((0,0),(0,2),(1,0),(1,2))):
            if kind:accept[c,1,g]=(c>>i)&1
            else:own[c,g]=(c>>i)&1
    changed=np.zeros(cases,np.uint8)
    new_masks=np.zeros((cases,4),np.uint8)
    for c in range(cases):
        new_masks[c]=[values[c,0,0,0]>own_cap[c,0],values[c,0,0,2]>own_cap[c,2],
                      values[c,0,2,0]<peer_cap[c,0],values[c,0,2,2]<peer_cap[c,2]]
        old=[own[c,0],own[c,2],accept[c,1,0],accept[c,1,2]]
        changed[c]=np.any(new_masks[c]!=old)
    normal=(Path(__file__).resolve().parents[1]/'src/emergent_money/backend/basket_session_kernel.cu').read_text()
    prefix=normal[:normal.index('__device__ void invalidate_after_trade(')]
    code=prefix+'''
extern "C" __global__ void probe(float *a,const int *roles,const float *levels,
    const float *elastic,unsigned char *raw_own,unsigned char *raw_accept,unsigned char *out) {
    const int c=blockIdx.x,G=3,F=3,f=1,row=2,need=0,offer=2;
    __shared__ int common_flag;int *common_dirty=&common_flag;
    __shared__ unsigned char supply[9];
    if(threadIdx.x==0) common_flag=0;
    __syncthreads();
    unsigned char *own=raw_own+c*G,*accept=raw_accept+c*F*G;
    Local s={};s.a=a+c*17*4*3;s.roles=roles+c*4*3;
    s.levels=levels+c*4;s.elastic=elastic+c*3;s.G=G;s.F=F;
    for(int g=threadIdx.x;g<G;g+=blockDim.x) if(g==need || g==offer) {
'''+GATED_MASK_UPDATE+'''
    }
    __syncthreads_or(0);
    if(threadIdx.x==0) out[c]=common_flag;
}'''
    kernel=cuda.RawKernel(code,'probe',options=('--std=c++17','--fmad=false','--ftz=false','--prec-div=true'))
    out=cuda.empty(cases,cuda.uint8)
    inputs=tuple(cuda.asarray(a) for a in (values,roles,levels,elastic,own,accept))
    kernel((cases,),(128,),inputs+(out,))
    np.testing.assert_array_equal(cuda.asnumpy(out),changed)
    after_own,after_accept=cuda.asnumpy(inputs[-2]),cuda.asnumpy(inputs[-1])
    np.testing.assert_array_equal(np.column_stack((after_own[:,0],after_own[:,2],
        after_accept[:,1,0],after_accept[:,1,2])),new_masks)
    assert np.any(changed==0) and np.any(changed==1)
    # Every unchanged case preserves all membership products; both refill and
    # depletion flips are detected, never persisted as offer-ineligibility flags.
    old=np.column_stack((own[:,0],own[:,2],accept[:,1,0],accept[:,1,2]))
    np.testing.assert_array_equal(old[changed==0],new_masks[changed==0])
    assert np.any((old==0)&(new_masks==1)) and np.any((old==1)&(new_masks==0))

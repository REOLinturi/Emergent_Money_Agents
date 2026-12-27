"""Explicit exact lazy-key trial; not production scheduling or heuristic pruning.

The proof gate bounds finite intermediates, not model prices. Outside that
conservative range the original exhaustive scorer still runs before any commit.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from .basket_gpu_population import ResidentBasketPopulation
from .basket_gpu_session import FIELDS, ResidentBasketSession, specialize_session_source


def _replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f'Unexpected lazy-score source anchor: {old[:100]}')
    return source.replace(old, new)


def lazy_score_sources(goods, friends, *, precompute_eligible=False):
    directory = Path(__file__).parent / 'backend'
    scorer = (directory/'wave_score_kernel.cu').read_text(encoding='utf-8')
    # Reuse the exact separate float32 instructions rather than restating them.
    arithmetic = scorer.split('    float score = ', 1)[1].split('    if (isnan(score)) {', 1)[0]
    helper = '''__device__ unsigned long long basket_frozen_score_key(
    const float* packed, int need, unsigned int local, int goods, int friends
) {
    const int slot=local/goods, offer=local%goods;
    if(need==offer) return ~0ULL;
    const long long base=0, peer=(3+5*slot)*goods;
    if(packed[peer+2*goods+need]==0.f) return ~0ULL;
    float score = ''' + arithmetic + '''
    return score>0.f?((unsigned long long)(~__float_as_uint(score))<<32)|local:~0ULL;
}
'''
    lazy = (directory/'basket_lazy_score.cu').read_text(encoding='utf-8')
    score_code = _replace_once(scorer, '    const long long row = first_row + i / cells;', '''
    if(!*unsafe) {keys[i]=~0ULL-1;return;}
    const long long row = first_row + i / cells;''')
    score_code = _replace_once(score_code, '    const float* packed, unsigned long long* keys, unsigned int* invalid,',
        '    const float* packed, unsigned long long* keys, unsigned int* invalid, const unsigned int* unsafe,')
    if precompute_eligible:
        score_code = _replace_once(score_code,'const unsigned int* unsafe,',
            '''const unsigned int* unsafe, const unsigned char* own,
    const unsigned char* supply, const unsigned char* accept,''')
        score_code = _replace_once(score_code,'    if(!*unsafe) {keys[i]=~0ULL-1;return;}', '''
    const int need_index=(first_row+i/cells)%goods, local_index=i%cells;
    if(!*unsafe && (!own[local_index%goods] || !supply[(local_index/goods)*goods+need_index] || !accept[local_index])) {
        keys[i]=~0ULL-1;return;
    }''')
    # Scores: each ratio <= 1e20 / 1e-6, each TCE <= 1, roles <= 12.
    # The largest possible intermediate is < 3e28, well below FLT_MAX.
    score_code = helper + lazy + score_code
    session = (directory/'basket_session_kernel.cu').read_text(encoding='utf-8')
    session = _replace_once(session, '    const Key* keys, const Key* raw_keys, float* values,',
        '    Key* keys, Key* raw_keys, float* values,')
    session = _replace_once(session, '    const Key* raw_keys, unsigned char* forbidden,',
        '    Key* raw_keys, unsigned char* forbidden,')
    session = _replace_once(session, 'Key* best, const unsigned int* deps) {',
        'Key* best, unsigned int* deps) {')
    session = _replace_once(session,
        '    const int need=c.need,offer=c.offer,f=c.f,row=c.row,G=s.G,cells=s.F*G;',
        '''    const int need=c.need,offer=c.offer,f=c.f,row=c.row,G=s.G,cells=s.F*G;
    const float* quotes=s.a+(long long)FIELD_COUNT*(s.F+1)*G;''')
    session = _replace_once(session, 'G>128 || deps[offer*G+g]',
        'G>128 || basket_lazy_dependency(raw_keys,quotes,deps,offer,g,G,s.F)')
    session = _replace_once(session, 'G>128 || deps[need*G+g]',
        'G>128 || basket_lazy_dependency(raw_keys,quotes,deps,need,g,G,s.F)')
    session = _replace_once(session, 'G>128 || raw_keys[(long long)g*cells+f*G+need]!=INVALID_KEY',
        'G>128 || basket_lazy_key(raw_keys,quotes,g,f*G+need,G,s.F)!=INVALID_KEY')
    session = _replace_once(session, 'if(raw_keys[i]!=INVALID_KEY) {',
        'if(raw_keys[i]!=INVALID_KEY && raw_keys[i]!=~0ULL-1) {')
    session = _replace_once(session, '                        Key key=keys[(long long)need*cells+local];',
        '                        Key key=basket_lazy_key(keys,quotes,need,local,G,F);')
    session = _replace_once(session, 'const Key key=keys[(long long)need*cells+local];',
        'const Key key=basket_lazy_key(keys,quotes,need,local,G,F);')
    return helper+lazy+specialize_session_source(session,goods,friends), score_code


class LazyResidentBasketSession(ResidentBasketSession):
    """Unsorted local keys computed on first exact eligibility/dependency use."""

    def __init__(self, capture, *, rank_mode='unsorted', blocks=None, warp_rows=False,
                 precompute_eligible=False):
        if rank_mode != 'unsorted':
            raise ValueError('Lazy score trial requires unsorted canonical reduction')
        if not isinstance(precompute_eligible,bool):
            raise ValueError('precompute_eligible must be bool')
        super().__init__(capture, rank_mode=rank_mode, blocks=blocks, warp_rows=warp_rows)
        self.precompute_eligible=precompute_eligible
        code, score = lazy_score_sources(self.goods,self.friends,precompute_eligible=precompute_eligible)
        options=('--std=c++17','--fmad=false','--ftz=false','--prec-div=true')
        self.kernel=self.cp.RawKernel(code,'basket_session',options=options,enable_cooperative_groups=True)
        self.source_hash=hashlib.sha256(code.encode()).hexdigest()
        self.lazy_score_hash=hashlib.sha256(score.encode()).hexdigest()
        self.safe_kernel=self.cp.RawKernel(score,'basket_lazy_score_safe',options=options)
        self.mask_kernel=self.cp.RawKernel(score,'basket_lazy_initial_masks',options=options)
        self.prepare_kernel=self.cp.RawKernel(score,'wave_score_keys',options=options)
        self.unsafe=self.cp.empty(1,self.cp.uint32)
        self._prepare_scores(self.device['local'][int(np.prod(self.local_shape)):])
        self.scratch['control'].fill(0)

    def _prepare_scores(self, packed, *, validate_on_host=True):
        self.unsafe.fill(0)
        self.search._invalid.fill(0)
        self.safe_kernel(((packed.size+255)//256,),(256,),
            (packed,self.unsafe,np.int32(self.goods),np.int32(self.friends)))
        masks=()
        if self.precompute_eligible:
            d,s=self.device,self.scratch
            self.mask_kernel(((self.goods*self.friends+255)//256,),(256,),
                (*(d[name] for name in ('local','roles','levels','elastic','ids')),
                 *(s[name] for name in ('own','supply','accept')),np.int32(self.goods),np.int32(self.friends)))
            masks=tuple(s[name] for name in ('own','supply','accept'))
        self.prepare_kernel(((self.keys.size+255)//256,),(256,),
            (packed,self.keys,self.search._invalid,self.unsafe,*masks,np.int32(self.goods),
             np.int32(self.friends),np.int64(0),np.int64(self.goods)))
        if validate_on_host and int(self.cp.asnumpy(self.search._invalid)[0]):
            raise FloatingPointError('NaN score: cannot preserve Rust ordering')

    def reset(self, capture):
        super().reset(capture)
        self._prepare_scores(self.device['local'][int(np.prod(self.local_shape)):])
        self.scratch['control'].fill(0)
        return self


class LazyBasketPopulation(ResidentBasketPopulation):
    """Diagnostic owner preserving the direct host-controlled actor schedule."""

    def __init__(self, engine, *, precompute_eligible=False, **kwargs):
        if not isinstance(precompute_eligible,bool):
            raise ValueError('precompute_eligible must be bool')
        super().__init__(engine,**kwargs)
        self.stream.synchronize()
        self.session=LazyResidentBasketSession(self.session.capture,blocks=self.session.blocks,
            precompute_eligible=precompute_eligible)
        self.cp.cuda.get_current_stream().synchronize()
        self.stats['lazy_scores']=True
        self.stats['precompute_eligible_scores']=precompute_eligible

    def _enqueue_session_prolog(self, actor, *, mark=lambda:None):
        # Gather and quotes remain exactly the production resident prolog.
        search=self.session.search
        rebuild=search._rebuild_scores
        search._rebuild_scores=self.session._prepare_scores
        try:
            super()._enqueue_session_prolog(actor,mark=mark)
        finally:
            search._rebuild_scores=rebuild

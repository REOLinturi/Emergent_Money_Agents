"""Isolated exact quantity-arithmetic trials, preserving original decisions."""
from __future__ import annotations

import hashlib
from pathlib import Path

from .basket_gpu_population import ResidentBasketPopulation
from .basket_gpu_session import specialize_session_source


def quantity_source(source, *, gain_sqrt=False, cap_shortcut=False):
    if any(not isinstance(v,bool) for v in (gain_sqrt,cap_shortcut)) or not (gain_sqrt or cap_shortcut):
        raise ValueError('Select explicit bool quantity trial options')
    def edit(old,new):
        nonlocal source
        if source.count(old)!=1:
            raise ValueError(f'Unexpected quantity source anchor: {old}')
        source=source.replace(old,new)
    if gain_sqrt:
        if any(source.count(anchor)!=1 for anchor in (
                'double me=(double)__fdiv_rn(', 'double them=(double)__fdiv_rn(')):
            raise ValueError('Gain-root identity requires exact widened f32 input anchors')
        # me/them are exact widened f32 values. Only float casts and >1 use
        # their roots. A f32 midpoint's square has <=50 significant bits;
        # positive f32 inputs cannot lie close enough for f64->f32 sqrt double
        # rounding. Retain the >1 test on INPUTS: sqrtf(nextafter(1,+inf))==1.
        edit('double cm=sqrt(fmax(me,EPS)),cf=sqrt(fmax(them,EPS));',
            'double cm=(double)__fsqrt_rn(fmaxf((float)me,(float)EPS)),cf=(double)__fsqrt_rn(fmaxf((float)them,(float)EPS));')
        edit('(int)(cm>1. && cf>1.)','(int)(me>1. && them>1.)')
    if cap_shortcut:
        edit('''                    double quantity=(((double)s.at(STOCK,0,offer)-(double)s.effective(0,offer))*outgoing)/fmax(ratio,EPS);''',
            '''                    const double available=((double)s.at(STOCK,0,offer)-(double)s.effective(0,offer))*outgoing;
                    const double denominator=fmax(ratio,EPS);
                    double quantity=available/denominator;''')
        # Correctly rounded division by a fixed positive denominator is monotone.
        # All intervening fmin caps only reduce quantity. Keep original handling
        # for nonfinite intermediates and every capacity that may bind.
        edit('''                            quantity=fmin(quantity,cap/fmax(ratio,EPS));''',
            '''                            if(!(isfinite(available) && isfinite(denominator) && cap>=available))
                                quantity=fmin(quantity,cap/denominator);''')
    return source


class QuantityBasketPopulation(ResidentBasketPopulation):
    """Explicit diagnostic variant, not a production or economic mode."""

    def __init__(self, engine, *, gain_sqrt=False, cap_shortcut=False, **kwargs):
        path=Path(__file__).parent/'backend/basket_session_kernel.cu'
        code=quantity_source(path.read_text(encoding='utf-8'),gain_sqrt=gain_sqrt,cap_shortcut=cap_shortcut)
        super().__init__(engine,**kwargs)
        code=specialize_session_source(code,self.goods,self.friends)
        self.session.kernel=self.cp.RawKernel(code,'basket_session',
            options=('--std=c++17','--fmad=false','--ftz=false','--prec-div=true'),
            enable_cooperative_groups=True)
        self.session.source_hash=hashlib.sha256(code.encode()).hexdigest()
        self.stats['quantity_gain_sqrt']=gain_sqrt
        self.stats['quantity_cap_shortcut']=cap_shortcut

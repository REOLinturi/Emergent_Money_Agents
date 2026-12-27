"""Bit-exact compression experiment; never use estimates to negotiate a trade.

Derive the predicted prior transparency array only from stored data and,
optionally, the last published signal and the actual closing order.
Store every differing bit pattern. Reconstruct the f32 array exactly and
do not feed uncorrected predictions back to the model.
"""
from hashlib import sha256
import numpy as np


class Residual:
    def __init__(self):
        self.items=self.pages=self.edits=self.wide=self.peak_ulp=0
        self.roll=sha256()

    def add(self,predicted,actual):
        if (predicted.shape!=actual.shape or predicted.dtype!=np.float32 or
                actual.dtype!=np.float32 or not actual.size or actual.ndim!=3):
            raise ValueError("Expected paired float32 pages")
        x=predicted.view(np.uint32).ravel()
        y=actual.view(np.uint32).ravel()
        edit=x!=y
        diff=y[edit].astype(np.int64)-x[edit].astype(np.int64)
        wide=np.abs(diff)>127
        # Exact byte payload per changed item; -128 escapes to absolute bits.
        deltas=np.where(wide,-128,diff).astype(np.int8)
        spill=y[edit][wide]
        mask=np.packbits(edit)
        self.pages+=(actual.shape[0]*actual.shape[1]+31)//32
        self.edits+=len(deltas)
        self.wide+=len(spill)
        self.items+=len(x)
        self.peak_ulp=max(self.peak_ulp,int(np.abs(diff).max(initial=0)))
        decoded=x.copy()
        changed=np.flatnonzero(np.unpackbits(mask,count=len(x)))
        writes=(decoded[changed].astype(np.int64)+deltas).astype(np.uint32)
        writes[deltas==-128]=spill
        decoded[changed]=writes
        if not np.array_equal(decoded,y):
            raise ValueError("Not bit preserving")
        self.roll.update(decoded)

    def report(self,extra):
        # 32 consecutive edges = 3200 bits under the 100 good setting.
        # Two 64-bit pointers per page (delta stream, absolute stream).
        stored=(self.items+7)//8+self.edits+4*self.wide+16*(self.pages+1)
        return dict(cells=self.items,bytes_dense=4*self.items,changed=self.edits,
                    large=self.wide,mask_delta_escape=stored,side_bytes=extra,
                    bytes_total=stored+extra,restored_hash=self.roll.hexdigest(),
                    peak_ulp=self.peak_ulp)


def predict(cfg,links,activity,bought,sold,skill,old,recent,reference):
    people,k=links.shape
    goods=skill.shape[1]
    if (cfg.history!=4 or cfg.experimental_transparency_learning_mode!="recent-count" or
            cfg.experimental_standardization_mode!="none" or cfg.activity_discount<=0.):
        raise ValueError("Expected the recent-count 4-period experiment")
    m=cfg.experimental_endogenous_standardization_strength
    decay=np.float32(cfg.activity_discount)
    cases={key:Residual() for key in ("current","two_dates")}
    for lo in range(0,people,128):
        hi=min(lo+128,people)
        block=slice(lo,hi)
        who=np.arange(lo,hi)
        ids=links[block]
        frozen=ids>who[:,None]
        # All corrections, including new introductions after owner close,
        # are stored verbatim: no assumption that the past is invertible.
        seen=(activity[block]/decay).astype(np.float64)
        f=cfg.initial_transparency
        base=f+((1.-f)*.7)*(seen/(seen+goods))
        trade=(bought[block]/decay+sold[block]/decay).astype(np.float64)
        ready=base[:,:,None]+((1.-base[:,:,None])*.7)*(trade/(trade+4.))
        for name,acc in cases.items():
            shared=recent[ids].copy()
            if name=="two_dates":
                shared[frozen]=old[ids[frozen]]
            shared[ids<0]=0.
            result=ready+((1.-ready)*m)*shared
            result+=np.where(skill[block,None,:]>0.,(1.-result)*.5,0.)
            acc.add(np.minimum(result,1.).astype(np.float32),reference[block])
    # Current and prior signals stored as exact doubles; charge both even
    # though the current one is derivable with a fixed arithmetic contract.
    return {key:acc.report(people*goods*8*(1+int(key=="two_dates"))+
                          (4*people if key=="two_dates" else 0))
            for key,acc in cases.items()}

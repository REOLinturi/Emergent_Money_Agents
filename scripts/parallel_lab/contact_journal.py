"""External record of independent outgoing address choices, never read by agents.

The order of each day's choices is the permanent owner id order. This needs
four bytes per owner-day, not one bit per potential directed pair. Recover
exact incoming and outgoing *people*, including reappearing callers, after
the run by sorting only a block of owners at a time. An analyst's private
record, not an address list, transaction log or simulation checkpoint.
"""
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

from emergent_money.long_run import _atomic_write_json


I = np.dtype("<i4")


class Journal:
    """Append one candidate selected by each owner at the close of a day."""
    def __init__(self, path, n, days, batch=8192):
        if not (1<n<=2**31-1 and 1<=days<=65535 and 0<batch<=65536):
            raise ValueError("Invalid address journal size")
        self.n,self.days,self.batch=n,days,batch
        self.path=Path(path)
        self.stack=ExitStack()
        self.written=0
        self.parts=[]

    def __enter__(self):
        self.path.mkdir()
        try:
            for lo in range(0,self.n,self.batch):
                f=self.stack.enter_context((self.path/f"owners_{lo}.i32").open("xb",buffering=262144))
                self.parts.append((lo,min(self.n,lo+self.batch),f,sha256()))
        except BaseException:
            self.stack.close()
            raise
        return self

    def append(self, ids):
        if self.written>=self.days or not self.parts:
            raise ValueError("Too many days or closed address journal")
        if (ids.shape!=(self.n,) or ids.dtype!=I or ids.min()<0 or ids.max()>=self.n or
                np.any(ids==np.arange(self.n,dtype=I))):
            raise ValueError("Invalid outgoing address")
        row=np.ascontiguousarray(ids)
        for lo,hi,f,sha in self.parts:
            view=memoryview(row[lo:hi]).cast("B")
            if f.write(view)!=len(view):
                raise OSError("Truncated address choices")
            sha.update(view)
        self.written+=1

    def __exit__(self,typ,val,tb):
        self.stack.close()
        if typ is None:
            if self.written!=self.days:
                raise ValueError("Incomplete series; do not publish manifest")
            manifest=dict(version=1,population=self.n,days=self.days,batch=self.batch,
                          digests=[sha.hexdigest() for _,_,_,sha in self.parts])
            _atomic_write_json(self.path/"metadata.json",manifest)
        self.parts.clear()


def counts(path):
    """Count once per directed person-pair and assign to the first such day."""
    root=Path(path)
    m=json.loads((root/"metadata.json").read_bytes())
    n,days,batch=(m[k] for k in ("population","days","batch"))
    if not (m["version"]==1 and 1<n<=2**31-1 and 1<=days<=65535 and 0<batch<=65536
            and len(m["digests"])==(n+batch-1)//batch):
        raise ValueError("Malformed address journal")
    degree=np.zeros(n,np.int64)
    distinct=np.zeros(n,np.int64)
    daily=np.zeros(days,np.int64)
    for group,lo in enumerate(range(0,n,batch)):
        width=min(n-lo,batch)
        src=root/f"owners_{lo}.i32"
        if src.stat().st_size!=width*days*I.itemsize:
            raise ValueError("Invalid length of owner shard")
        # A stable sort keeps the earliest date first on a revisited address.
        # Subdivide if one block contains more than 8 million choices.
        block=max(1,8_000_000//days)
        with src.open("rb") as f:
            raw=np.fromfile(f,I,count=width*days)
        if sha256(memoryview(raw).cast("B")).hexdigest()!=m["digests"][group]:
            raise ValueError("Corrupt directed contact history")
        matrix=raw.reshape(days,width)
        for a in range(0,width,block):
            b=min(width,a+block)
            data=np.ascontiguousarray(matrix[:,a:b].T)
            if data.min()<0 or data.max()>=n or np.any(data==np.arange(lo+a,lo+b,dtype=I)[:,None]):
                raise ValueError("Invalid candidate in journal")
            order=np.argsort(data,axis=1,kind="stable")
            dest=np.take_along_axis(data,order,axis=1)
            first=np.ones_like(dest,dtype=bool)
            first[:,1:]=dest[:,1:]!=dest[:,:-1]
            distinct[lo+a:lo+b]=first.sum(1)
            degree+=np.bincount(dest[first],minlength=n)
            daily+=np.bincount(order[first],minlength=days)
            del data,order,dest,first
        del matrix,raw
    if degree.sum()!=distinct.sum() or distinct.sum()!=daily.sum() or degree.max()>=n:
        raise ValueError("Unbalanced directed choices")
    return distinct,degree,daily

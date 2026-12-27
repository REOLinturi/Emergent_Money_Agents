"""Cross-economy comparisons, using people matched by id, not by their outcomes."""
import numpy as np


def ranks(y):
    """Midrank in [0,1], keeping equal values together."""
    y = np.asarray(y,float)
    if y.ndim!=1 or not np.isfinite(y).all() or len(y)<2:
        raise ValueError("Invalid univariate panel")
    _,back,counts = np.unique(y,return_inverse=True,return_counts=True)
    lo = counts.cumsum()-counts
    return (lo[back]+counts[back]*.5)/len(y)


def corr(x,y):
    a,b = x-np.mean(x),y-np.mean(y)
    scale = np.linalg.norm(a)*np.linalg.norm(b)
    return float(a@b/scale) if scale>1.e-12 else None


def tails(x):
    """Fractional membership if an exact tie straddles the boundary."""
    x = np.asarray(x)
    n = len(x)
    if n%10 or not n or x.ndim!=1 or not np.isfinite(x).all():
        raise ValueError("Need equal-sized deciles")
    k = n//10
    threshold = np.partition(x,k-1)[k-1]
    lower = x<threshold
    equal = x==threshold
    return lower.astype(float)+equal.astype(float)*((k-int(lower.sum()))/equal.sum())


def compare(a,b):
    if a.shape!=b.shape:
        raise ValueError("Unmatched individuals")
    r,s = ranks(a),ranks(b)
    delta = s-r
    early,late = np.array_split(delta,5)[::4]
    return dict(mean_a=float(a.mean()),mean_b=float(b.mean()),mean_abs=float(np.mean(np.abs(b-a))),
                rms_rank=float(np.sqrt(np.mean(delta**2))),mae_rank=float(np.abs(delta).mean()),
                shifted_quartile=float((np.abs(delta)>=.25).mean()),
                spearman=corr(r,s),retained_top=float(tails(-a)@tails(-b)*10/len(a)),
                retained_low=float(tails(a)@tails(b)*10/len(a)),
                change_last_vs_first=float(late.mean()-early.mean()))


def distribution(a):
    x = np.asarray(a,dtype=float)
    if x.ndim!=1 or len(x)%10 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Unbalanced population")
    p = np.sort(x)
    n = len(x)
    gini = None
    if p[0]>=0. and p[-1]>0.:
        gini = float(p@((2*np.arange(n)+1-n)/n)/p.sum())
    shares = None if gini is None else float(p[-n//10:].sum()/p.sum())
    pct = np.quantile(p,[.1,.5,.9])
    return dict(mean=float(p.mean()),p10=float(pct[0]),median=float(pct[1]),p90=float(pct[2]),
                gini=gini,top=shares,negative=float((p<0.).mean()),zero=float((p==0.).mean()))


def factors(table):
    """Two talent panels x two invitation panels. Contrast shares of *within-person* variation."""
    if len(table)!=4 or len(set(x.shape for x in table))!=1:
        raise ValueError("Expected matched AA,AB,BA,BB")
    a,b,c,d = [ranks(x) for x in table]
    parts = dict(talent=(a+b-c-d)/4,contact=(a-b+c-d)/4,interaction=(a-b-c+d)/4)
    squares = {k:float(v@v/len(v)) for k,v in parts.items()}
    variance = sum(squares.values())
    np.testing.assert_allclose(variance,np.var([a,b,c,d],axis=0).mean(),atol=1.e-12)
    return dict(variance=variance,
                shares={k:v/variance if variance>0 else None for k,v in squares.items()},
                rms={k:float(np.sqrt(v)) for k,v in squares.items()},
                talent=[compare(table[i],table[j]) for i,j in ((0,2),(1,3))],
                contact=[compare(table[i],table[j]) for i,j in ((0,1),(2,3))])


def transform(x):
    z = np.asarray(x,dtype=float)
    if z.ndim!=2 or len(z)<2 or not np.isfinite(z).all():
        raise ValueError("Invalid feature panel")
    z = z-z.mean(axis=0)
    scale = z.std(axis=0)
    return z/np.where(scale>1.e-8,scale,1.)


def design(features, target):
    """Never use another economy's realized labels to scale a feature."""
    columns = []
    levels = {}
    for key, block in features.items():
        data = np.asarray(block,dtype=float)
        if data.ndim!=2 or len(data)!=len(target):
            raise ValueError("Mismatched feature count")
        columns.append(transform(data))
        levels[key] = sum(v.shape[1] for v in columns)
    return np.column_stack(columns),levels,ranks(target)-.5


def heldout(panels):
    """Leave an entire paired-seed group out, not random people or periods."""
    groups = sorted({u[0] for u in panels})
    ids = {n for _,n,_,_ in panels}
    if len(groups)<2 or len(ids)!=len(panels):
        raise ValueError("Need independent economies with distinct ids")
    names = None
    moments = {}
    xy = []
    for group,name,features,target in panels:
        x,levels,y = design(features,target)
        if names is not None and names!=levels:
            raise ValueError("Inconsistent feature order")
        names = levels
        if group not in moments:
            moments[group] = [np.zeros((x.shape[1],x.shape[1])),np.zeros(x.shape[1])]
        moments[group][0] += x.T@x/len(y)
        moments[group][1] += x.T@y/len(y)
        xy.append((group,name,x,y))
    results = {}
    for test in groups:
        a = sum(v[0] for g,v in moments.items() if g!=test)
        b = sum(v[1] for g,v in moments.items() if g!=test)
        for group,name,x,y in xy:
            if group!=test:
                continue
            fits = {}
            prev = 0.
            for level,p in names.items():
                coef = np.linalg.lstsq(a[:p,:p],b[:p],rcond=1.e-9)[0]
                pred = x[:,:p]@coef
                resid = y-pred
                r2 = float(1-resid@resid/(y@y)) if y@y>0 else None
                fits[level] = dict(r2=r2,delta=None if r2 is None else float(r2-prev),
                                   mae=float(np.abs(resid).mean()),corr=corr(pred,y))
                prev = r2
            results[name] = dict(omitted=group,levels=fits)
    return results

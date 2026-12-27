"""Private-outcome panel writer for price trials, not simulation state or agent information."""
import os

import numpy as np
from scripts.price_households import observed, summarize
from scripts.acceptance_history import digest


def block_path(folder, first, last):
    return folder/"outcomes"/f"{first:04d}-{last:04d}.npz"


def read_block(path):
    with np.load(path,allow_pickle=False) as data:
        return {k:data[k] for k in data.files}


def checkpoints(n):
    scheduled = {40, 490, *range(25,n+1,25)}
    return sorted(i for i in scheduled | {n} if 0<i<=n)


def save_block(folder, start, end, rows):
    if not rows or len(rows) != end-start+1 or start < 1:
        raise ValueError("Noncontiguous outcome panel")
    path = block_path(folder,start,end)
    data = {k:np.stack([r[k] for r in rows]) for k in rows[0]}
    if path.exists():
        saved = read_block(path)
        if saved.keys()!=data.keys() or any(saved[k].dtype!=x.dtype or not np.array_equal(saved[k],x)
                                             for k,x in data.items()):
            raise ValueError(f"Different panel after recovery: {path}")
        return
    path.parent.mkdir(parents=True,exist_ok=True)
    # Write before the corresponding simulation checkpoint. Recompute and
    # compare, rather than appending to a partial panel, on journal recovery.
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as file:
        np.savez(file,**data)
    os.replace(tmp,path)


class Collector:
    def __init__(self, folder, completed):
        self.folder = folder
        self.last = completed
        self.rows = []
        self.hashes = {}
        start = 1
        for end in checkpoints(completed):
            path = block_path(folder,start,end)
            self.hashes[path.name] = digest(path)
            start = end+1

    def append(self, engine):
        if self.last+len(self.rows)+1 != engine.cycle:
            raise ValueError("A household interval was skipped")
        s = engine.state
        self.rows.append(observed(engine.config,s,s.market.previous_elastic_need))

    def publish(self, end):
        save_block(self.folder,self.last+1,end,self.rows)
        path = block_path(self.folder,self.last+1,end)
        self.hashes[path.name] = digest(path)
        self.last = end
        self.rows.clear()


def read_panel(folder, expected, n, population):
    blocks, start = [], 1
    for end in checkpoints(n):
        path = block_path(folder,start,end)
        if expected.get(path.name)!=digest(path):
            raise ValueError(f"Unexpected panel hash: {path}")
        block = read_block(path)
        if set(block)!={"mean","fixed","target","shortfall","pre_threshold","failed"}:
            raise ValueError("Wrong outcomes")
        if any(v.shape!=(end-start+1,population) for v in block.values()):
            raise ValueError("Invalid panel dimension")
        blocks.append(block)
        start = end+1
    if len(blocks)!=len(expected):
        raise ValueError("Unexpected panel count")
    return {k:np.concatenate([b[k] for b in blocks]) for k in blocks[0]}


def outcomes(data, start, end):
    rows = [{k:v[i] for k,v in data.items()} for i in range(start-1,end)]
    report = summarize(rows)
    mean = data["mean"][start-1:end]
    xs = np.sort(mean,axis=1)
    n = xs.shape[1]
    factor = (2*np.arange(1,n+1)-n-1)/n
    report["living_gini"] = float(np.mean((xs*factor).sum(axis=1)/xs.sum(axis=1)))
    target = data["target"][start-1:end]
    raised = target[1:]>1.01*target[:-1]
    result = report["after_raise"] = dict(raises=int(raised.sum()),
        missed=int((raised & (data["shortfall"][start:end]>.01)).sum()),
        no_gain=int((raised & (mean[1:]<=mean[:-1])).sum()))
    at_risk = raised[:-1]
    result.update(at_risk=int(at_risk.sum()),
                  deep_cuts=int((at_risk & (target[2:]<.8*target[1:-1])).sum()),
                  below_previous=int((at_risk & (mean[2:]<.99*mean[:-2])).sum()))
    if start>1:
        report["previous_level_not_met"] = float(np.mean(mean<.99*data["mean"][start-2:end-1]))
    return report

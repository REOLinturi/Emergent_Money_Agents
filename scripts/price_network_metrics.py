"""Separate raw contact opportunities from realized, weighted bilateral brokerage."""
import numpy as np


def first_draws(seed, n, periods):
    """First raw splitmix draw, before excluding self and existing contacts. No feedback."""
    if seed < 0 or n < 2 or periods < 1:
        raise ValueError("Invalid contact opportunities")
    actors = np.arange(n, dtype=np.uint64)[None, :]
    cycles = np.arange(1, periods + 1, dtype=np.uint64)[:, None]
    z = np.uint64(seed) + cycles * np.uint64(1_000_003) + actors * np.uint64(97) + np.uint64(17)
    z += np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> 27)) * np.uint64(0x94D049BB133111EB)
    return ((z ^ (z >> 31)) % np.uint64(n)).astype(np.int64)


def exposure(talents, seed, periods):
    """The proposed peer would record the initiator; ignore self draws, not duplicates."""
    n, m = talents.shape
    to = first_draws(seed, n, periods).ravel()
    who = np.tile(np.arange(n), periods)
    usable = to != who
    to, who = to[usable], who[usable]
    counts = np.bincount(to, minlength=n)
    strengths = np.zeros((n, m))
    np.add.at(strengths, to, talents[who])
    other = strengths * (1. - talents)
    offered = np.unique(to * n + who)
    return dict(invitations=counts, distinct=np.bincount(offered // n, minlength=n),
                complement=other.sum(axis=1) / counts.clip(min=1),
                unmatched=((strengths == 0) & (talents == 0)).sum(axis=1),
                earliest=np.bincount(to[who < to], minlength=n) / counts.clip(min=1))


def ties(n, pairs, weights, talents):
    """Undirected trade counts. Sum Burt constraint over direct neighbors only."""
    a, b = np.divmod(np.asarray(pairs, dtype=np.int64), n)
    w = np.asarray(weights, dtype=float)
    if (talents.shape[0] != n or a.ndim != 1 or a.shape != w.shape or np.any(a >= b) or
            np.any(b >= n) or np.any(a < 0) or not np.isfinite(w).all() or np.any(w <= 0)
            or len(np.unique(pairs)) != len(a)):
        raise ValueError("Invalid weighted pairs")
    i, j = np.concatenate((a,b)), np.concatenate((b,a))
    total = np.bincount(i, np.tile(w, 2), minlength=n)
    degree = np.bincount(i, minlength=n)
    if not np.isclose(total.sum(), 2. * w.sum()):
        raise ValueError("Incomplete edge weights")
    p = np.zeros((n,n), dtype=float)
    p[i,j] = np.tile(w, 2) / total[i]
    concentration = np.einsum("ij,ij->i",p,p)
    # Use induced neighborhoods, not a population-wide dense matrix product.
    constraint = np.zeros(n)
    closure = np.zeros(n)
    for k in np.flatnonzero(degree):
        ids = np.flatnonzero(p[k])
        u = p[k, ids]
        neighbors = p[np.ix_(ids,ids)]
        overlap = u @ neighbors
        constraint[k] = (u + overlap) @ (u + overlap)
        if len(ids) > 1:
            closure[k] = np.count_nonzero(neighbors) / (len(ids)*(len(ids)-1))
    if (constraint + 1.e-10 < concentration).any():
        raise ValueError("Indirect reach cannot reduce constraint")
    complement = (p @ talents * (1. - talents)).sum(axis=1)
    return dict(partners=degree, trades=total, inactive=(degree==0).astype(float),
                direct=concentration, redundancy=constraint - concentration,
                constraint=constraint, closure=closure, complement=complement)


def tiegroups(n, pairs, weights, peer_scores):
    """Partner scores are frozen in a prior window. No agent can read this."""
    if len(peer_scores) != n:
        raise ValueError("Incompatible partner scores")
    a,b = np.divmod(pairs,n)
    i,j = np.concatenate((a,b)), np.concatenate((b,a))
    w = np.tile(weights,2)
    total = np.bincount(i,w,minlength=n)
    high = np.asarray(peer_scores)
    if high.ndim != 1 or not np.isfinite(high).all():
        raise ValueError("Need one peer indicator per agent")
    return np.bincount(i, w * high[j], minlength=n) / np.where(total>0, total, 1)

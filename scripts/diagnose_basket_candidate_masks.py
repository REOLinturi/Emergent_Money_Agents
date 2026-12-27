"""Offline necessary-mask density, not information used in actor heuristics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.long_run import load_checkpoint


def distribution(values):
    return dict(mean=float(np.mean(values)), median=float(np.median(values)),
        p10=float(np.quantile(values, .1)), p90=float(np.quantile(values, .9)))


def diagnose(engine):
    s, c = engine.state, engine.config
    effective = s.base_need+np.maximum(s.needs_level[:, None]-np.float32(1),
        np.float32(0))*s.market.elastic_need
    own = s.stock > effective+np.float32(1)
    cap = np.where(s.role == 11, s.stock_limit-np.float32(1), effective-np.float32(1))
    accept = s.stock < cap
    own_counts = own.sum(axis=1)
    supply_counts = np.empty((c.population, c.goods), np.int32)
    common_counts = np.empty(c.population, np.int64)
    for start in range(0, c.population, 128):
        contacts = s.friend_id[start:start+128]
        known = contacts >= 0
        supply_counts[start:start+128] = (own[np.maximum(contacts, 0)] & known[:, :, None]).sum(axis=1)
        common_counts[start:start+128] = (accept[np.maximum(contacts, 0)] & known[:, :, None]
            & own[start:start+128, None, :]).sum(axis=(1, 2))
    potential = int((own_counts[:, None]*supply_counts).sum())
    full = c.population*c.goods*c.acquaintances*c.goods
    return dict(cycle=engine.cycle, population=c.population, goods=c.goods,
        friends=c.acquaintances, own_offer_count=distribution(own_counts),
        accepted_own_pair_count=distribution(common_counts),
        accepted_own_pair_density=float(common_counts.sum())/(c.population*c.goods*c.acquaintances),
        supplier_count_per_need=distribution(supply_counts),
        necessary_candidate_upper_bound=potential, full_rectangle_candidates=full,
        necessary_density=potential/full,
        scope='read-only completed checkpoint stock snapshot; not timed actor selection; '
            'supply bound ignores accept; common-pair bound ignores need-specific supply; '
            'both ignore forbidden/raw-score/maximum/frontier filters; '
            'density is only an exact necessary-mask upper bound, not a speed forecast')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', action='append', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    _worker_setup(8)
    panels = []
    for path in args.checkpoint:
        panel = diagnose(load_checkpoint(path))
        panel['checkpoint'] = str(Path(path).resolve())
        panels.append(panel)
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(dict(panels=panels), indent=2), encoding='utf-8')
    print(json.dumps(panels), flush=True)


if __name__ == '__main__':
    main()

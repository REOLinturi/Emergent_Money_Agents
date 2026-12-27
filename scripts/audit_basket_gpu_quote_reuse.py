"""Observed frozen-quote reuse potential, not an optimization/speed benchmark."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path

from emergent_money.agent_wave_probe import COUNTERS, compare_states, _worker_setup
from emergent_money.basket_gpu_quote_audit import FrozenQuoteReusePopulation, COUNT_NAMES, AUDIT_SOURCE
from emergent_money.legacy_cycle_native import _load_native_search_module
from emergent_money.long_run import load_checkpoint
from emergent_money.power_guard import AwakeGuard
from sweep_basket_gpu_launch import prepared, release_trial_memory


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',action='append',required=True)
    parser.add_argument('--actors',type=int,default=512)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    if args.actors<=0:
        parser.error('actors must be positive')
    _worker_setup(8)
    native=_load_native_search_module()
    panels=[]
    with AwakeGuard():
        for path in args.checkpoint:
            source=load_checkpoint(path)
            actors=min(args.actors,source.config.population)
            events=[(a,p) for a in range(actors) for p in range(5)]
            oracle=prepared(source)
            native.run_basket_agent_events(oracle,events,score_lookahead=1,
                target_cache=True,score_precision=32,packed_scores=True)
            gpu=FrozenQuoteReusePopulation(prepared(source))
            gpu.run_actor_events(events)
            actual=gpu.export_engine()
            assert not compare_states(actual,oracle)['mismatches']
            assert all(getattr(actual,name)==getattr(oracle,name) for name in COUNTERS)
            assert actual.cycle==oracle.cycle and actual.history==oracle.history
            with gpu.stream:
                counts=gpu.cp.asnumpy(gpu.quote_audit_counts)
            assert int(counts[:,0].sum())==actual._proposed_trade_count
            assert int(counts[:,1].sum())==actual._accepted_trade_count
            panel=dict(checkpoint=str(Path(path).resolve()),cycle=source.cycle,
                population=source.config.population,goods=source.config.goods,
                friends=source.config.acquaintances,actors=actors,
                counts={str(deal):dict(zip(COUNT_NAMES,map(int,counts[deal-1]))) for deal in (1,2)},
                exact_all_arrays_counters_metadata=True,
                session_sha256=gpu.session.source_hash)
            panels.append(panel)
            print(json.dumps(panel),flush=True)
            cp=gpu.cp
            del gpu,actual,oracle,source
            gc.collect();release_trial_memory(cp)
    output=Path(args.output)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(dict(panels=panels,audit_sha256=hashlib.sha256(AUDIT_SOURCE.encode()).hexdigest(),
        scope='read-only serial actor prefix audit; added diagnostic work; no performance claim; '
            'counts potential one-last-key ratio and accepted-price reuse per need within each session'),indent=2),encoding='utf-8')


if __name__=='__main__':
    main()

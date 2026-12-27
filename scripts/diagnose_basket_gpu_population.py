"""Stop at the first mismatching attempt, never accept accumulated state drift."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import compare_states, _worker_setup
from emergent_money.basket_gpu_population import ResidentBasketPopulation
from emergent_money.basket_gpu_session import ResidentBasketSession, capture_session
from emergent_money.legacy_cycle import LegacyCycleRunner
from emergent_money.legacy_cycle_native import _load_native_search_module
from emergent_money.long_run import load_checkpoint
from emergent_money.power_guard import AwakeGuard


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--actors', type=int, default=3000)
    parser.add_argument('--deal', type=int, default=1)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    _worker_setup(8)
    native = _load_native_search_module()
    with AwakeGuard():
        oracle = load_checkpoint(args.checkpoint)
        gpu = ResidentBasketPopulation(oracle)
        runner = LegacyCycleRunner(oracle)
        cp = gpu.cp
        for actor in range(min(args.actors, oracle.config.population)):
            # Capture the unchanged reference input for a standalone local check.
            captured = capture_session(oracle, actor, native, deal_type=args.deal)
            counts = gpu.run_sessions([actor], deal_type=args.deal)[0]
            with gpu.stream:
                actual = cp.asnumpy(gpu.session.scratch['trace'][:counts[0]])
            trace = []
            totals = native.run_phenomenon_session_stage(runner, args.deal,
                np.array([actor], np.int32), gpu.max_attempts, trace=trace)
            expected = np.asarray(trace, np.float64).reshape(-1, 10)
            exact = actual.shape == expected.shape and np.array_equal(actual[:, :7], expected[:, :7])
            if not exact:
                isolated = ResidentBasketSession(captured).run()
                shared=min(len(actual),len(expected))
                mismatching=np.flatnonzero(np.any(actual[:shared,:7]!=expected[:shared,:7],axis=1))
                first=int(mismatching[0]) if mismatching.size else shared
                # Re-run only the matched prefix to expose live cache entries.
                prefix_capture=dict(captured, max_attempts=max(first,1))
                prefix_gpu=ResidentBasketSession(prefix_capture)
                prefix=prefix_gpu.run()
                result = dict(actor=actor, counts=counts, native_totals=totals,
                    gpu_trace=actual.tolist(), native_trace=expected.tolist(),
                    isolated_trace=isolated['trace'].tolist(),
                    state_mismatches=compare_states(oracle, gpu.export_engine())['mismatches'],
                    first_attempt=first, prefix_local=prefix['local'].tolist(),
                    prefix_sold=prefix['sold'].tolist(),
                    original_arrays={name:value.tolist() for name,value in captured['arrays'].items()
                        if name in ('params','levels','elastic','ids','transparency')},
                    prefix_targets=cp.asnumpy(prefix_gpu.scratch['targets']).tolist(),
                    prefix_valid=cp.asnumpy(prefix_gpu.scratch['target_valid']).tolist(),
                    prefix_budget=cp.asnumpy(prefix_gpu.scratch['budget_sensitive']).tolist(),
                    prefix_observations=cp.asnumpy(prefix_gpu.scratch['observations']).tolist(),
                    prefix_observation_valid=cp.asnumpy(prefix_gpu.scratch['observation_valid']).tolist())
                path = Path(args.output)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(result, indent=2), encoding='utf-8')
                print(json.dumps(dict(actor=actor, counts=counts, native_totals=totals,
                    output=str(path))), flush=True)
                return
            if actor % 100 == 0:
                print(json.dumps(dict(actor=actor, matched=True)), flush=True)
        assert not compare_states(oracle, gpu.export_engine())['mismatches']
        print(json.dumps(dict(all_matched=True)), flush=True)


if __name__ == '__main__':
    main()

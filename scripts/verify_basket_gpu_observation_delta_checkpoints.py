"""Read back paired whole-period artifacts and verify a fresh resume prefix."""
import argparse
import gc
import hashlib
import json
from pathlib import Path

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.basket_gpu_observation_delta_probe import ObservationDeltaBasketPopulation
from emergent_money.legacy_cycle_native import _load_native_search_module
from emergent_money.long_run import load_checkpoint
from emergent_money.power_guard import AwakeGuard
from benchmark_basket_gpu_actor_graph import clone, compare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint-dir', type=Path, required=True)
    parser.add_argument('--panels', type=int, default=2)
    parser.add_argument('--actors', type=int, default=128)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if min(args.panels,args.actors) < 1:
        parser.error('Positive panel/actor counts required')
    _worker_setup(8)
    native = _load_native_search_module()
    report = dict(status='running', panels=[], rayon_workers=8,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        native_sha256=hashlib.sha256(native_binary_path().read_bytes()).hexdigest(),
        scope='Reload saved full-period GPU/Rust checkpoints and compare all exported '
        'state/counters/metadata, then run a normal-reset resume actor prefix. '
        'NOT another full period, timing test or long-run macro acceptance.')

    def save():
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,indent=2),encoding='utf-8')

    save()
    with AwakeGuard():
        try:
            for index in range(args.panels):
                root = args.checkpoint_dir
                source = load_checkpoint(root/f'panel{index}_gpu_0_0')
                candidate = load_checkpoint(root/f'panel{index}_gpu_8_0')
                compare(candidate,source)
                assert candidate.config == source.config
                for label in ('rust_0_0','rust_8_0'):
                    restored = load_checkpoint(root/f'panel{index}_{label}')
                    compare(restored,source)
                    assert restored.config == source.config
                assert source.config.active_acquaintances == source.config.acquaintances
                actors = min(args.actors,source.config.population)
                events = [(a,p) for a in range(actors) for p in range(5)]
                oracle = clone(source,reset=True)
                native.run_basket_agent_events(oracle,events,score_lookahead=1,
                    target_cache=True,score_precision=32,packed_scores=True)
                owner = ObservationDeltaBasketPopulation(clone(candidate,reset=True),actor_batch=8)
                cp = owner.cp
                try:
                    owner.run_actor_events(events)
                    compare(owner.export_engine(),oracle)
                    panel = dict(panel=index,cycle=source.cycle,population=source.config.population,
                        goods=source.config.goods,friends=source.config.acquaintances,actors=actors,
                        proposed=oracle._proposed_trade_count,accepted=oracle._accepted_trade_count,
                        exact_checkpoint_readback=True,exact_resume_prefix=True,
                        experimental_session_sha256=owner.experimental_session_sha256)
                    report['panels'].append(panel)
                    save()
                    print(json.dumps(panel),flush=True)
                finally:
                    owner.stream.synchronize();owner.close_graphs()
                    del owner,source,candidate,restored,oracle
                    gc.collect();cp.get_default_memory_pool().free_all_blocks()
            report['status']='complete'
        except BaseException as error:
            report.update(status='failed',failure=repr(error));save();raise
    save()


if __name__=='__main__':
    main()

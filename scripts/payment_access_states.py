"""Recreate only missing entry checkpoints. Do not write to the baseline."""
import argparse
import json
from pathlib import Path

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.long_run import _metrics_payload, save_checkpoint, load_checkpoint
from emergent_money.power_guard import AwakeGuard

if __package__:
    from .run_inventory_pairs import research_config, SEEDS
else:
    from run_inventory_pairs import research_config, SEEDS


def prepare(pairs, output):
    for start, targets in [(40, [105, 130]), (300, [325, 385, 410])]:
        for seed in SEEDS:
            name = f"{seed}_inventory_bid"
            source = pairs / name
            recorded = (source/"metrics.jsonl").read_text().splitlines()
            engine = load_checkpoint(source/f"state_{start}")
            if engine.cycle != start or engine.config != research_config(seed):
                raise ValueError("Wrong baseline")
            for end in targets:
                path = output/name/f"state_{end}"
                if (path/"checkpoint_latest.json").exists():
                    engine = load_checkpoint(path)
                    if engine.cycle != end or engine.config != research_config(seed):
                        raise ValueError("Wrong saved state")
                    continue
                while engine.cycle < end:
                    if _metrics_payload(engine.step(), engine) != json.loads(recorded[engine.cycle-1]):
                        raise AssertionError((name, engine.cycle))
                save_checkpoint(engine, path, compressed=False)
                print(name, end, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        prepare(args.pairs, args.output)

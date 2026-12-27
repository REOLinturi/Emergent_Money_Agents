"""Restore cycle 374 from the previous audit, not the live simulation."""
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


def restore(pairs, states, output):
    for seed in SEEDS:
        name = f"{seed}_inventory_bid"
        recorded = (pairs/name/"metrics.jsonl").read_text().splitlines()
        engine = load_checkpoint(states/name/"state_325")
        if engine.cycle != 325 or engine.config != research_config(seed):
            raise ValueError("Wrong baseline")
        for n in range(326, 375):
            if _metrics_payload(engine.step(), engine) != json.loads(recorded[n-1]):
                raise AssertionError((name, n))
        save_checkpoint(engine, output/name/"state_374", compressed=False)
        print(name, engine.cycle, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("pairs", "states", "output"):
        p.add_argument(key, type=Path)
    _worker_setup(8)
    with AwakeGuard():
        restore(**vars(p.parse_args()))

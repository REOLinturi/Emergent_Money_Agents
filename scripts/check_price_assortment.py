"""Cross-check the new payment observer against signed matched histories, including rejections."""
import argparse
import json
from pathlib import Path

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.long_run import load_checkpoint, _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.continue_price_network import verified_states
from scripts.mature_capture import as_trades
from scripts.measure_price_cycles import scaled_config
from scripts.run_price_assortment import observations, SOURCES
from scripts.run_price_network import measure


def compare(folder, starts):
    stamp = folder / "trial.json"
    manifest = json.loads(stamp.read_bytes())
    status = verified_states(folder, manifest)
    goods = manifest["config"]["goods"]
    cfg = scaled_config(manifest["seed"], manifest["arm"], 10000, goods, 100)
    if goods not in (30, 100) or manifest["start"] != 0:
        raise ValueError("Invalid catalogue reference")
    saved = {}
    for limit in status["blocks"]:
        for row in json.loads((folder/f"rows_{limit}.json").read_bytes()):
            t = row["cycle"]
            if t in saved:
                raise ValueError("Duplicate reference observation")
            saved[t] = row
    if sorted(saved) != list(range(1, status["cycles"]+1)):
        raise ValueError("Incomplete observation trace")
    entries = []
    for initial in starts:
        name = f"state_{initial}"
        if name not in status["archives"] or initial+1 not in saved:
            raise ValueError("No matching restart and subsequent decision")
        for ext, digest_value in status["archives"][name].items():
            if digest(folder/name/f"checkpoint_latest.{ext}") != digest_value:
                raise ValueError("Corrupt checkpoint")
        engine = load_checkpoint(folder/name)
        if engine.cycle != initial or engine.config != cfg:
            raise ValueError("Different simulation")
        engine._inventory_choice_stride = 1_000_000
        engine._trace_price_attempts = True
        state = engine.state
        before = state.purchase_price.copy(), state.sales_price.copy()
        speed = state.efficiency.copy()
        _, _, result = measure(engine, None)
        trades = as_trades(engine)
        result.update(observations(cfg, engine.state, before, speed, trades))
        historical = saved[initial+1]
        if goods == 30:
            for field in ("pay_value", "pay_people", "pay_diverse", "pay_pairs"):
                del result["products"][field]
        if result != historical:
            raise ValueError(f"{folder} differs at {initial+1}: "
                             f"{[k for k in result if historical.get(k) != result[k]]}")
        entries.append(dict(cycle=initial+1, start=status["archives"][name],
                            trades=len(trades), attempts=result["metrics"]["proposed_trade_count"],
                            prices=result["prices"], decisions=result["decisions"]))
        print(folder.name, initial+1, len(trades), "matched", flush=True)
    return dict(reference=digest(folder/"complete.json"), settings=digest(stamp),
                native=manifest["native"], goods=goods, results=entries)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folders", type=Path, nargs="+", required=True)
    p.add_argument("--starts", type=int, nargs="+", default=[40, 150, 300, 450])
    p.add_argument("--out", type=Path, required=True)
    opts = p.parse_args()
    if len(set(opts.starts)) != len(opts.starts) or len(set(opts.folders)) != len(opts.folders):
        p.error("Duplicate period or trial")
    _worker_setup(8)
    with AwakeGuard():
        _atomic_write_json(opts.out, dict(
            current=digest(native_binary_path()),
            scripts={x:digest(Path(__file__).with_name(x)) for x in (*SOURCES, Path(__file__).name)},
            cases={x.as_posix():compare(x, opts.starts) for x in opts.folders}))

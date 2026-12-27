"""Verify float64 reporting against recorded, independently replayed trade flows."""
import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.long_run import _metrics_payload
from emergent_money.power_guard import AwakeGuard

if __package__:
    from .audit_basket_stock import balance, digest, prepare
else:
    from audit_basket_stock import balance, digest, prepare


def verify(flow_file):
    flows = json.loads(flow_file.read_text(encoding='utf-8'))
    previous = json.loads(Path(flows['source']).read_text(encoding='utf-8'))
    arm = flows['arm']
    reference = previous['arms'][arm]['cycles'][0]
    engine = prepare(Path(previous['checkpoint']), arm)
    if engine.cycle + 1 != flows['cycle'] or not flows['final_stock_and_count_match']:
        raise ValueError('Expected the original checkpoint and verified trade ledger')
    engine.config = replace(engine.config, tce_f64=True)
    state = engine.state
    market = state.market
    market.periodic_tce_cost = market.periodic_tce_cost.astype(np.float64)
    market.cost_of_tce_in_time = market.cost_of_tce_in_time.astype(np.float64)
    opening = state.stock.sum(axis=0, dtype=np.float64)
    payload = _metrics_payload(engine.step(), engine)
    expected = np.asarray(flows['tce_from_transfers'], dtype=np.float64)
    np.testing.assert_array_equal(market.periodic_tce_cost, expected)
    np.testing.assert_array_equal(market.cost_of_tce_in_time, expected * market.average_price)
    if (digest(state.stock) != reference['stock_sha256']
            or payload['accepted_trade_count'] != flows['accepted']
            or payload['periodic_tce_cost_total'] != expected.sum()
            or payload['tce_cost_in_time_total'] != (expected * market.average_price).sum()):
        raise AssertionError('Physical state, count or reported aggregate mismatch')
    old = reference['metrics']
    for key in ('production_total', 'accepted_trade_volume', 'periodic_spoilage_total',
                'living_standard_mean', 'living_standard_gini', 'stock_total'):
        if old[key] != payload[key]:
            raise AssertionError(f'Unexpected change in {key}')
    after = balance(engine, opening)
    return dict(flow_source=str(flow_file), cycle=engine.cycle, population=engine.config.population,
                accepted=flows['accepted'], stock_sha256=digest(state.stock), goods=len(expected),
                max_product_tce_error=float(np.abs(expected-market.periodic_tce_cost).max()),
                old_balance_l1=flows['original_l1'], new_balance_l1=after['absolute_error_sum'],
                metrics={key: [old[key], payload[key]] for key in (
                    'periodic_tce_cost_total', 'tce_cost_in_time_total', 'tce_share_of_output_value',
                    'accepted_trade_count', 'production_total', 'living_standard_mean')})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('flows', nargs='+', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    _worker_setup(8)
    os.environ['EM_NATIVE_BASKET_SEARCH'] = 'optimized'
    report = dict(native_sha256=hashlib.sha256(native_binary_path().read_bytes()).hexdigest(),
                  panels=[])
    with AwakeGuard():
        for path in args.flows:
            panel = verify(path)
            print(panel, flush=True)
            report['panels'].append(panel)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')

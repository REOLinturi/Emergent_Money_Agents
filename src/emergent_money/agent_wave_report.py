"""Summarize isolated wave probes without declaring economic equivalence."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

SIGNALS = (
    'living_standard_mean', 'living_standard_median', 'living_standard_gini',
    'production_total', 'accepted_trade_count', 'friction_share_of_output_value',
    'rare_goods_exchange_media_share', 'value_weighted_rare_goods_monetary_share',
    'stock_total', 'retailer_role_share', 'production_time_focus_proxy_mean',
)


def drawdown_diagnostic(rows, signal: str, skip: int = 50) -> dict:
    values = np.array([row[signal] for row in rows[skip:]], dtype=np.float64)
    if not len(values):
        return dict(max_drawdown=None, recoveries_20_percent=None)
    # Rolling medians reject isolated numerical/noisy ticks. These thresholds
    # describe excursions, not independently validated business cycles.
    smoothed = np.array([np.median(values[max(0, i - 5):i + 6]) for i in range(len(values))])
    peaks = np.maximum.accumulate(smoothed)
    drawdown = 1.0 - smoothed / np.maximum(peaks, 1e-12)
    peak, trough, active, recoveries = smoothed[0], smoothed[0], False, 0
    for value in smoothed[1:]:
        if not active:
            peak = max(peak, value)
            if value < 0.8 * peak:
                active, trough = True, value
        else:
            trough = min(trough, value)
            if value >= trough + 0.5 * (peak - trough):
                recoveries += 1
                peak, active = value, False
    return dict(max_drawdown=float(np.max(drawdown)), recoveries_20_percent=recoveries)


def summarize(source: Path) -> dict:
    raw = source.read_bytes()
    data = json.loads(raw)
    if 'trials' in data:
        return summarize_benchmark(data, source, hashlib.sha256(raw).hexdigest())
    result = dict(source=str(source), source_sha256=hashlib.sha256(raw).hexdigest(),
                  provenance=data.get('provenance'), runs=[],
                  caveat='Short/small probes do not establish scale or phenomenon equivalence; '
                         'staggered-events is a serial semantic oracle, not parallel throughput.')
    for run in data['runs']:
        rows, stats = run['metrics'], run['stats']
        count = len(rows)
        runtime = run['runtime_seconds']
        record = dict(seed=run['seed'], mode=run['mode'], start_cycle=run['start_cycle'],
            end_cycle=rows[-1]['cycle'], cycles=count, runtime_seconds=runtime,
            seconds_per_cycle=runtime / count, health=run['health'],
            agent_arrays_exact=run.get('state_comparison', {}).get('agent_arrays_exact'),
            first50_median={}, last100_median={}, excursions={},
            completed_agents=stats[0]['completed_agents'],
            partial_cycle=stats[0]['partial_cycle'])
        for signal in SIGNALS:
            if all(signal in row for row in rows):
                record['first50_median'][signal] = float(np.median([r[signal] for r in rows[:50]]))
                record['last100_median'][signal] = float(np.median([r[signal] for r in rows[-100:]]))
        for signal in ('living_standard_mean', 'production_total'):
            record['excursions'][signal] = drawdown_diagnostic(rows, signal)
        tasks = sum(s.get('shadow_tasks', 0) for s in stats)
        if tasks:
            record['recomputed_fraction'] = sum(s['recomputed_tasks'] for s in stats) / tasks
            record['returned_bytes'] = sum(s['returned_bytes'] for s in stats)
        if 'physical_balance_relative_error' in stats[0]:
            record['max_physical_balance_relative_error'] = max(
                abs(s['physical_balance_relative_error']) for s in stats)
        result['runs'].append(record)
    return result


def summarize_benchmark(data, source, digest):
    result = dict(source=str(source), source_sha256=digest, args=data['args'],
        start_cycle=data['start_cycle'], population=data['population'], goods=data['goods'],
        acquaintances=data['acquaintances'], config=data.get('config'),
        native_sha256=data['native_sha256'], control_native=data.get('control_native'),
        rayon_threads=data.get('rayon_threads'),
        warmup=data['warmup'], modes=[],
        caveat='Matched single-cycle timing/parity, not economic-phenomenon validation. '
            'Missing counter parity is unrecorded, never inferred from array parity.')
    for mode in dict.fromkeys(trial['mode'] for trial in data['trials']):
        trials = [trial for trial in data['trials'] if trial['mode'] == mode]
        timings = [trial['stats']['cycle_seconds'] for trial in trials]
        record = dict(mode=mode, completed_repetitions=len(trials),
            scheduler_width=trials[0].get('scheduler_width', data['args'].get('width')),
            expected_repetitions=data['args']['repeats'], comparison_oracle=trials[0]['comparison_oracle'],
            seconds_median=float(np.median(timings)), seconds_min=min(timings), seconds_max=max(timings),
            accepted_trades=sorted(set(trial['accepted_trades'] for trial in trials)),
            arrays_exact=all(not trial['state_comparison']['mismatches'] for trial in trials),
            counters_exact=(None if any('counter_mismatches' not in trial for trial in trials)
                            else all(not trial['counter_mismatches'] for trial in trials)),
            health_failures=sum(bool(trial['health']['nonfinite_fields'])
                or trial['health']['minimum_stock'] < 0 or trial['health']['minimum_need'] < 0
                or trial['health']['retailer_negative_margin_count'] > 0 for trial in trials))
        if 'gpu' in trials[0]['stats']:
            record['gpu_medians'] = {name: float(np.median([trial['stats']['gpu'][name] for trial in trials]))
                                    for name in trials[0]['stats']['gpu']}
            record['gpu_configuration'] = trials[0]['stats'].get('gpu_configuration')
        for name in ('score_plans_prepared', 'score_sessions_validated', 'score_sessions_invalidated',
                     'score_cache_peak_agents', 'score_plans_repaired', 'score_friend_tiles_repaired',
                     'target_cache_hits', 'target_cache_misses'):
            if all(name in trial['stats'] for trial in trials):
                record[name + '_median'] = float(np.median([trial['stats'][name] for trial in trials]))
        if 'search_options' in trials[0]['stats']:
            record['search_options'] = trials[0]['stats']['search_options']
        result['modes'].append(record)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sources', nargs='+', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    rendered = json.dumps([summarize(source) for source in args.sources], indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding='utf-8')
    else:
        print(rendered)


if __name__ == '__main__':
    main()

"""Compare new economic probes with frozen full metric traces, not agent identity."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .agent_wave_report import summarize


def compare_metric_traces(reference, candidate):
    if reference['config'] != candidate['config']:
        raise ValueError('Cannot compare different model configurations')
    left, right = reference['metrics'], candidate['metrics']
    if not left or not right:
        raise ValueError('Cannot compare empty metric traces')
    if len(left) != len(right) or any(a['cycle'] != b['cycle'] for a, b in zip(left, right)):
        raise ValueError('Cannot compare unmatched cycle ranges')
    common = set.intersection(*(set(a) & set(b) for a, b in zip(left, right)))
    differences = {}
    for field in sorted(common):
        pairs = [(a[field], b[field]) for a, b in zip(left, right)]
        changed = [(a, b) for a, b in pairs if a != b]
        if not changed:
            continue
        record = dict(different_cycles=len(changed))
        if all(isinstance(a, (int, float)) and isinstance(b, (int, float)) for a, b in changed):
            record['max_absolute_difference'] = max(abs(a - b) for a, b in changed)
        differences[field] = record
    return dict(common_metric_fields=len(common), common_metrics_exact=not differences,
                differences=differences,
                caveat='Metric-trace parity is not full per-agent-array parity.')


def compare_economics(reference_path: Path, candidate_path: Path):
    reference = json.loads(reference_path.read_bytes())
    candidate = json.loads(candidate_path.read_bytes())
    comparisons = []
    for run in candidate['runs']:
        oracle_mode = 'staggered-events' if run['mode'].startswith('staggered-') else 'sequential'
        matches = [r for r in reference['runs'] if r['seed'] == run['seed'] and r['mode'] == oracle_mode]
        if len(matches) != 1:
            raise ValueError('Expected exactly one frozen oracle per seed/scheduler')
        oracle = matches[0]
        trace = compare_metric_traces(oracle, run)
        late = {}
        for signal in ('living_standard_mean', 'living_standard_median', 'living_standard_gini',
                       'production_total', 'stock_total', 'rare_goods_exchange_media_share'):
            a = float(np.median([row[signal] for row in oracle['metrics'][-100:]]))
            b = float(np.median([row[signal] for row in run['metrics'][-100:]]))
            late[signal] = dict(reference=a, candidate=b,
                                relative_change=None if a == 0 else b / a - 1)
        comparisons.append(dict(seed=run['seed'], mode=run['mode'], oracle_mode=oracle_mode,
                                trace=trace, late100_medians=late))
    return dict(reference_source=str(reference_path), candidate_source=str(candidate_path),
                reference_sha256=hashlib.sha256(reference_path.read_bytes()).hexdigest(),
                candidate_sha256=hashlib.sha256(candidate_path.read_bytes()).hexdigest(),
                summaries=summarize(candidate_path), comparisons=comparisons,
                caveat='Frozen references avoid rerunning expensive exact trajectories. '
                       'Older raw reference provenance may identify a wrapper, not the DLL; '
                       'only verified matching configurations/cycles and complete common '
                       'metric traces are asserted. Dense small populations do not qualify '
                       'target-scale economic dynamics.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', required=True, type=Path)
    parser.add_argument('--candidate', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    result = compare_economics(args.reference, args.candidate)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps([dict(seed=r['seed'], mode=r['mode'], exact=r['trace']['common_metrics_exact'])
                      for r in result['comparisons']]))


if __name__ == '__main__':
    main()

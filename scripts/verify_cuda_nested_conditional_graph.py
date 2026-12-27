"""Bounded nested-loop CUDA graph API/visibility prerequisite; no economy."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.cuda_conditional_graph_probe import local_driver_api
from emergent_money.cuda_nested_conditional_probe import NestedCounterGraph, SOURCE
from emergent_money.power_guard import AwakeGuard


def expected(outer, inner, stop, failed_outer, failed_inner):
    if stop or outer == 0:
        return 0, 0, 0, None
    completed, count, status, epoch = 0, 0, 0, None
    for actor in range(min(outer, 4)):
        count = 0
        for step in range(1, min(inner, 128) + 1):
            count, epoch = step, actor * 128 + step
            if actor == failed_outer and step >= failed_inner:
                status = 2
            if step >= 128 and step < inner:
                status = 3
            if status:
                break
        if status:
            break
        completed += 1
    if not status and completed >= 4 and completed < outer:
        status = 4
    return completed, count, status, epoch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    _worker_setup(8)
    started = time.perf_counter()
    report = dict(passed=False, cases=[], started_utc=datetime.now(timezone.utc).isoformat(),
        source_sha256=hashlib.sha256(SOURCE.encode()).hexdigest(),
        scope='Nested counter-loop capability/visibility only; no agent state, macro phenomena or throughput claim',
        hard_outer_cap=4, hard_inner_cap=128, priority='Idle', rayon_workers=8, scoped_awake_guard=True)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        api = local_driver_api()
        report['driver_version'] = api.version
        with AwakeGuard():
            import cupy as cp
            for threads in (64, 128, 256):
                for blocks in (1, 2, 17, 76):
                    with NestedCounterGraph(cp, api, blocks=blocks, threads=threads) as graph:
                        requests = [(0,31,False,-1,0),(1,1,False,-1,0),
                            (4,3,False,-1,0),(5,3,False,-1,0),(4,0,False,-1,0),
                            (4,128,False,-1,0),(1,129,False,-1,0),
                            (4,3,True,-1,0),(4,3,False,1,2),(4,3,False,-1,0)]
                        for outer,inner,stop,failed_outer,failed_inner in requests:
                            state, payload = graph.run(outer,inner,stop=stop,
                                failure_outer=failed_outer,failure_inner=failed_inner)
                            count, step, status, epoch = expected(outer,inner,stop,failed_outer,failed_inner)
                            assert (int(state[0]),int(state[2]),int(state[7])) == (count,step,status), state
                            if epoch is not None:
                                np.testing.assert_array_equal(payload,
                                    epoch*(payload.size+1)+np.arange(payload.size,dtype=np.int32))
                            report['cases'].append(dict(blocks=blocks,threads=threads,
                                outer_goal=outer,inner_goal=inner,pre_requested_stop=stop,
                                failure_outer=failed_outer,failure_inner=failed_inner,
                                completed_outer=count,inner_steps=step,status=status,
                                compiled_occupancy_limit=graph.occupancy_limit))
                    assert graph.closed and not graph.graph.value and not graph.executable.value
                    graph.close()
            report['passed'] = True
    except BaseException as error:
        report['error_type'],report['error'] = type(error).__name__,str(error)
        raise
    finally:
        report['seconds'] = time.perf_counter()-started
        report['completed_utc'] = datetime.now(timezone.utc).isoformat()
        temporary = path.with_suffix(path.suffix+'.tmp')
        temporary.write_text(json.dumps(report,indent=2),encoding='utf-8')
        temporary.replace(path)
        print(json.dumps(dict(passed=report['passed'],cases=len(report['cases']),
            seconds=report['seconds'],error=report.get('error'))),flush=True)


if __name__ == '__main__':
    main()

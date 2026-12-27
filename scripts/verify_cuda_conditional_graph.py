"""Non-economic, bounded cooperative conditional-graph capability gate."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.cuda_conditional_graph_probe import CounterGraph, DriverAPI, SOURCE
from emergent_money.power_guard import AwakeGuard


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--abi-executable', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    _worker_setup(8)
    started = time.perf_counter()
    report = dict(started_utc=datetime.now(timezone.utc).isoformat(), passed=False,
        scope='Non-economic API/ABI, cooperative visibility and bounded counter-loop gates; '
              'not a simulation prototype or throughput qualification', cases=[],
        source_sha256=hashlib.sha256(SOURCE.encode()).hexdigest(),
        bridge_sha256=hashlib.sha256(Path('src/emergent_money/cuda_conditional_graph_probe.py').read_bytes()).hexdigest(),
        sdk_cuda_h_sha256=hashlib.sha256(Path('.venv/Lib/site-packages/nvidia/cuda_runtime/include/cuda.h').read_bytes()).hexdigest(),
        abi_executable_sha256=hashlib.sha256(Path(args.abi_executable).read_bytes()).hexdigest(),
        priority='Idle', rayon_workers=8, scoped_awake_guard=True)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        abi = json.loads(subprocess.check_output([str(Path(args.abi_executable).resolve())], text=True))
        report['compiled_host_abi'] = abi
        api = DriverAPI(abi)
        report['driver_version'] = api.version
        with AwakeGuard():
            import cupy as cp
            report['cupy_version'] = cp.__version__
            report['runtime_version'] = cp.cuda.runtime.runtimeGetVersion()
            report['device'] = cp.cuda.runtime.getDeviceProperties(cp.cuda.runtime.getDevice())['name'].decode()
            for threads in (64, 128, 256):
                for blocks in (1, 2, 17, 76):
                    prepared = time.perf_counter()
                    with CounterGraph(cp, api, blocks=blocks, threads=threads) as graph:
                        prepare_seconds = time.perf_counter() - prepared
                        requests = [(0, False, 0), (1, False, 0), (31, False, 0),
                            (128, False, 0), (129, False, 0), (31, True, 0),
                            (31, False, 3), (2, False, 0), (0, False, 0), (31, False, 0)]
                        for goal, stop, failure in requests:
                            state, payload = graph.run(goal, stop=stop, failure_at=failure)
                            expected = 0 if stop else min(goal, failure or 128, 128)
                            status = 0 if stop or goal == 0 else 2 if failure else 3 if goal > 128 else 0
                            assert state[0] == expected and state[4] == status, (state, goal, stop, failure)
                            if expected:
                                np.testing.assert_array_equal(payload,
                                    expected * (payload.size + 1) + np.arange(payload.size, dtype=np.int32))
                            report['cases'].append(dict(blocks=blocks, threads=threads,
                                goal=goal, pre_requested_stop=stop, injected_failure=failure,
                                steps=int(state[0]), status=int(state[4]),
                                compiled_occupancy_limit=graph.occupancy_limit,
                                prepare_seconds=prepare_seconds))
                    assert graph.closed and not graph.graph.value and not graph.executable.value
                    graph.close()
            report['passed'] = True
    except BaseException as error:
        report['error_type'], report['error'] = type(error).__name__, str(error)
        raise
    finally:
        report['elapsed_seconds'] = time.perf_counter() - started
        report['completed_utc'] = datetime.now(timezone.utc).isoformat()
        temporary = path.with_suffix(path.suffix + '.tmp')
        temporary.write_text(json.dumps(report, indent=2), encoding='utf-8')
        temporary.replace(path)
        print(json.dumps(dict(passed=report['passed'], cases=len(report['cases']),
            seconds=report['elapsed_seconds'], error=report.get('error'))), flush=True)


if __name__ == '__main__':
    main()

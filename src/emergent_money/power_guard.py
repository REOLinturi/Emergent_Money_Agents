"""Scoped Windows idle-sleep inhibition; never changes the power plan."""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import threading
import time
from functools import wraps
from datetime import datetime, timezone
from pathlib import Path

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


def _execution_state_api():
    from ctypes import wintypes

    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    call = kernel.SetThreadExecutionState
    call.argtypes = [wintypes.DWORD]
    call.restype = wintypes.DWORD
    return call


class AwakeGuard:
    """Hold and restore this thread's power requirement, including on exceptions.

    Explicit user sleep, closing the lid, updates and power loss are not blocked.
    The display may sleep. Non-Windows platforms are unchanged.
    """

    def __enter__(self):
        if getattr(self, '_owner', None) is not None:
            raise RuntimeError('AwakeGuard cannot be entered twice')
        self._owner = threading.get_ident()
        self._call = _execution_state_api() if os.name == 'nt' else None
        self._previous = None
        if self._call is not None:
            previous = self._call(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
            if not previous:
                self._owner = None
                raise OSError('SetThreadExecutionState failed to inhibit idle sleep')
            self._previous = previous
        return self

    def __exit__(self, exc_type, exc, traceback):
        if threading.get_ident() != self._owner:
            raise RuntimeError('AwakeGuard must exit on the thread that entered it')
        if self._call is not None and not self._call(self._previous | ES_CONTINUOUS):
            raise OSError('SetThreadExecutionState failed to restore prior requirements')
        self._owner = None


def keep_awake(function):
    """Ensure long foreground jobs release the power requirement on every exit."""
    @wraps(function)
    def guarded(*args, **kwargs):
        with AwakeGuard():
            return function(*args, **kwargs)
    return guarded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', type=float, default=14400)
    parser.add_argument('--stop-file', required=True)
    parser.add_argument('--status-file', required=True)
    args = parser.parse_args()
    if not 0 < args.seconds <= 86400:
        parser.error('seconds must be positive and at most one day')
    stop, status = Path(args.stop_file), Path(args.status_file)
    status.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()

    def report(active):
        payload = dict(pid=os.getpid(), active=active, platform=os.name,
            updated_utc=datetime.now(timezone.utc).isoformat(),
            elapsed_seconds=time.monotonic() - started,
            limitation='idle sleep only; not explicit sleep, power loss or forced restart')
        temporary = status.with_suffix(status.suffix + '.tmp')
        temporary.write_text(json.dumps(payload, indent=2), encoding='utf-8')
        temporary.replace(status)

    try:
        with AwakeGuard():
            report(True)
            while not stop.exists() and time.monotonic() - started < args.seconds:
                time.sleep(2)
                report(True)
    finally:
        report(False)


if __name__ == '__main__':
    main()

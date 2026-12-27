"""Explicit host-control transport probe; all kernels/decisions are unchanged."""
from __future__ import annotations

import numpy as np

from .basket_gpu_population import ResidentBasketPopulation
from .basket_gpu_session import ResidentBasketSession


class PinnedControlSession(ResidentBasketSession):
    def __init__(self, capture, **kwargs):
        super().__init__(capture, **kwargs)
        self._pinned_control = self.cp.cuda.alloc_pinned_memory(self.scratch['control'].nbytes)
        self._host_control = np.frombuffer(self._pinned_control, dtype=np.int32, count=5)

    def _download_control(self):
        # Blocking read on the current owner stream. No other actor can advance
        # before the same completion/error flags used by the ordinary session.
        self.scratch['control'].get(out=self._host_control, blocking=True)
        return self._host_control

    def execute(self, **kwargs):
        # A caller may keep the result across later launches/reset. Never expose
        # the reusable transfer buffer as an owned diagnostic snapshot.
        return super().execute(**kwargs).copy()


class PinnedControlBasketPopulation(ResidentBasketPopulation):
    """Diagnostic only; no new economic mode or production dispatch."""

    session_type = PinnedControlSession

    def __init__(self, engine, **kwargs):
        super().__init__(engine, **kwargs)
        self.stats['pinned_control_bytes'] = self.session._host_control.nbytes

"""Compile the owner kernels with the requested subnormal handling.

CuPy 14.0.1's cached NVRTC compilation appends -ftz=true even when
--ftz=false is requested. In a mature population, discounted counts in
unvisited contacts really can be smaller than the normal f32 range.
"""
from functools import lru_cache

from scripts.parallel_lab.replay import OPTIONS


def options(cp):
    return (*OPTIONS, f"--gpu-architecture=sm_{cp.cuda.Device().compute_capability}")


def precise(cp, source):
    return _load(cp.cuda.Device().id, source, options(cp))


@lru_cache(maxsize=6)
def _load(device, source, flags):
    import cupy as cp
    from cupy_backends.cuda.libs import nvrtc
    if device != cp.cuda.Device().id:
        raise RuntimeError("Device changed during compilation")
    program = nvrtc.createProgram(source, "private_updates.cu", (), ())
    try:
        try:
            nvrtc.compileProgram(program, flags)
        except Exception as exc:
            raise RuntimeError(nvrtc.getProgramLog(program)) from exc
        module = cp.cuda.function.Module()
        module.load(nvrtc.getCUBIN(program))
        return module
    finally:
        nvrtc.destroyProgram(program)

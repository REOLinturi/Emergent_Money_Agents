"""Exhaust all positive f32 root inputs >= the existing EPS, read-only CUDA."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.power_guard import AwakeGuard


CODE='''
__device__ __noinline__ double diagnostic_original_root(float x) {
    return sqrt(fmax((double)x,(double)1.e-6f));
}
extern "C" __global__ void root_bits(unsigned int first,unsigned int count,unsigned int* failures) {
    unsigned int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count) return;
    unsigned int bits=first+i;
    const float x=__uint_as_float(bits);
    const double original=diagnostic_original_root(x);
    const float trial=__fsqrt_rn(fmaxf(x,1.e-6f));
    if(__float_as_uint((float)original)!=__float_as_uint(trial)) {
        atomicMin(failures,bits);atomicAdd(failures+1,1u);
    }
    if((original>1.) != ((double)x>1.)) atomicAdd(failures+2,1u);
    if(threadIdx.x==0) atomicAdd(failures+3,min((unsigned int)blockDim.x,count-blockIdx.x*blockDim.x));
}
'''


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--chunk',type=int,default=262144)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    if not 1<=args.chunk<=1048576:
        parser.error('chunk must be 1..1048576')
    _worker_setup(8)
    cache=Path(__file__).resolve().parents[1]/'tmp/wave_gpu_cache'
    cache.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault('CUPY_CACHE_DIR',str(cache))
    import cupy as cp
    start_bits=int(np.array([1e-6],np.float32).view(np.uint32)[0])
    end_bits=0x7f800001
    failures=cp.asarray(np.array([0xffffffff,0,0,0],np.uint32))
    kernel=cp.RawKernel(CODE,'root_bits',options=('--fmad=false','--ftz=false','--prec-div=true'))
    kernel.compile()
    peak=0.
    start=time.perf_counter()
    completed=0
    with AwakeGuard():
        for first in range(start_bits,end_bits,args.chunk):
            count=min(args.chunk,end_bits-first)
            begin,end=cp.cuda.Event(),cp.cuda.Event()
            begin.record()
            kernel(((count+255)//256,),(256,),(np.uint32(first),np.uint32(count),failures))
            end.record();end.synchronize()
            duration=cp.cuda.get_elapsed_time(begin,end)/1000.
            peak=max(peak,duration)
            completed+=count
            if duration>.25:
                raise RuntimeError('Numerical probe dispatch exceeded .25 seconds; stop')
        result=cp.asnumpy(failures)
    device=cp.cuda.runtime.getDeviceProperties(cp.cuda.runtime.getDevice())['name']
    report=dict(first_bits=start_bits,last_bits=end_bits-1,tested_patterns=completed,
        device_counted_patterns=int(result[3]),original_root_noinline=True,
        root_cast_mismatches=int(result[1]),gain_predicate_mismatches=int(result[2]),
        first_mismatch_bits=int(result[0]) if result[1] else None,
        seconds=time.perf_counter()-start,peak_dispatch_seconds=peak,chunk=args.chunk,
        gpu_device=device.decode() if isinstance(device,bytes) else device,
        cupy_version=cp.__version__,kernel_sha256=hashlib.sha256(CODE.encode()).hexdigest(),
        scope='numerical f32-input sqrt/cast and >1 equivalence only; not economy or speed acceptance')
    path=Path(args.output);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report),flush=True)
    assert not (result[1] or result[2]),report
    assert int(result[3])==completed,report


if __name__=='__main__':
    main()

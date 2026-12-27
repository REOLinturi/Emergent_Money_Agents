"""Capture actual NVRTC options/PTX without changing compilation or running a kernel."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import re
import uuid

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.basket_gpu_live_bounds_probe import live_bounds_source
from emergent_money.basket_gpu_observation_sum_probe import observation_sum_source
from emergent_money.basket_gpu_session import specialize_session_source
from emergent_money.power_guard import AwakeGuard


def instruction_counts(ptx):
    text=re.sub(r'/\*.*?\*/', '',ptx,flags=re.DOTALL)
    text=re.sub(r'//[^\n]*','',text)
    return dict(sorted(Counter(re.findall(
        r'^\s*(?:@!?%\w+\s+)?([a-z][a-z0-9_.]+)\s+[^;]*;',
        text,flags=re.MULTILINE)).items()))


def capture_compile(nvrtc,compile_kernel,*,source_marker=None):
    """Observer in this process only; delegate unchanged and always restore API."""
    original=nvrtc.compileProgram
    original_create=nvrtc.createProgram if source_marker else None
    captures=[]
    selected_programs=set()
    def observed_create(source,*args,**kwargs):
        program=original_create(source,*args,**kwargs)
        if source_marker in source:selected_programs.add(program)
        return program
    def observed(program,options):
        original(program,options)
        if source_marker is None or program in selected_programs:
            captures.append(dict(options=list(options),ptx=nvrtc.getPTX(program)))
    nvrtc.compileProgram=observed
    if source_marker:nvrtc.createProgram=observed_create
    try:
        compile_kernel()
    finally:
        nvrtc.compileProgram=original
        if source_marker:nvrtc.createProgram=original_create
    if len(captures)!=1:
        raise ValueError('Expected exactly one fresh session compilation')
    return captures[0]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    _worker_setup(8)
    root=Path(__file__).resolve().parents[1]
    source=(root/'src/emergent_money/backend/basket_session_kernel.cu').read_text()
    import cupy as cp
    from cupy_backends.cuda.libs import nvrtc
    props=cp.cuda.runtime.getDeviceProperties(cp.cuda.runtime.getDevice())
    report=dict(status='running',panels=[],gpu={name:props[name] for name in
        ('major','minor','multiProcessorCount')},cupy=cp.__version__,nvrtc=nvrtc.getVersion(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        normal_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        compiler_module_sha256=hashlib.sha256(
            (Path(cp.__file__).parent/'cuda/compiler.py').read_bytes()).hexdigest(),
        scope='READ-ONLY fresh RawKernel compilation with actual NVRTC options and '
            'getPTX capture. No kernel launched, no economic state, no timing/ISA stall '
            'measurement. PTX is virtual code including device helpers, not final SASS; '
            'static counts are not dynamic instruction frequencies or speed bounds.')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    def save():args.output.write_text(json.dumps(report,indent=2),encoding='utf-8')
    save()
    with AwakeGuard():
        for friends in (100,30):
            for name,transform in (('combined',lambda s:observation_sum_source(s,'combined')),
                    ('live_bounds',live_bounds_source)):
                code=specialize_session_source(transform(source),100,friends)
                # A fresh comment defeats CuPy's disk cache; no executable token changes.
                marker='// EM_CODEGEN_AUDIT_'+uuid.uuid4().hex
                compiled_source=code+'\n'+marker+'\n'
                kernel=cp.RawKernel(compiled_source,'basket_session',options=(
                    '--std=c++17','--fmad=false','--ftz=false','--prec-div=true'),
                    enable_cooperative_groups=True)
                log=io.StringIO()
                try:
                    capture=capture_compile(nvrtc,lambda:kernel.compile(log_stream=log),
                        source_marker=marker)
                except Exception as exc:
                    report.update(status='failed',error=f'{type(exc).__name__}: {exc}')
                    save();raise
                ptx=capture.pop('ptx')
                path=args.output.with_name(args.output.stem+f'_{name}_G100_F{friends}.ptx')
                path.write_bytes(ptx)
                counts=instruction_counts(ptx.decode().rstrip('\0'))
                panel=dict(variant=name,goods=100,friends=friends,
                    executable_source_sha256=hashlib.sha256(code.encode()).hexdigest(),
                    audit_source_sha256=hashlib.sha256(compiled_source.encode()).hexdigest(),
                    cache_marker=marker,ptx=str(path.resolve()),
                    ptx_sha256=hashlib.sha256(ptx).hexdigest(),
                    kernel_attributes=kernel.attributes,nvrtc_options=capture['options'],
                    compiler_log=log.getvalue(),static_module_instruction_counts=counts,
                    explicit_fp64_divide_sqrt_counts={key:value for key,value in counts.items()
                        if key.startswith(('div.','sqrt.')) and key.endswith('.f64')},
                    explicit_ftz_opcodes={key:value for key,value in counts.items() if '.ftz.' in key})
                report['panels'].append(panel);save()
                print(json.dumps({key:panel[key] for key in ('variant','goods','friends',
                    'executable_source_sha256','explicit_fp64_divide_sqrt_counts')}),flush=True)
    report['status']='complete';save()


if __name__=='__main__':main()

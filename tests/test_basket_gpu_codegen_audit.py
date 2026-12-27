from pathlib import Path

import pytest


def module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    import audit_basket_gpu_codegen
    return audit_basket_gpu_codegen


def test_static_counter_ignores_directives_labels_and_comments(monkeypatch):
    audit=module(monkeypatch)
    text='''// div.rn.f64 %d, %e, %f;
 .version 8.9
 .entry basket_session()
 {
 label:
  div.rn.f64 %d, %e, %f;
  @%p1 bra label;
  @!%p2 sqrt.rn.f64 %a, %b;
  /* mul.rn.f64 %a, %b, %c; */
  add.rn.ftz.f32 %a, %b, %c;
  ret;
 }
'''
    # No-operand ret is deliberately outside this arithmetic-oriented parser.
    assert audit.instruction_counts(text)=={'add.rn.ftz.f32':1,'bra':1,
        'div.rn.f64':1,'sqrt.rn.f64':1}


def test_compile_observer_delegates_unchanged_and_restores_on_success(monkeypatch):
    audit=module(monkeypatch)
    calls=[]
    class NVRTC:
        def compileProgram(self,p,options):calls.append((p,options))
        def getPTX(self,p):assert p==7;return b'.version 8.9'
    api=NVRTC();original=api.compileProgram
    options=('--fmad=false','--ftz=false')
    captured=audit.capture_compile(api,lambda:api.compileProgram(7,options))
    assert calls==[(7,options)] and captured==dict(options=list(options),ptx=b'.version 8.9')
    assert api.compileProgram==original


def test_compile_observer_restores_on_failure_and_rejects_cache_hit(monkeypatch):
    audit=module(monkeypatch)
    class NVRTC:
        def compileProgram(self,p,options):raise RuntimeError('compile failure')
    api=NVRTC();original=api.compileProgram
    with pytest.raises(RuntimeError,match='compile failure'):
        audit.capture_compile(api,lambda:api.compileProgram(1,()))
    assert api.compileProgram==original
    with pytest.raises(ValueError,match='fresh'):
        audit.capture_compile(api,lambda:None)
    assert api.compileProgram==original


def test_compile_observer_filters_cupy_preprocessing_programs(monkeypatch):
    audit=module(monkeypatch)
    created=[];compiled=[]
    class NVRTC:
        def createProgram(self,source,name,headers,include_names):
            created.append(source);return len(created)
        def compileProgram(self,p,options):compiled.append((p,options))
        def getPTX(self,p):assert p==2;return b'PTX'
    api=NVRTC();original=api.compileProgram;original_create=api.createProgram
    def compile_all():
        for source in ('', '// unique marker\n kernel'):
            program=api.createProgram(source,'kern.cu',(),())
            api.compileProgram(program,('--fmad=false',))
    result=audit.capture_compile(api,compile_all,source_marker='// unique marker')
    assert len(compiled)==2 and result['ptx']==b'PTX'
    assert api.compileProgram==original and api.createProgram==original_create
    def failed_compile(p,options):
        if p==4:raise RuntimeError('marked compile failure')
    api.compileProgram=failed_compile
    with pytest.raises(RuntimeError,match='marked compile failure'):
        audit.capture_compile(api,compile_all,source_marker='// unique marker')
    assert api.compileProgram==failed_compile and api.createProgram==original_create

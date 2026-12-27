"""Count actual observation-sum guards in both sessions; NOT a speed benchmark."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.basket_gpu_actor_graph_probe import ActorGraphBasketPopulation
from emergent_money.basket_gpu_observation_sum_probe import SUM_GUARD_HELPERS
from emergent_money.basket_gpu_session import specialize_session_source
from emergent_money.legacy_cycle_native import _load_native_search_module
from emergent_money.long_run import load_checkpoint
from emergent_money.power_guard import AwakeGuard
from benchmark_basket_gpu_actor_graph import clone, compare


COUNT_NAMES = ('rows','both_exact','sold_exact','tce_exact',
               'sold_invalid','tce_invalid','sold_wide','tce_wide')
HISTOGRAM_BINS = 279  # spans 0..276, empty 277, invalid 278


def sum_audit_source(source):
    def edit(old,new):
        nonlocal source
        if source.count(old)!=1:
            raise ValueError('Unexpected observation-sum audit source anchor')
        source=source.replace(old,new)
    edit('struct Local {',SUM_GUARD_HELPERS+'\nstruct Local {')
    edit('    int G, F, history;','    int G, F, history; unsigned long long* audit;')
    edit('observations,observation_valid,G,F,history};',
         'observations,observation_valid,G,F,history,(unsigned long long*)(trace+(long long)max_attempts*10)};')
    edit('                    int known=0,accepting=0;double volume=0.,tce=0.;',
         '                    int known=0,accepting=0;double volume=0.,tce=0.;\n'
         '                    ObservationRange vr=empty_observation_range(),tr=empty_observation_range();')
    edit('                        ++known;double v=observed_sold[f];volume+=v;\n'
         '                        if(v>0.) {++accepting;tce+=observed_tce[f];}',
         '                        ++known;double v=observed_sold[f];volume+=v;include_observation(vr,v);\n'
         '                        if(v>0.) {++accepting;tce+=observed_tce[f];include_observation(tr,observed_tce[f]);}')
    edit('                    observations[4*need]=known;observations[4*need+1]=accepting;',
         '                    bool ve=exact_observation_range(vr,F),te=exact_observation_range(tr,F);\n'
         '                    unsigned long long *counts=s.audit+(deal==2?0:8);\n'
         '                    atomicAdd(counts,1ULL);\n'
         '                    if(ve && te) atomicAdd(counts+1,1ULL);\n'
         '                    if(ve) atomicAdd(counts+2,1ULL);if(te) atomicAdd(counts+3,1ULL);\n'
         '                    if(vr.invalid) atomicAdd(counts+4,1ULL);if(tr.invalid) atomicAdd(counts+5,1ULL);\n'
         '                    if(!ve && !vr.invalid) atomicAdd(counts+6,1ULL);\n'
         '                    if(!te && !tr.invalid) atomicAdd(counts+7,1ULL);\n'
         '                    int vh=vr.invalid?278:(vr.minimum==999?277:vr.maximum-vr.minimum);\n'
         '                    int th=tr.invalid?278:(tr.minimum==999?277:tr.maximum-tr.minimum);\n'
         '                    unsigned long long *hist=s.audit+16+(deal==2?0:558);\n'
         '                    atomicAdd(hist+vh,1ULL);atomicAdd(hist+279+th,1ULL);\n'
         '                    observations[4*need]=known;observations[4*need+1]=accepting;')
    return source


class ObservationAuditPopulation(ActorGraphBasketPopulation):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        path=Path(__file__).resolve().parents[1]/'src/emergent_money/backend/basket_session_kernel.cu'
        code=specialize_session_source(sum_audit_source(path.read_text(encoding='utf-8')),self.goods,self.friends)
        self.experimental_session_sha256=hashlib.sha256(code.encode()).hexdigest()
        slots=16+4*HISTOGRAM_BINS
        with self.stream:
            self.session.kernel=self.cp.RawKernel(code,'basket_session',
                options=('--std=c++17','--fmad=false','--ftz=false','--prec-div=true'),
                enable_cooperative_groups=True)
            self.session.scratch['trace']=self.cp.zeros(
                (self.session._attempt_capacity+(slots+9)//10,10),self.cp.float64)
            first=self.max_attempts*10
            self.counts=self.session.scratch['trace'].reshape(-1)[first:first+slots].view(self.cp.uint64)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',action='append',required=True)
    parser.add_argument('--actors',type=int,default=512)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.actors<=0:parser.error('Positive actor count required')
    _worker_setup(8)
    native=_load_native_search_module()
    report=dict(status='running',panels=[],rayon_workers=8,
        native_sha256=hashlib.sha256(native_binary_path().read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        guard_source_sha256=hashlib.sha256(SUM_GUARD_HELPERS.encode()).hexdigest(),
        scope='Normal-reset ordered actor prefixes; all configured goods/direct contacts; '
              'read-only atomic guard/histogram counts. Instrumented seconds include observer '
              'overhead, NOT a speed benchmark, complete cycle or macro qualification.')
    def save():
        args.output.parent.mkdir(parents=True,exist_ok=True)
        tmp=args.output.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(report,indent=2),encoding='utf-8');tmp.replace(args.output)
    save()
    with AwakeGuard():
        try:
            for path in args.checkpoint:
                source=load_checkpoint(path)
                assert source.config.active_acquaintances==source.config.acquaintances
                count=min(args.actors,source.config.population)
                events=[(a,p) for a in range(count) for p in range(5)]
                oracle=clone(source,reset=True)
                native.run_basket_agent_events(oracle,events,score_lookahead=1,
                    target_cache=True,score_precision=32,packed_scores=True)
                owner=ObservationAuditPopulation(clone(source,reset=True),actor_batch=8)
                owner.run_actor_events(events[:5]);cp=owner.cp
                owner.close_graphs();del owner;gc.collect();cp.get_default_memory_pool().free_all_blocks()
                owner=ObservationAuditPopulation(clone(source,reset=True),actor_batch=8)
                try:
                    owner.stream.synchronize();start=time.perf_counter()
                    owner.run_actor_events(events);elapsed=time.perf_counter()-start
                    compare(owner.export_engine(),oracle)
                    with owner.stream:counts=cp.asnumpy(owner.counts).tolist()
                    panel=dict(checkpoint=str(Path(path).resolve()),cycle=source.cycle,
                        effective_config=asdict(source.config),actors=count,
                        instrumented_seconds=elapsed,proposed=oracle._proposed_trade_count,
                        accepted=oracle._accepted_trade_count,exact_all_arrays_counters_scalars_history=True,
                        session_sha256=owner.experimental_session_sha256)
                    for i,name in enumerate(('consumption','surplus')):
                        offset=16+i*2*HISTOGRAM_BINS
                        panel[name]=dict(counts=dict(zip(COUNT_NAMES,counts[i*8:(i+1)*8])),
                            sold_span_histogram=counts[offset:offset+HISTOGRAM_BINS],
                            tce_span_histogram=counts[offset+HISTOGRAM_BINS:offset+2*HISTOGRAM_BINS])
                    report['panels'].append(panel);save()
                    print(json.dumps({k:v for k,v in panel.items() if k not in ('effective_config','consumption','surplus')} |
                        {name:panel[name]['counts'] for name in ('consumption','surplus')}),flush=True)
                finally:
                    owner.close_graphs();del owner,oracle;gc.collect();cp.get_default_memory_pool().free_all_blocks()
            report['status']='complete'
        except BaseException as error:
            report.update(status='failed',failure=repr(error));save();raise
    save()


if __name__=='__main__':main()

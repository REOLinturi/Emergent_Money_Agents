"""Count certified omitted rows independently of uninstrumented timing."""
import argparse
import hashlib
import json
from pathlib import Path

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.basket_gpu_frontier_certificate_probe import FrontierCertificateAuditPopulation
from emergent_money.basket_gpu_empty_consumption_probe import (EmptyConsumptionAuditPopulation,
    FusedEmptyConsumptionAuditPopulation,ScreenedConsumptionAuditPopulation)
from emergent_money.legacy_cycle_native import _load_native_search_module
from emergent_money.long_run import load_checkpoint
from emergent_money.power_guard import AwakeGuard
from benchmark_basket_gpu_actor_graph import clone,compare


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',action='append',required=True)
    parser.add_argument('--actors',type=int,default=512)
    parser.add_argument('--empty-consumption',action='store_true')
    parser.add_argument('--consumption-guard',choices=['separate','fused'],default='separate')
    parser.add_argument('--consumption-scope',choices=['rows','rows-and-offers'],default='rows')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.actors<=0:parser.error('Positive actor count required')
    if args.consumption_scope!='rows' and (not args.empty_consumption or args.consumption_guard!='fused'):
        parser.error('Offer screening requires fused empty-consumption trial')
    _worker_setup(8)
    native=_load_native_search_module()
    report=dict(status='running',panels=[],empty_consumption=args.empty_consumption,
        consumption_guard=args.consumption_guard if args.empty_consumption else None,
        consumption_scope=args.consumption_scope if args.empty_consumption else None,
        scope='Read-only integer counters in a separate build. '
        'Loop slots count the ORIGINAL unsorted enumeration lengths, not arithmetic operations. '
        'Skipped slots are certified irrelevant to the minimum, not excluded economic options. '
        'No performance estimate from instrumented times.')
    def save():
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,indent=2),encoding='utf-8')
    with AwakeGuard():
        try:
            for path in args.checkpoint:
                source=load_checkpoint(path)
                assert source.config.active_acquaintances==source.config.acquaintances
                events=[(a,p) for a in range(min(args.actors,source.config.population)) for p in range(5)]
                oracle=clone(source,reset=True)
                native.run_basket_agent_events(oracle,events,score_lookahead=1,
                    target_cache=True,score_precision=32,packed_scores=True)
                cls=(FusedEmptyConsumptionAuditPopulation if args.consumption_guard=='fused' else EmptyConsumptionAuditPopulation) if args.empty_consumption else FrontierCertificateAuditPopulation
                if args.consumption_scope=='rows-and-offers':cls=ScreenedConsumptionAuditPopulation
                owner=cls(clone(source,reset=True),actor_batch=8)
                try:
                    owner.run_actor_events(events)
                    compare(owner.export_engine(),oracle)
                    panel=dict(checkpoint=str(Path(path).resolve()),cycle=source.cycle,
                        population=source.config.population,goods=source.config.goods,
                        friends=source.config.acquaintances,actors=len(events)//5,
                        experimental_session_sha256=owner.experimental_session_sha256,
                        exact_all_arrays_counters_scalars_history=True)
                    if args.empty_consumption:
                        with owner.stream:counts=owner.cp.asnumpy(owner._actor_graph.consumption_counts).tolist()
                        rows,skipped,unsafe=counts[:3]
                        assert skipped+unsafe<=rows
                        panel.update(consumption_rows=rows,certified_empty_rows=skipped,
                            unsafe_quote_fallback_rows=unsafe,skipped_fraction_of_consumer_score_rows=skipped/rows if rows else 0.,
                            scope='Frozen score rows omitted only for sub-unit consumption NEED with bounded finite quotes. '
                                'Surplus rows all scored. Raw slot counts include self-good/preexisting invalid slots; '
                                'not a count of floating-point operations.',
                            score_sha256=owner._actor_graph.source_hashes['empty_consumption_scores'])
                        if len(counts)==5:
                            slots,omitted=counts[3:]
                            assert omitted<=slots
                            panel.update(consumption_key_slots=slots,certified_omitted_key_slots=omitted,
                                skipped_fraction_of_consumer_key_slots=omitted/slots if slots else 0.)
                    else:
                        with owner.stream:counts=owner.cp.asnumpy(owner.frontier_counts).tolist()
                        rows,positive,hits,slots,skipped=counts
                        assert hits<=positive<=rows and skipped<=slots
                        panel.update(dirty_rows=rows,positive_need_rows=positive,certified_rows=hits,
                            original_enumeration_slots=slots,certified_skipped_slots=skipped,
                            certified_fraction_of_positive_rows=hits/positive if positive else 0.,
                            skipped_fraction_of_original_slots=skipped/slots if slots else 0.)
                    report['panels'].append(panel);print(json.dumps(panel),flush=True);save()
                finally:
                    owner.stream.synchronize()
                    owner.close_graphs()
            report['status']='complete'
        except BaseException as error:
            report.update(status='failed',failure=repr(error));save();raise
    report['script_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    save()


if __name__=='__main__':main()

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import available_backend_names
from .artifact_analysis import summarize_run_artifact
from .config import CONSUMPTION_RULES, PROPOSAL_RULES, SURPLUS_RULES, SimulationConfig
from .dashboard import serve_dashboard
from .drift_compare import run_hybrid_consumption_comparison, run_hybrid_consumption_frontier_sweep
from .native_behavior_compare import run_native_behavior_comparison
from .native_cycle_compare import run_native_cycle_comparison
from .native_exchange_stage_compare import run_native_exchange_stage_comparison
from .native_exchange_stage_trace_compare import run_native_exchange_stage_trace_comparison
from .native_post_period_compare import run_native_post_period_comparison
from .native_search_compare import run_native_search_comparison
from .native_stage_math_trace_compare import run_native_stage_math_trace_comparison
from .long_run import run_long_simulation
from .service import SimulationService


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the Emergent Money scaffold")
    parser.add_argument("--backend", default="numpy", choices=available_backend_names())
    parser.add_argument("--cycles", type=int, default=3)
    parser.add_argument("--population", type=int, default=256)
    parser.add_argument("--goods", type=int, default=12)
    parser.add_argument("--acquaintances", type=int, default=24)
    parser.add_argument("--active-acquaintances", type=int, default=8)
    parser.add_argument("--demand-candidates", type=int, default=4)
    parser.add_argument("--supply-candidates", type=int, default=4)
    parser.add_argument("--base-good-id-offset", type=int, default=0)
    parser.add_argument("--base-good-id-stride", type=int, default=1)
    parser.add_argument("--cuda-friend-block", type=int, default=12)
    parser.add_argument("--cuda-goods-block", type=int, default=25)
    parser.add_argument("--experimental-hybrid-batches", type=int, default=0)
    parser.add_argument("--experimental-hybrid-frontier-size", type=int, default=0)
    parser.add_argument("--experimental-hybrid-seed-stride", type=int, default=9973)
    parser.add_argument("--experimental-hybrid-consumption", action="store_true")
    parser.add_argument("--experimental-hybrid-surplus", action="store_true")
    parser.add_argument("--experimental-hybrid-allow-frontier-partners", action="store_true")
    parser.add_argument("--experimental-hybrid-preserve-proposer-order", action="store_true")
    parser.add_argument("--experimental-hybrid-rolling-frontier", action="store_true")
    parser.add_argument(
        "--experimental-parallel-phenomenon-exchange",
        action="store_true",
        help="Deprecated wave-based phenomenon path; use --experimental-session-clearing-phenomenon-exchange for new realism-path runs.",
    )
    parser.add_argument(
        "--experimental-session-clearing-phenomenon-exchange",
        action="store_true",
        help="Preferred non-exact phenomenon path: local agents run revalidated barter sessions over known acquaintances.",
    )
    parser.add_argument("--experimental-native-stage-math", action="store_true")
    parser.add_argument(
        "--native-basket-search", choices=("auto", "reference", "optimized"),
        help="Computation only: qualified exact basket acceleration, or explicit reference rollback. Applies on resume too.",
    )
    parser.add_argument(
        "--experimental-disable-native-cycle-bridge",
        action="store_true",
        help=(
            "Diagnostic only: keep native stage/search helpers available, but force the Python "
            "agent loop instead of the full Rust cycle entrypoint."
        ),
    )
    parser.add_argument("--experimental-native-exchange-stage", action="store_true")
    parser.add_argument("--experimental-agent-basket-planning", action="store_true")
    parser.add_argument("--experimental-local-liquidity-stock-bias", type=float, default=0.0)
    parser.add_argument("--experimental-local-liquidity-min-sales", type=float, default=2.0)
    parser.add_argument(
        "--experimental-aspirational-stock-target",
        type=float,
        default=0.0,
        help=(
            "Phenomenon-path surplus heuristic: let agents trade surplus goods for missing own-consumption "
            "buffer up to this multiple of current need; 0 disables it."
        ),
    )
    parser.add_argument(
        "--experimental-exchange-media-reserve-bias",
        type=float,
        default=0.0,
        help=(
            "Phenomenon-path surplus heuristic: raise stock targets for goods that the active "
            "agent locally observes as useful exchange media; 0 disables it."
        ),
    )
    parser.add_argument("--experimental-exchange-media-reserve-min-acceptance", type=float, default=0.01)
    parser.add_argument("--experimental-exchange-media-reserve-bootstrap-floor", type=float, default=1.0)
    parser.add_argument(
        "--experimental-storage-class-mode",
        default="none",
        choices=("none", "mod3", "rare-good"),
        help=(
            "Phenomenon-path experiment: vary product storability classes. 'mod3' assigns "
            "classes by internal good_id %% 3; 'rare-good' makes the lowest-demand quartile "
            "well storable and leaves other goods medium. Class 0 is poorly storable, "
            "1 medium, 2 well storable."
        ),
    )
    parser.add_argument("--experimental-storage-poor-spoilage-multiplier", type=float, default=2.0)
    parser.add_argument("--experimental-storage-medium-spoilage-multiplier", type=float, default=1.0)
    parser.add_argument("--experimental-storage-good-spoilage-multiplier", type=float, default=0.25)
    parser.add_argument("--experimental-storage-poor-target-multiplier", type=float, default=0.5)
    parser.add_argument("--experimental-storage-medium-target-multiplier", type=float, default=1.0)
    parser.add_argument("--experimental-storage-good-target-multiplier", type=float, default=2.0)
    parser.add_argument(
        "--experimental-standardization-mode",
        default="none",
        choices=("none", "rare", "common", "rare-gradient", "common-gradient", "random"),
        help=(
            "Phenomenon-path experiment: reduce verification friction for selected goods without "
            "giving agents global market information. 'rare' targets the lowest-demand quartile; "
            "'common' targets the highest-demand quartile."
        ),
    )
    parser.add_argument(
        "--experimental-standardization-strength",
        type=float,
        default=0.0,
        help="0..1 friction-relief strength for --experimental-standardization-mode; 0 disables it.",
    )
    parser.add_argument(
        "--experimental-standardization-random-seed",
        type=int,
        default=0,
        help="Additional seed offset for the random standardization control mode.",
    )
    parser.add_argument(
        "--experimental-transparency-learning-mode",
        default="legacy-volume",
        choices=("legacy-volume", "recent-count"),
        help=(
            "Transparency learning rule. 'legacy-volume' preserves the current base-need/volume "
            "calibration; 'recent-count' uses decayed transaction counts so high transparency "
            "requires repeated recent trades and is not increased by trade size."
        ),
    )
    parser.add_argument(
        "--experimental-endogenous-standardization-strength",
        type=float,
        default=0.0,
        help=(
            "0..1 local transparency boost from a direct friend's own recent product experience "
            "and seller-breadth reputation; 0 disables it."
        ),
    )
    parser.add_argument(
        "--experimental-endogenous-standardization-need-power",
        type=float,
        default=0.5,
        help=(
            "Need-normalization exponent for endogenous standardization evidence. Higher values "
            "require more repeated observations for high-direct-need goods."
        ),
    )
    parser.add_argument(
        "--experimental-session-replan-passes",
        type=int,
        default=1,
        help=(
            "Phenomenon session path: number of local re-planning passes per agent encounter. "
            "1 preserves the original fast session-clearing behavior."
        ),
    )
    parser.add_argument(
        "--experimental-session-replan-after-trade",
        action="store_true",
        help=(
            "Phenomenon session path: re-plan the local opportunity list after every committed "
            "barter decision inside Rust."
        ),
    )
    parser.add_argument(
        "--tce-f64",
        action="store_true",
        help="Native after-trade basket: accumulate both transfer losses and value them in float64.",
    )
    parser.add_argument(
        "--experimental-stock-f64",
        action="store_true",
        help="Native after-trade basket: use float64 physical stock and reject unbookable transfers.",
    )
    parser.add_argument(
        "--experimental-no-roundtrip",
        action="store_true",
        help="Native after-trade basket: prevent an unchanged same-peer reverse inventory swap.",
    )
    parser.add_argument(
        "--experimental-inventory-bid-limit",
        action="store_true",
        help="Native basket: cap the actor's inventory bids at own asks, not consumption bids (float64 stock).",
    )
    parser.add_argument(
        "--experimental-personal-prices",
        action="store_true",
        help="Inventory-bid basket: measure pricing flows between each agent's own turns.",
    )
    parser.add_argument(
        "--experimental-retail-price-window", type=int, choices=(1, 4), default=1,
        help="Weight each of the last four personal periods equally when raising a retailer's ask.",
    )
    parser.add_argument(
        "--experimental-price-gross-outflow", action="store_true",
        help="Observe both agents' own gross stock debits for private price decisions only.",
    )
    parser.add_argument(
        "--experimental-complete-price-observations", action="store_true",
        help="Keep a private unit value for every settled trade, including gains rounded to one.",
    )
    parser.add_argument(
        "--experimental-retail-hold-bid", action="store_true",
        help="Do not raise a continuing retailer's bid while accumulating stock above own needs.",
    )
    parser.add_argument(
        "--experimental-consumption-rule", choices=CONSUMPTION_RULES, default="proportional",
        help="Keep sub-lot demand; baseline also prioritizes essential own production in a shortage.",
    )
    parser.add_argument(
        "--experimental-surplus-rule", choices=SURPLUS_RULES, default="legacy",
        help="Private affordability of the next basket. Proposal variants require baseline consumption.",
    )
    parser.add_argument(
        "--experimental-producer-deliveries", action="store_true",
        help="Separate net deliveries for producer pricing from gross retail shelf turnover.",
    )
    parser.add_argument(
        "--experimental-retail-step", action="store_true",
        help="Limit learned retail ask increases to one ordinary price hike per personal period.",
    )
    parser.add_argument(
        "--experimental-retail-replacement-floor", action="store_true",
        help="Allow a retailer's own recent inventory purchases to lower the surplus price floor.",
    )
    parser.add_argument(
        "--experimental-retail-floor-in-scarcity", action="store_true",
        help="Keep using observed replacement costs when retail stocks fall to own need or below.",
    )
    parser.add_argument(
        "--experimental-liquidity-single-inflow", action="store_true",
        help="Count inventory receipts once in the local liquidity buffer, as part of purchases.",
    )
    parser.add_argument(
        "--experimental-trade-memory",
        action="store_true",
        help="Native basket: compare same-peer repurchases to local net terms (implies float64 stock).",
    )
    parser.add_argument(
        "--experimental-session-disable-replan-cache",
        action="store_true",
        help=(
            "Diagnostic only: with --experimental-session-replan-after-trade, force a full local "
            "basket rebuild after each accepted trade instead of using the Rust replan cache."
        ),
    )
    parser.add_argument(
        "--experimental-session-disable-offer-prefilter",
        action="store_true",
        help=(
            "Diagnostic only: score all offer goods in the local basket search instead of "
            "pre-filtering goods by the proposer's current surplus stock."
        ),
    )
    parser.add_argument(
        "--experimental-session-pairwise-offer-exhaustion",
        action="store_true",
        help=(
            "Retained for backwards-compatible scripts. This pairwise behavior is now the default: "
            "when an offer good is exhausted, forbid only the active need/offer pair instead of "
            "banning that offer good for every need in the current basket."
        ),
    )
    parser.add_argument(
        "--experimental-session-global-offer-exhaustion",
        action="store_true",
        help=(
            "Diagnostic only: restore the rejected optimization that bans an exhausted offer good "
            "for every need in the current basket. This is known to weaken the 3000/100/100 "
            "per-agent basket dynamics."
        ),
    )
    parser.add_argument(
        "--experimental-session-candidate-depth",
        type=int,
        default=1,
        help=(
            "Phenomenon session path: keep this many locally ranked alternatives per need-good "
            "in the one-agent basket shopping list. 1 preserves current behavior."
        ),
    )
    parser.add_argument("--seed", type=int, default=2009)
    parser.add_argument("--initial-transparency", type=float, default=0.70)
    parser.add_argument("--talent-probability", type=float, default=0.20)
    parser.add_argument("--use-value-price-floor-fraction", type=float, default=1.0)
    parser.add_argument(
        "--lifestyle-promotion-threshold",
        type=float,
        default=1.05,
        help=(
            "Stock-level threshold required before applying the small living-standard increase. "
            "Default 1.05 preserves the legacy small-needs behavior."
        ),
    )
    parser.add_argument("--dashboard", action="store_true")
    parser.add_argument("--dashboard-run-dir")
    parser.add_argument("--summarize-run-dir")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8050)
    parser.add_argument("--batch-cycles", type=int, default=1)
    parser.add_argument("--analysis", action="store_true")
    parser.add_argument("--compare-hybrid-consumption", action="store_true")
    parser.add_argument("--compare-native-search", action="store_true")
    parser.add_argument("--compare-native-cycle", action="store_true")
    parser.add_argument("--compare-native-behavior", action="store_true")
    parser.add_argument("--compare-native-exchange-stage", action="store_true")
    parser.add_argument("--compare-native-exchange-trace", action="store_true")
    parser.add_argument("--compare-native-post-period", action="store_true")
    parser.add_argument("--compare-native-stage-math-trace", action="store_true")
    parser.add_argument("--compare-seeds", nargs='+', type=int)
    parser.add_argument("--compare-frontier-sizes", nargs='+', type=int)
    parser.add_argument("--compare-native-sample-limit", type=int, default=256)
    parser.add_argument("--compare-native-benchmark-iterations", type=int, default=10)
    parser.add_argument("--compare-max-seconds", type=float)
    parser.add_argument("--compare-output")
    parser.add_argument("--checkpoint-dir")
    parser.add_argument("--resume-from")
    parser.add_argument("--checkpoint-every", type=int, default=50)
    parser.add_argument("--sample-every", type=int, default=10)
    parser.add_argument("--uncompressed-checkpoint", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.resume_from and (args.experimental_producer_deliveries or args.experimental_liquidity_single_inflow
                             or args.experimental_complete_price_observations or args.experimental_surplus_rule != "legacy"
                             or args.experimental_consumption_rule != "proportional" or args.experimental_retail_hold_bid
                             or args.experimental_retail_floor_in_scarcity
                             or args.experimental_price_gross_outflow or args.experimental_retail_step
                             or args.experimental_retail_replacement_floor
                             or args.experimental_retail_price_window != 1 or args.experimental_personal_prices
                             or args.experimental_stock_f64 or args.experimental_no_roundtrip
                             or args.experimental_trade_memory or args.experimental_inventory_bid_limit or args.tce_f64):
        parser.error("Resume restores stock settings and TCE precision from the checkpoint. Omit these flags.")
    if args.experimental_personal_prices and not args.experimental_inventory_bid_limit:
        parser.error("Personal prices require --experimental-inventory-bid-limit.")
    if args.experimental_retail_price_window != 1 and not args.experimental_personal_prices:
        parser.error("Retail price averaging requires --experimental-personal-prices.")
    if args.experimental_retail_hold_bid and (not args.experimental_price_gross_outflow
            or not args.experimental_complete_price_observations or args.experimental_retail_replacement_floor):
        parser.error("Bid hold requires complete gross observations and the ordinary use-value floor.")
    if args.experimental_consumption_rule != "proportional" and not args.experimental_complete_price_observations:
        parser.error("Consumption trial requires --experimental-complete-price-observations.")
    if args.experimental_surplus_rule in PROPOSAL_RULES and args.experimental_consumption_rule != "baseline":
        parser.error("A small-basket proposal requires --experimental-consumption-rule baseline.")
    if args.experimental_surplus_rule in ("passive","bounded") and args.experimental_retail_replacement_floor:
        parser.error("Run passive and replacement floor diagnostics separately.")
    if args.experimental_surplus_rule != "legacy" and not args.experimental_complete_price_observations:
        parser.error("Surplus experiments require --experimental-complete-price-observations.")
    if args.experimental_surplus_rule in ("passive","bounded") and not args.experimental_price_gross_outflow:
        parser.error("Passive sales history requires --experimental-price-gross-outflow.")
    if args.experimental_complete_price_observations and not args.experimental_personal_prices:
        parser.error("Complete price observations require --experimental-personal-prices.")
    if args.experimental_producer_deliveries and not args.experimental_price_gross_outflow:
        parser.error("Producer delivery test requires --experimental-price-gross-outflow.")
    if args.experimental_price_gross_outflow and not args.experimental_personal_prices:
        parser.error("Gross outflow requires --experimental-personal-prices.")
    if args.experimental_retail_replacement_floor and not args.experimental_personal_prices:
        parser.error("Retail replacement floor requires --experimental-personal-prices.")
    if args.experimental_retail_floor_in_scarcity and not args.experimental_retail_replacement_floor:
        parser.error("Scarcity test requires --experimental-retail-replacement-floor.")
    if args.experimental_liquidity_single_inflow and (not args.experimental_personal_prices
            or args.experimental_local_liquidity_stock_bias <= 0 or args.experimental_exchange_media_reserve_bias != 0):
        parser.error("Single inflow requires personal prices and only the local liquidity buffer.")
    if args.experimental_retail_step and (not args.experimental_personal_prices
                                         or args.experimental_retail_price_window != 1):
        parser.error("Retail step requires --experimental-personal-prices and a window of 1.")
    if args.experimental_trade_memory and args.experimental_no_roundtrip:
        parser.error("Choose either trade memory or the no-roundtrip guard, not both.")
    if args.experimental_inventory_bid_limit and (args.experimental_trade_memory or args.experimental_no_roundtrip):
        parser.error("Run the inventory bid limit without trade memory or the no-roundtrip guard.")
    previous = os.environ.get('EM_NATIVE_BASKET_SEARCH')
    try:
        if args.native_basket_search is not None:
            os.environ['EM_NATIVE_BASKET_SEARCH'] = args.native_basket_search
        return _run_args(args)
    finally:
        if previous is None:
            os.environ.pop('EM_NATIVE_BASKET_SEARCH', None)
        else:
            os.environ['EM_NATIVE_BASKET_SEARCH'] = previous


def _run_args(args) -> int:
    config = SimulationConfig(
        population=args.population,
        goods=args.goods,
        acquaintances=args.acquaintances,
        active_acquaintances=args.active_acquaintances,
        demand_candidates=args.demand_candidates,
        supply_candidates=args.supply_candidates,
        base_good_id_offset=args.base_good_id_offset,
        base_good_id_stride=args.base_good_id_stride,
        cuda_friend_block=args.cuda_friend_block,
        cuda_goods_block=args.cuda_goods_block,
        experimental_hybrid_batches=args.experimental_hybrid_batches,
        experimental_hybrid_frontier_size=args.experimental_hybrid_frontier_size,
        experimental_hybrid_seed_stride=args.experimental_hybrid_seed_stride,
        experimental_hybrid_consumption_stage=args.experimental_hybrid_consumption,
        experimental_hybrid_surplus_stage=args.experimental_hybrid_surplus,
        experimental_hybrid_block_frontier_partners=not args.experimental_hybrid_allow_frontier_partners,
        experimental_hybrid_preserve_proposer_order=args.experimental_hybrid_preserve_proposer_order,
        experimental_hybrid_rolling_frontier=args.experimental_hybrid_rolling_frontier,
        experimental_parallel_phenomenon_exchange=args.experimental_parallel_phenomenon_exchange,
        experimental_session_clearing_phenomenon_exchange=args.experimental_session_clearing_phenomenon_exchange,
        experimental_native_stage_math=args.experimental_native_stage_math,
        experimental_disable_native_cycle_bridge=args.experimental_disable_native_cycle_bridge,
        experimental_native_exchange_stage=args.experimental_native_exchange_stage,
        experimental_agent_basket_planning=args.experimental_agent_basket_planning,
        experimental_local_liquidity_stock_bias=args.experimental_local_liquidity_stock_bias,
        experimental_local_liquidity_min_sales=args.experimental_local_liquidity_min_sales,
        experimental_aspirational_stock_target=args.experimental_aspirational_stock_target,
        experimental_exchange_media_reserve_bias=args.experimental_exchange_media_reserve_bias,
        experimental_exchange_media_reserve_min_acceptance=args.experimental_exchange_media_reserve_min_acceptance,
        experimental_exchange_media_reserve_bootstrap_floor=args.experimental_exchange_media_reserve_bootstrap_floor,
        experimental_storage_class_mode=args.experimental_storage_class_mode,
        experimental_poor_storage_spoilage_multiplier=args.experimental_storage_poor_spoilage_multiplier,
        experimental_medium_storage_spoilage_multiplier=args.experimental_storage_medium_spoilage_multiplier,
        experimental_good_storage_spoilage_multiplier=args.experimental_storage_good_spoilage_multiplier,
        experimental_poor_storage_target_multiplier=args.experimental_storage_poor_target_multiplier,
        experimental_medium_storage_target_multiplier=args.experimental_storage_medium_target_multiplier,
        experimental_good_storage_target_multiplier=args.experimental_storage_good_target_multiplier,
        experimental_standardization_mode=args.experimental_standardization_mode,
        experimental_standardization_strength=args.experimental_standardization_strength,
        experimental_standardization_random_seed=args.experimental_standardization_random_seed,
        experimental_transparency_learning_mode=args.experimental_transparency_learning_mode,
        experimental_endogenous_standardization_strength=args.experimental_endogenous_standardization_strength,
        experimental_endogenous_standardization_need_power=args.experimental_endogenous_standardization_need_power,
        experimental_session_replan_passes=args.experimental_session_replan_passes,
        experimental_session_replan_after_trade=args.experimental_session_replan_after_trade,
        experimental_stock_f64=(args.experimental_stock_f64 or args.experimental_trade_memory
                                or args.experimental_inventory_bid_limit),
        experimental_inventory_bid_limit=args.experimental_inventory_bid_limit,
        experimental_personal_prices=args.experimental_personal_prices,
        experimental_retail_price_window=args.experimental_retail_price_window,
        experimental_retail_replacement_floor=args.experimental_retail_replacement_floor,
        experimental_retail_floor_in_scarcity=args.experimental_retail_floor_in_scarcity,
        experimental_liquidity_single_inflow=args.experimental_liquidity_single_inflow,
        experimental_retail_step=args.experimental_retail_step,
        experimental_price_gross_outflow=args.experimental_price_gross_outflow,
        experimental_producer_deliveries=args.experimental_producer_deliveries,
        experimental_complete_price_observations=args.experimental_complete_price_observations,
        experimental_surplus_rule=args.experimental_surplus_rule,
        experimental_consumption_rule=args.experimental_consumption_rule,
        experimental_retail_hold_bid=args.experimental_retail_hold_bid,
        experimental_trade_memory=args.experimental_trade_memory,
        tce_f64=args.tce_f64,
        experimental_no_roundtrip=args.experimental_no_roundtrip,
        experimental_session_disable_replan_cache=args.experimental_session_disable_replan_cache,
        experimental_session_disable_offer_prefilter=args.experimental_session_disable_offer_prefilter,
        experimental_session_pairwise_offer_exhaustion=(
            args.experimental_session_pairwise_offer_exhaustion
            or not args.experimental_session_global_offer_exhaustion
        ),
        experimental_session_candidate_depth=args.experimental_session_candidate_depth,
        seed=args.seed,
        initial_transparency=args.initial_transparency,
        talent_probability=args.talent_probability,
        use_value_price_floor_fraction=args.use_value_price_floor_fraction,
        lifestyle_promotion_threshold=args.lifestyle_promotion_threshold,
    )
    if args.experimental_parallel_phenomenon_exchange:
        print(
            "warning: --experimental-parallel-phenomenon-exchange is the deprecated wave-based phenomenon path; "
            "new phenomenon runs should use --experimental-session-clearing-phenomenon-exchange.",
            file=sys.stderr,
        )

    if args.dashboard:
        serve_dashboard(
            host=args.host,
            port=args.port,
            config=config,
            backend_name=args.backend,
            batch_cycles=args.batch_cycles,
            artifact_dir=args.dashboard_run_dir,
        )
        return 0

    if args.summarize_run_dir:
        summary = summarize_run_artifact(args.summarize_run_dir)
        flags = summary['phenomenon_flags']
        print(
            f"artifact_summary run={Path(args.summarize_run_dir).resolve()} "
            f"samples={summary['sample_count']} cycles={summary['first_cycle']}..{summary['last_cycle']} "
            f"production_grew={flags['production_grew']} rare_money_emerged={flags['rare_money_emerged']} "
            f"utility_peaked_before_end={flags['utility_peaked_before_end']} friction_rose={flags['friction_rose']} "
            f"living_inequality_high={flags['living_standard_inequality_high']}"
        )
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0

    if args.compare_native_post_period:
        summary = run_native_post_period_comparison(
            cycles=args.cycles,
            seeds=args.compare_seeds or [args.seed],
            config=config,
            backend_name=args.backend,
            output_path=args.compare_output,
        )
        benchmark = summary['benchmark']
        print(
            f"native_post_period seeds={len(summary['seeds'])} cycles={summary['cycles']} "
            f"matched_seeds={summary['matched_seed_count']} mismatches={summary['mismatch_count']} "
            f"reference_seconds={benchmark['reference_seconds']:.6f} target_seconds={benchmark['target_seconds']:.6f} "
            f"speedup={benchmark['speedup_vs_reference']:.4f}"
        )
        if summary['mismatch_examples']:
            first = summary['mismatch_examples'][0]
            example = first['field_mismatch_examples'][0] if first['field_mismatch_examples'] else None
            detail = 'none'
            if example is not None:
                detail = example.get('field', str(example))
            print(
                f"first_post_period_mismatch seed={first['seed']} cycle={first['cycle']} agent={first['agent_id']} field={detail}"
            )
        if args.compare_output:
            print(f"comparison_output={Path(args.compare_output).resolve()}")
        return 0

    if args.compare_native_stage_math_trace:
        summary = run_native_stage_math_trace_comparison(
            cycles=args.cycles,
            seeds=args.compare_seeds or [args.seed],
            config=config,
            backend_name=args.backend,
            output_path=args.compare_output,
        )
        benchmark = summary['benchmark']
        print(
            f"native_stage_math_trace seeds={len(summary['seeds'])} cycles={summary['cycles']} "
            f"matched_seeds={summary['matched_seed_count']} mismatches={summary['mismatch_count']} "
            f"reference_seconds={benchmark['reference_seconds']:.6f} target_seconds={benchmark['target_seconds']:.6f} "
            f"speedup={benchmark['speedup_vs_reference']:.4f}"
        )
        if summary['mismatch_examples']:
            first = summary['mismatch_examples'][0]
            example = first['field_mismatch_examples'][0] if first['field_mismatch_examples'] else None
            detail = 'none'
            if example is not None:
                detail = example.get('field', str(example))
            print(
                f"first_stage_math_mismatch seed={first['seed']} cycle={first['cycle']} agent={first['agent_id']} stage={first['stage']} field={detail}"
            )
        if args.compare_output:
            print(f"comparison_output={Path(args.compare_output).resolve()}")
        return 0

    if args.compare_native_exchange_stage:
        summary = run_native_exchange_stage_comparison(
            cycles=args.cycles,
            seeds=args.compare_seeds or [args.seed],
            config=config,
            backend_name=args.backend,
            output_path=args.compare_output,
        )
        benchmark = summary['benchmark']
        print(
            f"native_exchange_stage seeds={len(summary['seeds'])} cycles={summary['cycles']} "
            f"matched_seeds={summary['matched_seed_count']} mismatches={summary['mismatch_count']} "
            f"reference_seconds={benchmark['reference_seconds']:.6f} target_seconds={benchmark['target_seconds']:.6f} "
            f"speedup={benchmark['speedup_vs_reference']:.4f}"
        )
        if summary['mismatch_examples']:
            first = summary['mismatch_examples'][0]
            example = first['field_mismatch_examples'][0] if first['field_mismatch_examples'] else None
            detail = 'none'
            if example is not None:
                detail = example.get('field', str(example))
            print(
                f"first_exchange_stage_mismatch seed={first['seed']} cycle={first['cycle']} agent={first['agent_id']} stage={first['stage']} field={detail}"
            )
        if args.compare_output:
            print(f"comparison_output={Path(args.compare_output).resolve()}")
        return 0

    if args.compare_native_exchange_trace:
        summary = run_native_exchange_stage_trace_comparison(
            cycles=args.cycles,
            seeds=args.compare_seeds or [args.seed],
            config=config,
            backend_name=args.backend,
            output_path=args.compare_output,
        )
        benchmark = summary['benchmark']
        print(
            f"native_exchange_trace seeds={len(summary['seeds'])} cycles={summary['cycles']} "
            f"matched_seeds={summary['matched_seed_count']} mismatches={summary['mismatch_count']} "
            f"reference_seconds={benchmark['reference_seconds']:.6f} target_seconds={benchmark['target_seconds']:.6f} "
            f"speedup={benchmark['speedup_vs_reference']:.4f}"
        )
        if summary['mismatch_examples']:
            first = summary['mismatch_examples'][0]
            print(
                f"first_trace_mismatch seed={first['seed']} cycle={first['cycle']} stage={first.get('stage', 'unknown')} "
                f"agent={first.get('agent_id', 'unknown')} reason={first['reason']}"
            )
        if args.compare_output:
            print(f"comparison_output={Path(args.compare_output).resolve()}")
        return 0

    if args.compare_native_behavior:
        summary = run_native_behavior_comparison(
            cycles=args.cycles,
            seeds=args.compare_seeds or [args.seed],
            config=config,
            backend_name=args.backend,
            output_path=args.compare_output,
            max_runtime_seconds=args.compare_max_seconds,
        )
        benchmark = summary['benchmark']
        mean_delta = summary['mean_final_delta']
        print(
            f"native_behavior seeds={len(summary['seeds'])} cycles={summary['cycles']} "
            f"matched_seeds={summary['matched_seed_count']} mismatches={summary['mismatch_count']} "
            f"completed_seeds={summary.get('completed_seed_count', summary['matched_seed_count'])} "
            f"stopped_early={summary.get('stopped_early', False)} "
            f"reference_seconds={benchmark['reference_seconds']:.6f} target_seconds={benchmark['target_seconds']:.6f} "
            f"speedup={benchmark['speedup_vs_reference']:.4f}"
        )
        print(
            f"mean_final_delta trade={mean_delta['accepted_trade_count']:.4f} volume={mean_delta['accepted_trade_volume']:.4f} "
            f"production={mean_delta['production_total']:.4f} utility={mean_delta['utility_proxy_total']:.4f} "
            f"rare_money={mean_delta['rare_goods_monetary_share']:.6f}"
        )
        if summary['mismatch_examples']:
            first = summary['mismatch_examples'][0]
            print(
                f"first_behavioral_mismatch seed={first['seed']} cycle={first['cycle']} deltas={first['deltas']}"
            )
        if args.compare_output:
            print(f"comparison_output={Path(args.compare_output).resolve()}")
        return 0

    if args.compare_native_cycle:
        summary = run_native_cycle_comparison(
            cycles=args.cycles,
            seeds=args.compare_seeds or [args.seed],
            config=config,
            backend_name=args.backend,
            output_path=args.compare_output,
        )
        benchmark = summary['benchmark']
        print(
            f"native_cycle seeds={len(summary['seeds'])} cycles={summary['cycles']} "
            f"matched_seeds={summary['matched_seed_count']} mismatches={summary['mismatch_count']} "
            f"matched_seeds_tolerant={summary.get('matched_seed_count_tolerant', summary['matched_seed_count'])} "
            f"material_mismatches={summary.get('material_mismatch_count', summary['mismatch_count'])} "
            f"tolerated_boundary_mismatches={summary.get('tolerated_mismatch_count', 0)} "
            f"python_seconds={benchmark['python_seconds']:.6f} native_seconds={benchmark['native_seconds']:.6f} "
            f"speedup={benchmark['speedup_vs_python']:.4f}"
        )
        if summary.get('material_mismatch_examples'):
            first = summary['material_mismatch_examples'][0]
            example = first['field_mismatch_examples'][0] if first['field_mismatch_examples'] else None
            detail = 'none'
            if example is not None:
                detail = example.get('field', str(example))
            print(
                f"first_material_mismatch seed={first['seed']} cycle={first['cycle']} field={detail} "
                f"snapshot_deltas={first['snapshot_deltas']}"
            )
        if summary['mismatch_examples']:
            first = summary['mismatch_examples'][0]
            example = first['field_mismatch_examples'][0] if first['field_mismatch_examples'] else None
            detail = 'none'
            if example is not None:
                detail = example.get('field', str(example))
            print(
                f"first_mismatch seed={first['seed']} cycle={first['cycle']} field={detail} "
                f"snapshot_deltas={first['snapshot_deltas']}"
            )
        if args.compare_output:
            print(f"comparison_output={Path(args.compare_output).resolve()}")
        return 0
    if args.compare_native_search:
        summary = run_native_search_comparison(
            cycles=args.cycles,
            seeds=args.compare_seeds or [args.seed],
            config=config,
            backend_name=args.backend,
            sample_limit=args.compare_native_sample_limit,
            benchmark_iterations=args.compare_native_benchmark_iterations,
            output_path=args.compare_output,
        )
        comparison = summary['comparison']
        benchmark = comparison['benchmark']
        print(
            f"native_search cases={comparison['captured_calls']} mismatches={comparison['mismatch_count']} "
            f"python_seconds={benchmark['python_seconds']:.6f} native_seconds={benchmark['native_seconds']:.6f} "
            f"speedup={benchmark['speedup_vs_python']:.4f}"
        )
        if comparison['mismatch_examples']:
            first = comparison['mismatch_examples'][0]
            print(
                f"first_mismatch seed={first['seed']} cycle={first['cycle']} call_index={first['call_index']} "
                f"python={first['python_result']} native={first['native_result']}"
            )
        if args.compare_output:
            print(f"comparison_output={Path(args.compare_output).resolve()}")
        return 0

    if args.compare_hybrid_consumption:
        if args.compare_frontier_sizes:
            summary = run_hybrid_consumption_frontier_sweep(
                cycles=args.cycles,
                seeds=args.compare_seeds or [args.seed],
                config=config,
                frontier_sizes=args.compare_frontier_sizes,
                backend_name=args.backend,
                output_path=args.compare_output,
            )
            recommended = summary['recommended_frontier']
            recommended_nontrivial = summary.get('recommended_nontrivial_frontier')
            recommended_nontrivial_frontier = 'none'
            if recommended_nontrivial is not None:
                recommended_nontrivial_frontier = str(recommended_nontrivial['frontier_size'])
            print(
                f"frontier_sweep cycles={summary['cycles']} seeds={len(summary['seeds'])} frontiers={summary['frontier_sizes']} "
                f"recommended_frontier={recommended['frontier_size']} recommended_nontrivial_frontier={recommended_nontrivial_frontier}"
            )
            for comparison in summary['comparisons']:
                mean_delta = comparison['mean_delta']
                peak_cycles = comparison['peak_delta_cycles']
                print(
                    f"frontier_result frontier={comparison['frontier_size']} "
                    f"trade_delta={mean_delta['accepted_trade_count']:.4f} volume_delta={mean_delta['accepted_trade_volume']:.4f} "
                    f"production_delta={mean_delta['production_total']:.4f} utility_delta={mean_delta['utility_proxy_total']:.4f} "
                    f"peak_volume_delta={peak_cycles['accepted_trade_volume']['delta']:.4f} "
                    f"peak_production_delta={peak_cycles['production_total']['delta']:.4f}"
                )
            if args.compare_output:
                print(f"comparison_output={Path(args.compare_output).resolve()}")
            return 0

        summary = run_hybrid_consumption_comparison(
            cycles=args.cycles,
            seeds=args.compare_seeds or [args.seed],
            config=config,
            backend_name=args.backend,
            output_path=args.compare_output,
        )
        mean_delta = summary['mean_delta']
        print(
            f"comparison cycles={summary['cycles']} seeds={len(summary['seeds'])} "
            f"trade_delta={mean_delta['accepted_trade_count']:.4f} volume_delta={mean_delta['accepted_trade_volume']:.4f} "
            f"production_delta={mean_delta['production_total']:.4f} utility_delta={mean_delta['utility_proxy_total']:.4f} "
            f"rare_money_delta={mean_delta['rare_goods_monetary_share']:.4f}"
        )
        peak_cycles = summary['peak_delta_cycles']
        print(
            f"cycle_peaks trade_volume_cycle={peak_cycles['accepted_trade_volume']['cycle']} "
            f"trade_volume_delta={peak_cycles['accepted_trade_volume']['delta']:.4f} "
            f"production_cycle={peak_cycles['production_total']['cycle']} "
            f"production_delta={peak_cycles['production_total']['delta']:.4f}"
        )
        hybrid_wave = summary.get('hybrid_wave_diagnostics')
        if hybrid_wave and hybrid_wave['cycles_with_diagnostics'] > 0:
            mean_wave = hybrid_wave['mean_wave']
            no_candidate = hybrid_wave['no_candidate_reasons_total']
            execution_fail = hybrid_wave['execution_failure_reasons_total']
            print(
                f"hybrid_wave cycles={hybrid_wave['cycles_with_diagnostics']} waves={hybrid_wave['wave_count_total']} "
                f"scheduled_per_wave={mean_wave['scheduled']:.4f} executed_per_wave={mean_wave['executed']:.4f} "
                f"qty_per_scheduled={mean_wave['mean_scheduled_quantity_per_exchange']:.4f} qty_per_executed={mean_wave['mean_executed_quantity_per_exchange']:.4f} "
                f"conflicts_total={hybrid_wave['scheduler_conflict_exchanges_total']} exec_fail_total={hybrid_wave['execution_failures_total']} "
                f"retry_exhausted_total={hybrid_wave['retry_exhausted_agents_total']} stalled_waves={hybrid_wave['stalled_waves_total']} "
                f"no_candidate={no_candidate} exec_fail={execution_fail}"
            )
            stage_activation = hybrid_wave.get('stage_activation', {})
            if stage_activation:
                print(
                    f"hybrid_stage surplus_activated={stage_activation.get('surplus_activated', False)} "
                    f"stage_cycles={stage_activation.get('stage_cycle_counts', {})} "
                    f"stage_waves={stage_activation.get('stage_wave_counts', {})} "
                    f"first_cycle_overall={stage_activation.get('first_cycle_overall', {})}"
                )
        if args.compare_output:
            print(f"comparison_output={Path(args.compare_output).resolve()}")
        return 0

    if args.checkpoint_dir or args.resume_from:
        checkpoint_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else Path(args.resume_from)
        if args.resume_from and checkpoint_dir.suffix:
            checkpoint_dir = checkpoint_dir.parent
        summary = run_long_simulation(
            cycles=args.cycles,
            checkpoint_dir=checkpoint_dir,
            config=None if args.resume_from else config,
            backend_name=args.backend,
            checkpoint_every=args.checkpoint_every,
            sample_every=args.sample_every,
            resume_from=args.resume_from,
            compress_checkpoint=not args.uncompressed_checkpoint,
        )
        latest = summary["latest_market"]
        phenomena = summary["phenomena"]
        print(
            f"long_run start={summary['start_cycle']} end={summary['end_cycle']} "
            f"seconds={summary['runtime_seconds']:.2f} utility={latest['utility_proxy_total']:.4f} "
            f"production={latest['production_total']:.2f} rare_money={latest['rare_goods_monetary_share']:.4f} "
            f"value_rare_money={latest.get('value_weighted_rare_goods_monetary_share', 0.0):.4f}"
        )
        print(
            f"analysis production_trend={phenomena['production_trend']:.4f} utility_trend={phenomena['utility_trend']:.4f} "
            f"cycle_strength={phenomena['cycle_strength']:.4f} dominant_period={phenomena['dominant_cycle_length']} "
            f"economy_growing={phenomena['economy_growing']} utility_growing={phenomena['utility_growing']}"
        )
        print(f"artifacts summary={summary['artifacts']['summary_json']} checkpoint={summary['artifacts']['checkpoint_json']}")
        return 0

    service = SimulationService.create(config=config, backend_name=args.backend)
    snapshots = service.step(args.cycles)
    for snapshot in snapshots:
        print(
            f"cycle={snapshot.cycle} fulfilled={snapshot.fulfilled_share:.4f} "
            f"utility={snapshot.utility_proxy_total:.2f} production={snapshot.production_total:.2f} "
            f"stock={snapshot.stock_total:.2f} proposed_trades={snapshot.proposed_trade_count} "
            f"accepted_trades={snapshot.accepted_trade_count} accepted_volume={snapshot.accepted_trade_volume:.2f} "
            f"rare_money={snapshot.rare_goods_monetary_share:.4f} "
            f"value_rare_money={snapshot.value_weighted_rare_goods_monetary_share:.4f}"
        )

    if args.analysis:
        phenomena = service.get_phenomena_snapshot(top_goods=5)
        goods = service.get_goods_snapshot(limit=5)
        print(
            f"analysis cycles={phenomena.cycles_observed} production_trend={phenomena.production_trend:.4f} "
            f"utility_trend={phenomena.utility_trend:.4f} cycle_strength={phenomena.cycle_strength:.4f} "
            f"dominant_period={phenomena.dominant_cycle_length} economy_growing={phenomena.economy_growing} "
            f"utility_growing={phenomena.utility_growing}"
        )
        if goods:
            top = ", ".join(
                f"g{item.good_id}:score={item.monetary_score:.3f}:value_score={item.value_weighted_monetary_score:.3f}:rare={int(item.is_rare)}" for item in goods
            )
            print(f"top_monetary_goods={top}")

    return 0


